"""Turn an instruction into structured edit steps with a local vision-language model (MLX)."""
import json
import re

from PIL import Image

from . import config, ops, runtime, safety

SCHEMA = """You are the editing planner of a video editor. Look at the frame and convert the instruction into JSON.
Operations (use only these names):
- recolor {color}: change only the colour of an object.
- generate_object {prompt}: replace an object, garment or surface, or change its material/texture.
- remove_object {}: erase an object.
- move_object {dx, dy}: reposition an object. dx/dy are fractions of the frame; left and up are negative.
- replace_background {prompt}: keep the foreground subject, swap everything else. target = the subject to KEEP.
- stylize {prompt, strength 0.3-0.7}: repaint the whole frame in a style or turn the room into something else.
- grade {look: golden_hour|night|teal_orange|noir|vintage|sci_fi}
- snow {amount 0-1}, rain {amount 0-1}, fog {amount 0-1}
- depth_of_field {amount 0-1}, relight {amount 0-1, warmth -1..1}, grain {amount 0-1}
Reply with ONLY this JSON:
{"steps":[{"operation":"...","target":"short noun phrase of the visible object, or null","params":{},"preserve":["..."]}]}
Examples:
"make my shirt blue" -> {"steps":[{"operation":"recolor","target":"shirt","params":{"color":"blue"},"preserve":["face","background"]}]}
"put me on the moon and make it grainy" -> {"steps":[{"operation":"replace_background","target":"person","params":{"prompt":"surface of the moon, black sky"},"preserve":["person"]},{"operation":"grain","target":null,"params":{"amount":0.5},"preserve":[]}]}
Instruction: """


def _load():
    from mlx_vlm import load
    return load(config.MODELS["planner"])


def _vlm(instruction, frame, history):
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template
    with runtime.lock:
        model, processor = runtime.get("planner", _load)
        text = SCHEMA + json.dumps(instruction)
        if history:
            text += "\nEdits already accepted (keep them, do not repeat): " + "; ".join(history[-6:])
        prompt = apply_chat_template(processor, model.config, text, num_images=1)
        image = Image.fromarray(frame)
        image.thumbnail((640, 640))
        with runtime.timed("planning"):
            out = generate(model, processor, prompt, [image], max_tokens=500, temperature=0.0, verbose=False)
    return getattr(out, "text", out)


RULES = [
    (r"\bmove\s+(?:the |this |my )?(?P<t>[\w ]+?)\s+(?:to the )?(?P<d>left|right|up|down)", "move_object",
     lambda m: {"dx": {"left": -0.25, "right": 0.25}.get(m["d"], 0.0), "dy": {"up": -0.2, "down": 0.2}.get(m["d"], 0.0)}),
    (r"\b(remove|erase|delete|get rid of)\s+(?:the |a |my )?(?P<t>[\w ]+)", "remove_object", lambda m: {}),
    (r"\bbackground\b.*?\b(?:with|to|into)\s+(?P<p>.+)", "replace_background", lambda m: {"prompt": m["p"]}),
    (r"\bsnow", "snow", lambda m: {"amount": 0.6}),
    (r"\brain", "rain", lambda m: {"amount": 0.6}),
    (r"\bfog|\bmist", "fog", lambda m: {"amount": 0.6}),
    (r"golden hour|sunset", "grade", lambda m: {"look": "golden_hour"}),
    (r"night", "grade", lambda m: {"look": "night"}),
    (r"noir|black and white", "grade", lambda m: {"look": "noir"}),
    (r"\b(?:change|replace|turn)\s+(?:the |my )?(?P<t>[\w ]+?)\s+(?:into|to|with)\s+(?P<p>.+)", "generate_object", lambda m: {"prompt": m["p"]}),
]


def rules(instruction):
    steps = []
    for clause in re.split(r"\band then\b|;|\bthen\b|\. ", instruction.lower()):
        for pattern, name, params in RULES:
            match = re.search(pattern, clause)
            if match:
                groups = match.groupdict()
                target = (groups.get("t") or "").strip() or ("person" if name == "replace_background" else None)
                steps.append({"operation": name, "target": target, "params": params(groups), "preserve": []})
                break
    return steps


def validate(steps):
    clean = []
    for step in steps if isinstance(steps, list) else []:
        name = step.get("operation") if isinstance(step, dict) else None
        if name not in ops.REGISTRY:
            continue
        spec = ops.REGISTRY[name]
        params = {**spec["params"], **{k: v for k, v in (step.get("params") or {}).items() if v not in (None, "")}}
        target = step.get("target")
        target = None if target in (None, "", "null") else str(target)
        if name == "replace_background":
            target = target or "person"
        safety.check_text(params.get("prompt"))
        clean.append({"operation": name, "target": target, "params": params, "method": spec["method"],
                      "label": spec["label"], "needs_mask": spec["needs_mask"],
                      "preserve": [str(x) for x in step.get("preserve") or []]})
    return clean


def plan(instruction, frame, history=()):
    safety.check_text(instruction)
    source, warning = "vision-language model", None
    try:
        text = _vlm(instruction, frame, list(history))
        match = re.search(r"\{.*\}", text, re.S)
        steps = validate(json.loads(match.group(0))["steps"]) if match else []
        if not steps:
            raise ValueError("the model returned no usable steps")
    except safety.Refused:
        raise
    except Exception as error:
        source, warning = "keyword rules", f"The vision-language planner was not used: {str(error)[:200]}"
        steps = validate(rules(instruction))
    return {"instruction": instruction, "planner": source, "model": config.MODELS["planner"] if source != "keyword rules" else None,
            "warning": warning, "steps": steps}
