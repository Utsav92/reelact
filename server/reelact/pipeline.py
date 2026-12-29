"""Orchestrator: planner -> perception -> generation -> temporal/quality check -> render."""
import base64
import time

import cv2
import numpy as np

from . import config, motion, ops, perception, quality, runtime, safety, store, video

HUMAN_WORDS = ("person", "people", "man", "woman", "face", "hair", "skin", "shirt", "jacket", "dress", "top",
               "outfit", "clothes", "clothing", "coat", "hoodie", "trousers", "pants", "body", "girl", "boy", "me")


def is_human(label):
    words = set((label or "").lower().replace("-", " ").split())
    return bool(words & set(HUMAN_WORDS))


def require_consent(doc, label):
    if is_human(label) and not doc.get("consent"):
        raise PermissionError("Editing a person's appearance needs confirmation that you have their consent "
                              "(tick the consent box in the Inspector).")


def create_project(source, name, start=0.0, seconds=None):
    pid = store.new_id()
    root = store.folder(pid)
    (root / "versions").mkdir(parents=True)
    try:
        meta = video.ingest(source, root / "source.mp4", start, seconds)
        frames = video.read(root / "source.mp4")
    except Exception:
        store.delete(pid)
        raise
    doc = {"id": pid, "name": name, "created": time.time(), "fps": meta["fps"], "width": meta["width"],
           "height": meta["height"], "frames": len(frames), "has_audio": meta["has_audio"], "consent": False,
           "cuts": motion.scene_cuts(frames), "objects": [], "head": "v0", "redo": [],
           "versions": [{"id": "v0", "parent": None, "file": "source.mp4", "operation": "source",
                         "label": "Original", "method": "source", "created": time.time()}]}
    store.log(doc, "Imported media")
    return store.save(doc)


def paint(shape, brush):
    """Rasterise one brush stroke {points, radius} into a mask of the given (h, w)."""
    points = np.array(brush.get("points") or [], float)
    if points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 2000 or not np.isfinite(points).all():
        raise ValueError("Bad brush stroke.")
    radius = int(np.clip(brush.get("radius", 12), 1, 200))
    points = np.clip(points, -1e4, 1e4).round().astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    for a, b in zip(points, points[1:] if len(points) > 1 else points):
        cv2.line(mask, a.tolist(), b.tolist(), 1, radius * 2)
        cv2.circle(mask, b.tolist(), radius, 1, -1)
    cv2.circle(mask, points[0].tolist(), radius, 1, -1)
    return mask.astype(bool)


def _pack(mask):
    return base64.b64encode(cv2.imencode(".png", mask.astype(np.uint8) * 255)[1]).decode()


def add_object(pid, frame_index, points=None, labels=None, box=None, text=None, object_id=None, progress=lambda f: None,
               brush=None):
    """Create a tracked object from a click/box/brush/text, or correct an existing one."""
    doc = store.get(pid)
    frames = video.read(store.folder(pid) / "source.mp4")
    if not 0 <= frame_index < len(frames):
        raise ValueError("Frame out of range.")
    score = None
    if text and not (points or box):
        safety.check_text(text)
        found = perception.detect(frames[frame_index], text)
        if not found:
            raise ValueError(f"'{text}' was not found on frame {frame_index}. Click or box it instead.")
        box, score = found[0]["box"], found[0]["score"]
    existing = next((o for o in doc["objects"] if o["id"] == object_id), None)
    if object_id and not existing:
        raise KeyError("No such object")
    prompt = {"frame": frame_index, "points": points, "labels": labels, "box": box}
    if brush:
        # What you paint is the mask; on an existing object it is added to what is already selected on this frame.
        painted = paint(frames.shape[1:3], brush)
        if existing:
            painted |= store.load_masks(pid, existing["id"])[0][frame_index]
        prompt["mask"] = _pack(painted)
    elif existing and any(p["frame"] == frame_index and p.get("mask") for p in existing["prompts"]):
        # SAM 2 would discard the paint if given a point here, so add or subtract what the point or box selects.
        base = store.load_masks(pid, existing["id"])[0][frame_index]
        image = frames[frame_index]
        if box:
            base = base | perception.segment_image(image, box=box)[0]
        for point, label in zip(points or [], labels or [1] * len(points or [])):
            part = perception.segment_image(image, points=[point])[0]
            base = base | part if label else base & ~part
        prompt = {"frame": frame_index, "points": None, "labels": None, "box": None, "mask": _pack(base)}
    prompts = (existing["prompts"] if existing else []) + [prompt]
    # A correction must be combined with the earlier selection on the same frame.
    merged = {}
    for p in prompts:
        slot = merged.setdefault(p["frame"], {"frame": p["frame"], "points": [], "labels": [], "box": None})
        if p.get("mask"):  # already contains the effect of earlier selections on this frame
            data = np.frombuffer(base64.b64decode(p["mask"]), np.uint8)
            slot.update(mask=cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) > 127, points=[], labels=[], box=None)
        slot["box"] = p.get("box") or slot["box"]
        if p.get("points"):
            slot["points"] += p["points"]
            slot["labels"] += p.get("labels") or [1] * len(p["points"])
    shot = motion.shot_of(frames, frame_index)
    masks, confidence = perception.track(frames, list(merged.values()), shot, progress)
    oid = object_id or f"obj{len(doc['objects']) + 1}_{store.new_id()[:4]}"
    store.save_masks(pid, oid, masks, confidence)
    present = masks.reshape(len(masks), -1).any(1)
    boxes = []
    for m in masks:
        ys, xs = np.nonzero(m)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None)
    doc = store.get(pid)
    record = {"id": oid, "label": existing["label"] if existing else (text or f"object {len(doc['objects']) + 1}"),
              "color": existing["color"] if existing else store.PALETTE[len(doc["objects"]) % len(store.PALETTE)],
              "prompts": prompts, "boxes": boxes, "detection_score": score,
              "present": [bool(v) for v in present], "revision": (existing or {}).get("revision", 0) + 1,
              "confidence": round(float(confidence[present].mean()), 3) if present.any() else 0.0,
              "tracking_ms_per_frame": runtime.timings.get("tracking", {}).get("ms_per_frame")}
    doc["objects"] = [record if o["id"] == oid else o for o in doc["objects"]] if existing else doc["objects"] + [record]
    store.log(doc, f"{'Corrected' if existing else 'Segmented'} {record['label']}", frame=frame_index)
    store.save(doc)
    return record


def auto_segment(pid, frame_index, text="person, chair, car, table, bag, bottle, laptop, dog, cat", limit=4, progress=lambda f: None):
    doc = store.get(pid)
    frames = video.read(store.folder(pid) / "source.mp4")
    found, chosen = perception.detect(frames[frame_index], text, 0.35), []
    for d in found:
        def overlap(a, b):
            x = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
            return x / max(area(a) + area(b) - x, 1)
        if all(overlap(d["box"], c["box"]) < 0.6 for c in chosen):
            chosen.append(d)
    created = []
    for i, d in enumerate(chosen[:limit]):
        record = add_object(pid, frame_index, box=d["box"],
                            progress=lambda f, i=i: progress((i + f) / min(len(chosen), limit)))
        doc = store.get(pid)
        for o in doc["objects"]:
            if o["id"] == record["id"]:
                o["label"], o["detection_score"] = d["label"], d["score"]
                record = o
        store.save(doc)
        created.append(record)
    return created


def _objects_for(pid, step, object_ids, frame_index, progress):
    if object_ids:
        return object_ids
    target = step.get("target")
    if not target:
        return []
    doc = store.get(pid)
    for o in doc["objects"]:
        if o["label"].lower() == target.lower():
            return [o["id"]]
    return [add_object(pid, frame_index, text=target, progress=progress)["id"]]


def apply_step(pid, step, object_ids=None, frame_index=0, image=None, keyframes=None, progress=lambda f: None):
    name = step["operation"]
    if name not in ops.REGISTRY:
        raise ValueError(f"Unknown operation '{name}'.")
    spec = ops.REGISTRY[name]
    params = {**spec["params"], **(step.get("params") or {})}
    safety.check_text(params.get("prompt"))
    doc = store.get(pid)
    wants_mask = spec["needs_mask"] or bool(object_ids) or bool(step.get("target"))
    ids = []
    if wants_mask:
        ids = _objects_for(pid, step, object_ids, frame_index, lambda f: progress(f * 0.3))
        doc = store.get(pid)
    labels = [o["label"] for o in doc["objects"] if o["id"] in ids]
    if name in ("generate_object", "recolor", "remove_object", "move_object"):
        for label in labels + [step.get("target"), params.get("prompt")]:
            require_consent(doc, label)
    if name == "stylize":
        require_consent(doc, "person" if not ids else " ".join(labels))
    start = time.perf_counter()
    current = video.read(store.video_path(doc))
    source = video.read(store.folder(pid) / "source.mp4")
    masks = store.union_masks(doc, ids) if ids else None
    ctx = ops.Context(current, doc["fps"], masks, lambda: perception.depth(source), image,
                      lambda f: progress(0.3 + f * 0.55))
    result = spec["fn"](ctx, params)
    result = ops.apply_keyframes(current, result, keyframes)
    render_seconds = time.perf_counter() - start
    progress(0.88)
    metrics = quality.evaluate(current, result, masks,
                               params.get("prompt") if spec["method"] in ("generative", "hybrid") else None,
                               "preserved" if name == "replace_background" else "edited")
    vid = f"v{store.new_id()[:6]}"
    video.write(store.folder(pid) / "versions" / f"{vid}.mp4", result, doc["fps"],
                audio_from=store.folder(pid) / "source.mp4" if doc["has_audio"] else None)
    doc = store.get(pid)
    doc["versions"].append({"id": vid, "parent": doc["head"], "file": f"versions/{vid}.mp4", "operation": name,
                            "label": spec["label"], "method": spec["method"], "params": params, "objects": ids,
                            "keyframes": keyframes, "seconds": round(render_seconds, 2), "metrics": metrics,
                            "created": time.time()})
    doc["head"], doc["redo"] = vid, []
    store.log(doc, f"Applied {spec['label']}", version=vid, params=params)
    store.save(doc)
    progress(1.0)
    return vid


def apply_plan(pid, steps, object_ids=None, frame_index=0, progress=lambda f: None):
    n = len(steps)
    return [apply_step(pid, step, object_ids if ops.REGISTRY.get(step["operation"], {}).get("needs_mask") and
                       step["operation"] != "replace_background" else None,
                       frame_index, progress=lambda f, i=i: progress((i + f) / n))
            for i, step in enumerate(steps)]


def undo(pid):
    doc = store.get(pid)
    parent = store.version(doc)["parent"]
    if parent:
        doc["redo"].append(doc["head"])
        doc["head"] = parent
        store.log(doc, "Undo")
    return store.save(doc)


def redo(pid):
    doc = store.get(pid)
    if doc["redo"]:
        doc["head"] = doc["redo"].pop()
        store.log(doc, "Redo")
    return store.save(doc)


def checkout(pid, vid):
    doc = store.get(pid)
    store.version(doc, vid)
    doc["head"], doc["redo"] = vid, []
    store.log(doc, "Checked out version", version=vid)
    return store.save(doc)
