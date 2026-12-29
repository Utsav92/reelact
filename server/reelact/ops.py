"""Edit operations. Each takes a Context and params and returns new frames.

`method` states honestly how pixels are produced:
  generative      diffusion model output (keyframe + optical-flow propagation)
  hybrid          generated or reconstructed content composited over tracked masks
  compositing     deterministic pixel math over real model masks/depth
  effect          deterministic filter
"""
import cv2
import numpy as np

from . import diffusion, motion, perception

REGISTRY = {}


def op(name, method, label, needs_mask=False, params=None):
    def register(fn):
        REGISTRY[name] = {"fn": fn, "method": method, "label": label, "needs_mask": needs_mask,
                          "params": params or {}}
        return fn
    return register


class Context:
    def __init__(self, frames, fps, masks=None, depth_fn=None, image=None, progress=lambda f: None):
        self.frames, self.fps, self.masks, self.image, self.progress = frames, fps, masks, image, progress
        self._depth = None
        self._depth_fn = depth_fn or (lambda: perception.depth(frames))

    @property
    def depth(self):
        if self._depth is None:
            self._depth = self._depth_fn()
        return self._depth

    def selection(self):
        if self.masks is None or not self.masks.any():
            raise ValueError("Select an object first (this edit needs a mask).")
        return self.masks


def soft(mask, sigma=1.5):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)[..., None]


def blend(a, b, alpha):
    return np.clip(a * (1 - alpha) + b * alpha, 0, 255).astype(np.uint8)


COLORS = {"red": (185, 28, 40), "blue": (30, 80, 200), "green": (25, 130, 70), "yellow": (225, 185, 30),
          "orange": (220, 105, 20), "purple": (115, 55, 165), "pink": (215, 80, 140), "black": (28, 28, 30),
          "white": (235, 235, 232), "brown": (110, 70, 40), "grey": (125, 125, 128), "gray": (125, 125, 128),
          "gold": (200, 160, 60), "teal": (20, 140, 140), "navy": (25, 40, 90)}


def parse_color(value):
    value = str(value or "").strip().lower()
    if value.startswith("#") and len(value) == 7:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    for name, rgb in COLORS.items():
        if name in value:
            return rgb
    raise ValueError(f"Unknown colour '{value}'. Use a name like red or a #rrggbb value.")


@op("recolor", "compositing", "Recolour (keeps shading)", True, {"color": "red"})
def recolor(ctx, p):
    masks = ctx.selection()
    target = cv2.cvtColor(np.uint8([[parse_color(p.get("color", "red"))]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    # One reference lightness for the clip, so exposure does not pump frame to frame.
    values = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2LAB)[..., 0][m] for f, m in zip(ctx.frames[::6], masks[::6]) if m.any()]
    reference = float(np.median(np.concatenate(values))) if values else 128.0
    out = []
    for i, (frame, mask) in enumerate(zip(ctx.frames, masks)):
        if not mask.any():
            out.append(frame)
            continue
        lab = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] = target[0] + (lab[..., 0] - reference) * 0.85
        lab[..., 1:] = target[1:]
        painted = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        out.append(blend(frame, painted, soft(mask)))
        ctx.progress((i + 1) / len(ctx.frames))
    return np.stack(out)


def propagate_keyframe(ctx, masks, render, base=None, refresh=None, refresh_every=12):
    """Generate on a keyframe per shot, then carry it along optical flow.

    With `base` (a per-frame colour-painted clip) only the generated *detail* is carried, and it fades out wherever
    flow is unreliable, so geometry always follows the source. Without it the pixels are carried, and `refresh`
    re-sharpens them every few frames to limit drift.
    """
    frames = ctx.frames
    out = np.ascontiguousarray(frames).copy()
    done = 0
    for start, end in motion.shots(frames):
        areas = masks[start:end].reshape(end - start, -1).sum(1)
        if not areas.any():
            continue
        key = start + int(areas.argmax())
        generated = render(key)
        out[key] = blend(frames[key], generated, soft(masks[key]))
        for direction, stop in ((1, end), (-1, start - 1)):
            carried = generated if base is None else generated.astype(np.float32) - base[key]
            valid = masks[key].astype(np.float32)
            for step, i in enumerate(range(key + direction, stop, direction), 1):
                back = motion.flow(frames[i], frames[i - direction])
                carried = motion.warp(carried, back)
                valid = motion.warp(valid, back)
                if base is not None:
                    # Forward-backward check: drop detail where the flow does not round-trip.
                    forward = motion.flow(frames[i - direction], frames[i])
                    error = np.linalg.norm(back + motion.warp(forward, back), axis=2)
                    valid *= np.clip(1.5 - error / 2, 0, 1).astype(np.float32) * 0.97
                    if masks[i].any():
                        weight = cv2.GaussianBlur(valid, (0, 0), 3)[..., None]
                        painted = np.clip(base[i] + carried * weight, 0, 255)
                        out[i] = blend(frames[i], painted, soft(masks[i]))
                elif masks[i].any():
                    holes = (masks[i] & (valid < 0.5)).astype(np.uint8)
                    if holes.any():
                        carried = cv2.inpaint(carried, holes, 4, cv2.INPAINT_TELEA)
                        valid = np.maximum(valid, holes.astype(np.float32))
                    if refresh is not None and step % refresh_every == 0:
                        carried = refresh(i, blend(frames[i], carried, soft(masks[i])))
                    out[i] = blend(frames[i], carried, soft(masks[i]))
                done += 1
                ctx.progress(min(done / len(frames), 1.0))
    return out


@op("generate_object", "generative", "Generative object / material replacement", True,
    {"prompt": "a red leather jacket", "strength": None, "seed": 0, "quality": "per_frame"})
def generate_object(ctx, p):
    masks = ctx.selection()
    words = str(p["prompt"]).lower().split()
    colour = next((c for c in words if c in COLORS), None)
    base = ctx.frames
    if colour:
        # Painting the requested colour first gives the few-step model far stronger guidance.
        base = recolor(Context(ctx.frames, ctx.fps, masks), {"color": colour})
    strength = float(p.get("strength") or (0.75 if colour else 0.9))
    prompt = f"{p['prompt']}, photorealistic, detailed, matching scene lighting"
    seed = int(p.get("seed", 0))
    if p.get("quality", "per_frame") == "per_frame":
        # Same noise, painted base and prompt on every frame: detail persists through fast motion (~3 s per frame).
        out = np.ascontiguousarray(ctx.frames).copy()
        for i, mask in enumerate(masks):
            if mask.sum() > 64:
                painted = diffusion.inpaint(base[i], mask, prompt, min(strength, 0.65) if colour else strength, seed, 8)
                out[i] = blend(ctx.frames[i], painted, soft(mask))
            ctx.progress((i + 1) / len(masks))
        return out
    return propagate_keyframe(ctx, masks, lambda k: diffusion.inpaint(base[k], masks[k], prompt, strength, seed, 8),
                              base=base if colour else None,
                              refresh=lambda i, frame: diffusion.inpaint(frame, masks[i], prompt, 0.5, seed, 8))


@op("remove_object", "hybrid", "Object removal (temporal background reconstruction)", True, {"dilate": 9})
def remove_object(ctx, p):
    masks = ctx.selection()
    size = int(p.get("dilate", 9)) | 1
    grown = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((size, size))) for m in masks]).astype(bool)
    frames, out = ctx.frames, np.ascontiguousarray(ctx.frames).copy()
    h, w = masks.shape[1:]
    for start, end in motion.shots(frames):
        path = motion.camera_path(frames[start:end], grown[start:end])
        sample = np.unique(np.linspace(0, end - start - 1, min(24, end - start)).astype(int))
        # Background observed elsewhere in the shot, aligned into frame 0 coordinates.
        stack = []
        for j in sample:
            inverse = np.linalg.inv(path[j])
            colour = cv2.warpPerspective(np.ascontiguousarray(frames[start + j]), inverse, (w, h)).astype(np.float32)
            seen = cv2.warpPerspective((~grown[start + j]).astype(np.uint8), inverse, (w, h), flags=cv2.INTER_NEAREST)
            colour[seen == 0] = np.nan
            stack.append(colour.astype(np.float16))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                plate = np.nanmedian(np.stack(stack), axis=0)
        known = ~np.isnan(plate[..., 0])
        plate = np.nan_to_num(plate).astype(np.uint8)
        if (~known).any():
            # Never observed: fill once per shot so it stays stable over time.
            hole = (~known).astype(np.uint8)
            plate = cv2.inpaint(plate, hole, 6, cv2.INPAINT_TELEA)
            region = hole.astype(bool) & grown[start]
            if region.sum() > 400 and p.get("generative_fill", True):
                plate = diffusion.inpaint(plate, region, p.get("prompt") or "empty background, seamless, no objects", 0.75)
        for i in range(start, end):
            if grown[i].any():
                matrix = path[i - start]
                aligned = cv2.warpPerspective(plate, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
                # Match local exposure using a ring around the hole.
                ring = cv2.dilate(grown[i].astype(np.uint8), np.ones((21, 21))).astype(bool) & ~grown[i]
                gain = 0.0
                if ring.any():
                    gain = np.clip(frames[i][ring].astype(np.float32).mean(0) - aligned[ring].mean(0), -20, 20)
                out[i] = blend(frames[i], np.clip(aligned + gain, 0, 255), soft(grown[i], 2.5))
            ctx.progress((i + 1) / len(frames))
    return out


@op("move_object", "hybrid", "Move object (reposition and fill behind)", True, {"dx": -0.25, "dy": 0.0, "scale": 1.0})
def move_object(ctx, p):
    """dx/dy are fractions of the frame size; negative is left/up."""
    masks = ctx.selection()
    h, w = masks.shape[1:]
    dx, dy = float(p.get("dx", 0)), float(p.get("dy", 0))
    scale = float(np.clip(float(p.get("scale", 1)), 0.25, 3))
    if abs(dx) > 1 or abs(dy) > 1:
        raise ValueError("dx and dy are fractions of the frame, between -1 and 1.")
    clean = remove_object(ctx, {"dilate": 17})
    ys, xs = np.nonzero(masks[int(masks.reshape(len(masks), -1).sum(1).argmax())])
    cx, cy = float(xs.mean()), float(ys.mean())
    matrix = np.float32([[scale, 0, cx * (1 - scale) + dx * w], [0, scale, cy * (1 - scale) + dy * h]])
    out = []
    for i, frame in enumerate(ctx.frames):
        moved = cv2.warpAffine(np.ascontiguousarray(frame), matrix, (w, h))
        alpha = cv2.warpAffine(masks[i].astype(np.float32), matrix, (w, h))
        out.append(blend(clean[i], moved.astype(np.float32), cv2.GaussianBlur(alpha, (0, 0), 1)[..., None]))
    return np.stack(out)


def cover(image, width, height):
    scale = max(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(np.ceil(image.shape[1] * scale)), int(np.ceil(image.shape[0] * scale))))
    y, x = (resized.shape[0] - height) // 2, (resized.shape[1] - width) // 2
    return resized[y:y + height, x:x + width]


@op("replace_background", "hybrid", "Background replacement (generated or uploaded plate)", True,
    {"prompt": "Tokyo street at night, neon lights", "seed": 0, "relight": 0.25, "follow_camera": True})
def replace_background(ctx, p):
    """The selection is the FOREGROUND to keep."""
    masks = ctx.selection()
    n, h, w = masks.shape
    plate = ctx.image if ctx.image is not None else diffusion.generate(
        f"{p.get('prompt') or 'a photo studio backdrop'}, photorealistic background, no people",
        w, h, int(p.get("seed", 0)), 4)
    big = cover(plate, int(w * 1.16) // 2 * 2, int(h * 1.16) // 2 * 2)
    offset = np.array([[1, 0, -(big.shape[1] - w) / 2], [0, 1, -(big.shape[0] - h) / 2], [0, 0, 1]], float)
    path = motion.camera_path(ctx.frames, masks) if p.get("follow_camera", True) else [np.eye(3)] * n
    relight = float(p.get("relight", 0.25))
    tone = big.reshape(-1, 3).mean(0).astype(np.float32)
    out = []
    for i in range(n):
        back = cv2.warpPerspective(big, path[i] @ offset, (w, h), borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        eroded = cv2.erode(masks[i].astype(np.uint8), np.ones((3, 3)))
        alpha = cv2.GaussianBlur(eroded.astype(np.float32), (0, 0), 1.2)[..., None]
        fore = ctx.frames[i].astype(np.float32)
        fore = fore * (1 - relight) + np.clip(fore * (tone / max(float(tone.mean()), 1)), 0, 255) * relight
        # Light wrap: background colour spills slightly onto the matte edge.
        edge = cv2.GaussianBlur((1 - alpha[..., 0]), (0, 0), 6)[..., None] * alpha * relight * 2
        fore = fore * (1 - edge) + cv2.GaussianBlur(back, (0, 0), 8) * edge
        out.append(blend(back, fore, alpha))
        ctx.progress((i + 1) / n)
    return np.stack(out)


@op("stylize", "generative", "Generative restyle", False,
    {"prompt": "cinematic science fiction film still", "strength": 0.5, "seed": 0, "quality": "per_frame"})
def stylize(ctx, p):
    full = np.ones(ctx.frames.shape[:3], bool) if ctx.masks is None else ctx.masks
    def restyle(i):
        return diffusion.img2img(ctx.frames[i], p["prompt"], float(p.get("strength", 0.5)), int(p.get("seed", 0)))
    if p.get("quality", "per_frame") != "per_frame":
        return propagate_keyframe(ctx, full, restyle)
    # Same seed and prompt on every frame: some flicker, but no smearing when people move.
    out = np.ascontiguousarray(ctx.frames).copy()
    for i, mask in enumerate(full):
        if mask.any():
            out[i] = blend(ctx.frames[i], restyle(i), soft(mask))
        ctx.progress((i + 1) / len(full))
    return out


def per_frame(ctx, fn):
    out = []
    for i, frame in enumerate(ctx.frames):
        styled = np.clip(fn(i, frame.astype(np.float32)), 0, 255).astype(np.uint8)
        if ctx.masks is not None:
            styled = blend(frame, styled, soft(ctx.masks[i]))
        out.append(styled)
        ctx.progress((i + 1) / len(ctx.frames))
    return np.stack(out)


GRADES = {
    "golden_hour": lambda x: x * [1.14, 1.0, 0.78] + [10, 4, 0],
    "night": lambda x: (x / 255) ** 1.55 * 255 * [0.42, 0.52, 0.82] + [2, 5, 14],
    "teal_orange": lambda x: x + (x.mean(-1, keepdims=True) / 255 - 0.5) * [55, 4, -55],
    "noir": lambda x: np.repeat((x @ [0.299, 0.587, 0.114])[..., None], 3, -1) * 1.25 - 28,
    "vintage": lambda x: x * [1.02, 0.95, 0.82] * 0.9 + 24,
    "sci_fi": lambda x: (x - 128) * 1.12 + 128 + [-16, 6, 26],
}


@op("grade", "effect", "Colour grade / time of day", False, {"look": "golden_hour", "amount": 1.0})
def grade(ctx, p):
    look = p.get("look", "golden_hour")
    if look not in GRADES:
        raise ValueError(f"Unknown look. Choose one of {', '.join(GRADES)}.")
    amount = float(p.get("amount", 1.0))
    return per_frame(ctx, lambda i, x: x * (1 - amount) + np.clip(GRADES[look](x), 0, 255) * amount)


def particles(ctx, p, kind):
    n, h, w = ctx.frames.shape[:3]
    amount = float(p.get("amount", 0.6))
    depth = ctx.depth if p.get("depth_aware", True) else None
    rng = np.random.default_rng(int(p.get("seed", 1)))
    layers = []
    for near in (0.25, 0.5, 0.8):
        count = int(amount * w * h / (900 if kind == "snow" else 1400) * (1.1 - near))
        layers.append((near, rng.uniform(0, 1, (count, 2)) * [w, h], rng.uniform(0.8, 1.2, count)))

    def render(i, x):
        base = x.copy()
        for near, position, jitter in layers:
            layer = np.zeros((h, w), np.float32)
            t = i / ctx.fps
            if kind == "snow":
                xs = (position[:, 0] + np.sin(t * 2 * jitter + position[:, 1]) * 8 * near) % w
                ys = (position[:, 1] + t * h * 0.28 * near * jitter) % h
                for px, py in zip(xs.astype(int), ys.astype(int)):
                    cv2.circle(layer, (int(px), int(py)), max(1, int(near * 3)), 1.0, -1, cv2.LINE_AA)
            else:
                xs = (position[:, 0] + t * w * 0.12) % w
                ys = (position[:, 1] + t * h * 1.6 * near * jitter) % h
                for px, py in zip(xs.astype(int), ys.astype(int)):
                    cv2.line(layer, (int(px), int(py)), (int(px + 6 * near), int(py + 34 * near)), 0.55, 1, cv2.LINE_AA)
            if depth is not None:
                layer *= depth[i] < near + 0.15  # scene objects nearer than the layer occlude it
            base = base + layer[..., None] * (245 - base) * (0.9 if kind == "snow" else 0.6)
        cool = [0.93, 0.97, 1.06] if kind == "snow" else [0.82, 0.87, 0.95]
        return base * (1 - amount * 0.35) + base * cool * amount * 0.35
    return per_frame(ctx, render)


@op("snow", "effect", "Snowfall (depth-occluded)", False, {"amount": 0.6})
def snow(ctx, p):
    return particles(ctx, p, "snow")


@op("rain", "effect", "Rain (depth-occluded)", False, {"amount": 0.6})
def rain(ctx, p):
    return particles(ctx, p, "rain")


@op("fog", "compositing", "Atmospheric fog (depth)", False, {"amount": 0.6})
def fog(ctx, p):
    depth, amount = ctx.depth, float(p.get("amount", 0.6))
    colour = np.array([205, 210, 218], np.float32)

    def render(i, x):
        alpha = (1 - depth[i])[..., None] ** 1.4 * amount
        return x * (1 - alpha) + colour * alpha
    return per_frame(ctx, render)


@op("depth_of_field", "compositing", "Depth of field (depth)", False, {"focus": None, "amount": 0.6})
def depth_of_field(ctx, p):
    depth, amount = ctx.depth, float(p.get("amount", 0.6))
    focus = p.get("focus")
    if focus is None:  # auto: the nearer part of the middle of the picture, where the subject usually is
        h, w = depth.shape[1:]
        focus = np.percentile(depth[:, h // 4:3 * h // 4, w // 4:3 * w // 4], 75)
    focus = float(focus)
    if ctx.masks is not None and ctx.masks.any():
        focus = float(np.median(depth[ctx.masks]))
    out = []
    for i, frame in enumerate(ctx.frames):
        blurred = cv2.GaussianBlur(np.ascontiguousarray(frame), (0, 0), 1 + 9 * amount)
        weight = np.clip((np.abs(depth[i] - focus) - 0.08) * 3, 0, 1)
        if ctx.masks is not None:
            weight *= ~ctx.masks[i]
        out.append(blend(frame, blurred, cv2.GaussianBlur(weight.astype(np.float32), (0, 0), 3)[..., None]))
        ctx.progress((i + 1) / len(ctx.frames))
    return np.stack(out)


@op("relight", "compositing", "Directional relight (depth normals)", False,
    {"azimuth": 45, "elevation": 35, "amount": 0.6, "warmth": 0.3})
def relight(ctx, p):
    depth = ctx.depth
    az, el = np.radians(float(p.get("azimuth", 45))), np.radians(float(p.get("elevation", 35)))
    light = np.array([np.cos(el) * np.sin(az), -np.sin(el), np.cos(el) * np.cos(az)], np.float32)
    amount, warmth = float(p.get("amount", 0.6)), float(p.get("warmth", 0.3))
    tint = np.array([1 + 0.25 * warmth, 1.0, 1 - 0.3 * warmth], np.float32)

    def render(i, x):
        smooth = cv2.GaussianBlur(depth[i], (0, 0), 3) * 60
        gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        normal = np.dstack([-gx, -gy, np.ones_like(smooth)])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        lambert = np.clip(normal @ light, 0, 1)[..., None]
        return x * (1 - amount * 0.45) + x * (0.25 + lambert) * tint * amount * 0.75
    return per_frame(ctx, render)


@op("grain", "effect", "Film grain", False, {"amount": 0.4})
def grain(ctx, p):
    amount = float(p.get("amount", 0.4))
    rng = np.random.default_rng(3)
    return per_frame(ctx, lambda i, x: x + rng.normal(0, 18 * amount, x.shape[:2])[..., None])


@op("isolate", "compositing", "Isolate object (green screen)", True, {})
def isolate(ctx, p):
    green = np.array([0, 177, 64], np.float32)
    masks = ctx.selection()
    return np.stack([blend(np.broadcast_to(green, f.shape), f.astype(np.float32), soft(m, 1))
                     for f, m in zip(ctx.frames, masks)])


def apply_keyframes(before, after, keyframes):
    """Per-frame layer opacity: keyframes = [[frame, 0..1], ...]."""
    if not keyframes:
        return after
    points = sorted((int(f), float(v)) for f, v in keyframes)
    weights = np.interp(np.arange(len(before)), [f for f, _ in points], [v for _, v in points])
    return np.stack([blend(a.astype(np.float32), b.astype(np.float32), float(np.clip(w, 0, 1)))
                     for a, b, w in zip(before, after, weights)])
