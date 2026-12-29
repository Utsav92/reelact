"""Exports: video presets, frames, masks, depth, transparency, project JSON."""
import json
import subprocess
import zipfile

import cv2
import numpy as np

from . import analysis, diffusion, motion, store, video

ASPECTS = {"source": None, "9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0, "4:5": 4 / 5}


def _folder(pid):
    path = store.folder(pid) / "exports"
    path.mkdir(exist_ok=True)
    return path


def output_size(width, height, aspect, resolution):
    ratio = ASPECTS[aspect] or width / height
    short = int(resolution) if resolution else min(width, height)
    w, h = (short, short / ratio) if ratio < 1 else (short * ratio, short)
    return int(round(w / 2) * 2), int(round(h / 2) * 2)


def reframe(frame, size, fit):
    w, h = size
    sh, sw = frame.shape[:2]
    if fit == "crop":
        scale = max(w / sw, h / sh)
        r = cv2.resize(frame, (max(w, int(np.ceil(sw * scale))), max(h, int(np.ceil(sh * scale)))), interpolation=cv2.INTER_LANCZOS4)
        y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
        return r[y:y + h, x:x + w]
    scale = min(w / sw, h / sh)
    r = cv2.resize(frame, (int(sw * scale) // 2 * 2, int(sh * scale) // 2 * 2), interpolation=cv2.INTER_LANCZOS4)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def extend(frames, size, progress=lambda f: None):
    """Fit the clip inside `size` and generate the surroundings: one plate per shot, moved with the camera."""
    w, h = size
    sh, sw = frames.shape[1:3]
    scale = min(w / sw, h / sh)
    iw, ih = int(sw * scale) // 2 * 2, int(sh * scale) // 2 * 2
    x, y = (w - iw) // 2, (h - ih) // 2
    inner = np.stack([cv2.resize(np.ascontiguousarray(f), (iw, ih), interpolation=cv2.INTER_LANCZOS4) for f in frames])
    if iw >= w - 2 and ih >= h - 2:
        return [cv2.resize(f, size) for f in inner]
    feather = np.ones((ih, iw), np.float32)
    ramp = max(min(iw, ih) // 40, 4)
    for i in range(ramp):
        if x:
            feather[:, i] = feather[:, -1 - i] = i / ramp
        if y:
            feather[i] = feather[-1 - i] = i / ramp
    out = []
    for start, end in motion.shots(inner):
        key = (start + end) // 2
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[y:y + ih, x:x + iw] = inner[key]
        hole = np.ones((h, w), bool)
        hole[y:y + ih, x:x + iw] = False
        plate = diffusion.outpaint(canvas, hole, "empty background, soft focus, plain continuation of the walls and surroundings")
        path = motion.camera_path(inner[start:end])
        # A moving subject in a locked-off shot can fool the estimate; ignore motion under 3% of the frame.
        corners = np.float64([[[0, 0], [iw, 0], [iw, ih], [0, ih]]])
        if max(np.abs(cv2.perspectiveTransform(corners, m) - corners).max() for m in path) < 0.03 * max(iw, ih):
            path = [np.eye(3)] * (end - start)
        shift = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)
        anchor = np.linalg.inv(path[key - start])
        for i in range(start, end):
            matrix = shift @ path[i - start] @ anchor @ np.linalg.inv(shift)
            back = cv2.warpPerspective(plate, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            alpha = feather[..., None]
            back[y:y + ih, x:x + iw] = back[y:y + ih, x:x + iw] * (1 - alpha) + inner[i] * alpha
            out.append(back.astype(np.uint8))
            progress((i + 1) / len(inner))
    return out


def run(pid, kind="video", container="mp4", aspect="source", resolution=None, fit="pad", label_ai=True,
        frame=0, object_id=None, audio_file=None, start_frame=0, end_frame=None):
    doc = store.get(pid)
    out = _folder(pid)
    version = store.version(doc)
    current = store.video_path(doc)
    if not 0 <= frame < doc["frames"]:
        raise ValueError("Frame out of range.")
    if kind == "video":
        if container not in ("mp4", "mov") or aspect not in ASPECTS or str(resolution or "480") not in ("480", "720", "1080"):
            raise ValueError("Unsupported export preset.")
        first, last = max(int(start_frame), 0), int(end_frame if end_frame is not None else doc["frames"] - 1)
        frames = video.read(current)[first:last + 1]
        if not len(frames):
            raise ValueError("The trim range is empty.")
        size = output_size(doc["width"], doc["height"], aspect, resolution)
        if fit not in ("pad", "crop", "extend"):
            raise ValueError("Unknown fit mode.")
        edited = version["id"] != "v0" or fit == "extend"

        def render(f):
            f = np.ascontiguousarray(f if fit == "extend" else reframe(f, size, fit))
            if label_ai and edited:
                scale = max(0.4, size[0] / 1100)
                org = (10, size[1] - 12)
                cv2.putText(f, "AI-edited", org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(f, "AI-edited", org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
            return f
        suffix = "_newaudio" if audio_file else ""
        file = out / f"{doc['id']}_{version['id']}_{aspect.replace(':', 'x')}_{resolution or 'src'}_{fit}{suffix}.{container}"
        audio = audio_file or (store.folder(pid) / "source.mp4" if doc["has_audio"] else None)
        if fit == "extend":
            frames = extend(frames, size)
        video.write(file, [render(f) for f in frames], doc["fps"], audio_from=audio,
                    audio_start=0.0 if audio_file else first / doc["fps"])
    elif kind == "frame":
        file = out / f"frame_{frame:04d}.png"
        cv2.imwrite(str(file), video.read(current)[frame][..., ::-1])
    elif kind in ("masks", "transparent"):
        ids = [object_id] if object_id else [o["id"] for o in doc["objects"]]
        if not ids:
            raise ValueError("No objects to export.")
        if kind == "masks":
            file = out / "masks.zip"
            with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as z:
                for oid in ids:
                    for i, m in enumerate(store.load_masks(pid, oid)[0]):
                        z.writestr(f"{oid}/{i:04d}.png", cv2.imencode(".png", m.astype(np.uint8) * 255)[1].tobytes())
        else:
            video.check_disk()
            masks = store.union_masks(doc, ids)
            frames = video.read(current)
            file = out / "transparent_prores4444.mov"
            proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s",
                                     f"{doc['width']}x{doc['height']}", "-r", str(doc["fps"]), "-i", "-",
                                     "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(file)],
                                    stdin=subprocess.PIPE)
            for f, m in zip(frames, masks):
                proc.stdin.write(np.dstack([f, m.astype(np.uint8) * 255]).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg failed to encode the transparent video.")
    elif kind == "depth":
        return analysis.run(pid, "depth")["file"]
    elif kind == "pointcloud":
        return analysis.point_cloud(pid, frame)["file"]
    elif kind in ("project", "history"):
        file = out / f"{kind}.json"
        file.write_text(json.dumps(doc if kind == "project" else doc["history"], indent=2))
    else:
        raise ValueError("Unknown export kind.")
    return f"exports/{file.name}"
