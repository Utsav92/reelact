"""Synthetic clips with exact ground-truth masks (no third-party footage)."""
from pathlib import Path

import cv2
import numpy as np


def clip(n=48, w=640, h=360, seed=0, occlude=False):
    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.uniform(60, 200, (h, w + 2 * n, 3)).astype(np.float32), (0, 0), 3)
    texture = np.clip((texture - 130) * 2.5 + 130, 0, 255).astype(np.uint8)
    frames, masks = [], []
    for i in range(n):
        frame = np.ascontiguousarray(texture[:, i:i + w]).copy()  # camera pans 1 px per frame
        mask = np.zeros((h, w), np.uint8)
        cx, cy = 140 + i * 6, h // 2 + int(30 * np.sin(i / 7))
        cv2.ellipse(mask, (cx, cy), (55, 80), 0, 0, 360, 1, -1)
        frame[mask > 0] = (200, 40, 50)
        for k in range(-2, 3):
            cv2.line(frame, (cx - 30, cy + k * 25), (cx + 30, cy + k * 25 + 8), (245, 225, 90), 5)
        frame[(mask == 0) & (frame[..., 0] == 245)] = 0
        frame = np.where(mask[..., None] > 0, frame, texture[:, i:i + w])
        if occlude:
            x = w // 2
            frame = np.ascontiguousarray(frame)
            frame[:, x:x + 45] = (30, 90, 60)
            mask[:, x:x + 45] = 0
        frames.append(np.ascontiguousarray(frame))
        masks.append(mask.astype(bool))
    return np.stack(frames), np.stack(masks)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
    from reelact import video
    out = Path(__file__).resolve().parents[1] / "samples"
    out.mkdir(exist_ok=True)
    video.write(out / "synthetic_pan.mp4", clip()[0], 24)
    video.write(out / "synthetic_occlusion.mp4", clip(occlude=True)[0], 24)
    print("wrote", out)
