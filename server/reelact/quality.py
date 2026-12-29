"""Measured quality metrics between a clip and its edit."""
import numpy as np
import torch
from PIL import Image

from . import config, motion, runtime


def warping_error(frames, reference=None):
    """Mean absolute error between frame t and frame t-1 warped by optical flow (0-255 scale).

    Flow is computed on `reference` (the original clip) so an edit cannot hide its own flicker.
    """
    reference = frames if reference is None else reference
    cuts = set(motion.scene_cuts(reference))
    errors = []
    for i in range(1, len(frames)):
        if i in cuts:
            continue
        back = motion.flow(reference[i], reference[i - 1])
        forward = motion.flow(reference[i - 1], reference[i])
        visible = np.linalg.norm(back + motion.warp(forward, back), axis=2) < 1.0  # skip occlusions
        if visible.any():
            warped = motion.warp(np.ascontiguousarray(frames[i - 1]), back).astype(np.float32)
            errors.append(float(np.abs(warped - frames[i])[visible].mean()))
    return errors


def psnr(a, b, where=None):
    diff = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    if where is not None:
        if not where.any():
            return None
        diff = diff[where]
    mse = float(diff.mean())
    return 99.0 if mse < 1e-6 else float(10 * np.log10(255 ** 2 / mse))


def ssim(a, b):
    import cv2
    x, y = motion.gray(a).astype(np.float32), motion.gray(b).astype(np.float32)
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = 6.5025, 58.5225
    return float((((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())


def _clip():
    from transformers import CLIPModel, CLIPProcessor
    name = config.MODELS["clip"]
    return CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).to(runtime.DEVICE).eval()


def clip_alignment(frames, text):
    """Mean cosine similarity between the prompt and sampled frames."""
    with runtime.lock:
        processor, model = runtime.get("clip", _clip)
        sample = [Image.fromarray(frames[i]) for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
        with torch.inference_mode():
            inputs = processor(text=[text], images=sample, return_tensors="pt", padding=True, truncation=True).to(runtime.DEVICE)
            out = model(**inputs)
            return float((out.image_embeds @ out.text_embeds.T).mean())


def evaluate(before, after, masks=None, prompt=None, mask_is="edited"):
    """mask_is: 'edited' (selection was changed) or 'preserved' (selection should be untouched)."""
    n = min(len(before), len(after))
    before, after = before[:n], after[:n]
    mean = lambda values: round(float(np.mean(values)), 3) if len(values) else None
    original, edited = warping_error(before), warping_error(after)
    report = {"frames": n,
              "warping_error_original": mean(original),
              "warping_error_edited": mean(edited),
              "warping_error_edited_source_flow": mean(warping_error(after, before)),
              "flicker_increase": round(mean(edited) - mean(original), 3) if edited and original else None}
    step = max(n // 12, 1)
    if masks is not None:
        keep = masks if mask_is == "preserved" else ~masks
        values = [psnr(before[i], after[i], keep[i]) for i in range(0, n, step)]
        report["psnr_preserved_region_db"] = mean([v for v in values if v is not None])
    report["psnr_vs_original_db"] = mean([psnr(before[i], after[i]) for i in range(0, n, step)])
    report["ssim_vs_original"] = mean([ssim(before[i], after[i]) for i in range(0, n, step)])
    if prompt:
        try:
            report["clip_alignment_before"] = round(clip_alignment(before, prompt), 4)
            report["clip_alignment_after"] = round(clip_alignment(after, prompt), 4)
        except Exception as error:
            report["clip_error"] = str(error)[:200]
    flags = []
    if report["flicker_increase"] is not None and report["flicker_increase"] > 3:
        flags.append("Noticeably less temporally stable than the source; review before accepting.")
    if masks is not None and (report.get("psnr_preserved_region_db") or 99) < 28:
        flags.append("A region that should be preserved changed visibly.")
    report["flags"] = flags
    report["per_frame_warping_error"] = [round(v, 2) for v in edited]
    return report
