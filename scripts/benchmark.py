"""Measures segmentation accuracy and model speed on this machine. Writes data/benchmark.json."""
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "scripts")]
import synthetic
from reelact import config, diffusion, ops, perception, planner, quality, runtime


def boundary_f(pred, truth, tolerance=2):
    edge = lambda m: (m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), np.ones((3, 3)))) > 0
    a, b = edge(pred), edge(truth)
    if not a.any() and not b.any():
        return 1.0
    if not a.any() or not b.any():
        return 0.0
    k = np.ones((2 * tolerance + 1,) * 2)
    precision = (a & (cv2.dilate(b.astype(np.uint8), k) > 0)).sum() / a.sum()
    recall = (b & (cv2.dilate(a.astype(np.uint8), k) > 0)).sum() / b.sum()
    return float(2 * precision * recall / max(precision + recall, 1e-9))


def segmentation(occlude):
    frames, truth = synthetic.clip(occlude=occlude)
    ys, xs = np.nonzero(truth[0])
    masks, _ = perception.track(frames, [{"frame": 0, "box": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]}])
    iou = [float((m & t).sum() / max((m | t).sum(), 1)) for m, t in zip(masks, truth)]
    f = [boundary_f(m, t) for m, t in zip(masks, truth)]
    return {"J_mean_iou": round(float(np.mean(iou)), 4), "F_boundary": round(float(np.mean(f)), 4),
            "J_and_F": round(float(np.mean(iou) + np.mean(f)) / 2, 4),
            "ms_per_frame": runtime.timings["tracking"]["ms_per_frame"], "resolution": "640x360", "frames": len(frames),
            "data": "synthetic " + ("with occluder" if occlude else "pan") + " (easy; not comparable to DAVIS)"}


def main():
    sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
    result = {"when": time.strftime("%Y-%m-%d %H:%M"), "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
              "memory_gb": int(sh("sysctl", "-n", "hw.memsize")) / 2 ** 30, "os": platform.mac_ver()[0],
              "device": runtime.DEVICE, "models": config.MODELS, "results": {}}
    frames, truth = synthetic.clip(n=24)

    def measure(name, fn):
        print(name, flush=True)
        try:
            start = time.perf_counter()
            entry = fn() or {}
            entry["wall_seconds_including_load"] = round(time.perf_counter() - start, 2)
            if runtime.DEVICE == "mps":
                import torch
                entry["mps_driver_gb_after"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        except Exception as error:
            entry = {"error": str(error)[:300]}
        result["results"][name] = entry

    measure("segmentation_pan", lambda: segmentation(False))
    measure("segmentation_occlusion", lambda: segmentation(True))
    measure("detection", lambda: (perception.detect(frames[0], "red object"), {"ms": runtime.timings["detection"]["ms_per_frame"]})[1])
    measure("depth", lambda: (perception.depth(frames), {"ms_per_frame": runtime.timings["depth"]["ms_per_frame"]})[1])
    measure("pose_cpu", lambda: (perception.pose(frames[:6]), {"ms_per_frame": runtime.timings["pose"]["ms_per_frame"]})[1])
    measure("planner", lambda: {"planner_used": planner.plan("make the red object blue", frames[0])["planner"],
                                "seconds": runtime.timings.get("planning", {}).get("seconds")})
    measure("diffusion_inpaint_512", lambda: (diffusion.inpaint(frames[0], truth[0], "a green apple"),
                                              {"seconds": runtime.timings["generation"]["seconds"]})[1])

    def edit():
        start = time.perf_counter()
        out = ops.REGISTRY["generate_object"]["fn"](ops.Context(frames, 24, truth), {"prompt": "a green watermelon"})
        report = quality.evaluate(frames, out, truth)
        report.pop("per_frame_warping_error")
        return {"seconds": round(time.perf_counter() - start, 2), "frames": len(frames), **report}
    measure("generative_edit_24_frames", edit)
    result["peak_process_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    result["not_measured"] = ["LPIPS / temporal LPIPS (weights not installed)", "FVD", "DAVIS / YouTube-VOS J&F", "human ratings"]
    config.DATA.mkdir(parents=True, exist_ok=True)
    (config.DATA / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
