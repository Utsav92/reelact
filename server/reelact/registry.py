"""Model compatibility matrix, computed from what is actually on disk."""
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from . import config, runtime, tryon


def cached(repo):
    for name in ("config.json", "model_index.json"):
        if isinstance(try_to_load_from_cache(repo, name), str):
            return True
    return False


def matrix():
    def hf(role, key, name, note):
        ok = cached(config.MODELS[key])
        return {"role": role, "model": name, "repo": config.MODELS[key], "status": "ready" if ok else "not installed", "note": note}

    def no(role, name, note, status="not integrated"):
        return {"role": role, "model": name, "repo": None, "status": status, "note": note}

    rows = [
        hf("Instruction planning", "planner", "Qwen3-VL 4B (MLX 4-bit)", "Keyword rules are used, and labelled, if it fails."),
        hf("Text detection", "detector", "Grounding DINO tiny", "Stands in for SAM 3 text prompts."),
        hf("Segmentation and tracking", "sam2", "SAM 2.1 hiera tiny", "Click, box, correction, propagation."),
        hf("Depth", "depth", "Depth Anything V2 small", "Relative depth."),
        hf("Image generation", "diffusion", "SD-Turbo", "Keyframes and plates; video consistency comes from optical flow."),
        hf("Instruction alignment metric", "clip", "CLIP ViT-B/32", ""),
        hf("Action recognition", "action", "X-CLIP base", "Zero-shot labels."),
        {"role": "Pose", "model": "Keypoint R-CNN (torchvision)", "repo": None, "note": "Body joints only; CPU.",
         "status": "ready" if list(Path.home().glob(".cache/torch/hub/checkpoints/keypointrcnn*")) else "not installed"},
        {"role": "Virtual try-on", "model": "WearAct 480p (external)", "repo": None, "note": "CC BY-NC-ND, non-commercial.",
         "status": "ready" if not tryon.missing() else "not installed"},
        no("Segmentation", "SAM 3", "Gated checkpoint; not downloaded or wired in."),
        no("Body mesh", "SAM 3D Body / SMPL-X", "Gated / licensed; no adapter written."),
        no("World model", "V-JEPA 2", "No adapter written."),
        no("Features", "DINOv3", "Gated; nothing here depends on it."),
        no("Video generation", "Wan / VACE", "No adapter; VACE-class editing is very slow or unsupported on MPS."),
        no("Real-time diffusion", "StreamDiffusion", "Targets CUDA/TensorRT.", "needs CUDA"),
        no("Try-on", "CatV2TON / MagicTryOn / IDM-VTON", "Reference implementations assume CUDA; no adapter.", "needs CUDA"),
        no("Hands and face", "MediaPipe", "No adapter written."),
        no("3D reconstruction", "Gaussian splatting", "No adapter; only single-view point clouds."),
        no("Live video editing", "JoyAI-Video-Edit", "Smallest consumer GPU reported by its authors is a 32 GB RTX 5090.", "needs CUDA"),
        no("Streaming video editing", "LiveEdit", "Built on Wan 2.1 and Self-Forcing; no MPS adapter.", "needs CUDA"),
        no("Masked video editing", "EditCtrl", "No adapter; no official code found."),
        no("Real-time platform", "Daydream Scope", "Separate application; not integrated."),
        no("Point tracking", "CoTracker", "Not downloaded or wired in."),
        no("Video object removal", "ProPainter", "Not downloaded; non-commercial licence."),
        no("Cloud GPU backend", "Remote inference", "Not implemented. All processing is local."),
    ]
    return {"device": runtime.DEVICE, "models": rows}
