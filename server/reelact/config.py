import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("REELACT_DATA", ROOT / "data"))
MAX_SIDE = int(os.environ.get("REELACT_MAX_SIDE", 960))
MAX_SECONDS = float(os.environ.get("REELACT_MAX_SECONDS", 10))
MAX_FPS = 24.0
MIN_FREE_BYTES = 800 * 1024 * 1024
TRY_ANYTHING = Path(os.environ.get("REELACT_WEARACT_DIR", Path.home() / "try-anything" / "local"))

# Nothing here downloads weights; scripts/install_models.py does that explicitly.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODELS = {
    "detector": "IDEA-Research/grounding-dino-tiny",
    "sam2": "facebook/sam2.1-hiera-tiny",
    "depth": "depth-anything/Depth-Anything-V2-Small-hf",
    "diffusion": "stabilityai/sd-turbo",
    "planner": "mlx-community/Qwen3-VL-4B-Instruct-4bit",
    "clip": "openai/clip-vit-base-patch32",
    "action": "microsoft/xclip-base-patch32",
}
