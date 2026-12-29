"""Download the weights ReelAct uses. Run explicitly; the server never downloads anything."""
import os
import shutil
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from huggingface_hub import snapshot_download

from reelact import config, registry

SIZES_GB = {"detector": 0.7, "sam2": 0.2, "depth": 0.1, "diffusion": 2.6, "planner": 3.1, "clip": 0.6, "action": 0.8}

wanted = [k for k in config.MODELS if not registry.cached(config.MODELS[k])]
if not wanted:
    print("All models are already installed.")
else:
    need = sum(SIZES_GB[k] for k in wanted)
    free = shutil.disk_usage(Path.home()).free / 1e9
    print(f"Downloading {', '.join(wanted)} (about {need:.1f} GB; {free:.1f} GB free)")
    if free < need + 2:
        sys.exit("Not enough free disk space.")
    for key in wanted:
        patterns = ["*.json", "*.txt", "*.model", "*.safetensors", "*.jinja"]
        if key == "diffusion":
            patterns = ["*.json", "*.txt", "*/*.json", "*/*.txt", "*/*fp16.safetensors"]
        if key == "clip" or key == "action":
            patterns.append("pytorch_model.bin")
        snapshot_download(config.MODELS[key], allow_patterns=patterns)
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights as Pose
Pose.DEFAULT.get_state_dict(progress=True)
