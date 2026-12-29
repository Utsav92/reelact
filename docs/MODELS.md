# Model compatibility (M-series Mac, MPS)

| Role | Model | State | Notes |
|---|---|---|---|
| Planning | Qwen3-VL 4B 4-bit (MLX) | runs | keyword-rule fallback, labelled in the UI |
| Text detection | Grounding DINO tiny | runs | used in place of SAM 3 text prompts |
| Segmentation, tracking | SAM 2.1 hiera tiny | runs | about 0.4 s/frame at 640×360 |
| Depth | Depth Anything V2 small | runs | relative depth |
| Generation | SD-Turbo | runs | image model; no native video consistency |
| Metric | CLIP ViT-B/32 | runs | |
| Action | X-CLIP base | runs | zero-shot |
| Pose | Keypoint R-CNN | runs (CPU) | body only |
| Try-on | WearAct 480p | adapter only, **untested** | external install, CC BY-NC-ND |
| SAM 3, SAM 3D Body, DINOv3 | | not integrated | gated checkpoints |
| V-JEPA 2, Wan/VACE, SMPL-X, MediaPipe | | not integrated | no adapter |
| StreamDiffusion, CatV2TON, MagicTryOn, IDM-VTON | | not integrated | reference code assumes CUDA |

The dashboard reports installed state from disk. `scripts/install_models.py` downloads the "runs" rows.

## Reference repositories

- SAM 3: https://github.com/facebookresearch/sam3
- SAM 3D Body: https://github.com/facebookresearch/sam-3d-body
- V-JEPA 2: https://github.com/facebookresearch/vjepa2
- StreamDiffusion: https://github.com/cumulo-autumn/StreamDiffusion
- WearAct, CatV2TON, MagicTryOn: see their authors' repositories; check each licence before use.

## Surveyed, not integrated

| Project | Fit on a 24 GB Mac | Source checked |
|---|---|---|
| [JoyAI-Video-Edit](https://github.com/jd-opensource/JoyAI-Video-Edit) (Apache 2.0, 16B) | cloud NVIDIA GPU; authors report 840×480 at 24 FPS on a 32 GB RTX 5090 | model card and release notes |
| [LiveEdit](https://github.com/cp-cp/liveedit) | needs backend porting; paper reports 12.66 FPS on a GPU | paper page and README |
| [EditCtrl](https://yehonathanlitman.github.io/edit_ctrl) | no official code found | paper and project page |
| [Daydream Scope](https://github.com/daydreamlive/scope) | requirements and licence not confirmed; read both before building on it | search results only |
| VACE 1.3B | experimental on MPS; about 19 GB with its text encoder (estimate) | not checked |
| CoTracker, ProPainter | plausible local additions; need a download | not checked |

Figures are the authors' own; none were measured here.

## WearAct try-on

The adapter (`server/reelact/tryon.py`) expects a directory with `venv/`, `worker.py` and `weights/` (about 20 GB),
as in the `try-anything` project's `local/` folder. Set `REELACT_WEARACT_DIR` to it. It supports top, jacket, dress
and outfit from a reference photo. Weights and code are non-commercial and are not part of this repository.

## Adding a backend

Load it through `runtime.get(name, loader, group)` (handles one-model-at-a-time memory), register operations with
`@ops.op(...)` declaring an honest `method`, and add a row in `registry.py`.
