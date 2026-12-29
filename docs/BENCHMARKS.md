# Measured results

Apple M5 Pro, 24 GB, macOS 27.0, mps, 2026-12-29 15:00. Reproduce with `python scripts/benchmark.py`.

| Measure | Result |
|---|---|
| SAM 2.1 tiny, synthetic pan, 640×360, 48 frames | J 0.9973, F 1.0, 402.2 ms/frame |
| Same, with an occluder splitting the object | J 0.7104, F 0.744 |
| Grounding DINO tiny, one frame | 421.7 ms |
| Depth Anything V2 small | 14.9 ms/frame |
| Keypoint R-CNN (CPU) | 240.7 ms/frame |
| SD-Turbo inpaint, 512 px, 4 steps | 3.324 s |
| Peak process RSS over the run | 4.09 GB (excludes some Metal allocations) |

Measured separately on a real 332×560 clip of a person dancing:

| Measure | Result |
|---|---|
| Red leather jacket, per-frame mode, 48 frames | about 1 s/frame; warping error 1.65 → 2.00 |
| Same, flow-carried mode | much faster; texture fades to plain recolour after ~10 frames |
| Live Preview, SAM 2 + background blur | about 108 ms/frame median (first frame ~2 s) |

Segmentation data is synthetic and easy; it is **not** comparable to DAVIS or YouTube-VOS scores.
Not measured: LPIPS, temporal LPIPS, FVD, DAVIS/YouTube-VOS J&F, ID consistency across many objects, human ratings.
