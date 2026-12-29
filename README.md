# ReelAct

Local-first video editing with real model inference on Apple Silicon: select an object, describe an edit, review the
plan, render, measure temporal stability, export. Nothing is sent to a cloud service.

## Demo video

[Watch the 50-second demo](docs/demo.mp4): tracking, diffusion outfit change, new background and colour grade.
It is AI-edited. Source footage: Mixkit stock clips
[41634](https://mixkit.co/free-stock-video/female-model-posing-captivatingly-towards-the-lens-41634/) and
[100157](https://mixkit.co/free-stock-video/male-model-posing-100157/), under the Mixkit Stock Video Free License.
The people shown have not endorsed this project.

## Quick start

    ./setup.sh            # add --models on a new machine to download weights (up to ~8 GB)
    ./start.sh            # http://localhost:3300  (inference service on 127.0.0.1:8300)

Needs an Apple Silicon Mac, FFmpeg, Node 20+ and [uv](https://docs.astral.sh/uv/). Developed on an M5 Pro, 24 GB.

## Demonstration

With the app running, on any clip you have the right to edit:

    .venv/bin/python scripts/demo.py clip.mp4 --object shirt --instruction "change the shirt to a red leather jacket" --consent

It uploads, selects, plans, renders, prints temporal metrics and exports a 9:16 video. In the UI the same flow is:
Import video → Find object → type an instruction → Plan edit → Approve and render → Export.
`samples/` holds synthetic clips (`scripts/synthetic.py`) for trying things without real footage.

## Layout

    server/reelact/   planner.py  perception.py  diffusion.py  ops.py  motion.py  quality.py
                      pipeline.py (orchestrator)  live.py  analysis.py  export.py  app.py
    web/              Next.js editor, live mode, research dashboard
    scripts/          install_models, prepare_dataset, benchmark, synthetic, demo
    tests/            pytest (`-m "not models"` skips weights); web/e2e is Playwright

The "agents" in the design are plain stages of one pipeline, not separate LLM agents: planner → perception →
generation → temporal/quality check → render. Only the planner is a language model. You approve the plan before
anything expensive runs, and every edit is a new version, so the source is never modified.

## How edits are made (shown in the UI on every operation)

| method | meaning |
|---|---|
| generative | SD-Turbo output, per frame or carried by optical flow |
| hybrid | generated or reconstructed pixels composited through tracked masks |
| compositing | pixel math over real masks or depth |
| effect | deterministic filter |

## Tests

    .venv/bin/python -m pytest
    cd web && npm run typecheck && npx playwright test     # with ./start.sh running

## Troubleshooting

- **Service not reachable**: run `./start.sh`; check ports 8300 and 3300 are free.
- **Model "could not load"**: `.venv/bin/python scripts/install_models.py`.
- **Render refused for disk space**: ReelAct stops below 0.8 GB free. Delete projects in the UI.
- **Slow or swapping**: lower `REELACT_MAX_SIDE` (default 960) or `REELACT_MAX_SECONDS` (default 10).
- **Object not found by text**: click or box it instead.
- **Mask wrong after an occlusion**: go to a bad frame, keep the object ticked, add + or − points.
- **Python edits not applied**: the service does not auto-reload; restart `./start.sh`.
- **Web edits not applied**: `start.sh` reuses an existing build; run `npm run build` in `web/` first.

See [docs/STATUS.md](docs/STATUS.md) for what is and is not built, [docs/MODELS.md](docs/MODELS.md) and
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the demo video (`docs/demo.mp4`), which is built
from Mixkit stock footage, or the models ReelAct downloads and the WearAct adapter's external install, which have
their own terms.
