#!/bin/sh
# One-time setup on an Apple Silicon Mac. Add --models to download missing weights (up to ~8 GB).
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "Install FFmpeg first (brew install ffmpeg)."; exit 1; }
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
command -v npm >/dev/null || { echo "Install Node.js 20+ first."; exit 1; }
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
(cd web && npm install --no-audit --no-fund && npm run build)
.venv/bin/python scripts/synthetic.py
[ "$1" = "--models" ] && .venv/bin/python scripts/install_models.py
echo "Done. Run ./start.sh"
