#!/bin/sh
# Starts the inference service (127.0.0.1:8300) and the web app (127.0.0.1:3300). Ctrl-C stops both.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] && [ -d web/node_modules ] || { echo "Run ./setup.sh first."; exit 1; }
for port in 8300 3300; do
  lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null && { echo "Port $port is already in use."; exit 1; }
done
[ -d web/.next ] || (cd web && npm run build) || exit 1
PYTHONPATH=server .venv/bin/python -m uvicorn reelact.app:app --host 127.0.0.1 --port 8300 &
API=$!
(cd web && exec node_modules/.bin/next start -H 127.0.0.1 -p 3300) &
WEB=$!
trap 'kill $API $WEB 2>/dev/null' INT TERM EXIT
echo "ReelAct: http://localhost:3300"
wait
