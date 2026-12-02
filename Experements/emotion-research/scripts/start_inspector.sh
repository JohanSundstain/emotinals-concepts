#!/usr/bin/env bash
# Start the interactive emotion inspector inside the GPU container.
# Usage:  ./scripts/start_inspector.sh [port]
# Then open the printed URL in a browser on the host.
set -euo pipefail

CONTAINER="${CONTAINER:-emotion-work}"
PORT="${1:-${PORT:-8765}}"

if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "container '$CONTAINER' does not exist" >&2
  exit 1
fi
if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != "true" ]; then
  echo "starting container $CONTAINER ..."
  docker start "$CONTAINER" >/dev/null
fi

# Replace a previous inspector instance.
docker exec "$CONTAINER" bash -lc 'pkill -f "scripts/emotion_inspector.py" || true' \
  >/dev/null 2>&1 || true

echo "loading model and emotion vectors (a few seconds) ..."
docker exec -d "$CONTAINER" bash -lc \
  "cd /work/emotion-research && PYTHONUNBUFFERED=1 python3 scripts/emotion_inspector.py --serve --port $PORT > logs/inspector.log 2>&1"

for _ in $(seq 1 60); do
  if docker exec "$CONTAINER" bash -lc \
       "curl -fsS http://127.0.0.1:$PORT/health >/dev/null 2>&1"; then
    IP="$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$CONTAINER")"
    echo
    echo "Emotion Inspector:  http://$IP:$PORT"
    echo "Logs:               docker exec $CONTAINER tail -f /work/emotion-research/logs/inspector.log"
    exit 0
  fi
  sleep 2
done

echo "inspector did not become healthy; recent log:" >&2
docker exec "$CONTAINER" bash -lc 'tail -40 /work/emotion-research/logs/inspector.log' >&2 || true
exit 1
