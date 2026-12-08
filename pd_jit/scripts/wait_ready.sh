#!/usr/bin/env bash
# Block until the engine <tag> answers /health on <port>, or its process dies, or timeout.
#   wait_ready.sh <tag> <port> [timeout_s]
source "$(dirname "$0")/env.sh"
TAG=$1; PORT=$2; TIMEOUT=${3:-900}
PID=$(cat "$LOGS/${TAG}.pid"); t0=$(date +%s)
while true; do
  if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then echo "$TAG ready after $(( $(date +%s)-t0 )) s"; exit 0; fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "$TAG died"; tail -40 "$LOGS/${TAG}.log"; exit 1; fi
  if (( $(date +%s)-t0 > TIMEOUT )); then echo "$TAG timeout"; exit 1; fi
  sleep 2
done
