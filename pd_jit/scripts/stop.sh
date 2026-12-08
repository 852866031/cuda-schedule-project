#!/usr/bin/env bash
# Stop the processes started by this directory's launchers, by the pids they recorded
# (process groups, so the engine-core children go too). No name matching: other projects'
# processes on this machine are never touched.
#   stop.sh [tag ...]     (no tag = every pid file in logs/)
source "$(dirname "$0")/env.sh"
if [[ $# -gt 0 ]]; then FILES=(); for t in "$@"; do FILES+=("$LOGS/$t.pid"); done; else FILES=("$LOGS"/*.pid); fi
for f in "${FILES[@]}"; do
  [[ -f $f ]] || continue
  pid=$(cat "$f")
  if kill -0 "$pid" 2>/dev/null; then echo "stopping $(basename "$f" .pid) pgid $pid"; kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; fi
done
for i in $(seq 1 30); do
  alive=0; for f in "${FILES[@]}"; do [[ -f $f ]] && kill -0 "$(cat "$f")" 2>/dev/null && alive=1; done
  [[ $alive -eq 0 ]] && break; sleep 1
done
for f in "${FILES[@]}"; do
  [[ -f $f ]] || continue
  pid=$(cat "$f"); kill -0 "$pid" 2>/dev/null && { echo "force-killing pgid $pid"; kill -KILL -- "-$pid" 2>/dev/null; }
  rm -f "$f"
done
sleep 2
# The host-RAM tier is a file in /dev/shm named after the engine id; vLLM leaves it behind when the engine
# is stopped by a signal, and it keeps its full size in host RAM. Remove only the files of our engine ids
# (pd-*), and only when no engine of ours is left.
if ! ls "$LOGS"/[pds][0-9]*.pid >/dev/null 2>&1; then rm -f /dev/shm/vllm_offload_pd-*.mmap; fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
