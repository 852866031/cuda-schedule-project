#!/usr/bin/env bash
# Launch one vLLM engine in its own process group.
#   serve.sh <tag> <gpu> <port> [--kvcached IPC_NAME] [--env K=V ...] [-- extra vllm args]
# Log: logs/<tag>.log ; pid (= process group id): logs/<tag>.pid
set -euo pipefail
source "$(dirname "$0")/env.sh"
TAG=$1; GPU=$2; PORT=$3; shift 3
KVC=""; EXTRA_ENV=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --kvcached) KVC=$2; shift 2;;
    --env) EXTRA_ENV+=("$2"); shift 2;;
    --) shift; break;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
export CUDA_VISIBLE_DEVICES=$GPU
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
if [[ -n $KVC ]]; then
  export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME=$KVC
fi
for kv in "${EXTRA_ENV[@]}"; do export "$kv"; done
ARGS=(serve "$MODEL" --port "$PORT" --dtype bfloat16 --seed 0 "$@")
LOG="$LOGS/${TAG}.log"
{
  echo "# $(date -Is) tag=$TAG gpu=$GPU port=$PORT kvcached=${KVC:-off}"
  echo "# vllm ${ARGS[*]}"
  env | grep -E "^(ENABLE_KVCACHED|KVCACHED_|VLLM_|UCX_|PYTHONHASHSEED|CUDA_VISIBLE)" | sed 's/^/# env /'
} > "$LOG"
setsid nohup vllm "${ARGS[@]}" >> "$LOG" 2>&1 &
echo $! > "$LOGS/${TAG}.pid"
echo "started $TAG pid $(cat "$LOGS/${TAG}.pid") log $LOG"
