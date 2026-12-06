#!/bin/bash
# Nov 23: does a default-mode (CUDA graph) vLLM engine keep off the second task's 32 SMs?
# One plain engine (no kvcached, no host-RAM KV tier) under MPS on GPU <gpu>; a closed-loop decode load (4, then 8 requests in flight)
# first alone, then next to the compute-only task (512 x 512 matrix products on a 32-SM green context, no pacing).
# The detector is the compute-only task's own rate: it is higher when decode does not run on its SMs.
#   bash run_confine_pair.sh <gpu> <port> <label>
# How the engine is confined (environment, engine only):
#   (nothing)                          not confined
#   ENGINE_PCT=81                      MPS active thread percentage of the engine process
#   ENGINE_GREEN=1                     green context of the 138 SMs left after the first 32, CUDA graphs recorded on its stream
#   ENGINE_GREEN=1 NOCAPTURE=1         the same green context, graphs recorded as before (the state of the earlier experiments)
#   EAGER=1                            --enforce-eager (with ENGINE_GREEN=1 NOCAPTURE=1: the confined engine of the night of Nov 22/23)
# The compute-only task: on the green context of the first 32 SMs; with TASK_PCT=19 instead under an MPS active thread percentage, no green context.
# Results: results_sm/pair_<label>_alone.json, pair_<label>_with.json, pair_<label>_aggr.csv, pair_<label>_marks.txt
G=$1; PORT=$2; LAB=$3
C=$(cd "$(dirname "$0")" && pwd); KV=$C/../kvcached_validation; mkdir -p "$C/results_sm" "$C/logs_sm"
export VENV_NAME=.venv-main VLLM_PORT=$PORT; source "$KV/scripts/env.sh"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/coloc_mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/coloc_mps/log
TAG=pair_gpu${G}; R=$C/results_sm/pair_${LAB}; EXTRA=()
[[ ${EAGER:-0} == 1 ]] && EXTRA=(-- --enforce-eager)
(
  [[ -n ${ENGINE_PCT:-} ]] && export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$ENGINE_PCT
  if [[ ${ENGINE_GREEN:-0} == 1 ]]; then
    export PYTHONPATH=$C/hp_patch COLOC_ENGINE_SMS=32 COLOC_ENGINE_SMS_REMAINING=1
    [[ ${NOCAPTURE:-0} == 1 ]] || export COLOC_ENGINE_GREEN_CAPTURE=1
  fi
  "$KV/scripts/serve.sh" "$TAG" plain --gpu "$G" "${EXTRA[@]}" > /dev/null
)
if ! "$KV/scripts/wait_ready.sh" "$TAG" 600 > "$C/logs_sm/${TAG}_${LAB}_start.txt" 2>&1; then
  echo "$(date +%T) $LAB: engine did not start"; tail -5 "$C/logs_sm/${TAG}_${LAB}_start.txt"; cp "$KV/logs/vllm_${TAG}.log" "$C/logs_sm/${TAG}_${LAB}_engine.log"
  pid=$(cat "$KV/logs/vllm_${TAG}.pid"); pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null; exit 1
fi
python "$C/sm_quick_client.py" --url "http://localhost:$PORT" --levels 4,8 --secs 20 --out "${R}_alone.json" > "$C/logs_sm/${TAG}_${LAB}_alone.txt" 2>&1
ACTL=/dev/shm/coloc_pair_ctl_${G}.json; TSMS=32; [[ -n ${TASK_PCT:-} ]] && TSMS=0
echo "{\"seq\": 1, \"sms\": $TSMS, \"gbps\": -1, \"kernel\": \"compute\"}" > "$ACTL"
# buffer of 128 MB only (the compute mode does not touch it): the eager engine leaves less than 2 GB of GPU memory free
(cd "$C" && [[ -n ${TASK_PCT:-} ]] && export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$TASK_PCT; CUDA_VISIBLE_DEVICES=$G python bw_aggr.py --ctl "$ACTL" --out "${R}_aggr.csv" --sms-set "${TSMS/#0/}" --kernel compute --chunk-mb 4 --chunks 32 > "$C/logs_sm/${TAG}_${LAB}_aggr.log" 2>&1) & AP=$!
sleep 30                                       # contexts ready, then some seconds of the task with the engine idle
echo "load_start $(date +%s.%N)" > "${R}_marks.txt"
python "$C/sm_quick_client.py" --url "http://localhost:$PORT" --levels 4,8 --secs 20 --out "${R}_with.json" > "$C/logs_sm/${TAG}_${LAB}_with.txt" 2>&1
echo "load_end $(date +%s.%N)" >> "${R}_marks.txt"
pkill -TERM -P "$AP" 2>/dev/null; kill -TERM "$AP" 2>/dev/null
g=$(grep -h "coloc hp_patch" "$KV/logs/vllm_${TAG}.log" | tr '\n' ' ')
pid=$(cat "$KV/logs/vllm_${TAG}.pid"); pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; sleep 5; pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null
cp "$KV/logs/vllm_${TAG}.log" "$C/logs_sm/${TAG}_${LAB}_engine.log"
echo "$(date +%T) $LAB done | alone: $(tail -2 "$C/logs_sm/${TAG}_${LAB}_alone.txt" | tr '\n' ' ') | with: $(tail -2 "$C/logs_sm/${TAG}_${LAB}_with.txt" | tr '\n' ' ') | ${g:-no patch line}"; sleep 3
