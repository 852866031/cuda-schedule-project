#!/usr/bin/env bash
# Baseline for D14: one LMCache multiprocess server (KV in host RAM, shared by all engines), one prefill
# engine and N decode engines, all stock vLLM with the LMCacheMPConnector.
#   serve_lmc.sh up [n_decode=3]      prefill on GPU 0 port 8100; decode i on GPU i port 8200+i
# SUF, P_GPU, D_GPU0, P_PORT, D_PORT0, LMC_PORT move a second set to other GPUs and ports (used to compare settings).
#   serve_lmc.sh down
# Uses a copy of the Python environment with lmcache 0.5.5 installed (.venv_lmc55; made with
# `cp -a .venv .venv_lmc55; uv pip install --python .venv_lmc55/bin/python lmcache==0.5.5`). 0.5.5 was released
# ten days before vLLM 0.30.0 and its compiled CUDA extension loads with torch 2.13.0. lmcache 0.5.9 (.venv_lmc)
# does not work here: its extension is built for a newer torch, it falls back to a torch-only copy path, and the
# server then dies with a segmentation fault on the first retrieves (D14). The engines are started with
# `python -m vllm...` because the copied `vllm` script still points at the original environment.
# Logs and pid files go to logs/ (lmc, p0, d1..dN), so stop.sh stops them by recorded pid.
set -euo pipefail
PDJIT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY="$PDJIT/${VENV:-.venv_lmc55}/bin/python"
LOGS="$PDJIT/logs"; mkdir -p "$LOGS"
export MODEL=${MODEL:-Qwen/Qwen3-8B}
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export LMCACHE_TRACK_USAGE=false LMCACHE_DISABLE_BANNER=1     # no usage reports to the LMCache project
LMC_PORT=${LMC_PORT:-6555}
SUF=${SUF:-}                        # tag suffix and GPU/port offsets, to run a second set beside the first
P_GPU=${P_GPU:-0}; D_GPU0=${D_GPU0:-1}; P_PORT=${P_PORT:-8100}; D_PORT0=${D_PORT0:-8201}
L1_GB=${L1_GB:-256}                 # host RAM for KV; the machine has 334 GiB, 327 GiB free before the run
D_KV=${D_KV:-20G}                   # decode KV pool, as in D10
LMC_EXTRA=${LMC_EXTRA:-'"lmcache.mp.mq_timeout": 300'}
# KV_MODULE=timed_lmc_connector runs the same connector with time stamps (scripts/timed_lmc_connector.py);
# each engine then writes logs/timed_<tag>.<role>.<pid>.jsonl
KV_NAME='"kv_connector":"LMCacheMPConnector"'
if [[ -n ${KV_MODULE:-} ]]; then
  KV_NAME='"kv_connector":"'${KV_CLASS:-TimedLMCacheMPConnector}'","kv_connector_module_path":"'$KV_MODULE'"'
  export PYTHONPATH="$PDJIT/scripts${PYTHONPATH:+:$PYTHONPATH}"
fi
CFG='{'$KV_NAME',"kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"'${LMC_HOST:-tcp://localhost}'","lmcache.mp.port":'$LMC_PORT','$LMC_EXTRA'}}'

start() {  # start <tag> <gpus> <cmd...>
  local tag=$1 gpus=$2; shift 2
  local log="$LOGS/$tag.log"
  { echo "# $(date -Is) tag=$tag gpus=$gpus"; echo "# $*"; } > "$log"
  [[ -n ${KV_MODULE:-} ]] && { rm -f "$LOGS/timed_$tag".*.jsonl; export TIMED_LMC_LOG="$LOGS/timed_$tag"; }
  export LMC_ENGINE_TAG=$tag   # read by timed_lmc_connector.py: its JIT_* switches apply to decode engines (d*) only
  CUDA_VISIBLE_DEVICES=$gpus setsid nohup "$@" >> "$log" 2>&1 &
  echo $! > "$LOGS/$tag.pid"
  echo "started $tag pid $(cat "$LOGS/$tag.pid") log $log"
}

case ${1:-up} in
  up)
    N=${2:-3}
    start lmc$SUF 0,1,2,3 "$PY" -m lmcache.cli.main server --host localhost --port "$LMC_PORT" \
      --l1-size-gb "$L1_GB" --eviction-policy LRU --max-workers ${LMC_WORKERS:-4} --eviction-trigger-watermark 0.95 --eviction-ratio 0.05 --http-port $((LMC_PORT + 1)) ${LMC_ARGS:-}
    sleep 8
    kill -0 "$(cat "$LOGS/lmc$SUF.pid")" || { echo "lmcache server died"; tail -30 "$LOGS/lmc$SUF.log"; exit 1; }
    VLLM=("$PY" -m vllm.entrypoints.cli.main serve "$MODEL" --dtype bfloat16 --seed 0 --max-model-len 40960
          --enable-prompt-tokens-details --kv-transfer-config "$CFG")
    start p0$SUF "$P_GPU" "${VLLM[@]}" --port "$P_PORT" ${P_ARGS:-}
    for i in $(seq 1 "$N"); do
      start "d$i$SUF" $((D_GPU0 + i - 1)) "${VLLM[@]}" --port $((D_PORT0 + i - 1)) --kv-cache-memory-bytes "$D_KV" ${D_ARGS:-}
    done
    "$PDJIT/scripts/wait_ready.sh" p0$SUF "$P_PORT" 900
    for i in $(seq 1 "$N"); do "$PDJIT/scripts/wait_ready.sh" "d$i$SUF" $((D_PORT0 + i - 1)) 900; done
    ;;
  down)
    "$PDJIT/scripts/stop.sh" p0$SUF d1$SUF d2$SUF d3$SUF lmc$SUF
    ;;
esac
