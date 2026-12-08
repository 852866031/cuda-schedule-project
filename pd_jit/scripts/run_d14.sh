#!/usr/bin/env bash
# D14 baseline run on the engines started by serve_lmc.sh (1 prefill + 3 decode):
# one sampler per engine (GPU memory, running / waiting requests, KV pool usage), the replay, and each engine's
# /metrics before and after.   run_d14.sh <tag> [replay_bailian.py options]
# Output: results/d14/<tag>.jsonl, <tag>_<engine>.csv, <tag>_<engine>_metrics_{before,after}.txt, <tag>.log
set -uo pipefail
cd "$(dirname "$0")"; source env.sh; export MODEL=Qwen/Qwen3-8B
TAG=$1; shift
OUT="$RESULTS/d14"; mkdir -p "$OUT"
ENG=("p0 0 8100" "d1 1 8201" "d2 2 8202" "d3 3 8203")
PIDS=()
for e in "${ENG[@]}"; do
  set -- $e "$@"; n=$1; g=$2; p=$3; shift 3
  curl -s "http://localhost:$p/metrics" > "$OUT/${TAG}_${n}_metrics_before.txt"
  python sampler.py --out "$OUT/${TAG}_${n}.csv" --gpus "$g" --metrics-url "http://localhost:$p/metrics" --interval 0.5 &
  PIDS+=($!)
done
curl -s "http://localhost:6556/metrics" > "$OUT/${TAG}_lmc_metrics_before.txt"
python replay_bailian.py ../traces/bailian_coder_q4_30min.jsonl --out "$OUT/$TAG.jsonl" "$@" 2>&1 | tee "$OUT/$TAG.log"
sleep 2
kill "${PIDS[@]}" 2>/dev/null; wait "${PIDS[@]}" 2>/dev/null
for e in "${ENG[@]}"; do
  set -- $e; curl -s "http://localhost:$3/metrics" > "$OUT/${TAG}_$1_metrics_after.txt"
done
curl -s "http://localhost:6556/metrics" > "$OUT/${TAG}_lmc_metrics_after.txt"
free -g | sed -n 2p >> "$OUT/$TAG.log"
echo "done $TAG"
