#!/usr/bin/env bash
# One D15 run: everything is started fresh (LMCache server, prefill on GPU 0, one decode engine on GPU 3 with a
# static KV pool), the load is run with a sampler on each engine, and everything is stopped again.
#   run_d15.sh <tag> <decode KV pool: bytes or e.g. 20G> syn   [loadgen_lmc.py options, e.g. --rate 0.33 --oracle]
#   run_d15.sh <tag> <decode KV pool>                    trace [replay_bailian.py options, e.g. --from-s 1080 --until-s 1200 --oracle]
# Output: results/d15/<tag>.jsonl, <tag>_{p0,d1}.csv, <tag>_{p0,d1,lmc}_metrics_{before,after}.txt, <tag>.log
# KEEP=1 leaves the engines running at the end (smoke tests).
set -uo pipefail
cd "$(dirname "$0")"; source env.sh; export MODEL=Qwen/Qwen3-8B
TAG=$1; POOL=$2; KIND=$3; shift 3
OUT="$RESULTS/d15"; mkdir -p "$OUT"
D_GPU=${D_GPU:-3}
if [[ ${REUSE:-0} != 1 ]]; then
  ./serve_lmc.sh down >/dev/null 2>&1
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,$D_GPU | paste -sd' ')
  for u in $used; do (( u < 500 )) || { echo "GPU 0 or $D_GPU is in use ($used MiB): not starting"; exit 1; }; done
  L1_GB=${L1_GB:-256} D_KV=$POOL D_GPU0=$D_GPU ./serve_lmc.sh up 1 || { echo "start failed"; ./serve_lmc.sh down; exit 1; }
fi
{ echo "# $(date -Is) tag=$TAG pool=$POOL kind=$KIND args=$*"; } > "$OUT/$TAG.log"
ENG=("p0 0 8100" "d1 $D_GPU 8201")
PIDS=()
for e in "${ENG[@]}"; do
  read -r n g p <<< "$e"
  curl -s "http://localhost:$p/metrics" > "$OUT/${TAG}_${n}_metrics_before.txt"
  python sampler.py --out "$OUT/${TAG}_${n}.csv" --gpus "$g" --metrics-url "http://localhost:$p/metrics" --interval 0.25 --metrics-interval 0.25 &
  PIDS+=($!)
done
curl -s "http://localhost:6556/metrics" > "$OUT/${TAG}_lmc_metrics_before.txt"
if [[ $KIND == syn ]]; then
  python loadgen_lmc.py --out-file "$OUT/$TAG.jsonl" "$@" 2>&1 | tee -a "$OUT/$TAG.log"
else
  python replay_bailian.py ../traces/bailian_coder_q4_30min.jsonl --out "$OUT/$TAG.jsonl" --d-urls http://localhost:8201 \
    --session-mod 3 --session-rem 2 "$@" 2>&1 | tee -a "$OUT/$TAG.log"
fi
sleep 2
kill "${PIDS[@]}" 2>/dev/null; wait "${PIDS[@]}" 2>/dev/null
for e in "${ENG[@]}"; do
  read -r n g p <<< "$e"; curl -s "http://localhost:$p/metrics" > "$OUT/${TAG}_${n}_metrics_after.txt"
done
curl -s "http://localhost:6556/metrics" > "$OUT/${TAG}_lmc_metrics_after.txt"
free -g | sed -n 2p >> "$OUT/$TAG.log"
for f in "$LOGS"/timed_d1.*.jsonl; do [[ -f $f ]] && cp "$f" "$OUT/${TAG}_timed_$(basename "$f" | cut -d. -f2).jsonl"; done
[[ ${KEEP:-0} == 1 ]] || ./serve_lmc.sh down >> "$OUT/$TAG.log" 2>&1
echo "done $TAG"
