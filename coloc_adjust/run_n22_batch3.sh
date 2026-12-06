#!/usr/bin/env bash
# Third batch of the night of Nov 22/23; waits for the second (run_n22_batch2.sh). Latency feedback with decode's step time as the signal
# (controller2.py), tenant with both changes, chunks of 12 ms, budget between 0.5 and 20 GB/s; targets 2 % and 1 %.
cd "$(dirname "$0")"; C=$(pwd)
until grep -q "BATCH 2 DONE" logs_n22_batch2.out 2>/dev/null; do sleep 20; done
BOTH="--compile-blocks --no-slow-shapes --head vocab --vocab-block 4096 --head-fused --bpt-json $C/results_prof/bytes_per_token_prof.json --bpt-variant cb_vocab4096f --tiers-json $C/results_prof/tiers_cb_vocab4096f.json"
for p in ${1:-2 1}; do
  tag=sstep${p}_w12; echo "$(date +%H:%M:%S) start $tag (gen_slo2) SLO=$p %" | tee -a logs_n22/batch_gpu0.log
  RESDIR=results_n22 TAG=$tag SLO=$(python3 -c "print($p / 100)") GBPS_MIN=0.5 GBPS_MAX=20 TFLAGS="$BOTH --pace bytes --pace-window-ms 12" ./run_eval11.sh gen_slo2 > logs_n22/${tag}_run.log 2>&1
  echo "$(date +%H:%M:%S) end $tag rc=$? $(grep -c . results_n22/${tag}_load.jsonl 2>/dev/null) request rows; tenant steps $(grep -c . results_n22/${tag}_ft.csv 2>/dev/null)" | tee -a logs_n22/batch_gpu0.log; sleep 15
done
echo "BATCH 3 DONE"
