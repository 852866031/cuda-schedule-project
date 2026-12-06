#!/usr/bin/env bash
# Rest of the night of Nov 22/23 after the confined set of run_n22_batch2.sh turned out not to be confined (see run_eval12.sh). Waits for that set to end.
#   results_n22d/  engine in eager mode, confined to the 138 SMs the second task does not have (green context checked in the engine's log)
#   results_n22/   latency feedback on decode's step time (targets 2 % and 1 %); small fixed budgets; the strict budget next to decode; change 1 only at 50 GB/s; engine alone
cd "$(dirname "$0")"; C=$(pwd)
until grep -q "batch done: compute_max,bw50,both_b50_step" logs_n22c/batch_gpu0.log 2>/dev/null; do sleep 20; done
ok() { [[ $(grep -c . "$1" 2>/dev/null || echo 0) -gt 1000 ]]; }
RESDIR=results_n22d EAGER=1 ENGINE_REMAINING_OF=32 ./run_n22d_gpu0.sh notenant
if ok results_n22d/adjust_notenant_load.jsonl && grep -q "engine steps on a green context of 138 SMs" ../kvcached_validation/logs/vllm_coloc_adjust_notenant.log; then
  RESDIR=results_n22d EAGER=1 ENGINE_REMAINING_OF=32 ./run_n22d_gpu0.sh compute_max,bw50,both_b50_step
else echo "confined eager engine did not run or was not on its green context: skipping the confined set"; fi
BOTH="--compile-blocks --no-slow-shapes --head vocab --vocab-block 4096 --head-fused --bpt-json $C/results_prof/bytes_per_token_prof.json --bpt-variant cb_vocab4096f --tiers-json $C/results_prof/tiers_cb_vocab4096f.json"
for p in 2 1; do
  tag=sstep${p}_w12; echo "$(date +%H:%M:%S) start $tag (gen_slo2) SLO=$p %" | tee -a logs_n22/batch_gpu0.log
  RESDIR=results_n22 TAG=$tag SLO=$(python3 -c "print($p / 100)") GBPS_MIN=0.5 GBPS_MAX=20 TFLAGS="$BOTH --pace bytes --pace-window-ms 12" ./run_eval12.sh gen_slo2 > logs_n22/${tag}_run.log 2>&1
  echo "$(date +%H:%M:%S) end $tag rc=$? $(grep -c . results_n22/${tag}_load.jsonl 2>/dev/null) request rows; tenant steps $(grep -c . results_n22/${tag}_ft.csv 2>/dev/null)" | tee -a logs_n22/batch_gpu0.log; sleep 15
done
RESDIR=results_n22 ./run_n22d_gpu0.sh both_b5_w12,both_b2.5_w12,both_b19.2_w12,both_b19.2_strict,both_b50_strict,v_b50_step,notenant_end2
echo "BATCH 4 DONE"
