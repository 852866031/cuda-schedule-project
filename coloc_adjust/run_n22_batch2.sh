#!/usr/bin/env bash
# Second batch of the night of Nov 22/23; waits for the first batch (run_n22_gpu0.sh) to finish.
#   results_n22e/  engine in eager mode (no CUDA graphs), on all SMs:              engine alone, compute-only task, bandwidth workload 50 GB/s, tenant with both changes at 50 GB/s
#   results_n22c/  engine in eager mode, confined to the 138 SMs the second task does not have: the same four runs
#   results_n22/   default engine: small fixed budgets (5 and 2.5 GB/s: what a tight latency target would leave the tenant); budget as an upper bound (strict)
#                  next to decode; change 1 only at 50 GB/s; engine alone once more
cd "$(dirname "$0")"
until grep -q "batch done" logs_n22/batch_gpu0.log 2>/dev/null; do sleep 20; done
ok() { [[ $(grep -c . "$1" 2>/dev/null || echo 0) -gt 1000 ]]; }
RESDIR=results_n22e EAGER=1 ./run_n22b_gpu0.sh notenant
if ok results_n22e/adjust_notenant_load.jsonl; then RESDIR=results_n22e EAGER=1 ./run_n22b_gpu0.sh compute_max,bw50,both_b50_step; else echo "eager engine did not run: skipping the eager set"; fi
RESDIR=results_n22c EAGER=1 ENGINE_REMAINING_OF=32 ./run_n22b_gpu0.sh notenant
if ok results_n22c/adjust_notenant_load.jsonl; then RESDIR=results_n22c EAGER=1 ENGINE_REMAINING_OF=32 ./run_n22b_gpu0.sh compute_max,bw50,both_b50_step; else echo "confined eager engine did not run: skipping the confined set"; fi
RESDIR=results_n22 ./run_n22b_gpu0.sh both_b5_w12,both_b2.5_w12,both_b19.2_w12,both_b19.2_strict,both_b50_strict,v_b50_step,notenant_end2
echo "BATCH 2 DONE"
