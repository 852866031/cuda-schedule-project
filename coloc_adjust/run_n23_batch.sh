#!/usr/bin/env bash
# Nov 24: the comparison of report section 2.5 on the default-mode engine, with MPS percentage limits instead of green contexts (PLAN_n22.md, Nov 23 afternoon).
#   results_n23a/  second task under MPS 19 %, engine not limited:   engine alone, compute-only task, bandwidth workload 50 GB/s, tenant with both changes at 50 GB/s
#   results_n23b/  second task under MPS 19 %, engine under MPS 81 %: the same four runs
# One thing changes between the two sets (the engine's limit). Against the night of Nov 22/23 (results_n22/) the second task's limit changed from a
# 32-SM green context to MPS 19 %.
cd "$(dirname "$0")"
ok() { [[ $(grep -c . "$1" 2>/dev/null || echo 0) -gt 1000 ]]; }
RESDIR=results_n23a TASK_PCT=19 ./run_n23_gpu0.sh notenant
if ok results_n23a/adjust_notenant_load.jsonl; then RESDIR=results_n23a TASK_PCT=19 ./run_n23_gpu0.sh compute_max,bw50,both_b50_step; else echo "engine did not run: skipping set a"; fi
RESDIR=results_n23b ENGINE_PCT=81 TASK_PCT=19 ./run_n23_gpu0.sh notenant
if ok results_n23b/adjust_notenant_load.jsonl; then RESDIR=results_n23b ENGINE_PCT=81 TASK_PCT=19 ./run_n23_gpu0.sh compute_max,bw50,both_b50_step; else echo "engine under MPS 81 % did not run: skipping set b"; fi
echo "N23 BATCH DONE"
