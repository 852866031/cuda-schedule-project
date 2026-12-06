#!/bin/bash
# Decode alone on vLLM with its decode steps confined to N SMs (a green context, fixed from the first step), no tenant.
# One engine launch per N, through run_eval8.sh unchanged (arm adjust_notenant; COLOC_ENGINE_SMS is read by hp_patch/sitecustomize.py).
# "full" = no green context (all 170 SMs).
#   setsid nohup bash run_sm_sweep.sh > logs_sm/sweep.out 2>&1 &
C=$(cd "$(dirname "$0")" && pwd); cd "$C"; mkdir -p logs_sm results_sm
# A short run per N: 1, 2 and 3 req/s for 25 s each.
SCHED=${SCHED:-"0:1,25:2,50:3"}; export RESDIR=results_sm DUR=${DUR:-75}
for n in ${SM_LIST:-full 96 64 128 80 32}; do
  if [[ $n == full* ]]; then unset COLOC_ENGINE_SMS; else export COLOC_ENGINE_SMS=$n; fi
  TAG=sm_$n bash run_eval8.sh adjust_notenant "$SCHED" > "logs_sm/sm_$n.out" 2>&1
  g=$(grep -h "engine steps on a green context" ../kvcached_validation/logs/*coloc_adjust_notenant* 2>/dev/null | tail -1)
  echo "$(date +%T) done $n: $(tail -1 "logs_sm/sm_$n.out") | ${g:-no green context line}"
done
echo "SWEEP DONE"
