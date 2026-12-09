#!/usr/bin/env bash
# D15, Experiment 2, the second segment again without the 15 s after it (tags t1200n_*), so that its pool is set by
# its own 120 s and not by the peak at the start of the next segment. Log: results/d15/all_exp2n.log
cd "$(dirname "$0")"; source env.sh
export ORACLE_ARGS="--load-fixed-ms 200 --load-ms-per-gib 105 --lead-factor 1.5"
{
  ./d15_segment.sh t1200n trace --from-s 1200 --until-s 1320 --warmup-s 180 --cooldown-s 0 --fill-s 300 --first-from-prefill
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_exp2n.log" 2>&1
