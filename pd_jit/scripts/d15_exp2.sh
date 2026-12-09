#!/usr/bin/env bash
# Experiment 2 of D15: the three trace segments, arms A B C, then arm A of the busiest segment again.
# The first token comes from prefill (--first-from-prefill). Log: results/d15/all_exp2.log
cd "$(dirname "$0")"; source env.sh
export ORACLE_ARGS="--load-fixed-ms 200 --load-ms-per-gib 105 --lead-factor 1.5"
T="--warmup-s 180 --cooldown-s 15 --fill-s 300 --first-from-prefill"
{
  for f in ${SEGS:-1080 1200 1320}; do ./d15_segment.sh "t$f" trace --from-s "$f" --until-s $((f + 120)) $T; done
  ARMS=A2 ./d15_segment.sh t1320 trace --from-s 1320 --until-s 1440 $T
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_exp2.log" 2>&1
