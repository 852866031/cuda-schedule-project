#!/usr/bin/env bash
# All D15 runs in order (about 3 hours). Log: results/d15/all.log
cd "$(dirname "$0")"; source env.sh
export ORACLE_ARGS="--load-fixed-ms 200 --load-ms-per-gib 105 --lead-factor 1.5"
T="--warmup-s 180 --cooldown-s 15 --fill-s 300"
{
  for r in 17 33 43; do ./d15_segment.sh "s0$r" syn --rate "0.$r"; done
  for f in 1080 1200 1320; do ./d15_segment.sh "t$f" trace --from-s "$f" --until-s $((f + 120)) $T; done
  ARMS=A2 ./d15_segment.sh t1320 trace --from-s 1320 --until-s 1440 $T
  ARMS=A2 ./d15_segment.sh s043 syn --rate 0.43
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all.log" 2>&1
