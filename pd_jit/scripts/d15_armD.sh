#!/usr/bin/env bash
# D15 arm D (pool of B + just-in-time load started when the turn reaches prefill) for every segment.
# Log: results/d15/all_armD.log
cd "$(dirname "$0")"; source env.sh
export ARMS=D
T="--warmup-s 180 --fill-s 300 --first-from-prefill"
{
  ./d15_segment.sh s017 syn --rate 0.17
  ./d15_segment.sh s033 syn --rate 0.33
  ./d15_segment.sh t1080 trace --from-s 1080 --until-s 1200 --cooldown-s 15 $T
  ./d15_segment.sh t1200n trace --from-s 1200 --until-s 1320 --cooldown-s 0 $T
  ./d15_segment.sh s043 syn --rate 0.43
  ./d15_segment.sh t1200 trace --from-s 1200 --until-s 1320 --cooldown-s 15 $T
  ./d15_segment.sh t1320 trace --from-s 1320 --until-s 1440 --cooldown-s 15 $T
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_armD.log" 2>&1
