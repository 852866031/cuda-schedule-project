#!/usr/bin/env bash
# The three arms of one D15 segment, one after the other, each on freshly started engines:
#   A  decode KV pool 20 GiB;  B  pool = A's peak KV in use + 15 % (d15_check.py);  C  B's pool + oracle early load;
#   D  B's pool + just-in-time load: the earlier KV is loaded starting when the turn reaches prefill (ARMS=D).
#   d15_segment.sh <name> syn   --rate 0.33
#   d15_segment.sh <name> trace --from-s 1200 --until-s 1320 --warmup-s 180 --cooldown-s 15 --fill-s 300
# ORACLE_ARGS holds the oracle's lead (e.g. "--load-fixed-ms 60 --load-ms-per-gib 140"), from d15_probe.py.
# ARMS="A B C" by default; ARMS="A2" reruns arm A under another tag; ARMS="B C" reuses <name>_A's check.
set -uo pipefail
cd "$(dirname "$0")"; source env.sh
NAME=$1; KIND=$2; shift 2
for arm in ${ARMS:-A B C}; do
  case $arm in
    A|A2) ./run_d15.sh "${NAME}_$arm" 20G "$KIND" "$@" || exit 1
          python d15_check.py "${NAME}_$arm" --pool-gib 20 ;;
    B|C|D) POOL=$(python -c "import json; print(json.load(open('$RESULTS/d15/${NAME}_A_check.json'))['next_pool_bytes'])")
          GIBS=$(python -c "print($POOL / 2**30)")
          extra=(); [[ $arm == C ]] && extra=(--oracle ${ORACLE_ARGS:-}); [[ $arm == D ]] && extra=(--jit)
          ./run_d15.sh "${NAME}_$arm" "$POOL" "$KIND" "$@" "${extra[@]}" || exit 1
          python d15_check.py "${NAME}_$arm" --pool-gib "$GIBS" ;;
  esac
done
