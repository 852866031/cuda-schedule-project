#!/usr/bin/env bash
# D15, Experiment 2 again with the three switches of timed_lmc_connector.py on: arms A, B, C, D on the two trace
# segments whose pool is clearly below 20 GiB (1,080-1,200 s with 15 s after it; 1,200-1,320 s without).
# Same pools as t1080_B / t1200n_B (from t1080_A / t1200n_A), same oracle lead and replay options as d15_exp2.sh
# and d15_exp2n.sh; the switches are the only difference from those runs. Tags g1080_* and g1200n_*.
# Log: results/d15/all_trace2.log
cd "$(dirname "$0")"; source env.sh
export KV_MODULE=timed_lmc_connector JIT_LOOKUP_WAIT_MS=5 JIT_FAST_PROMOTE=1 JIT_STORE_WAIT_MS=200
ORACLE_ARGS="--load-fixed-ms 200 --load-ms-per-gib 105 --lead-factor 1.5"
T="--warmup-s 180 --fill-s 300 --first-from-prefill"
pool() { python -c "import json; print(json.load(open('$RESULTS/d15/$1_A_check.json'))['next_pool_bytes'])"; }
one() {  # one <tag> <pool bytes | 20G> <replay options...>
  local tag=$1 p=$2; shift 2
  local gib=20; [[ $p != 20G ]] && gib=$(python -c "print($p / 2**30)")
  ./run_d15.sh "$tag" "$p" trace "$@" && python d15_check.py "$tag" --pool-gib "$gib"
}
seg() {  # seg <new name> <old name, for the pool> <replay options...>
  local n=$1 p; p=$(pool "$2"); shift 2
  one "${n}_A" 20G "$@"
  one "${n}_B" "$p" "$@"
  one "${n}_C" "$p" "$@" --oracle $ORACLE_ARGS
  one "${n}_D" "$p" "$@" --jit
}
{
  seg g1080 t1080 --from-s 1080 --until-s 1200 --cooldown-s 15 $T
  seg g1200n t1200n --from-s 1200 --until-s 1320 --cooldown-s 0 $T
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_trace2.log" 2>&1
