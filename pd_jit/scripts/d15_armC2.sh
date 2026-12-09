#!/usr/bin/env bash
# D15: arm C (pool of B + oracle early load) with the three switches of timed_lmc_connector.py on, at 0.33 and
# 0.17 new sessions per second. Same pools as g033_B / g017_B, same oracle lead as s033_C / s017_C (d15_all.sh).
# Log: results/d15/all_armC2.log
cd "$(dirname "$0")"; source env.sh
export KV_MODULE=timed_lmc_connector JIT_LOOKUP_WAIT_MS=5 JIT_FAST_PROMOTE=1 JIT_STORE_WAIT_MS=200
ORACLE_ARGS="--load-fixed-ms 200 --load-ms-per-gib 105 --lead-factor 1.5"
pool() { python -c "import json; print(json.load(open('$RESULTS/d15/$1_A_check.json'))['next_pool_bytes'])"; }
one() {  # one <tag> <pool bytes> <rate> [extra]
  local tag=$1 p=$2 rate=$3; shift 3
  ./run_d15.sh "$tag" "$p" syn --rate "$rate" "$@" && python d15_check.py "$tag" --pool-gib "$(python -c "print($p / 2**30)")"
}
{
  one g033_C "$(pool s033)" 0.33 --oracle $ORACLE_ARGS
  one g017_C "$(pool s017)" 0.17 --oracle $ORACLE_ARGS
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_armC2.log" 2>&1
