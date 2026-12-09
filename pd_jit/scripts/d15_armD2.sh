#!/usr/bin/env bash
# D15: arms A, B, D again with the three switches of timed_lmc_connector.py on. Log: results/d15/all_armD2.log
cd "$(dirname "$0")"; source env.sh
export KV_MODULE=timed_lmc_connector JIT_LOOKUP_WAIT_MS=5 JIT_FAST_PROMOTE=1 JIT_STORE_WAIT_MS=200
pool() { python -c "import json; print(json.load(open('$RESULTS/d15/$1_A_check.json'))['next_pool_bytes'])"; }
one() {  # one <tag> <pool bytes | 20G> <rate> [extra]
  local tag=$1 p=$2 rate=$3; shift 3
  local gib=20; [[ $p != 20G ]] && gib=$(python -c "print($p / 2**30)")
  ./run_d15.sh "$tag" "$p" syn --rate "$rate" "$@" && python d15_check.py "$tag" --pool-gib "$gib"
}
{
  P33=$(pool s033); P17=$(pool s017)
  one g033_B "$P33" 0.33
  one g033_D "$P33" 0.33 --jit
  one g017_A 20G 0.17
  one g017_B "$P17" 0.17
  one g017_D "$P17" 0.17 --jit
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_armD2.log" 2>&1
