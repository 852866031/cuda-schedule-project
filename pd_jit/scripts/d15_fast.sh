#!/usr/bin/env bash
# D15: remove the waiting around the load on decode, one switch added per run. Log: results/d15/all_fast.log
cd "$(dirname "$0")"; source env.sh
export KV_MODULE=timed_lmc_connector
{
  JIT_LOOKUP_WAIT_MS=5 ./run_d15.sh f033_lookup 20G syn --rate 0.33 && python d15_check.py f033_lookup --pool-gib 20
  JIT_LOOKUP_WAIT_MS=5 JIT_FAST_PROMOTE=1 ./run_d15.sh f033_promote 20G syn --rate 0.33 && python d15_check.py f033_promote --pool-gib 20
  JIT_LOOKUP_WAIT_MS=5 JIT_FAST_PROMOTE=1 JIT_STORE_WAIT_MS=200 ./run_d15.sh f033_store 20G syn --rate 0.33 && python d15_check.py f033_store --pool-gib 20
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_fast.log" 2>&1
