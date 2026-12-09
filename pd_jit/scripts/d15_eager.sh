#!/usr/bin/env bash
# D15: time stamps on decode's connector, lmcache.mp.eager_prefetch off and on. Log: results/d15/all_eager.log
cd "$(dirname "$0")"; source env.sh
export KV_MODULE=timed_lmc_connector
{
  LMC_EXTRA='"lmcache.mp.mq_timeout": 300' ./run_d15.sh e033_off 20G syn --rate 0.33 && python d15_check.py e033_off --pool-gib 20
  LMC_EXTRA='"lmcache.mp.mq_timeout": 300, "lmcache.mp.eager_prefetch": true' ./run_d15.sh e033_on 20G syn --rate 0.33 && python d15_check.py e033_on --pool-gib 20
  echo "ALL DONE $(date -Is)"
} > "$RESULTS/d15/all_eager.log" 2>&1
