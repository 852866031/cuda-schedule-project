#!/usr/bin/env bash
# One arm of the 1P1D comparison on a freshly started pair (scripts/serve_8b_pull.sh must be up).
#   run_arm.sh <tag> <retention tokens, -1 = no cap> <early: 0|1> [phases]
# Sets decode's idle prefix cache, warms both engines with 3 requests whose tokens the load never uses,
# samples both GPUs and both engines' metrics, runs the agreed load, and saves both engines' /metrics
# before and after. Output: results/<tag>.jsonl, <tag>_sampler.csv (decode), <tag>_sampler_p.csv (prefill),
# <tag>_metrics.json, <tag>.txt.
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"; export MODEL=Qwen/Qwen3-8B
TAG=$1; RET=$2; EARLY=$3; PHASES=${4:-"0.17:120,0.33:120,0.43:120,0.50:120"}
cd "$HERE"
python - "$RET" <<'PY'
import sys, kvcached.control as ctl
r = ctl.set_prefix_cache_retention_limit(int(sys.argv[1]), instance_name="pd_d0")
print("retention ->", sys.argv[1], r.get("status") if isinstance(r, dict) else r)
PY
python - <<'PY'
import asyncio
from pdlib import make_tokens, client_session
from pd_client import pd_request
async def main():
    async with client_session() as s:
        for i in range(3):
            r = await pd_request(s, "pull", "http://localhost:8100", "http://localhost:8200",
                                 make_tokens(900001 + i, 2048), 4, min_tokens=4)
            print("warm", i, r["error"], round(r["ttft_s"] or -1, 3))
asyncio.run(main())
PY
sleep 3
snap() { python -c "
import json,sys
from pdlib import scrape
K=('prompt_tokens','prefix_cache','preemptions','request_success','generation_tokens','kv_offload','nixl')
print(json.dumps({'P':scrape('http://localhost:8100',K),'D':scrape('http://localhost:8200',K)}))"; }
B=$(snap)
python sampler.py --out "$RESULTS/${TAG}_sampler.csv" --gpus 0,1 --ipc pd_d0 --metrics-url http://localhost:8200/metrics --interval 0.2 & SD=$!
python sampler.py --out "$RESULTS/${TAG}_sampler_p.csv" --gpus 0 --metrics-url http://localhost:8100/metrics --interval 0.5 & SP=$!
sleep 5
date +"load start %F %T"
python loadgen.py --path pull --phases "$PHASES" --turns 6 --first 4096 --new 512 --out 256 --think 5 --seed 0 \
  $([[ $EARLY == 1 ]] && echo --early) --out-file "$RESULTS/${TAG}.jsonl" | tee "$RESULTS/${TAG}.txt"
date +"load end %F %T"
sleep 20          # idle tail: what decode holds after the load
kill $SD $SP; wait $SD $SP 2>/dev/null || true
A=$(snap)
echo "{\"before\":$B,\"after\":$A}" > "$RESULTS/${TAG}_metrics.json"
python summarize.py "$RESULTS/${TAG}.jsonl" | tee -a "$RESULTS/${TAG}.txt" || true
