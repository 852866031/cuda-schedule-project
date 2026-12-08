#!/usr/bin/env bash
# D13, sixth addition: decode on GPU 1 (engine d0 on :8200 must be up), copies from a second process to
# and from one GPU per run. Writes results/d13/path_*.  Usage: run_d13_path.sh
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
R=results/d13; L="python scripts/decode_load.py --url http://localhost:8200 --streams 16 --prompt 1024 --out-tokens 5500"
$L --out $R/path_control_tokens.jsonl > logs/d13_path_control.log 2>&1; echo "control: $(cat logs/d13_path_control.log)"
for pair in "1 0" "0 2" "2 3"; do
  set -- $pair; DST=$1; SRC=$2
  nohup $L --out $R/path_dst${DST}_tokens.jsonl > logs/d13_path_dst${DST}_load.log 2>&1 &
  LP=$!
  python scripts/bench_xfer.py --plan part3 --dst $DST --src $SRC --out $R/path_dst${DST}.json > logs/d13_path_dst${DST}.log 2>&1
  echo "== copies to/from GPU $DST (other GPU $SRC), exit $?"; wait $LP; cat logs/d13_path_dst${DST}_load.log
  python scripts/decode_load.py --out $R/path_dst${DST}_tokens.jsonl --phases $R/path_dst${DST}.json --control $R/path_control_tokens.jsonl --summary
  python - <<PY
import json
for p in json.load(open("$R/path_dst${DST}.json"))["phases"]:
    if p["copies"]: print(f"   {p['name']:8s} copy {p['median']:7.2f} GiB/s")
PY
done
