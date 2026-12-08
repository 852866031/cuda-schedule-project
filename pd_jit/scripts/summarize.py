#!/usr/bin/env python
"""Summarise a loadgen JSONL: counts, TTFT, gap (prefill response -> first token), TPOT with queue wait."""
import json, sys
import numpy as np
def pct(x, q): return float(np.percentile(x, q)) if len(x) else float("nan")
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    ok = [r for r in rows if not r["error"] and r["t_first"]]
    err = [r for r in rows if r["error"]]
    ttft = [r["t_first"] - r["t_send"] for r in ok]
    gap = [r["t_first"] - r["t_prefill_done"] for r in ok if r["t_prefill_done"]]
    tpot = [(r["t_last"] - r["t_send"]) / r["n_out"] for r in ok if r["n_out"]]
    ends = [r["t_last"] for r in rows if r["t_last"]]; starts = [r["t_send"] for r in rows if r["t_send"]]
    dur = (max(ends) - min(starts)) if ends and starts else 0
    print(f"{path}: {len(ok)} ok, {len(err)} errors, {dur:.0f} s, {len(ok)/dur if dur else 0:.2f} req/s, prompt tokens median {np.median([r['prompt_tokens'] for r in rows]):.0f} max {max(r['prompt_tokens'] for r in rows)}")
    for name, x, unit, k in (("TTFT", ttft, "s", 1), ("gap", gap, "ms", 1000), ("TPOT incl. queue", tpot, "ms", 1000)):
        if x: print(f"  {name:17s} p50 {pct(x,50)*k:8.2f}  p90 {pct(x,90)*k:8.2f}  p99 {pct(x,99)*k:8.2f}  max {max(x)*k:8.2f} {unit}")
    for e in err[:3]: print("  error:", str(e["error"])[:200])
