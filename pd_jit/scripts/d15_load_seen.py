#!/usr/bin/env python
"""D15: how long after a load is handed to LMCache does the decode scheduler see it finished, in scheduler passes
and by the size loaded. No GPU run: reads results/d15/<tag>_timed_*.jsonl (runs with JIT_FAST_PROMOTE=1, which
write copy_seen), requests arriving in the measured 120 s.
  d15_load_seen.py f033_promote f033_store [--dir ../results/d15]
A scheduler pass ends with a 'step' event. The pass that sees the load finished writes copy_seen before its step
event, so the last step event before copy_seen is the end of a pass that did not see it."""
import argparse, bisect, glob, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="+"); ap.add_argument("--dir", default="../results/d15")
ap.add_argument("--from-s", type=float, default=90); ap.add_argument("--to-s", type=float, default=210)
a = ap.parse_args()
BPT, LINK = 147456, 11.5          # bytes of KV per token (Qwen3-8B); host RAM -> GPU, GiB/s (D13)
f = lambda v: f"mean {np.mean(v):6.1f}  p10 {np.percentile(v, 10):6.1f}  p50 {np.percentile(v, 50):6.1f}  p90 {np.percentile(v, 90):6.1f}"

for tag in a.tags:
    ev = sorted((json.loads(l) for p in glob.glob(f"{a.dir}/{tag}_timed_*.jsonl") for l in open(p)), key=lambda e: e["t"])
    steps = [e["t"] for e in ev if e["ev"] == "step"]
    R = {}
    for e in ev:
        if e["ev"] in ("step", "lookup_poll", "config"): continue
        r = R.setdefault(e["req"], {}); r.setdefault(e["ev"], e["t"])
        if e["ev"] == "alloc": r["to_load"] = e["to_load"]
    R = [r for r in R.values() if "arrive" in r and "forward" in r]; t0 = min(r["arrive"] for r in R)
    W = [r for r in R if a.from_s <= r["arrive"] - t0 < a.to_s and "copy_seen" in r and "load_submit" in r]
    not_done, last, passes, total = [], [], [], []
    for r in W:
        i = bisect.bisect_left(steps, r["copy_seen"]); j = bisect.bisect_right(steps, r["load_submit"])
        prev = steps[i - 1] if i > j else r["load_submit"]
        not_done.append((prev - r["load_submit"]) * 1e3); last.append((r["copy_seen"] - prev) * 1e3)
        passes.append(i - j); total.append((r["copy_seen"] - r["load_submit"]) * 1e3)
    gib = np.array([r["to_load"] for r in W]) * BPT / 2**30; total = np.array(total); passes = np.array(passes)
    print(f"{tag}: {len(W)} loads; size GiB mean {gib.mean():.2f} p50 {np.median(gib):.2f} p90 {np.percentile(gib, 90):.2f}")
    print("  handed to LMCache -> seen finished, ms              ", f(total))
    print("  handed to LMCache -> last pass that did not see it  ", f(not_done))
    print("  that pass -> the pass that saw it                   ", f(last))
    print("  passes that did not see it:", {int(k): int((passes == k).sum()) for k in sorted(set(passes))})
    for lo, hi in ((0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 99)):
        m = (gib >= lo) & (gib < hi)
        if m.sum(): print(f"    loads of {lo}-{hi} GiB: n {m.sum():3d}, mean {gib[m].mean():.2f} GiB, seen after {total[m].mean():6.1f} ms; "
                          f"the copy alone at {LINK} GiB/s would be {gib[m].mean() / LINK * 1e3:5.1f} ms")
