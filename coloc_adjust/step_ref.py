#!/usr/bin/env python3
"""Reference table for controller2.py's step-time signal: the median time of an ordinary decode step with no tenant, per number of requests in the step.
  python3 step_ref.py results_n22/adjust_notenant [more baseline tags ...] > results_n22/step_ref.json
With --check <tag> it replays a run's token times through controller2.step_signal every 2 s and prints the signal per arrival rate (no GPU needed)."""
import json, re, sys
from collections import deque
import numpy as np
src = open(__file__.replace("step_ref.py", "controller2.py")).read(); m = re.search(r"\ndef step_signal\(.*?\n    return \(num / den, den\) if den >= min_total else \(None, den\)", src, re.S)
ns = {"tok_events": deque()}; exec(m.group(0), ns); step_signal = ns["step_signal"]
def tokens(tag):
    t0 = float(open(f"{tag}_t0.txt").read().split()[0]); out = []
    for l in open(f"{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"] and r["status"] == 200: out += [t - t0 for t in r["tok_t"]]
    return np.sort(np.array(out))
def table(tags, min_n=200):
    by = {}
    for tag in tags:
        ts = tokens(tag); new = np.concatenate([[True], np.diff(ts) > 0.003]); st = ts[new]; size = np.diff(np.concatenate([np.where(new)[0], [len(ts)]])); d = np.diff(st) * 1e3
        for b, x in zip(size[:-1], d):
            if 8.0 < x < 20.0: by.setdefault(int(b), []).append(float(x))
    return {b: round(float(np.median(v)), 4) for b, v in sorted(by.items()) if len(v) >= min_n}
if "--check" in sys.argv:
    i = sys.argv.index("--check"); ref = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
    SCHED = [(0, 1), (90, 2), (180, 3), (270, 1), (360, 4), (420, 0.5), (480, 2), (510, 3), (540, 2), (570, 1), (600, 1)]; END = 660
    PH = [(ta, tb, v) for (ta, v), tb in zip(SCHED, [t for t, _ in SCHED[1:]] + [END])]
    for tag in sys.argv[i + 1:]:
        ts = tokens(tag); out = []
        for rate in (0.5, 1, 2, 3):
            e = []
            for a, b, r in PH:
                if r != rate: continue
                for t in np.arange(a + 12, b, 2.0):
                    lo, hi = np.searchsorted(ts, [t - 10, t]); s, n = step_signal(t, ref, events=ts[lo:hi].tolist())
                    if s is not None: e.append(s * 100)
            out.append(f"{rate:g} req/s: mean {np.mean(e):+.2f} % sd {np.std(e):.2f} (n={len(e)})" if e else f"{rate:g} req/s: no signal")
        print(f"{tag.split('/')[-1]:18s} " + " | ".join(out))
else:
    print(json.dumps(table(sys.argv[1:]), indent=0))
