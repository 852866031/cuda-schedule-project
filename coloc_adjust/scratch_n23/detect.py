"""The compute-only task's own rate (thousand matrix products per second, 0.25 s rows) while decode is idle (no token in the row and 0.3 s around it)
and while decode runs (>= 40 decode steps/s in the row). Equal rates = decode does not run on the task's SMs."""
import json, sys, os, numpy as np, pandas as pd
C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"
for d in sys.argv[1:]:
    p = f"{C}/{d}/compute_max_aggr.csv"
    if not os.path.exists(p): print(d, "no compute_max yet"); continue
    g = pd.read_csv(p); toks = []
    for l in open(f"{C}/{d}/compute_max_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"]: toks += r["tok_t"]
    tk = np.sort(np.array(toks)); st = tk[np.concatenate([[True], np.diff(tk) > 0.003])]; a, b = g.t0.values, g.t1.values
    r = g.calls.values / (b - a) / 1e3; ok = (a > tk[0]) & (b < tk[-1])
    idle = ok & ((np.searchsorted(tk, b + 0.3) - np.searchsorted(tk, a - 0.3)) == 0); busy = ok & ((np.searchsorted(st, b) - np.searchsorted(st, a)) / (b - a) >= 40)
    print(f"{d:14s} task rate, k products/s: decode idle {r[idle].mean():5.1f} (n={idle.sum()})   decode running {r[busy].mean():5.1f} (n={busy.sum()})   ratio {r[busy].mean()/r[idle].mean():.2f}")
