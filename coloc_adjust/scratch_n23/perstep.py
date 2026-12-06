"""GB the device counter shows per tenant step, for tenant steps during which decode produced no token at all (and none 0.15 s around),
against the tenant's table for that step. Counter integrated over the step from the 0.25 s samples (weighted by overlap)."""
import json, sys, numpy as np, pandas as pd
K = 17.8; C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"
BPT = json.load(open(f"{C}/results_prof/bytes_per_token_prof.json"))
for spec in sys.argv[1:]:
    d, tag, v = spec.split(":")
    g = pd.read_csv(f"{C}/{d}/{tag}_gpm.csv"); f = pd.read_csv(f"{C}/{d}/{tag}_ft.csv")
    toks = []
    for l in open(f"{C}/{d}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"]: toks += r["tok_t"]
    tk = np.sort(np.array(toks)); a, b, gb = g.t0.values, g.t1.values, K * g.bw_util.values
    out = {True: [], False: []}; tab = []
    for i in range(1, len(f)):
        e = f.ts.values[i]; s = f.ts.values[i - 1]          # one step and the pause after it: from the previous step's log line to this one
        if e - s > 2 or e < tk[0] or e > tk[-1]: continue
        if str(int(f.cfg.values[i])) not in BPT[v]: continue
        ov = np.clip(np.minimum(b, e) - np.maximum(a, s), 0, None); tot = float((ov * gb).sum())
        if ov.sum() < 0.9 * (e - s): continue
        idle = (np.searchsorted(tk, e + 0.15) - np.searchsorted(tk, s - 0.15)) == 0
        out[idle].append((tot, e - s)); tab.append(4096 * BPT[v][str(int(f.cfg.values[i]))] / 1e3)
    i_ = np.array(out[True]); b_ = np.array(out[False])
    print(f"{d}/{tag}: table {np.mean(tab):.1f} GB per step | decode idle: {len(i_)} steps, counter {np.median(i_[:,0]):.1f} GB per step (mean {i_[:,0].mean():.1f}), step+pause {np.median(i_[:,1])*1e3:.0f} ms"
          f" | decode running: {len(b_)} steps, counter incl. decode {np.median(b_[:,0]):.0f} GB per step, step+pause {np.median(b_[:,1])*1e3:.0f} ms")
