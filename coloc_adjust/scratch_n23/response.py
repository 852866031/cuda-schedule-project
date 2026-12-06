"""Decode's ordinary step time (against the engine alone, per number of requests in the step) as a function of the time since the tenant's
last step log line, runs of results_n22 with the tenant pausing after each whole step. No GPU: existing logs only."""
import json, sys, numpy as np, pandas as pd
C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"; D = f"{C}/results_n22"
def st(tag):
    toks = []
    for l in open(f"{D}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"] and r["status"] == 200: toks += r["tok_t"]
    tk = np.sort(np.array(toks)); s = tk[np.concatenate([[True], np.diff(tk) > 0.003])]
    size = np.diff(np.concatenate([np.searchsorted(tk, s), [len(tk)]])); dd = np.diff(s) * 1e3; ok = (dd > 8) & (dd < 20)
    return s[:-1][ok], dd[ok], size[:-1][ok]
_, d0, b0 = st("adjust_notenant"); REF = {int(x): float(np.median(d0[b0 == x])) for x in np.unique(b0) if (b0 == x).sum() >= 200}
for tag in sys.argv[1:]:
    f = pd.read_csv(f"{D}/{tag}_ft.csv"); t, d, b = st(tag); ts = f.ts.values
    busy = (f.dt_ms - f.sleep_ms.fillna(0) - f.slice_sleep_ms.fillna(0)).clip(lower=0)
    print(f"\n{tag}: {len(f)} tenant steps; between log lines median {np.median(np.diff(ts)):.2f} s; dt_ms median {f.dt_ms.median():.0f}, sleep_ms median {f.sleep_ms.median():.0f}, computing {busy.median():.0f} ms; late_ms median {f.late_ms.median():.0f}")
    ok = np.array([int(x) in REF for x in b]) & (t > ts[0]) & (t < ts[-1]); t, d, b = t[ok], d[ok], b[ok]
    slow = 100 * (d / np.array([REF[int(x)] for x in b]) - 1); j = np.searchsorted(ts, t) - 1; since = t - ts[j]; until = ts[j + 1] - t
    print(f"  all decode steps: mean {slow.mean():+.2f} %, median {np.median(slow):+.2f} % (n={len(slow)})")
    for name, v, edges in (("since the last tenant log line", since, [0, .1, .2, .3, .45, .6, .8, 1, 1.5, 2, 3, 4, 5, 6, 8, 12, 20, 40, 100]), ("until the next tenant log line", until, [0, .1, .2, .3, .45, .6, .8, 1, 1.5, 2, 3, 4, 6, 8, 12, 100])):
        out = []
        for a, e in zip(edges[:-1], edges[1:]):
            m = (v >= a) & (v < e)
            if m.sum() >= 40: out.append(f"{a:g}-{e:g}s {np.median(slow[m]):+.1f} ({m.sum()})")
        print(f"  median slowdown by seconds {name}: " + "  ".join(out))
