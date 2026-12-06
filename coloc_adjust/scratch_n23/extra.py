"""Per 0.25 s GPM sample: device counter (GB/s) against decode's activity in that sample.
For each run: counter in samples with decode idle (no token within the sample and 0.3 s around it), and the excess over decode's own
model (a x steps/s + b x tokens/s, fitted on the baseline of that directory, per sample) binned by decode steps/s."""
import json, os, sys, numpy as np, pandas as pd
K = 17.8; C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"
def load(d, tag):
    t0 = float(open(f"{C}/{d}/{tag}_t0.txt").read().split()[0]); g = pd.read_csv(f"{C}/{d}/{tag}_gpm.csv")
    toks = []
    for l in open(f"{C}/{d}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"] and r["status"] == 200: toks += r["tok_t"]
    tk = np.sort(np.array(toks)); st = tk[np.concatenate([[True], np.diff(tk) > 0.003])]
    a, b = g.t0.values, g.t1.values; dt = b - a
    ns = (np.searchsorted(st, b) - np.searchsorted(st, a)) / dt; nt = (np.searchsorted(tk, b) - np.searchsorted(tk, a)) / dt
    idle = (np.searchsorted(tk, b + 0.3) - np.searchsorted(tk, a - 0.3)) == 0
    t = (a + b) / 2 - t0; ok = (t > 10) & (t < 655)
    return pd.DataFrame(dict(t=t, gb=K * g.bw_util.values, ns=ns, nt=nt, idle=idle, sm=g.sm_util.values))[ok]
for d in sys.argv[1].split(","):
    base = load(d, "adjust_notenant"); bb = base[~base.idle]
    coef = np.linalg.lstsq(bb[["ns", "nt"]].values, bb.gb.values, rcond=None)[0]
    print(f"== {d}: decode model per sample {coef[0]:.2f} GB/step + {coef[1]:.3f} GB/token; baseline idle counter {base[base.idle].gb.mean():.1f} GB/s")
    for tag in sys.argv[2].split(","):
        if not os.path.exists(f"{C}/{d}/{tag}_gpm.csv"): continue
        x = load(d, tag); x["ex"] = x.gb - coef[0] * x.ns - coef[1] * x.nt
        bins = [(1, 20), (20, 40), (40, 60), (60, 75), (75, 100)]
        s = "  ".join(f"{lo}-{hi}/s: {x.ex[(~x.idle) & (x.ns >= lo) & (x.ns < hi)].mean():+6.1f} (n={((~x.idle) & (x.ns >= lo) & (x.ns < hi)).sum()})" for lo, hi in bins)
        print(f"{tag:16s} decode idle: {x.gb[x.idle].mean():6.1f} GB/s (n={x.idle.sum()}, sm_util {x.sm[x.idle].mean():.0f})   excess over decode's model by decode steps/s:  {s}")
