"""Mean (not median) decode step-time slowdown per run and arrival rate, results_n22, against the engine alone per number of requests in the step;
then the two-state model  y = r + (A - r) * p  (p = share of the time the tenant computes). No GPU."""
import json, numpy as np, pandas as pd
C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"; D = f"{C}/results_n22"
SCHED = [(0, 1), (90, 2), (180, 3), (270, 1), (360, 4), (420, 0.5), (480, 2), (510, 3), (540, 2), (570, 1), (600, 1)]; END = 660; SKIP = 10
PH = [(ta, tb, v) for (ta, v), tb in zip(SCHED, [t for t, _ in SCHED[1:]] + [END])]
def st(tag):
    t0 = float(open(f"{D}/{tag}_t0.txt").read().split()[0]); toks = []
    for l in open(f"{D}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"] and r["status"] == 200: toks += [t - t0 for t in r["tok_t"]]
    tk = np.sort(np.array(toks)); s = tk[np.concatenate([[True], np.diff(tk) > 0.003])]
    size = np.diff(np.concatenate([np.searchsorted(tk, s), [len(tk)]])); dd = np.diff(s) * 1e3; ok = (dd > 8) & (dd < 20)
    return s[:-1][ok], dd[ok], size[:-1][ok]
def inw(t, rate):
    m = np.zeros(len(t), bool)
    for a, b, r in PH:
        if r == rate: m |= (t >= a + SKIP) & (t < b)
    return m
_, d0, b0 = st("adjust_notenant"); RM = {int(x): float(d0[b0 == x].mean()) for x in np.unique(b0) if (b0 == x).sum() >= 200}; RMED = {int(x): float(np.median(d0[b0 == x])) for x in RM}
s = pd.read_csv(f"{D}/n22_summary.csv").set_index("run"); rows = []
for tag in s.index:
    if not tag.startswith(("both", "slo", "sstep", "bw", "compute", "adjust_notenant_end")): continue
    t, d, b = st(tag)
    for rate in (0.5, 1):
        m = inw(t, rate) & np.array([int(x) in RM for x in b]); k = f"{rate:g}"
        sl = 100 * (d[m] / np.array([RM[int(x)] for x in b[m]]) - 1); slm = 100 * (d[m] / np.array([RMED[int(x)] for x in b[m]]) - 1)
        rows.append(dict(run=tag, rate=k, x=s.loc[tag].get(f"ten_table_gbps_{k}", np.nan), p=s.loc[tag].get(f"ten_busy_{k}", np.nan), mean=sl.mean(), median_metric=s.loc[tag, f"step_{k}"],
                         p50=np.percentile(slm, 50), p90=np.percentile(slm, 90), p99=np.percentile(slm, 99), tpot_mean=s.loc[tag, f"tpot_avg_{k}"]))
d = pd.DataFrame(rows); pd.set_option("display.width", 220); print(d.round(2).to_string()); d.to_csv(f"{C}/scratch_n23/mean_fit.csv", index=False)
T = d[d.run.str.startswith(("both", "slo", "sstep"))]; x, p, y = T.x.values, T.p.values, T["mean"].values
for name, X in (("x = GB/s by its table", x), ("p = share of time computing", p)):
    A = np.c_[np.ones_like(X), X]; c = np.linalg.lstsq(A, y, rcond=None)[0]; e = A @ c - y
    print(f"all 30 tenant points, mean slowdown = {c[0]:.2f} + {c[1]:.3f} * ({name}); rms {np.sqrt((e**2).mean()):.2f}, max |err| {np.abs(e).max():.2f}")
short = ~T.run.isin(["both_b0.25_step", "both_b2.5_step"]); A = np.c_[np.ones(short.sum()), p[short]]; c = np.linalg.lstsq(A, y[short], rcond=None)[0]; e = A @ c - y[short]
print(f"without the two runs whose pauses are longer than the after-effect: {c[0]:.2f} + {c[1]:.2f} p  (at p = 1: {c.sum():.2f}); rms {np.sqrt((e**2).mean()):.2f}, max |err| {np.abs(e).max():.2f}")
for deg, nm in ((2, "quadratic"),):
    cc = np.polyfit(p[short], y[short], deg); e = np.polyval(cc, p[short]) - y[short]; print(f"{nm} in p: coeffs {np.round(cc,2)}; rms {np.sqrt((e**2).mean()):.2f}")
r, Aon = 1.3, 6.0; pred = r + (Aon - r) * p[short]; e = pred - y[short]; print(f"two-state model with r = 1.3, A = 6.0 taken from the folded step times (not fitted): rms {np.sqrt((e**2).mean()):.2f}, max |err| {np.abs(e).max():.2f}")
