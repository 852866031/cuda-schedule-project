"""Absolute ordinary decode step time (median, ms) per number of requests in the step, engine alone, per result dir; and the step-time
slowdown of every run of a dir against ANOTHER dir's engine alone (same method as analyze_n22.step_slow)."""
import json, sys, numpy as np
C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"
SCHED = [(0, 1), (90, 2), (180, 3), (270, 1), (360, 4), (420, 0.5), (480, 2), (510, 3), (540, 2), (570, 1), (600, 1)]; END = 660; SKIP = 10
PH = [(ta, tb, v) for (ta, v), tb in zip(SCHED, [t for t, _ in SCHED[1:]] + [END])]
def st(d, tag):
    t0 = float(open(f"{C}/{d}/{tag}_t0.txt").read().split()[0]); toks = []
    for l in open(f"{C}/{d}/{tag}_load.jsonl"):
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
def ref(d):
    _, dd, b = st(d, "adjust_notenant"); return {int(x): (float(np.median(dd[b == x])), float(np.percentile(dd[b == x], 99)), int((b == x).sum())) for x in np.unique(b) if (b == x).sum() >= 200}
refs = {d: ref(d) for d in sys.argv[1].split(",")}
print("engine alone, median step ms (p99) by requests in the step")
for d, r in refs.items(): print(f"  {d:14s}", "  ".join(f"{k}: {v[0]:.2f} ({v[1]:.2f})" for k, v in sorted(r.items())[:8]))
for spec in sys.argv[2:]:
    d, bd = spec.split("@"); R = refs[bd]
    for tag in ("adjust_notenant", "compute_max", "bw50", "both_b50_step"):
        t, dd, b = st(d, tag); out = []
        for rate in (0.5, 1):
            m = inw(t, rate); num = den = n99 = 0
            for bb in np.unique(b[m]):
                k = m & (b == bb)
                if int(bb) in R and k.sum() >= 30: num += k.sum() * (np.median(dd[k]) / R[int(bb)][0] - 1); n99 += k.sum() * (np.percentile(dd[k], 99) / R[int(bb)][1] - 1); den += k.sum()
            out.append((100 * num / den, 100 * n99 / den))
        print(f"  {d}/{tag:16s} against {bd} alone: step median {out[0][0]:+.1f} % / {out[1][0]:+.1f} %   step p99 {out[0][1]:+.1f} % / {out[1][1]:+.1f} %")
