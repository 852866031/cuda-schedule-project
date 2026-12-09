#!/usr/bin/env python
"""Plan figure for D15 (nothing is run): how the two loads are cut into segments and which static KV pool each
segment would get in the "just enough" arms. From existing logs only.

  fig_d15_plan.py <d10_A.jsonl> <d14_base.jsonl> <out.png> [--margin 0.15] [--decode 2] [--window 1080,1440] [--seg-s 120]

Lines: KV in use by the requests being decoded (as in sim_jit.py, no pool cap), and the same plus the earlier KV
an oracle would have loaded: ready exactly when the turn arrives, held until its request starts decoding (load
time from the D10 model: 34 ms + GiB * (1/11.5 + 0.015) s). Horizontal lines: the planned pool of each segment =
the peak of the first line (KV in use) in the segment * (1 + margin), rounded up to 0.1 GiB and never above the
baseline's pool. Vertical lines: segment borders.
Red bands: queuing in the baseline run, i.e. requests that waited more than 1 s between prefill's answer and their
first token (D10: prefill answer to first token is under 0.3 s without queuing; D14: under 0.5 s). No segment
overlaps a red band: the experiments leave queuing out."""
import argparse, json, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_jit import GIB, read, lines, load_s

ap = argparse.ArgumentParser()
ap.add_argument("d10"); ap.add_argument("d14"); ap.add_argument("out")
ap.add_argument("--margin", type=float, default=0.15); ap.add_argument("--decode", type=int, default=2)
ap.add_argument("--window", default="1080,1440"); ap.add_argument("--seg-s", type=float, default=120.0)
ap.add_argument("--warmup-s", type=float, default=180.0); ap.add_argument("--pool-gib", type=float, default=20.0)
a = ap.parse_args()
BPT = 147456 / GIB; DT = 0.1
BLUE, ORANGE, RED, INK, INK2, GRID = "#257de0", "#f47230", "#d63031", "#191919", "#666666", "#e6e6e6"


def need(reqs, grid, t0):
    """(in use, in use + oracle-loaded earlier KV) on the grid, GiB, no cap"""
    use, _ = lines(reqs, grid, t0, 11.5, BPT, pool=None)
    pre = np.zeros_like(grid)
    for r in reqs:
        if not r["earlier_tokens"]: continue
        L, g = load_s(r, 11.5, BPT); s, f = r["t_send"] - t0, r["t_first"] - t0
        m = (grid >= s - L) & (grid < f)
        pre[m] += np.minimum(1.0, (grid[m] - (s - L)) / L) * g
    return use, use + pre


def queue_spans(reqs, t0, over_s, lo, hi):
    """[start, end] spans (merged when under 20 s apart) covering each request that waited more than over_s between
    prefill's answer and its first token: from prefill's answer to the first token"""
    iv = sorted((r["t_prefill_done"] - t0, r["t_first"] - t0) for r in reqs if r["t_first"] - r["t_prefill_done"] > over_s)
    out = []
    for s_, e_ in iv:
        if e_ < lo or s_ > hi: continue
        if out and s_ - out[-1][1] < 20: out[-1][1] = max(out[-1][1], e_)
        else: out.append([s_, e_])
    return out


def shade(ax, spans, top, label=True):
    for i, (s_, e_) in enumerate(spans):
        ax.axvspan(s_, e_, color="#f8d2d0", lw=0, zorder=0)
        if label: ax.text((s_ + e_) / 2, top * 0.66, "queuing in the\nbaseline: excluded", ha="center", va="top", fontsize=8.3, color=RED)


def pool_for(y, grid, lo, hi):
    """(peak, pool, margin used): peak * (1 + margin) rounded up to 0.1 GiB, at most the baseline's pool"""
    m = (grid >= lo) & (grid < hi); pk = float(y[m].max())
    pool = min(a.pool_gib, math.ceil(round(pk * (1 + a.margin) / 0.1, 6)) * 0.1)
    return pk, pool, pool / pk - 1


def draw(ax, grid, use, orc, segs, xlim, title, top, labels=None):
    k = int(round(1 / DT)); n = len(grid) // k * k
    ts = grid[:n].reshape(-1, k).mean(1); mx = lambda y: y[:n].reshape(-1, k).max(1)      # 1-s maxima: peaks stay visible
    ax.fill_between(ts, 0, mx(use), color=BLUE, alpha=0.15, lw=0)
    ax.plot(ts, mx(orc), color=ORANGE, lw=1.0, label="in use + earlier KV loaded by an oracle (ready on arrival)")
    ax.plot(ts, mx(use), color=BLUE, lw=1.2, label="KV in use by the requests being decoded (from the baseline's log)")
    ax.axhline(a.pool_gib, color=INK, lw=1.4, label=f"arm A: the baseline's pool, {a.pool_gib:g} GiB")
    first = True
    for lo, hi, run in segs:
        pk_u, pool, mg = pool_for(use, grid, lo, hi); pk = pool_for(orc, grid, lo, hi)[0]
        m = (grid >= lo) & (grid < hi)
        if run:
            ax.hlines(pool, lo, hi, color=RED, lw=2.4, label="arms B and C: planned pool of the segment" if first else None); first = False
            near = a.pool_gib - pool < 2.5                      # no room between the two lines: write it above the black one
            ax.text((lo + hi) / 2, (a.pool_gib if near else pool) + 0.5, f"{pool:.1f} GiB (peak in use + {mg * 100:.0f} %)", ha="center", va="bottom", fontsize=9.5, color=RED, weight="bold")
        else:
            why = "not run: the baseline queues here"
            ax.text((lo + hi) / 2, top * 0.80, why, ha="center", va="top", fontsize=8.5, color=RED)
        lab = (labels[segs.index((lo, hi, run))] + "\n") if labels else ""
        ax.text((lo + hi) / 2, top * 0.985, f"{lab}in use mean {use[m].mean():.1f}, peak {pk_u:.1f}\npeak with oracle loads {pk:.1f}",
                ha="center", va="top", fontsize=8.3, color=INK2, linespacing=1.35)
    for x in sorted({s[0] for s in segs} | {s[1] for s in segs}): ax.axvline(x, color=INK, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(*xlim); ax.set_ylim(0, top); ax.set_ylabel("GiB")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9.8, color=INK)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(3, 1, figsize=(11.5, 13), gridspec_kw={"height_ratios": [3, 1.8, 3], "hspace": 0.42})

# 1: the constructed load (D10 arm A, 1P1D)
rows, t0, T = read(a.d10); grid = np.arange(0, T + DT, DT)
use, orc = need(rows, grid, t0)
segs1 = [(0, 120, True), (120, 240, True), (240, 360, True), (360, 480, False)]
draw(ax[0], grid, use, orc, segs1, (0, T),
     "Experiment 1, constructed load on 1 prefill + 1 decode (log of D10 arm A). One segment per rate step; "
     "each is rerun on its own, after 60 s of warm-up at its own rate", 34.0,
     ["0.17 new sessions / s", "0.33 new sessions / s", "0.43 new sessions / s", "0.50 new sessions / s"])
sp1 = queue_spans(rows, t0, 1.0, 0, T); shade(ax[0], sp1, 34.0, label=False)
print("experiment 1 queuing spans:", [[round(v) for v in x] for x in sp1])
from matplotlib.patches import Patch
H, Lb = ax[0].get_legend_handles_labels()
H.append(Patch(color="#f8d2d0")); Lb.append("queuing in the baseline (a request waited over 1 s to start decoding): left out")
fig.legend(H, Lb, frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955))
print("experiment 1:", [(lo, hi, *[round(float(v), 2) for v in pool_for(use, grid, lo, hi)]) for lo, hi, _ in segs1])

# 2 and 3: decode <n> of the D14 baseline
R = [json.loads(l) for l in open(a.d14)]; T0 = R[0]["t_sched"] - R[0]["timestamp"]
q = [r for r in R if r["decode"] == a.decode and not r.get("error")]
for r in q: r["earlier_tokens"] = min(r["earlier_tokens"], r.get("p_cached") or 0) // 256 * 256
grid = np.arange(-300, 1800 + DT, DT); use, orc = need(q, grid, T0)
w0, w1 = [float(x) for x in a.window.split(",")]
x = ax[1]; k = int(round(1 / DT)); n = len(grid) // k * k; ts = grid[:n].reshape(-1, k).mean(1)
x.axvspan(w0 - a.warmup_s, w0, color="#f0f0f0", lw=0); x.axvspan(w0, w1, color="#ffe9dc", lw=0)
x.fill_between(ts, 0, use[:n].reshape(-1, k).max(1), color=BLUE, alpha=0.15, lw=0); x.plot(ts, use[:n].reshape(-1, k).max(1), color=BLUE, lw=1.0)
x.axhline(a.pool_gib, color=INK, lw=1.4)
sp2 = queue_spans(q, T0, 1.0, -300, 1800); shade(x, sp2, a.pool_gib * 1.25, label=False)
print("experiment 2 queuing spans:", [[round(v) for v in y] for y in sp2])
for s_, e_ in sp2: x.text((s_ + e_) / 2, a.pool_gib * 1.07, "queuing", ha="center", fontsize=8.5, color=RED)
x.text((w0 + w1) / 2, a.pool_gib * 1.07, "chosen 6 minutes", ha="center", fontsize=9, color=RED, weight="bold")
x.text(w0 - a.warmup_s / 2, a.pool_gib * 1.07, "warm-up", ha="center", fontsize=8.5, color=INK2)
x.set_xlim(0, 1800); x.set_ylim(0, a.pool_gib * 1.25); x.set_ylabel("GiB"); x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
for sp in ("top", "right"): x.spines[sp].set_visible(False)
x.set_title(f"Experiment 2, where the window comes from: decode {a.decode} of the D14 baseline, the whole measured 30 minutes "
            f"(its {sum(0 <= r['timestamp'] < 1800 for r in q)} requests)", loc="left", fontsize=9.8, color=INK)
segs2 = [(lo, lo + a.seg_s, True) for lo in np.arange(w0, w1, a.seg_s)]
nreq = [sum(lo <= r["timestamp"] < hi for r in q) for lo, hi, _ in segs2]
draw(ax[2], grid, use, orc, segs2, (w0 - a.warmup_s, w1 + 20),
     f"Experiment 2, the chosen window of decode {a.decode} cut into {len(segs2)} segments of {a.seg_s:g} s "
     f"({', '.join(map(str, nreq))} requests); each is rerun on its own after {a.warmup_s:g} s of warm-up",
     28.0)
shade(ax[2], [y for y in sp2 if y[0] < w1 + 20], 28.0)
ax[2].text((w0 - a.warmup_s + w0) / 2, 28.0 * 0.985, "warm-up of the first segment\n(not measured)", ha="center", va="top", fontsize=8.3, color=INK2, linespacing=1.35)
ax[2].set_xlabel("seconds from the start of the measured 30 minutes of D14")
ax[0].set_xlabel("seconds from the first request of D10 arm A")
print("experiment 2:", [(float(lo), float(hi), *[round(float(v), 2) for v in pool_for(use, grid, lo, hi)], int(n_)) for (lo, hi, _), n_ in zip(segs2, nreq)])
fig.savefig(a.out, dpi=130, bbox_inches="tight"); print("wrote", a.out)
