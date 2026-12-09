#!/usr/bin/env python
"""D14: how long a request stays on the prefill engine and on its decode engine, in the 1 prefill + 3 decode
baseline on the public trace (Qwen-Bailian coder load). From the client's request log only; nothing simulated.

  fig_d14_stay.py <out.png> [--run ../results/d14/base.jsonl] [--from-s 0 --to-s 1800] [--zoom-s 300] [--zoom-sent-s 20]

  on prefill  = sent to prefill -> prefill's answer (t_send .. t_prefill_done), queue on prefill included.
  on decode   = handed to decode -> last token (t_d_send .. t_last), queue on decode included.

Panels:
  1  a piece of the run, one row per request sent in --zoom-sent-s seconds from trace time --zoom-s, in the order
     sent: its time on prefill and its time on decode as two bars on the same time axis.
  2  the whole run: requests on prefill and requests on decode (the three engines added) at each moment, mean per
     --bin-s. Time 0 is trace time 0 (the end of the warm-up)."""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--run", default="../results/d14/base.jsonl")
ap.add_argument("--from-s", type=float, default=0.0); ap.add_argument("--to-s", type=float, default=1800.0)
ap.add_argument("--zoom-s", type=float, default=300.0); ap.add_argument("--zoom-sent-s", type=float, default=20.0)
ap.add_argument("--zoom-len-s", type=float, default=60.0); ap.add_argument("--bin-s", type=float, default=20.0)
a = ap.parse_args()
F, T, B = a.from_s, a.to_s, a.bin_s
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"

R = [r for r in map(json.loads, open(a.run)) if not r.get("error") and r.get("t_last") and r.get("t_prefill_done")]
T0 = float(np.median([r["t_sched"] - r["timestamp"] for r in R]))
ps, pe, ds, de = (np.array([r[k] for r in R]) - T0 for k in ("t_send", "t_prefill_done", "t_d_send", "t_last"))
w = (ps >= F) & (ps < T)
on_p, on_d = (pe - ps)[w], (de - ds)[w]
grid = np.arange(F, T, 0.1)
count = lambda s, e: np.searchsorted(np.sort(s), grid, side="right") - np.searchsorted(np.sort(e), grid, side="right")
np_, nd_ = count(ps, pe), count(ds, de)                       # requests present at each moment (warm-up requests still decoding are counted)
k = int(round(B / 0.1)); binm = lambda y: y[: len(y) // k * k].reshape(-1, k).mean(axis=1); mid = binm(grid)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, (x1, x2) = plt.subplots(2, 1, figsize=(11, 9.2), gridspec_kw={"hspace": 0.38, "height_ratios": [1.5, 1]})
for x in (x1, x2):
    for sp in ("top", "right"): x.spines[sp].set_visible(False)

Z0, Z1 = a.zoom_s, a.zoom_s + a.zoom_len_s
z = np.where((ps >= Z0) & (ps < Z0 + a.zoom_sent_s))[0]; z = z[np.argsort(ps[z])]
for row, i in enumerate(z):
    x1.barh(row, de[i] - ds[i], left=ds[i], height=0.72, color=BLUE, lw=0)
    x1.barh(row, pe[i] - ps[i], left=ps[i], height=0.72, color=ORANGE, lw=0)
    if de[i] > Z1: x1.text(Z1 - 0.3, row, f"until {de[i]:.0f} s →", ha="right", va="center", fontsize=6.5, color="white")
x1.set_xlim(Z0, Z1); x1.set_ylim(len(z) - 0.4, -0.6); x1.set_yticks([]); x1.set_ylabel(f"{len(z)} requests, in the order sent")
x1.set_xlabel("trace time, s"); x1.grid(axis="x", color=GRID, lw=0.8); x1.set_axisbelow(True)
x1.legend([plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
          [f"on prefill: mean {on_p.mean():.2f} s, median {np.median(on_p):.2f} s", f"on decode: mean {on_d.mean():.1f} s, median {np.median(on_d):.1f} s"],
          frameon=False, fontsize=9.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
x1.set_title(f"A piece of the run: the requests sent in trace time {Z0:.0f}–{Z0 + a.zoom_sent_s:.0f} s, one row each", loc="left", fontsize=10.5, color=INK, weight="bold", pad=26)

x2.plot(mid, binm(nd_), color=BLUE, lw=1.6); x2.plot(mid, binm(np_), color=ORANGE, lw=1.6)
x2.text(F + 20, binm(nd_)[:20].max() + 6, f"on decode, three engines: mean {nd_.mean():.0f}", ha="left", va="bottom", color=INK, fontsize=9.5)
x2.text(T - 8, binm(np_).max() + 3, f"on prefill: mean {np_.mean():.2f}", ha="right", va="bottom", color=INK, fontsize=9.5)
x2.set_xlim(F, T); x2.set_ylim(0); x2.set_ylabel("requests present"); x2.set_xlabel(f"trace time, s ({B:.0f} s bins)")
x2.grid(axis="y", color=GRID, lw=0.8); x2.set_axisbelow(True)
x2.set_title(f"The whole run: requests on prefill and on decode at each moment ({w.sum():,} requests, {w.sum() / (T - F):.2f} /s)", loc="left", fontsize=10.5, color=INK, weight="bold")
fig.suptitle("D14, how long a request stays on prefill and on decode: 1 prefill + 3 decode baseline, public trace (Qwen3-8B)", x=0.125, y=0.965, ha="left", fontsize=12, color=INK)
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("wrote", a.out)
print(f"requests {w.sum()}; on prefill s mean {on_p.mean():.3f} p50 {np.median(on_p):.3f} p90 {np.percentile(on_p, 90):.3f}; on decode s mean {on_d.mean():.1f} p50 {np.median(on_d):.1f} p90 {np.percentile(on_d, 90):.1f}; "
      f"present: prefill mean {np_.mean():.2f} max {np_.max()}, decode mean {nd_.mean():.1f} max {nd_.max()}; zoom rows {len(z)}")
