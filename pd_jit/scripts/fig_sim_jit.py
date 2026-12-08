#!/usr/bin/env python
"""Figure for the offline simulation of sim_jit.py on one decode engine (1P1D), over the run's timeline.
  1  the load: requests sent per second, first turns and turns with earlier KV.
  2  decode GPU memory for KV: held by decode in the measured baseline run (kvcached's mapped KV memory, from
     the sampler); in use by the requests being decoded (what any policy needs; an oracle needs this plus each
     load's own duration); "JIT simulated" at each link speed = in use + the earlier turns' KV, loaded from the
     moment the turn reaches prefill. The KV pool is a hard limit for every line (see sim_jit.lines).
  3  JIT simulated minus in use: KV that is loaded and waits for its request to start decoding.
  4  every turn whose load would be longer than the time prefill took for it, and by how much, with the count.
  fig_sim_jit.py <run.jsonl> <sampler_d.csv> <out.png> [--links 11.5,23,46] [--names "a;b;c"]
Time 0 is the first request's send time. Same model and the same open-loop limits as sim_jit.py."""
import argparse, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_jit import GIB, read, lines, lateness_ms

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("sampler"); ap.add_argument("out")
ap.add_argument("--links", default="11.5,23,46")
ap.add_argument("--names", help="one name per link, separated by ;",
                default="PCIe 3.0 (11.5 GiB/s, measured here);PCIe 4.0 (23 GiB/s, assumed: 2x);PCIe 5.0 (46 GiB/s, assumed: 4x)")
ap.add_argument("--pool-gib", type=float, default=20.0); ap.add_argument("--bytes-per-token", type=int, default=147456)
ap.add_argument("--phase-s", default="120,240,360,480")
ap.add_argument("--phase-names", default="new sessions 0.17 /s,0.33 /s,0.43 /s,0.50 /s", help="one per phase, separated by ,")
ap.add_argument("--saturated-from", type=float, default=435.0, help="decode starts to queue (D10); 0 = do not mark")
ap.add_argument("--bin-s", type=float, default=5.0, help="bin of the load panel")
a = ap.parse_args()
BLUE, ORANGE, AQUA, VIOLET, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8e44ad", "#191919", "#666666", "#e6e6e6"
COL = [ORANGE, AQUA, VIOLET]
LS = ["-", (0, (4, 2)), (0, (1, 2))]; LW = [2.4, 1.5, 1.5]     # the links mostly coincide: solid under dashed under dotted
links = [float(x) for x in a.links.split(",")]; names = a.names.split(";"); short = [n.split(" (")[0] for n in names]
BPT = a.bytes_per_token / GIB

rows, t0, T = read(a.run)
dt = 0.05; grid = np.arange(0, T + dt, dt)
sec = lambda y: y[: len(y) // 20 * 20].reshape(-1, 20).mean(axis=1)          # 1 s means
ts = sec(grid)
use = None; jit = []; waits = []
for link in links:
    w = []; u, e = lines(rows, grid, t0, link, BPT, pool=a.pool_gib, waits=w); use = u; jit.append(e); waits.append(w)
s = list(csv.DictReader(open(a.sampler)))
st = np.array([float(x["t"]) for x in s]) - t0; sm = np.array([float(x["kvc_used"] or "nan") for x in s]) / GIB
keep = (st >= 0) & (st <= T); st, sm = st[keep], sm[keep]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig = plt.figure(figsize=(11, 13.6))                     # row 3 is empty: room for the last panel's caption and counts
gs = fig.add_gridspec(5, 1, height_ratios=[1.5, 3.4, 1.4, 0.22, 1.8], hspace=0.3)
ax = [fig.add_subplot(gs[0])]; ax += [fig.add_subplot(gs[i], sharex=ax[0]) for i in (1, 2, 4)]
for x in ax[:-1]: plt.setp(x.get_xticklabels(), visible=False)
bounds = [float(b) for b in a.phase_s.split(",")]
for i, x in enumerate(ax):
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
    for b in bounds: x.axvline(b, color=GRID, lw=1)
    if a.saturated_from: x.axvspan(a.saturated_from, T, color="#f3f3f3", lw=0)
cap = lambda x, t, **k: x.set_title(t, loc="left", fontsize=9.5, color=INK, **k)

x = ax[0]                                                # the load
edges = np.arange(0, T + a.bin_s, a.bin_s)
first = np.histogram([r["t_send"] - t0 for r in rows if not r["earlier_tokens"]], edges)[0] / a.bin_s
later = np.histogram([r["t_send"] - t0 for r in rows if r["earlier_tokens"]], edges)[0] / a.bin_s
x.bar(edges[:-1], later, width=a.bin_s, align="edge", color=BLUE, alpha=0.75, lw=0, label=f"turns with earlier KV ({sum(1 for r in rows if r['earlier_tokens'])})")
x.bar(edges[:-1], first, width=a.bin_s, align="edge", bottom=later, color=INK2, alpha=0.55, lw=0, label=f"first turns of a session ({sum(1 for r in rows if not r['earlier_tokens'])})")
ymax = (first + later).max(); x.set_ylim(0, ymax * 1.42); x.set_ylabel("requests sent / s")
b0 = 0.0
for b, n in zip(bounds, a.phase_names.split(",")):
    x.text((b0 + b) / 2, ymax * 1.3, n, ha="center", color=INK2, fontsize=9); b0 = b
x.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), frameon=False, fontsize=9, ncol=2)
pt = [r["prompt_tokens"] for r in rows]
cap(x, f"Load: requests sent per second, {a.bin_s:g} s bins ({len(rows)} requests of {len({r['session'] for r in rows})} sessions; prompts {min(pt):,}-{max(pt):,} tokens, "
       f"{int(np.median([r['n_out'] for r in rows]))} output tokens)")

x = ax[1]; top = a.pool_gib * 1.62                       # decode GPU memory for KV
x.axhline(a.pool_gib, color=INK2, lw=0.8, ls=(0, (2, 3)))
x.plot(st, sm, color=INK2, lw=1.6, label="held by decode in the baseline run (measured: KV memory mapped by kvcached)")
for e, c, n, ls, lw in zip(jit, COL, names, LS, LW):
    x.plot(ts, sec(e), color=c, lw=lw, ls=ls, label=f"JIT simulated, {n}")
x.plot(ts, sec(use), color=BLUE, lw=1.5, label="in use by the requests being decoded (what an oracle needs)")
x.set_ylabel("decode GPU memory for KV (GiB)"); x.set_ylim(0, top); x.set_yticks(np.arange(0, top, 5))
h, l = x.get_legend_handles_labels(); order = [0, len(h) - 1] + list(range(1, len(h) - 1))
x.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, handlelength=3.2)
x.text(bounds[0] + 4, a.pool_gib + 0.5, f"decode's KV pool, {a.pool_gib:g} GiB", color=INK2, fontsize=9)
if a.saturated_from:
    x.text(a.saturated_from + 3, top * 0.97, "decode saturated:\nrequests wait for room\nin the pool, in the\nbaseline run and in\nJIT simulated alike", color=INK2, fontsize=8.5, va="top")
cap(x, "Decode GPU memory for KV on one decode engine (1P1D, Qwen3-8B), 1 s means. Only the gray line is measured; the others are computed.")

x = ax[2]                                                # JIT simulated minus in use
for e, c, n, ls, lw in zip(jit, COL, short, LS, LW):
    x.plot(ts, sec(e - use), color=c, lw=lw, ls=ls, label=n)
x.set_ylabel("JIT simulated\n− in use (GiB)"); x.set_ylim(0, None)
cap(x, "JIT simulated minus in use: KV already loaded that waits for its request to start decoding, 1 s means")
x.legend(loc="upper left", frameon=False, fontsize=9, ncol=3, handlelength=3.2)

x = ax[3]; txt = []                                      # late turns
for link, c, n in zip(links, COL, short):
    t, late = lateness_ms(rows, link, BPT); m = late > 0
    txt.append(f"{n}: {m.sum()} of {len(m)} turns late ({m.mean() * 100:.0f} %)" + (f", by median {np.median(late[m]):.0f} ms, max {late.max():.0f} ms" if m.any() else ""))
    x.scatter(t[m] - t0, late[m], s=10, color=c, alpha=0.8, linewidths=0, label=txt[-1])
x.set_ylabel("late by (ms)"); x.set_ylim(0, None); x.set_xlabel("time since the first request (s)"); x.set_xlim(0, T)
cap(x, "Turns whose load would take longer than prefill took for them (one dot per late turn; first turns have nothing to load)", pad=50)
x.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), frameon=False, fontsize=9, ncol=1, handletextpad=0.1, markerscale=1.6, borderpad=0, labelspacing=0.25)
fig.savefig(a.out, dpi=150, bbox_inches="tight")
print("\n".join(txt))
for n, w in zip(short, waits):
    held = [x for _, x, _ in w if x]
    print(f"{n}: {len(w)} loads; waited for room in the pool {len(held)}" + (f" (median {np.median(held) * 1000:.0f} ms, first at {min(t for t, x, _ in w if x) - t0:.0f} s)" if held else "")
          + f"; not loaded early {sum(x is None for _, x, _ in w)}; waited and ended after the logged first token {sum(1 for _, x, k in w if (x or x is None) and k < 0)}")
print("JIT simulated, mean GiB per phase:", {n: [round(float(e[(grid >= b0) & (grid < b1)].mean()), 2) for b0, b1 in zip([0] + bounds[:-1], bounds)] for n, e in zip(short, jit)})
print("wrote", a.out)
