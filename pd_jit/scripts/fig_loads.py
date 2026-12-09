#!/usr/bin/env python
"""The two loads drawn the same way: requests arriving (later turns of a session / first requests) and input
tokens arriving (a prefix that an earlier request already had / new tokens), over the measured time.

  fig_loads.py public <trace.jsonl> <out.png> [--bin-s 30]
      a file cut by bailian_window.py; rows with a negative timestamp only set which prefixes are seen.
  fig_loads.py constructed <out.png> <label>=<run.jsonl> [<label>=<run.jsonl> ...] [--bin-s 10]
      request logs of loadgen_lmc.py (the baseline runs); the run's start time is read from <run>.log, and only
      the measured part is drawn. A later turn's seen prefix is the previous turn's prompt.
The trace file is derived from downloaded data: run this with `python -I`."""
import argparse, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("public", "constructed")); ap.add_argument("args", nargs="+")
ap.add_argument("--bin-s", type=float, default=0.0); ap.add_argument("--block", type=int, default=16)
a = ap.parse_args()


def public(path):
    """(t, later, input tokens, seen-prefix tokens, sessions, length in s) of the rows at time >= 0"""
    rows = sorted((json.loads(l) for l in open(path)), key=lambda r: r["timestamp"])
    seen = set(); out = []
    for r in rows:
        k = 0
        for h in r["hash_ids"]:
            if h in seen: k += 1
            else: break
        seen.update(r["hash_ids"])
        if r["timestamp"] >= 0: out.append((r["timestamp"], r["turn"] > 1, r["input_length"], min(k * a.block, r["input_length"]), r["session"]))
    t, later, inp, hit, sess = map(np.array, zip(*out))
    return t, later, inp, hit, len(set(sess)), float(np.ceil(t.max() / 60) * 60)


def constructed(path):
    log = open(re.sub(r"\.jsonl$", ".log", path)).read()
    t0 = float(re.search(r"T0 = ([0-9.]+)", log).group(1)); warm = float(re.search(r"warm-up ([0-9.]+) s", log).group(1))
    length = float(re.search(r"measured ([0-9.]+) s", log).group(1))
    rows = [r for r in map(json.loads, open(path)) if r["measured"]]
    prev = {(r["session"], r["turn"]): r["prompt_tokens"] for r in map(json.loads, open(path))}
    t = np.array([r["t_sched"] - t0 - warm for r in rows]); later = np.array([r["turn"] > 0 for r in rows])
    inp = np.array([r["prompt_tokens"] for r in rows]); hit = np.array([prev.get((r["session"], r["turn"] - 1), 0) for r in rows])
    return t, later, inp, hit, len({r["session"] for r in rows}), length


def draw(col, data, bin_s, name, unit, br):
    t, later, inp, hit, nsess, T = data; k = 60.0 if unit == "min" else 1.0
    edges = np.arange(0, T + bin_s, bin_s); left = edges[:-1] / k; w = bin_s / k
    H = lambda sel, wt=None: np.histogram(t[sel], edges, weights=None if wt is None else wt[sel])[0] / bin_s
    cap = lambda x, s: x.set_title(s, loc="left", fontsize=9.5, color=INK)
    x = col[0]; h1 = H(later); h0 = H(~later); n = len(t)
    x.bar(left, h1, width=w, align="edge", color=BLUE, alpha=0.85, lw=0, label=f"later turns of a session ({later.sum():,})")
    x.bar(left, h0, width=w, align="edge", bottom=h1, color=INK2, alpha=0.55, lw=0, label=f"first requests of a session ({(~later).sum():,})")
    cap(x, f"{name}\nRequests arriving, {bin_s:g} s bins:{br}{n:,} requests in {T / k:g} {unit} ({n / T:.2f} /s), {nsess:,} sessions")
    x = col[1]; allr = np.ones(n, bool); hs = H(allr, hit) / 1000; hn = H(allr, inp - hit) / 1000; share = hit.sum() / inp.sum() * 100
    x.bar(left, hs, width=w, align="edge", color=AQUA, alpha=0.85, lw=0, label=f"a prefix an earlier request already had ({share:.0f} %)")
    x.bar(left, hn, width=w, align="edge", bottom=hs, color=ORANGE, alpha=0.8, lw=0, label=f"new tokens ({100 - share:.0f} %)")
    cap(x, f"Input tokens arriving, {bin_s:g} s bins ({inp.sum() / T:,.0f} tokens/s);{br}per request: median {np.median(inp):,.0f}, "
           f"90th percentile {np.percentile(inp, 90):,.0f}, max {inp.max():,}")
    x.set_xlabel(f"time since the start of the measured part ({unit})"); x.set_xlim(0, T / k)
    return (h0 + h1).max(), (hs + hn).max()


plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
if a.kind == "public":
    out = a.args[1]; sets = [("Public trace as replayed", public(a.args[0]), a.bin_s or 30.0, "min")]
else:
    out = a.args[0]; sets = [(f"Constructed load, {s.split('=')[0]}", constructed(s.split("=")[1]), a.bin_s or 10.0, "s") for s in a.args[1:]]
fig, ax = plt.subplots(2, len(sets), figsize=(11, 5.6), sharex="col", sharey="row", squeeze=False, gridspec_kw={"hspace": 0.42 if len(sets) == 1 else 0.6, "wspace": 0.08})
tops = [draw(ax[:, c], d, b, name, unit, " " if len(sets) == 1 else "\n") for c, (name, d, b, unit) in enumerate(sets)]
for r, lab in enumerate(("requests / s", "thousand tokens / s")):
    ax[r, 0].set_ylabel(lab); ax[r, 0].set_ylim(0, max(tp[r] for tp in tops) * 1.45)
    for x in ax[r]:
        x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True); x.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=1 if len(sets) > 1 else 2)
        for sp in ("top", "right"): x.spines[sp].set_visible(False)
fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", out)
for name, d, b, unit in sets: print(name, len(d[0]), "requests", d[4], "sessions", f"{len(d[0]) / d[5]:.2f} /s", f"seen {d[3].sum() / d[2].sum() * 100:.1f} %")
