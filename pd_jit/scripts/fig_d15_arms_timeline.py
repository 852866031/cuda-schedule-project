#!/usr/bin/env python
"""D15 over time, one row per arm: the arm's runs put one after the other, TPOT per request and decode's GPU
memory limit.

  fig_d15_arms_timeline.py <out.png> [--dir ../results/d15]

Same runs as fig_d15_arms.py (constructed load, 1 prefill + 1 decode engine). A row is one arm; its run at 0.17 new
sessions per second is followed by its run at 0.33. Each run is a separate start of the engines: the vertical line
marks where one run ends and the next starts; a run is drawn up to its last sent request, so the next follows
directly. All runs are the ones with the three changes on decode (see fig_d15_arms.py); the runs before them are
not drawn.

Left axis   TPOT = (last token - prefill's answer) / (output tokens - 1), one dot per request at the time it was
            sent (faint = outside the measured 120 s); line = median of the requests sent in the 20 s around a moment.
Right axis  (red) GPU memory for KV on decode, GiB: horizontal red line = the run's KV pool, i.e. the limit decode
            was given, also written in red at the top of the run; filled = KV in use (vLLM's kv_cache_usage_perc
            x the pool, sampled every 0.25 s). The red line and the TPOT line are on different axes: where they
            cross means nothing."""
import argparse, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--dir", default="../results/d15")
ap.add_argument("--set", choices=("constructed", "trace"), default="constructed", help="trace = the public trace as decode 2 of the 1P3D run saw it, two 120 s segments")
a = ap.parse_args()

ARMS = [("A", "#4d4d4d", "Arm A: decode's KV pool is 20 GiB"), ("B", "#257de0", "Arm B: pool = peak KV in use of A + 15 %"),
        ("C", "#f47230", "Arm C: pool of B + early load by an oracle"),
        ("D", "#1a9a58", "Arm D: pool of B + early load when the turn reaches prefill")]
RATES = ["0.17", "0.33"]                                  # the order in which an arm's runs are put on the x axis
RUNS = {"0.17": dict(A="g017_A", B="g017_B", C="g017_C", D="g017_D"),
        "0.33": dict(A="f033_store", B="g033_B", C="g033_C", D="g033_D")}
TRACE = a.set == "trace"
if TRACE:
    RATES = ["1,080-1,200 s", "1,200-1,320 s"]
    RUNS = {"1,080-1,200 s": dict(A="g1080_A", B="g1080_B", C="g1080_C", D="g1080_D"),
            "1,200-1,320 s": dict(A="g1200n_A", B="g1200n_B", C="g1200n_C", D="g1200n_D")}
INK, INK2, GRID, RED, FILL = "#191919", "#666666", "#e6e6e6", "#c0392b", "#8aa4c8"
GIB_TOP = 24.0


def load(tag):
    p = f"{a.dir}/{tag}"
    c = json.load(open(p + "_check.json")); assert c["valid"], tag
    R = [r for r in map(json.loads, open(p + ".jsonl")) if not r.get("error") and r.get("t_last") and r["n_out"] > 1]
    t0 = min(r["t_send"] for r in R)
    s = [x for x in csv.DictReader(open(p + "_d1.csv")) if x["kv_cache_usage_perc"] not in ("", None)]
    # "len": a run is drawn up to its last sent request, so that the next run follows without an empty stretch
    # (after the last send the engines only finish what is running, about 15 s)
    return {"pool": c["pool_gib"], "mean": c["tpot_ms"]["mean"], "p50": c["tpot_ms"]["p50"], "len": max(r["t_send"] - t0 for r in R),
            "t": np.array([r["t_send"] - t0 for r in R]), "m": np.array([bool(r["measured"]) for r in R]),
            "tpot": np.array([(r["t_last"] - r["t_prefill_done"]) / (r["n_out"] - 1) for r in R]) * 1e3,
            "gt": np.array([float(x["t"]) for x in s]) - t0, "g": np.array([float(x["kv_cache_usage_perc"]) for x in s]) * c["pool_gib"]}


D = {(rate, arm): load(tag) for rate, m in RUNS.items() for arm, tag in m.items() if os.path.exists(f"{a.dir}/{tag}_check.json")}
v = np.concatenate([d["tpot"] for d in D.values()])
lo, hi = np.percentile(v, 0.2) - 0.6, np.percentile(v, 99.9) + 0.6          # one TPOT axis for all panels
if TRACE: hi = np.percentile(v, 96) + 1.0        # answers of a few tokens have a TPOT far above the rest; they are drawn at the top edge
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(len(ARMS), 1, figsize=(11, 14.5), gridspec_kw={"hspace": 0.6})
if True:
    for ai, (arm, col, armlab) in enumerate(ARMS):
        x = axs[ai]; y2 = x.twinx()
        x.set_zorder(y2.get_zorder() + 1); x.patch.set_visible(False)        # dots above the filled memory
        x.set_ylim(lo, hi + 0.13 * (hi - lo)); y2.set_ylim(0, GIB_TOP)       # room for the red text
        x.set_ylabel("TPOT, ms"); y2.set_ylabel("GPU memory for KV, GiB", color=RED)
        y2.tick_params(axis="y", colors=RED); y2.spines["right"].set_color(RED)
        x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
        for ax_ in (x, y2): ax_.spines["top"].set_visible(False)
        x.set_title(armlab, loc="left", fontsize=10.5, color=INK, pad=24, weight="bold")
        if ai == len(ARMS) - 1: x.set_xlabel("seconds, the arm's runs one after the other")
        if not all((rate, arm) in D for rate in RATES):
            x.text(0.5, 0.5, f"arm {arm}: runs not finished", transform=x.transAxes, ha="center", va="center", fontsize=10, color=INK2)
            x.set_xticks([]); continue
        off = 0.0
        for si, rate in enumerate(RATES):
            d = D[(rate, arm)]; S = d["len"]; gm = (d["gt"] >= 0) & (d["gt"] <= S)
            y2.fill_between(off + d["gt"][gm], 0, d["g"][gm], color=FILL, alpha=0.30, lw=0)
            y2.plot([off, off + S], [d["pool"]] * 2, color=RED, lw=1.8, solid_capstyle="butt")
            if si: x.axvline(off, color=INK, lw=1.2, ls=(0, (5, 3)))
            x.text(off + S / 2, 0.97, f"GPU memory limit: {d['pool']:.1f} GiB", transform=x.get_xaxis_transform(),
                   ha="center", va="top", fontsize=10, color=RED, weight="bold")
            tp = np.minimum(d["tpot"], hi); up = d["tpot"] > hi
            x.scatter(off + d["t"][~d["m"]], tp[~d["m"]], s=9, color=col, alpha=0.25, lw=0)
            x.scatter(off + d["t"][d["m"] & ~up], tp[d["m"] & ~up], s=11, color=col, alpha=0.85, lw=0)
            x.scatter(off + d["t"][d["m"] & up], tp[d["m"] & up], s=22, color=col, alpha=0.85, lw=0, marker="^")
            g = np.arange(0, S + 0.1, 2.0)
            med = np.array([np.median(d["tpot"][np.abs(d["t"] - t) <= 10]) if (np.abs(d["t"] - t) <= 10).sum() >= 3 else np.nan for t in g])
            x.plot(off + g, med, color=INK, lw=1.6)
            x.text(off + S / 2, 1.02, (f"trace time {rate}, TPOT median {d['p50']:.2f} ms" if TRACE else f"{rate} new sessions /s, TPOT mean {d['mean']:.2f} ms"),
                   transform=x.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=INK)
            off += S
        x.set_xlim(0, off); x.set_xticks(np.arange(0, off, 50))               # one time axis over the arm's runs

H = [Line2D([], [], marker="o", ls="", color=INK2, ms=5), Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3))),
     Line2D([], [], color=RED, lw=1.8), plt.Rectangle((0, 0), 1, 1, color=FILL, alpha=0.30)]
L = ["left axis: TPOT of one request, at the time it was sent (faint = outside the measured 120 s); colour = arm"
     + ("\ntriangle = above the axis (an answer of a few tokens)" if TRACE else ""),
     "left axis: TPOT, median of the requests sent within 20 s",
     "a new run starts here (engines restarted, " + ("next segment of the trace)" if TRACE else "other load rate)"),
     "right axis (red): GPU memory limit = the KV pool decode was given in that run",
     "right axis (red): KV in use on decode (vLLM's gauge)"]
fig.legend(H, L, frameon=False, fontsize=9.5, ncol=1, loc="upper left", bbox_to_anchor=(0.112, 1.002))
fig.text(0.125, 1.004, ("D15 over time, public trace (one decode engine's share), 1 prefill + 1 decode engine (Qwen3-8B, A100 40 GB):" if TRACE else
          "D15 over time, constructed load, 1 prefill + 1 decode engine (Qwen3-8B, A100 40 GB):") + "\none row per arm, the arm's runs one after the other",
         fontsize=12, color=INK, ha="left", va="bottom")
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("wrote", a.out)
