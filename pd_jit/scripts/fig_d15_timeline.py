#!/usr/bin/env python
"""D15 over time: for every segment, what decode's KV pool held in each arm and the TPOT of each request.

  fig_d15_timeline.py <out.png> [--dir ../results/d15]

Per experiment two rows, one column per segment:
  top     KV in use on decode (vLLM's kv_cache_usage_perc * the run's pool, sampled every 0.25 s) for arms A, B, C;
          black line = arm A's pool (20 GiB), red line = the static pool of arms B and C.
  bottom  one dot per measured request at its send time: TPOT = (last token - prefill's answer) /
          (output tokens - 1); line = median of the requests sent in the 20 s around each moment.
x is seconds from the start of the measured part (constructed load) or trace time (Qwen-Bailian load). The grey
band is warm-up, the dotted band the time after the measured part in which requests are still sent or finishing."""
import argparse, csv, json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--dir", default="../results/d15")
a = ap.parse_args()
EXPS = [("Experiment 1: constructed load, 1 prefill + 1 decode", "seconds from the start of the measured 120 s",
         [("s017", "0.17 new sessions / s"), ("s033", "0.33 new sessions / s"), ("s043", "0.43 new sessions / s")]),
        ("Experiment 2: Qwen-Bailian load of D14's decode 2, 1 prefill + 1 decode", "trace time, s",
         [("t1080", "1,080-1,200 s"), ("t1200n", "1,200-1,320 s, nothing sent after it"), ("t1200", "1,200-1,320 s"), ("t1320", "1,320-1,440 s")])]
ARMS = [("A", "arm A: pool 20 GiB", "#4d4d4d"), ("B", "arm B: pool = peak in use of A + 15 %", "#257de0"), ("C", "arm C: pool of B + oracle early load", "#f47230"),
        ("D", "arm D: pool of B + JIT load over PCIe 3.0, started when the turn reaches prefill", "#1a9a58")]
LINK = "KV is loaded from host RAM into the decode GPU over this machine's link: 11.5 GiB/s measured, the speed of PCIe 3.0 x16 (D13)."
INK, INK2, GRID, RED = "#191919", "#666666", "#e6e6e6", "#d63031"


def load(seg, arm):
    p = f"{a.dir}/{seg}_{arm}"
    if not os.path.exists(p + "_check.json"): return None
    c = json.load(open(p + "_check.json"))
    R = [r for r in map(json.loads, open(p + ".jsonl")) if not r.get("error") and r.get("t_first")]
    if seg.startswith("s"):                        # constructed load: x = seconds from the start of the measured part
        T0 = float(re.search(r"T0 = ([0-9.]+)", open(p + ".log").read()).group(1))
        warm = float(re.search(r"warm-up ([0-9.]+) s", open(p + ".log").read()).group(1)); x0 = T0 + warm; lo, hi = 0.0, 120.0
    else:                                          # trace: x = trace time
        x0 = R[0]["t_sched"] - R[0]["timestamp"]; lo = min(r["timestamp"] for r in R if r["measured"]) // 120 * 120; hi = lo + 120
    S = [s for s in csv.DictReader(open(p + "_d1.csv")) if s["kv_cache_usage_perc"] != ""]
    return {"pool": c["pool_gib"], "t": np.array([float(s["t"]) for s in S]) - x0,
            "g": np.array([float(s["kv_cache_usage_perc"]) for s in S]) * c["pool_gib"],
            "x": np.array([r["t_send"] - x0 for r in R if r["measured"] and r["n_out"] > 1]),
            "tpot": np.array([(r["t_last"] - r["t_prefill_done"]) / (r["n_out"] - 1) * 1e3 for r in R if r["measured"] and r["n_out"] > 1]),
            "first": min(r["t_send"] for r in R) - x0, "last": max(r["t_last"] for r in R) - x0, "lo": lo, "hi": hi,
            "weighted": c["tpot_weighted_ms"], "valid": c["valid"]}


plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig = plt.figure(figsize=(19, 15.5))
subs = fig.subfigures(2, 1, hspace=0.04)
for sub, (title, xlab, segs) in zip(subs, EXPS):
    segs = [(s, l) for s, l in segs if os.path.exists(f"{a.dir}/{s}_A_check.json")]
    ax = sub.subplots(2, len(segs), sharex="col", gridspec_kw={"hspace": 0.10, "wspace": 0.16, "height_ratios": [1.15, 1]}, squeeze=False)
    sub.suptitle(title, x=0.06, ha="left", fontsize=12.5, weight="bold", color=INK, y=0.955)
    D = {(s, arm): load(s, arm) for s, _ in segs for arm, _, _ in ARMS}
    ytop = np.percentile(np.concatenate([d["tpot"] for d in D.values() if d]), 97) * 1.25
    for j, (s, lab) in enumerate(segs):
        u, v = ax[0, j], ax[1, j]; A = D[(s, "A")]; B = D[(s, "B")] or D[(s, "C")]
        x_lo, x_hi = A["first"] - 3, max(d["last"] for d in (D[(s, k)] for k, _, _ in ARMS) if d) + 3
        x_hi = min(x_hi, A["hi"] + 75)                              # the last long answers run on for minutes: cut the axis
        for q in (u, v):
            q.axvspan(x_lo, A["lo"], color="#f0f0f0", lw=0, zorder=0); q.axvspan(A["hi"], x_hi, facecolor="none", edgecolor="#cfcfcf", hatch="....", lw=0, zorder=0)
            q.axvline(A["lo"], color=INK, lw=0.9, ls=(0, (4, 3))); q.axvline(A["hi"], color=INK, lw=0.9, ls=(0, (4, 3)))
            q.set_xlim(x_lo, x_hi); q.grid(axis="y", color=GRID, lw=0.8); q.set_axisbelow(True)
            for sp in ("top", "right"): q.spines[sp].set_visible(False)
        u.axhline(20, color=INK, lw=1.4, label="arm A's pool, 20 GiB")
        if B: u.hlines(B["pool"], x_lo, x_hi, color=RED, lw=2.2, label="static pool of arms B, C and D")
        if B: u.text(x_hi, B["pool"] + (0.5 if B["pool"] < 18.5 else -1.6), f"{B['pool']:.1f} GiB ", ha="right", va="bottom", fontsize=9.5, color=RED, weight="bold")
        w = []
        for arm, alab, col in ARMS:
            d = D[(s, arm)]
            if not d: continue
            u.plot(d["t"], d["g"], color=col, lw=1.1, alpha=0.9, label=f"KV in use, {alab}")
            hit = d["tpot"] > ytop
            v.plot(d["x"][~hit], d["tpot"][~hit], "o", ms=3.2, color=col, alpha=0.45, mew=0)
            v.plot(d["x"][hit], np.full(hit.sum(), ytop * 0.985), "^", ms=5, color=col, alpha=0.8, mew=0)
            gx = np.arange(d["lo"] + 5, d["hi"] - 4, 2.5)
            med = [np.median(d["tpot"][np.abs(d["x"] - g) <= 10]) if (np.abs(d["x"] - g) <= 10).sum() >= 3 else np.nan for g in gx]
            v.plot(gx, med, color=col, lw=1.8, label=f"{alab}: median of the requests sent within 10 s")
            w.append(f"{arm} {d['weighted']:.2f}")
        u.set_ylim(0, 23.5); v.set_ylim(0, ytop)
        u.set_title(lab, loc="left", fontsize=10.5, color=INK)
        v.text(0.985, 0.04, "token-weighted TPOT, ms:  " + "   ".join(w), transform=v.transAxes, ha="right", va="bottom", fontsize=9.2, color=INK,
               bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
        if j == 0: u.set_ylabel("GiB on decode"); v.set_ylabel("TPOT, ms per output token")
        v.set_xlabel(xlab)
        if j == 0:
            u.text(A["lo"] - 2, 22.9, "warm-up", ha="right", va="top", fontsize=8.5, color=INK2)
            u.text((A["lo"] + A["hi"]) / 2, 22.9, "measured", ha="center", va="top", fontsize=8.5, color=INK2)
    if sub is subs[0]:
        H, L = ax[0, 0].get_legend_handles_labels(); H2, L2 = ax[1, 0].get_legend_handles_labels()
        from matplotlib.lines import Line2D
        H2 = [Line2D([], [], marker="o", color=h.get_color(), lw=1.8, ms=4, alpha=0.9) for h in H2]
        L2 = ["TPOT, " + l.replace(": median of the requests sent within 10 s", "") for l in L2]
        fig.legend(H[:2] + H2, ["top rows: " + L[0], "top rows: " + L[1]] + L2, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.05), fontsize=9.8)
fig.text(0.5, -0.005, "Top rows: thin lines = KV in use on decode in each arm (same colours).  Bottom rows: dot = one request, line = median of the requests sent within 10 s.  " + LINK + "\n"
         "TPOT = (last token - prefill's answer) / (output tokens - 1) per request: decode's KV load before its own first token is inside it.  "
         "A triangle at the top edge is a request above the axis (short answers, where one load weighs several ms per token).\n"
         "Grey band = warm-up, dotted band = after the measured part (requests still finishing; in Experiment 2 new ones are sent for 15 s more, except in the "
         "segment marked \"nothing sent after it\").", ha="center", va="top", fontsize=9, color=INK2, linespacing=1.5)
fig.savefig(a.out, dpi=120, bbox_inches="tight"); print("wrote", a.out)
