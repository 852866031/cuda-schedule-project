#!/usr/bin/env python
"""D15: per segment and arm, the decode KV pool that was given and what a request cost. Figure + summary.

  fig_d15.py <out.png> [--dir ../results/d15] [--summary ../results/d15/summary.json]

Reads <segment>_<arm>.jsonl and <segment>_<arm>_check.json (written by d15_check.py). Segments: s017, s033, s043
(constructed load at 0.17 / 0.33 / 0.43 new sessions per second) and t1080, t1200, t1320 (120 s of the
Qwen-Bailian load of D14's decode 2, starting at that trace time; each run also sends the 15 s after the segment)
and t1200n (the segment at 1,200 s again, without the 15 s after it). Arms: A = 20 GiB pool, B = peak KV in use of
A + 15 %, C = B + oracle early load; A2 = arm A again (the run-to-run spread).

TPOT = (last token - prefill's answer) / (output tokens - 1) per request: the first token is prefill's, and what
decode does before its own first token (loading KV from host RAM) is inside it. Experiment 2 was run that way
(replay_bailian.py --first-from-prefill); Experiment 1 was run with decode generating all 256 tokens and is
computed with the same formula (one decode step too many, the same in every arm).

Columns of the figure, one row per experiment:
  1. the pool decode was given (bar) and the largest KV in use during the run (tick);
  2. TPOT (ms); the number above a mark is the token-weighted mean, sum of times / sum of tokens;
  3. prefill's answer -> decode's first token, turns that have earlier KV (ms): the part of TPOT where decode
     loads KV (the number above a mark is the median).
In columns 2-3 a mark is one arm in one segment: dot = median, thick bar = 25th-75th percentile, thin bar =
10th-90th percentile, over the measured requests."""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--dir", default="../results/d15"); ap.add_argument("--summary", default="")
a = ap.parse_args()
SEGS = [("Experiment 1: constructed load, 1 prefill + 1 decode", [("s017", "0.17 /s"), ("s033", "0.33 /s"), ("s043", "0.43 /s")]),
        ("Experiment 2: Qwen-Bailian load of D14's decode 2, 1 prefill + 1 decode",
         [("t1080", "1,080-1,200 s"), ("t1200n", "1,200-1,320 s\nnothing sent after it"), ("t1200", "1,200-1,320 s"), ("t1320", "1,320-1,440 s")])]
SEGS = [(t, [(s_, l) for s_, l in segs if os.path.exists(f"{a.dir}/{s_}_A_check.json")]) for t, segs in SEGS]
ARMS = [("A", "A: pool 20 GiB", "#4d4d4d"), ("A2", "A again (run-to-run spread)", "#a6a6a6"),
        ("B", "B: pool = peak in use of A + 15 %", "#257de0"), ("C", "C: pool of B + oracle early load", "#f47230"),
        ("D", "D: pool of B + JIT load over PCIe 3.0 (starts when the turn reaches prefill)", "#1a9a58")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(seg, arm):
    p = f"{a.dir}/{seg}_{arm}"
    if not os.path.exists(p + "_check.json"): return None
    c = json.load(open(p + "_check.json"))
    R = [r for r in map(json.loads, open(p + ".jsonl")) if r["measured"] and not r.get("error") and r.get("t_first")]
    for r in R: r.setdefault("t_d_first", r["t_first"])
    later = [r for r in R if r["earlier_tokens"] >= 256 and r["t_d_first"]]
    c["v"] = {"gap_later": np.array([r["t_d_first"] - r["t_prefill_done"] for r in later]) * 1e3,
              "gap_all": np.array([r["t_d_first"] - r["t_prefill_done"] for r in R if r["t_d_first"]]) * 1e3,
              "tok": np.array([(r["t_last"] - r["t_prefill_done"]) / (r["n_out"] - 1) for r in R if r["n_out"] > 1]) * 1e3,
              "e2e": np.array([r["t_last"] - r["t_send"] for r in R]),
              "ttft": np.array([r["t_first"] - r["t_send"] for r in R]) * 1e3}
    return c


D = {(s, arm): load(s, arm) for _, segs in SEGS for s, _ in segs for arm, _, _ in ARMS}
pc = lambda v, q: float(np.percentile(v, q)) if len(v) else float("nan")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(2, 3, figsize=(16.5, 10.2), gridspec_kw={"hspace": 0.50, "wspace": 0.17})
COLS = [(None, "GiB", "Decode KV pool given (bar) and largest KV in use (tick)"),
        ("tok", "ms per output token", "TPOT: time per output token after the first"),
        ("gap_later", "ms", "Prefill's answer to decode's first token, turns with earlier KV")]
summary = {}
for i, (title, segs) in enumerate(SEGS):
    for j, (key, ylab, ctitle) in enumerate(COLS):
        ax = axs[i, j]; top = 0.0
        for k, (s, lab) in enumerate(segs):
            arms = [(arm, col) for arm, _, col in ARMS if D[(s, arm)]]
            w = 0.8 / max(len(arms), 1)
            for n, (arm, col) in enumerate(arms):
                c = D[(s, arm)]; x = k - 0.4 + w * (n + 0.5)
                if key is None:
                    ax.bar(x, c["pool_gib"], width=w * 0.86, color=col, alpha=0.30, lw=0)
                    pk = max(c["kv_in_use_gib"]["gauge_peak_run"], c["kv_in_use_gib"]["log_peak_run"])
                    ax.hlines(pk, x - w * 0.43, x + w * 0.43, color=col, lw=2.6)
                    ax.text(x, c["pool_gib"] + 0.3, f"{c['pool_gib']:.1f}", ha="center", va="bottom", fontsize=7.6, color=INK, rotation=90 if len(arms) > 3 else 0)
                    top = max(top, c["pool_gib"])
                else:
                    v = c["v"][key]
                    ax.vlines(x, pc(v, 10), pc(v, 90), color=col, lw=1.2); ax.vlines(x, pc(v, 25), pc(v, 75), color=col, lw=5, alpha=0.55)
                    ax.plot([x], [pc(v, 50)], "o", ms=5.5, color=col, mec="white", mew=0.8, zorder=3)
                    ax.text(x, pc(v, 90) + (0.3 if key == "tok" else 4), f"{c['tpot_weighted_ms']:.1f}" if key == "tok" else f"{pc(v, 50):.0f}", ha="center", va="bottom",
                            fontsize=7.6, color=INK, rotation=90 if len(arms) > 3 else 0)
                    top = max(top, pc(v, 90))
                if not c["valid"] and key is None: ax.text(x, 0.3, "!", ha="center", va="bottom", fontsize=12, color="#d63031", weight="bold")
                summary.setdefault(s, {})[arm] = {
                    "pool_gib": c["pool_gib"], "valid": c["valid"], "tpot_weighted_ms": c["tpot_weighted_ms"], "tpot_mean_ms": c["tpot_ms"]["mean"], "measured": c["measured"], "errors": c["errors"],
                    "peak_in_use_gib": max(c["kv_in_use_gib"]["gauge_peak_run"], c["kv_in_use_gib"]["log_peak_run"]),
                    "mean_in_use_gib": c["kv_in_use_gib"]["gauge_mean_measured"], "preemptions": c["preemptions"],
                    "lmcache_evicted_chunks": c["lmcache_evicted_chunks"], "sent_late_s_max": c["sent_late_s_max"],
                    **{f"{name}_{q}": pc(c["v"][name], p) for name in c["v"] for q, p in (("p50", 50), ("p90", 90), ("max", 100))},
                    "n_later": int(len(c["v"]["gap_later"])), "decode_cached_share": c["decode_cached_share"],
                    "from_own_gpu_cache": c["decode_tokens_from_own_gpu_cache"], "from_lmcache": c["decode_tokens_from_lmcache"],
                    "preloads": c["preloads"]}
        ax.set_xticks(range(len(segs))); ax.set_xticklabels([l for _, l in segs]); ax.set_xlim(-0.6, len(segs) - 0.4)
        ax.tick_params(axis="x", labelsize=8.6)
        ax.set_ylim(0, top * 1.2 if top else 1); ax.set_ylabel(ylab); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(ctitle, loc="left", fontsize=9.6, color=INK2, pad=6)
        if j == 0: ax.text(0, 1.13, title, transform=ax.transAxes, fontsize=11.5, color=INK, weight="bold", va="bottom")
        ax.set_xlabel("new sessions per second" if i == 0 else "trace time of the segment")
from matplotlib.lines import Line2D
H = [Line2D([], [], marker="o", color=col, lw=5, alpha=0.9, ms=6, mec="white", label=lab) for _, lab, col in ARMS]
fig.legend(handles=H, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
fig.text(0.5, 0.045, "Middle and right: dot = median, thick bar = 25th-75th percentile, thin bar = 10th-90th percentile over the measured requests.  "
         "Number above a mark: middle = token-weighted TPOT (sum of times / sum of tokens), right = median.\n"
         "TPOT = (last token - prefill's answer) / (output tokens - 1); the time decode takes to load KV before its own first token is inside it.  "
         "! = KV in use reached 98 % of the pool at some moment of the run.\nKV is loaded from host RAM into the decode GPU over this machine's link: 11.5 GiB/s measured, the speed of PCIe 3.0 x16 (D13).  Through LMCache one load took 31 ms + 103 ms per GiB with nothing else running.", ha="center", va="top", fontsize=9, color=INK2, linespacing=1.5)
fig.savefig(a.out, dpi=130, bbox_inches="tight"); print("wrote", a.out)
if a.summary: json.dump(summary, open(a.summary, "w"), indent=1)
print(f"{'seg':6} {'arm':3} {'pool':>5} {'peak':>5} {'ok':>3} {'n':>4} | TPOT weighted mean p50 p90 | gap later p50/p90/max | own GPU / LMCache tokens | cached")
for s, arms in summary.items():
    for arm, m in arms.items():
        print(f"{s:6} {arm:3} {m['pool_gib']:5.1f} {m['peak_in_use_gib']:5.1f} {'y' if m['valid'] else 'N':>3} {m['measured']:4d} | "
              f"{m['tpot_weighted_ms']:6.2f} {m['tpot_mean_ms']:6.2f} {m['tok_p50']:6.2f} {m['tok_p90']:6.2f} | "
              f"{m['gap_later_p50']:5.0f} {m['gap_later_p90']:5.0f} {m['gap_later_max']:5.0f} (n={m['n_later']:3d}) | {m['from_own_gpu_cache']:8.0f} {m['from_lmcache']:8.0f} | {m['decode_cached_share'] * 100:5.1f} %")
