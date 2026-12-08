#!/usr/bin/env python
"""Two figures from the arm runs of D10 (1P1D, Qwen3-8B, NIXL pull, the agreed rate steps):
  1. performance over the run's timeline, one line per arm;
  2. GPU memory in use on decode's GPU over time, one line per arm.
Time 0 is the start of the load generator (first request's send time minus the first arrival gap, which
the seed fixes). A request is counted in the window in which the router sent its first request for it.
  fig_arms.py <results_dir> <out_perf.png> <out_mem.png> [tag:label ...]
Also prints the per-phase table the figures are drawn from."""
import csv, json, random, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
PHASES = [(0.17, 120), (0.33, 120), (0.43, 120), (0.50, 120)]     # sessions/s, seconds
TURNS, SEED, W = 6, 0, 15.0
GPU_TOTAL = 40960 * 2**20                                          # A100 40GB as NVML reports it
res = sys.argv[1]
arms = [a.split(":", 1) for a in sys.argv[4:]] or [
    ["d10_A", "A: baseline, decode keeps finished KV (no cap)"],
    ["d10_B", "B: just enough, load when the request reaches decode"],
    ["d10_C", "C: just enough, load when the request reaches prefill"]]
COL = [BLUE, ORANGE, AQUA]
GAP0 = random.Random(SEED).expovariate(PHASES[0][0])              # loadgen's first arrival gap
T_END = sum(d for _, d in PHASES)


def fl(x):
    try: return float(x)
    except Exception: return float("nan")


def load(tag):
    rows = [json.loads(l) for l in open(f"{res}/{tag}.jsonl")]
    t0 = min(r["t_send"] for r in rows if r["t_send"]) - GAP0
    for r in rows:                                                # a failed row with no send time
        r["t_send"] = r["t_send"] or r["t_prefill_done"] or r["t_last"]
    def samp(path):
        s = list(csv.DictReader(open(path)))
        return {k: np.array([fl(x.get(k)) for x in s]) for k in s[0]}
    d, p = samp(f"{res}/{tag}_sampler.csv"), samp(f"{res}/{tag}_sampler_p.csv")
    d["t"] -= t0; p["t"] -= t0
    for r in rows:
        r["ts"] = (r["t_send"] or r["t_prefill_done"] or r["t_last"]) - t0
    return rows, d, p


def pct(x, q): return float(np.percentile(x, q)) if len(x) else float("nan")


def series(rows, d, p, t_max):
    """Per window of W seconds: latency percentiles of the requests sent in it, sampler means over it."""
    out = {k: [] for k in ("t", "sent", "done", "ttft50", "ttft90", "pre50", "gap50", "tok50", "run", "wait", "pwait", "prun", "err")}
    t = 0.0
    while t < t_max:
        w = [r for r in rows if t <= r["ts"] < t + W]
        ok = [r for r in w if not r["error"] and r["t_first"]]
        md = (d["t"] >= t) & (d["t"] < t + W); mp = (p["t"] >= t) & (p["t"] < t + W)
        mean = lambda a, m: float(np.nanmean(a[m])) if m.any() and not np.all(np.isnan(a[m])) else float("nan")
        out["t"].append(t + W / 2)
        out["sent"].append(len(w) / W)
        out["done"].append(sum(1 for r in rows if r["t_last"] and r["t_first"] and not r["error"] and t <= r["ts"] + (r["t_last"] - r["t_send"]) < t + W) / W)
        out["err"].append(len(w) - len(ok))
        out["ttft50"].append(pct([r["t_first"] - r["t_send"] for r in ok], 50))
        out["ttft90"].append(pct([r["t_first"] - r["t_send"] for r in ok], 90))
        out["pre50"].append(pct([r["t_prefill_done"] - r["t_send"] for r in ok], 50))
        out["gap50"].append(pct([r["t_first"] - r["t_prefill_done"] for r in ok], 50))
        out["tok50"].append(pct([(r["t_last"] - r["t_first"]) / max(r["n_out"] - 1, 1) * 1000 for r in ok if r["n_out"]], 50))
        out["run"].append(mean(d["num_requests_running"], md)); out["wait"].append(mean(d["num_requests_waiting"], md))
        out["prun"].append(mean(p["num_requests_running"], mp)); out["pwait"].append(mean(p["num_requests_waiting"], mp))
        t += W
    return {k: np.array(v) for k, v in out.items()}


data = [load(tag) for tag, _ in arms]
t_max = max(max(r["ts"] + (r["t_last"] - r["t_send"]) for r in rows if r["t_last"] and r["t_send"]) for rows, _, _ in data)
t_plot = float(np.ceil((t_max + 20) / 30) * 30)
S = [series(rows, d, p, t_plot) for rows, d, p in data]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left"})


def frame(a, title, ylab, top_labels=False):
    a.set_title(title); a.set_ylabel(ylab); a.set_xlim(0, t_plot)
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    t = 0
    for i, (rate, dur) in enumerate(PHASES):
        if i: a.axvline(t, color=INK2, lw=0.6, ls=(0, (2, 3)))
        if top_labels:
            a.text(t + dur / 2, 1.0, f"{rate:.2f} sessions/s\n= {rate * TURNS:.1f} requests/s\nonce settled", transform=a.get_xaxis_transform(),
                   ha="center", va="top", fontsize=8.5, color=INK2)
        t += dur
    a.axvline(T_END, color=INK2, lw=0.6, ls=(0, (2, 3)))
    if top_labels:
        a.text((T_END + t_plot) / 2, 1.0, "no new\nsessions", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK2)


def lines(a, key, scale=1.0, log=False):
    for s, c, (_, lab) in zip(S, COL, arms):
        a.plot(s["t"], s[key] * scale, color=c, lw=2, label=lab)
    if log: a.set_yscale("log")
    else: a.set_ylim(bottom=0)


# ---- figure 1: performance over the timeline
LOG = "--log" in sys.argv
fig, ax = plt.subplots(4, 2, figsize=(15, 13), sharex=True)
panels = [(ax[0, 0], "sent", 1, "Requests sent per second (the load, same seed in every arm)", "requests/s"),
          (ax[0, 1], "done", 1, "Requests finished per second", "requests/s"),
          (ax[1, 0], "ttft50", 1, "Time to first token, median", "seconds"),
          (ax[1, 1], "ttft90", 1, "Time to first token, 90th percentile", "seconds"),
          (ax[2, 0], "pre50", 1000, "Send until prefill has answered the turn, median (C: early request included)", "ms"),
          (ax[2, 1], "gap50", 1000, "Prefill's answer until the first token, median (transfer + wait on decode)", "ms"),
          (ax[3, 0], "tok50", 1, "Decode time per output token, median (first to last token)", "ms/token"),
          (ax[3, 1], "run", 1, "Requests on decode: running (solid) and waiting (dashed)", "requests")]
for i, (a, key, scale, title, ylab) in enumerate(panels):
    frame(a, title, ylab, top_labels=(i < 2))
    lines(a, key, scale)
    a.title.set_fontsize(10)
for s, c in zip(S, COL):
    ax[3, 1].plot(s["t"], s["wait"], color=c, lw=1.6, ls=(0, (4, 2)))
for a in ax[0]: a.set_ylim(0, a.get_ylim()[1] * 1.5)
for a in ax[3]: a.set_xlabel("seconds since the load started (15 s windows; a request is counted where it was sent)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=10.5)
fig.suptitle("Three arms on one prefill + one decode engine (Qwen3-8B, A100 40GB, NIXL pull, 20 GiB KV pool on decode): performance over the run",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(sys.argv[2], dpi=130)

# ---- figure 2: GPU memory in use on decode's GPU
fig, ax = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
a = ax[0]
frame(a, "GPU memory in use on decode's GPU (NVML, 1 s means)", "GiB in use", top_labels=True)
means = []
base = []
for (rows, d, p), c, (_, lab) in zip(data, COL, arms):
    used = d["gpu1_used"] / 2**30
    tb = np.floor(d["t"]); ts = np.arange(0, t_plot)
    y = np.array([used[tb == t].mean() if (tb == t).any() else np.nan for t in ts])
    m = float(np.nanmean(used[(d["t"] >= 0) & (d["t"] < T_END)]))
    means.append(m); base.append(float(np.nanmin(used[d["t"] < GAP0])))
    a.plot(ts + 0.5, y, color=c, lw=2, label=f"{lab}  (mean over the 480 s of arrivals: {m:.1f} GiB)")
card = GPU_TOTAL / 2**30
a.axhline(card, color=INK2, lw=0.9, ls=(0, (5, 3)))
a.text(t_plot - 3, card + 0.4, f"the card: {card:.1f} GiB", ha="right", va="bottom", fontsize=9, color=INK2)
a.axhline(min(base), color=INK2, lw=0.9, ls=(0, (5, 3)))
a.text(t_plot - 3, min(base) - 0.5, f"before the load: {min(base):.1f} GiB (16.9 GiB right after engine start with no KV, plus the 3 warm-up requests)", ha="right", va="top", fontsize=9, color=INK2)
a.set_ylim(0, card * 1.3)
h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=1, frameon=False, bbox_to_anchor=(0.04, 0.955), fontsize=10)
a = ax[1]
frame(a, "Requests running on decode (15 s means)", "requests")
lines(a, "run")
a.set_xlabel("seconds since the load started")
fig.suptitle("GPU memory in use on the decode engine's GPU over the run (Qwen3-8B on an A100 40GB, 20 GiB KV pool in every arm)",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(sys.argv[3], dpi=130)

# ---- the per-phase table: second minute of each phase
print(f"{'arm':6s} {'phase':>5s} {'sent/s':>6s} {'n':>4s} {'err':>3s} {'TTFT p50':>8s} {'p90':>6s} {'pre p50':>7s} {'gap p50':>7s} {'ms/tok':>6s} {'D run':>5s} {'D wait':>6s} {'P run':>5s} {'P wait':>6s} {'used GiB':>8s} {'KV GiB':>6s}")
for (tag, _), (rows, d, p) in zip(arms, data):
    t = 0
    spans = []
    for i, (_, dur) in enumerate(PHASES):
        spans.append((str(i + 1), t + dur / 2, t + dur)); t += dur
    spans.append(("tail", t_max + 2, t_max + 18))
    for name, lo, hi in spans:
        w = [r for r in rows if lo <= r["ts"] < hi]; ok = [r for r in w if not r["error"] and r["t_first"]]
        md = (d["t"] >= lo) & (d["t"] < hi); mp = (p["t"] >= lo) & (p["t"] < hi)
        mean = lambda a_, m: float(np.nanmean(a_[m])) if m.any() and not np.all(np.isnan(a_[m])) else float("nan")
        print(f"{tag:6s} {name:>5s} {len(w)/(hi-lo):6.2f} {len(w):4d} {len(w)-len(ok):3d} "
              f"{pct([r['t_first']-r['t_send'] for r in ok],50):8.3f} {pct([r['t_first']-r['t_send'] for r in ok],90):6.3f} "
              f"{pct([r['t_prefill_done']-r['t_send'] for r in ok],50)*1000:7.0f} {pct([r['t_first']-r['t_prefill_done'] for r in ok],50)*1000:7.0f} "
              f"{pct([(r['t_last']-r['t_first'])/max(r['n_out']-1,1)*1000 for r in ok if r['n_out']],50):6.1f} "
              f"{mean(d['num_requests_running'],md):5.1f} {mean(d['num_requests_waiting'],md):6.2f} {mean(p['num_requests_running'],mp):5.1f} {mean(p['num_requests_waiting'],mp):6.2f} "
              f"{mean(d['gpu1_used']/2**30,md):8.2f} {mean(d['kvc_used']/2**30,md):6.2f}")
print("mean GiB in use on decode's GPU over the 480 s of arrivals:", [round(m, 2) for m in means])
