#!/usr/bin/env python
"""Figure of the constructed load: one session, sessions in flight, the stepped run of Dec 6 2026 (D8, as
measured) and the steps proposed for the arms (simulated: loadgen's own arrival draw with the same seed,
each answer taken as 7 s, which is 0.3 s to the first token + 256 tokens at 26 ms).
  fig_trace.py <run.jsonl> <sampler_p.csv> <out.png>"""
import csv, json, random, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
FIRST, NEW, OUT, TURNS, THINK = 4096, 512, 256, 6, 5.0
USED = [(0.25, 120), (0.42, 120), (0.58, 120), (0.75, 120)]
PLAN = [(0.17, 120), (0.33, 120), (0.43, 120), (0.50, 120)]
QUEUE = 3.2   # requests/s sent at which decode first had requests waiting in the Dec 6 run

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["t_send"]]
t0 = min(r["t_send"] for r in rows)
ps = list(csv.DictReader(open(sys.argv[2])))
pt = np.array([float(x["t"]) for x in ps]) - t0
pw = np.array([float(x["num_requests_waiting"] or "nan") for x in ps])
blocked = pt[np.nan_to_num(pw) >= 5]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left"})
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

# (a) one session: turn k sends 4,096 + (k-1) * 768 prompt tokens
a = ax[0, 0]
x = np.arange(1, TURNS + 1)
both = [0] + [FIRST + (k - 1) * (OUT + NEW) for k in range(1, TURNS)]      # KV exists on prefill and decode
ans = [0] + [OUT] * (TURNS - 1)                                             # last answer: decode has its KV
inp = [FIRST] + [NEW] * (TURNS - 1)
a.bar(x, both, 0.62, color=BLUE, label="earlier turns (KV exists)")
a.bar(x, ans, 0.62, bottom=both, color=AQUA, label="last answer, 256 (KV on decode; prefill computes it)")
a.bar(x, inp, 0.62, bottom=np.add(both, ans), color=ORANGE, label="new input: 4,096 in turn 1, then 512 (computed)")
for i in range(TURNS):
    a.text(x[i], both[i] + ans[i] + inp[i] + 120, f"{both[i] + ans[i] + inp[i]:,}", ha="center", color=INK, fontsize=9)
a.set_ylim(0, 11200); a.set_xticks(x); a.set_xlabel("turn of the session (256 output tokens per turn, 5 s think between turns)")
a.set_ylabel("prompt tokens"); a.set_title("One session: 6 turns, each prompt = everything before + new input")
a.legend(loc="upper left", frameon=False, fontsize=9); a.grid(axis="y", color=GRID); a.set_axisbelow(True)

# (b) sessions in flight, a slice of the measured run
b = ax[0, 1]
lo, hi = 60, 130
sess = {}
for r in rows:
    if r["t_last"] and not r["error"]:
        sess.setdefault(r["session"], []).append((r["t_send"] - t0, r["t_last"] - t0))
keep = [s for s, v in sorted(sess.items(), key=lambda kv: kv[1][0][0]) if any(e > lo and st < hi for st, e in v)]
for i, s in enumerate(keep):
    b.broken_barh([(st, e - st) for st, e in sess[s]], (i + 0.2, 0.6), color=BLUE)
b.set_xlim(lo, hi); b.set_ylim(0, len(keep) + 0.4); b.set_yticks([])
b.set_xlabel("seconds from the start of the run (bar = one request, from sent to last token)")
b.set_ylabel(f"sessions, one row each ({len(keep)} shown)")
b.set_title("Sessions in flight: Dec 6 run, 0.25 new sessions/s")
b.grid(axis="x", color=GRID); b.set_axisbelow(True)

def steps(phases):
    xs, ys, t = [], [], 0
    for rate, dur in phases:
        xs += [t, t + dur]; ys += [rate * TURNS] * 2; t += dur
    return xs, ys

def binned(ts, end, w=10):
    edges = np.arange(0, end + w, w)
    return edges[:-1] + w / 2, np.histogram(ts, edges)[0] / w

def rate_panel(a, ts, phases, title, label):
    end = max(ts) + 5
    xs, ys = steps(phases)
    a.plot(xs, ys, color=INK2, lw=1.2, ls=(0, (4, 3)), label="steady rate = new sessions/s × 6 turns")
    cx, cy = binned(ts, end)
    a.plot(cx, cy, color=BLUE, lw=2, label=label)
    a.axhline(QUEUE, color=INK2, lw=0.8)
    a.text(698, QUEUE + 0.08, "decode queues (Dec 6)", ha="right", color=INK2, fontsize=9)
    t = 0
    for rate, dur in phases:
        a.text(t + dur / 2, rate * TURNS + 0.1, f"{rate:.2f}/s", ha="center", color=INK2, fontsize=9); t += dur
    a.set_xlim(0, 700); a.set_ylim(0, 5.6); a.set_xlabel("seconds from the start of the run")
    a.set_ylabel("requests sent per second"); a.set_title(title, pad=28)
    a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    a.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncol=2, frameon=False, fontsize=9)

# (c) the run used on Dec 6
c = ax[1, 0]
rate_panel(c, [r["t_send"] - t0 for r in rows], USED, "Used on Dec 6 (D8, Qwen3-8B, 1P1D)", "measured (10 s bins)")
if len(blocked):
    c.axvspan(blocked.min(), blocked.max(), color="#efefef", zorder=0)
    c.text((blocked.min() + blocked.max()) / 2, 4.95, "prefill blocked:\nnot considered", ha="center", color=INK2, fontsize=9)

# (d) the steps proposed for the arms, simulated
rng = random.Random(0); ts = []; t = 0.0; tp = 0.0
for rate, dur in PLAN:
    end = tp + dur
    while True:
        gap = rng.expovariate(rate)
        if t + gap >= end:
            t = end; break
        t += gap
        ts += [t + k * (7.0 + THINK) for k in range(TURNS)]
    tp = end
rate_panel(ax[1, 1], ts, PLAN, "Proposed for arms A, B, C: 8 minutes of arrivals, same seed",
           "simulated, 7 s per answer (10 s bins)")
fig.tight_layout(h_pad=2.2, w_pad=2)
fig.savefig(sys.argv[3], dpi=130, facecolor="white")
print("blocked", blocked.min() if len(blocked) else None, blocked.max() if len(blocked) else None, "planned requests", len(ts), "last", max(ts))
