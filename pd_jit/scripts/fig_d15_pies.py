#!/usr/bin/env python
"""D15, decode's wait before a request is first scheduled, as one pie per step (constructed load, 0.33 /s, 20 GiB
pool, no early load): before the changes, after change 1 (lookup answer awaited), after change 2 (scheduled when
the copy is seen finished); and for change 3 the share of requests that compute a large part of their prompt on
decode, before and after. No GPU run: everything is read from results/d15/<tag>_timed_*.jsonl (requests arriving
in the 120 measured seconds; means per request) and <tag>_lmc_metrics_{before,after}.txt (the LMCache server's
own copy timers, whole run).
  fig_d15_pies.py [--dir ../results/d15] [--out-prefix ../results/fig_d15_pie]"""
import argparse, glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="../results/d15"); ap.add_argument("--out-prefix", default="../results/fig_d15_pie")
a = ap.parse_args()
INK, INK2 = "#191919", "#666666"
COL = {"copy": "#f47230", "lookup": "#257de0", "hand": "#c4c9d1", "seen": "#00b894", "sched": "#9b6fd6"}
NAME = {"copy": "the copy itself", "lookup": "waiting for the lookup answer", "hand": "handing the load to LMCache",
        "seen": "copy finished, engine has not seen it yet", "sched": "copy reported, waiting to be scheduled"}


def metric(tag, when, name, sel):
    v = 0.0
    for l in open(f"{a.dir}/{tag}_lmc_metrics_{when}.txt"):
        if l.startswith(name) and all(s in l for s in sel): v += float(l.split()[-1])
    return v


def run(tag):
    ev = sorted((json.loads(l) for f in glob.glob(f"{a.dir}/{tag}_timed_*.jsonl") for l in open(f)), key=lambda e: e["t"])
    R = {}
    for e in ev:
        if e["ev"] in ("step", "lookup_poll"): continue
        r = R.setdefault(e["req"], {}); r.setdefault(e["ev"], e["t"])
        if e["ev"] == "forward" and "tokens" in e: r.setdefault("ftok", e["tokens"])
    R = [r for r in R.values() if "arrive" in r and "forward" in r]; t0 = min(r["arrive"] for r in R)
    big = sum(r.get("ftok", 0) >= 1024 for r in R); nall = len(R)
    W = [r for r in R if 90 <= r["arrive"] - t0 < 210 and "alloc" in r]
    m = lambda x, y: float(np.mean([(r[y] - r[x]) * 1e3 for r in W]))
    d = lambda name, sel: metric(tag, "after", name, sel) - metric(tag, "before", name, sel)
    copy = d("lmcache_mp_transfer_phase_elapsed_seconds_total", ('direction="h2d"', 'device_index="3"')) / d("lmcache_mp_num_finished_retrieves_total", ('cuda:3',)) * 1e3
    total = m("arrive", "forward"); lookup = m("arrive", "lookup_done"); hand = m("lookup_done", "load_submit")
    rep = [r for r in W if "load_done" in r]
    if len(rep) == len(W): sched = m("load_done", "forward"); seen = m("load_submit", "load_done") - copy
    else: sched = 0.0; seen = total - lookup - hand - copy          # scheduled in the pass that sees the copy finished
    return dict(total=total, lookup=lookup, hand=hand, copy=copy, seen=seen, sched=sched, big=big, nall=nall, n=len(W))


def pie(ax, r, title):
    keys = [k for k in ("copy", "lookup", "hand", "seen", "sched") if r[k] >= 0.5]
    vals = [r[k] for k in keys]
    w, _ = ax.pie(vals, colors=[COL[k] for k in keys], startangle=90, counterclock=False, wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    for k, v, p in zip(keys, vals, w):
        ang = np.deg2rad((p.theta1 + p.theta2) / 2); x, y = np.cos(ang), np.sin(ang)
        ax.annotate(f"{NAME[k]}\n{v:.0f} ms ({v / r['total'] * 100:.0f} %)", (x * 0.8, y * 0.8), (x * 1.28, y * 1.22), ha="left" if x >= 0 else "right", va="center",
                    fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.text(0, 0.06, f"{r['total']:.0f} ms", ha="center", va="center", fontsize=17, weight="bold", color=INK)
    ax.text(0, -0.16, "arrival to\nfirst scheduling", ha="center", va="center", fontsize=8.5, color=INK2)
    ax.set_title(title, fontsize=11, weight="bold", color=INK, loc="center", pad=26)


runs = {t: run(t) for t in ("e033_off", "f033_lookup", "f033_promote", "f033_store")}
for t, r in runs.items(): print(t, {k: round(v, 1) for k, v in r.items()})
for i, (tag, title) in enumerate((("e033_off", "Before: where decode's wait goes"), ("f033_lookup", "After change 1: the lookup answer is awaited"),
                                  ("f033_promote", "After change 2: scheduled when the copy is seen finished"))):
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); pie(ax, runs[tag], title); ax.set_xlim(-2.4, 2.4)
    fig.savefig(f"{a.out_prefix}_{i}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
for ax, tag, title in zip(axs, ("f033_promote", "f033_store"), ("Before change 3", "After change 3: decode waits for prefill's store")):
    r = runs[tag]; b = r["big"]; n = r["nall"]
    ax.pie([b, n - b] if b else [n], colors=[COL["copy"], COL["hand"]] if b else [COL["hand"]], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    ax.text(0, 0.06, f"{b} of {n}", ha="center", va="center", fontsize=15, weight="bold", color=INK)
    ax.text(0, -0.2, "requests", ha="center", va="center", fontsize=8.5, color=INK2); ax.set_title(title, fontsize=10.5, weight="bold", color=INK)
fig.suptitle("Requests that compute 1,024 or more prompt tokens again on decode (orange)", fontsize=10, color=INK2, y=0.04)
fig.savefig(f"{a.out_prefix}_3.png", dpi=150, bbox_inches="tight"); print("wrote", a.out_prefix + "_0..3.png")
