#!/usr/bin/env python
"""D15, decode's wait before a request is first scheduled (constructed load, 0.33 /s, 20 GiB pool, no early load),
as one pie per step: before the fixes (f033_lookup: only the lookup wait is on), and after fix 1 (scheduled as soon as the load is seen done,
f033_promote); and for fix 2 (decode waits for prefill's store, f033_store) the share of requests that compute a
large part of their prompt again on decode, before and after. No GPU run: everything is read from
results/d15/<tag>_timed_*.jsonl (requests arriving in the 120 measured seconds; means per request) and
<tag>_lmc_metrics_{before,after}.txt (the LMCache server's own copy timers, whole run).
  fig_d15_pies.py [--dir ../results/d15] [--out-prefix ../results/fig_d15_pie]"""
import argparse, glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="../results/d15"); ap.add_argument("--out-prefix", default="../results/fig_d15_pie")
a = ap.parse_args()
INK, INK2 = "#191919", "#666666"
COL = {"copy": "#f47230", "lookup": "#257de0", "hand": "#c4c9d1", "seen": "#00b894", "sched": "#9b6fd6"}
# One request as the decode engine (vLLM) sees it, in time order. Each label names who the request is waiting for.
# 3 is the LMCache server's own timer; 4 is the rest of submit -> reported done, before or after the copy (not known).
ORDER = ("lookup", "hand", "copy", "seen", "sched")
NUM = dict(zip(ORDER, "\u2460\u2461\u2462\u2463\u2464"))
NAME = {"lookup": "scheduler waits for LMCache's lookup answer", "hand": "scheduler hands the load to LMCache",
        "copy": "LMCache server copies the KV, host RAM \u2192 GPU", "seen": "engine waits for \"load done\", beyond the copy",
        "sched": "request waits for the scheduler to take it"}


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
    """ring on the left (slices in time order, clockwise from the top), the list of the five parts on the right"""
    keys = [k for k in ORDER if r[k] >= 0.5]
    vals = [r[k] for k in keys]
    w, _ = ax.pie(vals, colors=[COL[k] for k in keys], startangle=90, counterclock=False, wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    for k, v, p in zip(keys, vals, w):
        ang = np.deg2rad((p.theta1 + p.theta2) / 2); big = v / r["total"] >= 0.08; rad = 0.79 if big else 1.13
        ax.text(np.cos(ang) * rad, np.sin(ang) * rad, NUM[k], ha="center", va="center", fontsize=13 if big else 11, color="white" if big else INK, weight="bold")
    ax.text(0, 0.06, f"{r['total']:.0f} ms", ha="center", va="center", fontsize=17, weight="bold", color=INK)
    ax.text(0, -0.17, "one request on decode:\narrival to first scheduling", ha="center", va="center", fontsize=7.5, color=INK2)
    for i, k in enumerate(ORDER):
        y = 0.72 - 0.36 * i; v = r[k]; gone = v < 0.5
        ax.add_patch(plt.Rectangle((1.5, y - 0.07), 0.13, 0.13, color=COL[k] if not gone else "#e3e5e8", lw=0))
        ax.text(1.74, y, f"{NUM[k]}  {NAME[k]}", ha="left", va="center", fontsize=9.5, weight="bold", color=INK if not gone else "#9aa0a8")
        ax.text(5.85, y, f"{v:.0f} ms", ha="right", va="center", fontsize=9.5, color=INK if not gone else "#9aa0a8")
        if not gone: ax.text(6.4, y, f"{v / r['total'] * 100:.0f} %", ha="right", va="center", fontsize=9.5, color=INK2)
    ax.set_xlim(-1.2, 6.45); ax.set_ylim(-1.22, 1.22)
    ax.text(-1.15, 1.62, title, ha="left", va="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(-1.15, 1.4, "One request as the decode engine (vLLM) sees it, mean per request; \u2460\u2013\u2464 in time order (\u2462 happens inside \u2463), each says who waits for whom.",
            ha="left", va="center", fontsize=8.5, color=INK2)


runs = {t: run(t) for t in ("e033_off", "f033_lookup", "f033_promote", "f033_store")}
for t, r in runs.items(): print(t, {k: round(v, 1) for k, v in r.items()})
# The lookup wait (JIT_LOOKUP_WAIT_MS=5, part 1: 43 -> 4 ms) is a setting of all runs drawn here, not a fix: it blocks the
# scheduler. "Before" is therefore f033_lookup, so that before and after differ in one thing. Stock is e033_off (printed).
for i, (tag, title) in enumerate((("f033_lookup", "Before the fixes: where a request's wait on the decode engine goes"),
                                  ("f033_promote", "After fix 1: scheduled as soon as the load is seen done"))):
    fig, ax = plt.subplots(figsize=(11.6, 3.7)); pie(ax, runs[tag], title)
    fig.savefig(f"{a.out_prefix}_{i}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
for ax, tag, title in zip(axs, ("f033_promote", "f033_store"), ("Before fix 2", "After fix 2: decode waits for prefill's store")):
    r = runs[tag]; b = r["big"]; n = r["nall"]
    ax.pie([b, n - b] if b else [n], colors=[COL["copy"], COL["hand"]] if b else [COL["hand"]], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    ax.text(0, 0.06, f"{b} of {n}", ha="center", va="center", fontsize=15, weight="bold", color=INK)
    ax.text(0, -0.2, "requests", ha="center", va="center", fontsize=8.5, color=INK2); ax.set_title(title, fontsize=10.5, weight="bold", color=INK)
fig.suptitle("Requests that compute 1,024 or more prompt tokens again on decode (orange)", fontsize=10, color=INK2, y=0.04)
fig.savefig(f"{a.out_prefix}_2.png", dpi=150, bbox_inches="tight"); print("wrote", a.out_prefix + "_0..2.png")
