#!/usr/bin/env python
"""D15, a request's wait on the decode engine before it is first scheduled (constructed load, 0.33 /s, 20 GiB pool,
no early load), drawn as a timeline with one row per component, so that parts that run at the same time are seen
as such: before the fixes (f033_lookup: only the lookup wait is on) and after fix 1 (scheduled as soon as the load is
seen done, f033_promote). For fix 2 (decode waits for prefill's store, f033_store): the share of requests that
compute a large part of their prompt again on decode, before and after. No GPU run: everything is read from
results/d15/<tag>_timed_*.jsonl (requests arriving in the 120 measured seconds; means per request) and
<tag>_lmc_metrics_{before,after}.txt (the LMCache server's own copy timers, whole run).
  fig_d15_wait.py [--dir ../results/d15] [--out-prefix ../results/fig_d15_wait]"""
import argparse, bisect, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="../results/d15"); ap.add_argument("--out-prefix", default="../results/fig_d15_wait")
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
    steps = [e["t"] for e in ev if e["ev"] == "step"]
    R = {}
    for e in ev:
        if e["ev"] in ("step", "lookup_poll", "config"): continue
        r = R.setdefault(e["req"], {}); r.setdefault(e["ev"], e["t"])
        if e["ev"] == "forward" and "tokens" in e: r.setdefault("ftok", e["tokens"])
    R = [r for r in R.values() if "arrive" in r and "forward" in r]; t0 = min(r["arrive"] for r in R)
    big = sum(r.get("ftok", 0) >= 1024 for r in R); nall = len(R)
    W = [r for r in R if 90 <= r["arrive"] - t0 < 210 and "alloc" in r]
    m = lambda x, y: float(np.mean([(r[y] - r[x]) * 1e3 for r in W]))
    d = lambda name, sel: metric(tag, "after", name, sel) - metric(tag, "before", name, sel)
    copy = d("lmcache_mp_transfer_phase_elapsed_seconds_total", ('direction="h2d"', 'device_index="3"')) / d("lmcache_mp_num_finished_retrieves_total", ('cuda:3',)) * 1e3
    out = dict(total=m("arrive", "forward"), lookup=m("arrive", "lookup_done"), hand=m("lookup_done", "load_submit"), copy=copy, big=big, nall=nall, n=len(W))
    out["submit"] = out["lookup"] + out["hand"]
    nrun = [e["n"] for e in ev if e["ev"] == "step" and 90 <= e["t"] - t0 < 210 and e["n"]]
    out["running"] = float(np.mean(nrun))
    # The most common case: requests that go through the same sequence of scheduler passes. Key = (passes between
    # arrival and hand-over, passes ended before the worker's report or None when the scheduler's own check took the
    # request, the pass after the hand-over in which the request is scheduled). Times are means over that group.
    for r in W:
        j = r["j"] = bisect.bisect_right(steps, r["load_submit"])
        slow = "load_done" in r and "promote" not in r
        r["key"] = (j - bisect.bisect_right(steps, r["arrive"]), (bisect.bisect_right(steps, r["load_done"]) - j) if slow else None,
                    bisect.bisect_left(steps, r["forward"] - 2e-4) - j + 1)
    key = max(set(r["key"] for r in W), key=lambda k: sum(r["key"] == k for r in W)); G = [r for r in W if r["key"] == key]
    g = lambda x, y: float(np.mean([(r[y] - r[x]) * 1e3 for r in G]))
    t = dict(n=len(G), of=len(W), total=g("arrive", "forward"), lookup=g("arrive", "lookup_done"), submit=g("arrive", "load_submit"), copy=copy,
             passes=[float(np.mean([(steps[r["j"] + k] - r["arrive"]) * 1e3 for r in G])) for k in range(-1, 8)], sched=key[2], rep=key[1])
    t["done"] = g("arrive", "load_done") if key[1] is not None else t["total"]
    out["typical"] = t
    return out


COL.update(req="#e9ebee")
def timeline(ax, r, title):
    """one row per component; x = ms after the request arrives at the decode engine. Drawn for the most common pass
    sequence (r["typical"]), so every mark falls on a scheduler pass."""
    t = r["typical"]; T, L, S, D, c, P = t["total"], t["lookup"], t["submit"], t["done"], t["copy"], t["passes"]
    rows = {"Request": 3.5, "vLLM scheduler": 2.5, "vLLM worker": 1.5, "LMCache server": 0}; H = 0.56
    bar = lambda y, x0, x1, col, **kw: ax.add_patch(plt.Rectangle((x0, y - H / 2), x1 - x0, H, fc=col, ec="white", lw=1.2, **kw))
    for name, y in rows.items(): ax.text(-3, y, name, ha="right", va="center", fontsize=10, weight="bold", color=INK)
    # what the worker does meanwhile: one decode step is issued per scheduler pass for the requests already running
    XM = 121; b = [0.0] + [x for x in P if 0 < x < XM] + [XM]
    for x0, x1 in zip(b[:-1], b[1:]):
        ax.add_patch(plt.Rectangle((x0, 0.74), x1 - x0, 0.34, fc="#eef4ff", ec="#9db8f2", lw=0.8))
        if x1 - x0 > 12: ax.text((x0 + x1) / 2, 0.91, "decode step", ha="center", va="center", fontsize=7.5, color="#3b5fa8")
    ax.text(-3, 0.98, "meanwhile: one decode step per pass", ha="right", va="center", fontsize=7.5, color=INK2)
    ax.text(-3, 0.8, f"for the {r['running']:.0f} requests already running", ha="right", va="center", fontsize=7.5, color=INK2)
    bar(3.5, 0, T, COL["req"]); ax.text(T / 2, 3.5, f"waits on the decode engine: {T:.0f} ms", ha="center", va="center", fontsize=9.5, color=INK)
    bar(2.5, 0, L, COL["lookup"]); bar(2.5, L, S, COL["hand"])
    ax.text(L / 2, 2.5, NUM["lookup"], ha="center", va="center", fontsize=10, color="white", weight="bold")
    ax.text((L + S) / 2, 2.5, NUM["hand"], ha="center", va="center", fontsize=10, color=INK, weight="bold")
    ax.text(S + 1.5, 2.63, f"{NUM['lookup']} waits for LMCache's lookup answer: {L:.0f} ms", ha="left", va="center", fontsize=8.5, color=INK)
    ax.text(S + 1.5, 2.37, f"{NUM['hand']} hands the load to LMCache: {S - L:.0f} ms", ha="left", va="center", fontsize=8.5, color=INK)
    bar(1.5, S, D, COL["seen"]); ax.text((S + D) / 2, 1.5, f"{NUM['seen']} waits for LMCache's \"load done\": {D - S:.0f} ms", ha="center", va="center", fontsize=9.5, color="white", weight="bold")
    ax.add_patch(plt.Rectangle((S, -H / 2), D - S, H, fc="none", ec=COL["copy"], lw=1, ls=(0, (4, 3))))
    x0 = (S + D - c) / 2; bar(0, x0, x0 + c, COL["copy"]); ax.text(x0 + c / 2, 0, NUM["copy"], ha="center", va="center", fontsize=10, color="white", weight="bold")
    ax.text(x0 + c + 1.5, 0, f"copies the KV: {c:.0f} ms", ha="left", va="center", fontsize=8.5, color=INK)
    ax.text(x0 - 1.5, 0, "position not known", ha="right", va="center", fontsize=8, color=INK2, style="italic")
    # P[0] = the pass that handed the load over, P[k] = the k-th pass after it
    if t["rep"] is not None:                            # the worker reports; the next pass does not take the request, the one after does
        bar(2.5, D, T, COL["sched"]); ax.text((D + T) / 2, 2.5, f"{NUM["sched"]} request not taken: {T - D:.0f} ms", ha="center", va="center", fontsize=9, color="white", weight="bold")
        ax.text(D + 1.5, 1.5, "\u2190 worker reports \"load done\"", ha="left", va="center", fontsize=8.5, color=INK2)
        marks = [(P[k], "not taken") for k in range(t["rep"] + 1, t["sched"])] + [(P[t["sched"]], "taken")]
    else:                                               # the scheduler checks in each pass
        marks = [(P[k], "not done") for k in range(1, t["sched"])] + [(P[t["sched"]], "done: scheduled")]
    for x, what in marks:
        ok = what in ("taken", "done: scheduled")
        ax.plot([x], [2.5 + H / 2 + 0.07], marker="v", ms=6, color=INK if ok else INK2, mfc=INK if ok else "white", clip_on=False)
        ax.text(x, 2.5 + H / 2 + 0.2, what, ha="center", va="bottom", fontsize=7.5, color=INK if ok else INK2, weight="bold" if ok else "normal")
    ax.text(marks[0][0] - 6, 2.5 + H / 2 + 0.2, "scheduler pass:", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.6, ls=":"); ax.axvline(T, color=INK2, lw=0.6, ls=":")
    ax.set_xlim(-1, 122); ax.set_ylim(-0.55, 3.95); ax.set_yticks([]); ax.set_xticks(range(0, 121, 20))
    ax.set_xlabel(f"ms after the request arrives at the decode engine (the most common case: {t['n']} of {t['of']} requests; mean of all requests {r['total']:.0f} ms)", fontsize=9, color=INK2)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5); ax.spines["bottom"].set_color(INK2)
    ax.set_title(title, fontsize=11.5, weight="bold", color=INK, loc="left", pad=22)


runs = {t: run(t) for t in ("e033_off", "f033_lookup", "f033_promote", "f033_store")}
for t, r in runs.items():
    print(t, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k != "typical"})
    print("   most common case:", {k: ([round(x, 1) for x in v] if isinstance(v, list) else round(v, 1) if isinstance(v, float) else v) for k, v in r["typical"].items()})
# The lookup wait (JIT_LOOKUP_WAIT_MS=5, part 1: 43 -> 4 ms) is a setting of all runs drawn here, not a fix: it blocks the
# scheduler. "Before" is therefore f033_lookup, so that before and after differ in one thing. Stock is e033_off (printed).
for i, (tag, title) in enumerate((("f033_lookup", "Before the fixes: a request's wait on the decode engine, by component"),
                                  ("f033_promote", "After fix 1: the scheduler checks in each pass and schedules when it sees the load done"))):
    fig, ax = plt.subplots(figsize=(11, 3.5)); timeline(ax, runs[tag], title)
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
