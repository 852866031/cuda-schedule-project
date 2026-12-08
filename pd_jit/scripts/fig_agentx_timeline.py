#!/usr/bin/env python
"""Timelines of single sessions of an AgentX trace build (SemiAnalysis cc-traces-weka), at the trace's own sizes.
One panel per session: every request as a bar from its start to start + api_time (the service time recorded in
the trace), as high as its input tokens; and the size of the main conversation's context between requests.
  fig_agentx_timeline.py <traces.jsonl> <out.png> --ids <id prefix>,<id prefix>,...
The trace file is downloaded data: run this with `python -I`. Nothing here is measured on our machine; the GiB
figures only convert tokens with Qwen3-8B's KV bytes per token."""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("traces"); ap.add_argument("out"); ap.add_argument("--ids", required=True)
ap.add_argument("--bytes-per-token", type=int, default=147456)
a = ap.parse_args()
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
GIB_PER_K = a.bytes_per_token * 1000 / 2**30
want = a.ids.split(","); recs = {}
for line in open(a.traces):
    head = line[:80]
    for w in want:
        if f'"id": "{w}' in head or f'"id":"{w}' in head: recs[w] = json.loads(line)
assert len(recs) == len(want), f"found {sorted(recs)}"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(len(want), 1, figsize=(11, 3.3 * len(want)), sharex=True, gridspec_kw={"hspace": 0.5})
xmax = 0.0
for x, w in zip(np.atleast_1d(ax), want):
    rec = recs[w]; bs = int(rec["block_size"]); seen = set()
    flat = []
    for r in rec["requests"]:
        if r["type"] == "subagent": flat += [(q["t"], q, False) for q in r["requests"]]
        else: flat.append((r["t"], r, True))
    flat.sort(key=lambda z: z[0]); new = []
    for t, r, m in flat:                                   # new tokens = input that is not a prefix seen earlier
        k = 0
        for h in r["hash_ids"]:
            if h in seen: k += 1
            else: break
        seen.update(r["hash_ids"]); new.append(r["in"] - min(k * bs, r["in"]))
    mains = [r for _, r, m in flat if m]; subs = [r for _, r, m in flat if not m]
    end = max(t + (r.get("api_time") or 0) for t, r, _ in flat); xmax = max(xmax, end / 60)
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
    bar = lambda rs, c, lab, al: x.bar([r["t"] / 60 for r in rs], [r["in"] / 1000 for r in rs], width=[max((r.get("api_time") or 0), 1.5) / 60 for r in rs],
                                       align="edge", color=c, alpha=al, lw=0, label=lab)
    if subs: bar(subs, ORANGE, "request inside a subagent (its own context)", 0.6)
    bar(mains, BLUE, "request of the main conversation", 0.85)
    ts = [r["t"] / 60 for r in mains] + [end / 60]; ys = [(r["in"] + r["out"]) / 1000 for r in mains]
    x.step(ts, ys + [ys[-1]], where="post", color=INK2, lw=1.1, label="main conversation's context (what stays if its KV is kept between requests)")
    api = np.array([r.get("api_time") or 0 for r in mains]); tok = np.array([r["in"] + r["out"] for r in mains], dtype=float)
    step = np.diff([r["t"] for r in mains] + [end]); gap = np.maximum(step - api, 0)[:-1]
    served = (tok * np.minimum(api, step)).sum() / (tok * step).sum()
    x.set_ylabel("input tokens (thousand)"); x.set_ylim(0, max(max(ys), max(r["in"] for _, r, _ in flat) / 1000) * 1.12)
    x.set_title(f"session {w[:8]}: {end / 60:.1f} min, {len(mains)} main requests" + (f" + {len(subs)} inside subagents" if subs else "")
                + f"; largest input {max(r['in'] for _, r, _ in flat):,} tokens ({max(r['in'] for _, r, _ in flat) / 1000 * GIB_PER_K:.1f} GiB of Qwen3-8B KV)\n"
                f"per request: new tokens median {np.median(new):,.0f}, output median {np.median([r['out'] for _, r, _ in flat]):,.0f}; gap between main requests "
                f"median {np.median(gap):.1f} s, max {gap.max():.0f} s\n"
                f"a main request is being served {api.sum() / end * 100:.0f} % of the time and {served * 100:.0f} % of the main context's token-seconds",
                loc="left", fontsize=9.5, color=INK)
    print(w[:8], f"{end / 60:.1f} min main {len(mains)} sub {len(subs)} served time {api.sum() / end * 100:.0f}% token-s {served * 100:.0f}% gap p50 {np.median(gap):.1f} new p50 {np.median(new):.0f}")
axs = np.atleast_1d(ax)
axs[-1].set_xlabel("time since the session's first request (min)"); axs[-1].set_xlim(0, xmax * 1.01)
h, l = max((x.get_legend_handles_labels() for x in axs), key=lambda z: len(z[0]))
fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.115, 0.925), frameon=False, fontsize=9, ncol=1, borderpad=0)
fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out)
