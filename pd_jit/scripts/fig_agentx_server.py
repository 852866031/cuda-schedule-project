#!/usr/bin/env python
"""What a server sees in a window of an AgentX trace build (SemiAnalysis cc-traces-weka), at the trace's sizes.

The trace has no common clock: every session starts at t = 0. A server's view therefore has to be built. Here
each of N sessions is put at a random time against the window, anywhere such that it overlaps the window (so a
session may begin or end inside it, and of a long session only a part is seen; --seed). This placement is our
assumption, not something recorded in the trace.

  1  requests arriving per second (main conversations and requests inside subagents)
  2  requests in flight (from a request's start to start + api_time, the service time recorded in the trace)
  3  KV of the contexts, in GiB at Qwen3-8B's bytes per token: in use by the requests in flight, and what the
     server holds if a context's KV is kept for at most 60 s / 480 s after its last request, or for as long as
     the conversation lasts. A context = the main conversation of a session, or one subagent.
  fig_agentx_server.py <traces.jsonl> <out.png> [--sessions 0=all] [--window-min 20] [--seed 0]
The trace file is downloaded data: run this with `python -I`. Requests of one conversation that overlap in time
are each counted with their whole context, although they share a prefix."""
import argparse, json, random
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("traces"); ap.add_argument("out"); ap.add_argument("--sessions", type=int, default=0)
ap.add_argument("--window-min", type=float, default=20.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bytes-per-token", type=int, default=147456); ap.add_argument("--bin-s", type=float, default=10.0)
ap.add_argument("--keep-s", default="60,480")
a = ap.parse_args()
BLUE, ORANGE, AQUA, VIOLET, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8e44ad", "#191919", "#666666", "#e6e6e6"
W = a.window_min * 60; GIB = a.bytes_per_token / 2**30; keeps = [float(k) for k in a.keep_s.split(",")] + [float("inf")]
rng = random.Random(a.seed)

sessions = []                                # per session: list of conversations, each a list of (t, api, tokens, is_main)
for line in open(a.traces):
    rec = json.loads(line); main = []; convs = []
    for r in rec["requests"]:
        if r["type"] == "subagent":
            convs.append(sorted((q["t"], q.get("api_time") or 0.0, q["in"] + q["out"], False) for q in r["requests"]))
        else: main.append((r["t"], r.get("api_time") or 0.0, r["in"] + r["out"], True))
    convs.append(sorted(main)); sessions.append([c for c in convs if c])
if a.sessions: sessions = rng.sample(sessions, a.sessions)

grid = np.arange(0, W, 1.0)
use = np.zeros_like(grid); held = [np.zeros_like(grid) for _ in keeps]; flight = np.zeros_like(grid)
arr = {True: [], False: []}; active = 0
for convs in sessions:
    end = max(t + d for c in convs for t, d, _, _ in c)
    tail = max(k for k in keeps if k != float("inf"))                 # a session that ended shortly before the window
    shift = -rng.uniform(-W, end + tail)     # still has KV kept; session time + shift = window time
    seen = False
    for c in convs:
        for i, (t, d, tok, m) in enumerate(c):
            s = t + shift; e = s + d; nxt = c[i + 1][0] + shift if i + 1 < len(c) else None
            if 0 <= s < W: arr[m].append(s); seen = True
            if e > 0 and s < W:
                k = (grid >= s) & (grid < e); use[k] += tok * GIB; flight[k] += 1
            for h, lim in zip(held, keeps):      # the context stays at most `lim` after the request, and only until the
                stop = e + lim if lim != float("inf") else e                      # conversation's next request replaces it
                if nxt is not None: stop = min(e + lim, nxt)
                stop = max(stop, e)
                if stop > 0 and s < W: h[(grid >= s) & (grid < stop)] += tok * GIB
    active += seen

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.1, 3.0], "hspace": 0.28})
for x in ax:
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
cap = lambda x, t: x.set_title(t, loc="left", fontsize=9.5, color=INK)
mins = grid / 60

x = ax[0]; edges = np.arange(0, W + a.bin_s, a.bin_s)
hm = np.histogram(arr[True], edges)[0] / a.bin_s; hs = np.histogram(arr[False], edges)[0] / a.bin_s
x.bar(edges[:-1] / 60, hm, width=a.bin_s / 60, align="edge", color=BLUE, alpha=0.85, lw=0, label=f"main conversations ({len(arr[True]):,})")
x.bar(edges[:-1] / 60, hs, width=a.bin_s / 60, align="edge", bottom=hm, color=ORANGE, alpha=0.7, lw=0, label=f"inside subagents ({len(arr[False]):,})")
x.set_ylabel("requests / s"); x.set_ylim(0, (hm + hs).max() * 1.35); x.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
n = len(arr[True]) + len(arr[False])
cap(x, f"Requests arriving at the server, {a.bin_s:g} s bins: {n:,} requests in {a.window_min:g} min ({n / W:.2f} /s) from {len(sessions)} sessions, "
       f"{active} of them with a request in the window")

x = ax[1]; x.plot(mins, flight, color=INK2, lw=1.2); x.set_ylabel("requests"); x.set_ylim(0, None)
cap(x, f"Requests in flight (mean {flight.mean():.1f}, max {flight.max():.0f})")

x = ax[2]; cols = [AQUA, ORANGE, INK2]
for h, lim, c in zip(held[::-1], keeps[::-1], cols[::-1]):
    lab = "held if KV is kept as long as the conversation lasts" if lim == float("inf") else f"held if KV is kept at most {lim:g} s after a request"
    x.plot(mins, h, color=c, lw=1.4, label=f"{lab} (mean {h.mean():,.0f} GiB)")
x.plot(mins, use, color=BLUE, lw=1.8, label=f"in use by the requests in flight (mean {use.mean():,.0f} GiB)")
x.set_ylabel("KV of the contexts (GiB at Qwen3-8B)"); x.set_ylim(0, held[-1].max() * 1.3); x.set_xlabel("time in the window (min)"); x.set_xlim(0, a.window_min)
x.legend(loc="upper left", frameon=False, fontsize=9)
cap(x, "KV of the contexts at the trace's own sizes (computed from token counts; 100,000 tokens = "
       f"{100000 * GIB:.1f} GiB)")
fig.savefig(a.out, dpi=150, bbox_inches="tight")
print(f"sessions {len(sessions)} (active in window {active}); requests {n} = {n / W:.2f}/s; in flight mean {flight.mean():.1f} max {flight.max():.0f}; "
      f"in use GiB mean {use.mean():.0f} max {use.max():.0f}; held " + ", ".join(f"{lim:g}s: {h.mean():.0f}" for h, lim in zip(held, keeps)))
print("wrote", a.out)
