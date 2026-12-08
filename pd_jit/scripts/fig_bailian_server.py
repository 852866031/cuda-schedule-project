#!/usr/bin/env python
"""A Qwen-Bailian trace (alibaba-edu/qwen-bailian-usagetraces-anon) over its whole length, as the server saw it.
The trace gives, per request, the arrival time, the session it continues (parent_chat_id), input and output
token counts and one hash per 16-token block of the input. It does not give when a request ended.

  1  requests arriving per second: first requests of a session, and later turns
  2  input tokens arriving per second: a prefix already seen in the trace, and new tokens
  3  requests in flight, with an ASSUMED service time (--fixed-s + output tokens * --ms-per-token)
  4  KV the server would have in GPU memory, GiB at Qwen3-8B's bytes per token, every 16-token block counted
     once however many requests share it: in use by the requests in flight (same assumed service time), and
     held if a request's KV is kept at most 60 s / 480 s after it ends, or until the session's last request
     in the trace. When the next turn of a session arrives it takes over the blocks it shares with the turn before.
  fig_bailian_server.py <trace.jsonl> <out.png> [--ms-per-token 20] [--fixed-s 0.1] [--bin-s 60]
A file cut by bailian_window.py works too: rows with a negative timestamp are history (they set what the server
already holds and which prefixes are seen) and only time 0 onwards is drawn and counted.
The trace file is downloaded data: run this with `python -I`. Nothing here is measured on our machine."""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("out")
ap.add_argument("--ms-per-token", type=float, default=20.0); ap.add_argument("--fixed-s", type=float, default=0.1)
ap.add_argument("--bin-s", type=float, default=60.0); ap.add_argument("--grid-s", type=float, default=5.0)
ap.add_argument("--keep-s", default="60,480"); ap.add_argument("--bytes-per-token", type=int, default=147456); ap.add_argument("--block", type=int, default=16)
a = ap.parse_args()
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
GIB = a.bytes_per_token / 2**30; keeps = [float(k) for k in a.keep_s.split(",")] + [float("inf")]

rows = sorted((json.loads(l) for l in open(a.trace)), key=lambda r: r["timestamp"])
T = rows[-1]["timestamp"]; n = len(rows)
t = np.array([r["timestamp"] for r in rows]); inp = np.array([r["input_length"] for r in rows]); out = np.array([r["output_length"] for r in rows])
end = t + a.fixed_s + out * a.ms_per_token / 1000
byid = {r["chat_id"]: i for i, r in enumerate(rows)}
root = np.arange(n)                                  # session = chain of parent_chat_id; rows are in time order
for i, r in enumerate(rows):
    p = byid.get(r["parent_chat_id"])
    if p is not None: root[i] = root[p]
nxt = np.full(n, np.inf); last = {}                  # arrival of the session's next request
for i in range(n - 1, -1, -1):
    nxt[i] = last.get(root[i], np.inf); last[root[i]] = t[i]
later = np.array([r["turn"] > 1 for r in rows]); win = t >= 0
uniq = [np.unique(np.asarray(r["hash_ids"], dtype=np.int64)) for r in rows]
seen = set(); hit = np.zeros(n)
for i, r in enumerate(rows):                         # tokens of the leading blocks already seen in the trace
    k = 0
    for h in r["hash_ids"]:
        if h in seen: k += 1
        else: break
    seen.update(r["hash_ids"]); hit[i] = min(k * a.block, inp[i])
nblk = max(int(u.max()) for u in uniq if len(u)) + 1
grid = np.arange(min(t.min(), 0.0), T + a.grid_s, a.grid_s); gw = grid >= 0

def sweep(stop):
    """GiB on the grid when request i's blocks and output stay from t[i] to stop[i]; a block counts once"""
    ev = sorted([(t[i], 1, i) for i in range(n)] + [(stop[i], 0, i) for i in range(n)], key=lambda e: (e[0], e[1]))
    ref = np.zeros(nblk, dtype=np.int32); blocks = 0; outtok = 0; res = np.zeros_like(grid); g = 0
    for when, add, i in ev:
        while g < len(grid) and grid[g] < when: res[g] = (blocks * a.block + outtok) * GIB; g += 1
        u = uniq[i]
        if add: blocks += int((ref[u] == 0).sum()); ref[u] += 1; outtok += out[i]
        else: ref[u] -= 1; blocks -= int((ref[u] == 0).sum()); outtok -= out[i]
    res[g:] = (blocks * a.block + outtok) * GIB
    return res

use = sweep(end); held = []
for lim in keeps:
    stop = np.where(np.isfinite(nxt), np.minimum(nxt, end + lim), end + lim if np.isfinite(lim) else end)
    held.append(sweep(np.maximum(stop, np.minimum(end, nxt))))
flight = np.array([((t <= g) & (end > g)).sum() for g in grid])
use, held, flight, grid = use[gw], [h[gw] for h in held], flight[gw], grid[gw]      # history only sets the state at time 0

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(4, 1, figsize=(11, 13), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.3, 1.0, 3.0], "hspace": 0.3})
for x in ax:
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
cap = lambda x, s: x.set_title(s, loc="left", fontsize=9.5, color=INK)
edges = np.arange(0, T + a.bin_s, a.bin_s); w = a.bin_s / 60; left = edges[:-1] / 60
H = lambda sel, wt=None: np.histogram(t[sel], edges, weights=None if wt is None else wt[sel])[0] / a.bin_s
n = int(win.sum()); nsess = len(set(root[win])); hist = "" if win.all() else f"; {int((~win).sum()):,} earlier requests of these sessions set the state at time 0"

x = ax[0]; h1 = H(later); h0 = H(~later)
x.bar(left, h1, width=w, align="edge", color=BLUE, alpha=0.85, lw=0, label=f"later turns of a session ({(later & win).sum():,})")
x.bar(left, h0, width=w, align="edge", bottom=h1, color=INK2, alpha=0.55, lw=0, label=f"first requests of a session ({(~later & win).sum():,})")
x.set_ylabel("requests / s"); x.set_ylim(0, (h0 + h1).max() * 1.3); x.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
cap(x, f"Requests arriving, {a.bin_s:g} s bins: {n:,} requests in {T / 60:.0f} min ({n / T:.2f} /s), {nsess:,} sessions{hist}")

x = ax[1]; allr = win; hs = H(allr, hit) / 1000; hn = H(allr, inp - hit) / 1000
x.bar(left, hs, width=w, align="edge", color=AQUA, alpha=0.85, lw=0, label=f"a prefix already seen in the trace ({hit[win].sum() / inp[win].sum() * 100:.0f} %)")
x.bar(left, hn, width=w, align="edge", bottom=hs, color=ORANGE, alpha=0.8, lw=0, label=f"new tokens ({100 - hit[win].sum() / inp[win].sum() * 100:.0f} %)")
x.set_ylabel("thousand tokens / s"); x.set_ylim(0, (hs + hn).max() * 1.3); x.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
cap(x, f"Input tokens arriving, {a.bin_s:g} s bins ({inp[win].sum() / T:,.0f} tokens/s); per request: input median {np.median(inp[win]):,.0f}, "
       f"p90 {np.percentile(inp[win], 90):,.0f}, max {inp[win].max():,}; output median {np.median(out[win]):,.0f}")

x = ax[2]; x.plot(grid / 60, flight, color=INK2, lw=1.0); x.set_ylabel("requests"); x.set_ylim(0, None)
cap(x, f"Requests in flight, ASSUMING a request takes {a.fixed_s:g} s + {a.ms_per_token:g} ms per output token (the trace has no end times): "
       f"mean {flight.mean():.0f}, max {flight.max()}")

x = ax[3]; cols = [AQUA, ORANGE, INK2]
for h, lim, c in zip(held[::-1], keeps[::-1], cols[::-1]):
    lab = "held if KV is kept until the session's last request" if lim == float("inf") else f"held if KV is kept at most {lim:g} s after a request ends"
    x.plot(grid / 60, h, color=c, lw=1.3, label=f"{lab} (mean {h.mean():,.0f} GiB)")
x.plot(grid / 60, use, color=BLUE, lw=1.6, label=f"in use by the requests in flight, same assumed service time (mean {use.mean():,.0f} GiB)")
x.set_ylabel("KV in GPU memory (GiB at Qwen3-8B)"); x.set_ylim(0, max(h.max() for h in held) * 1.32)
x.set_xlabel("time since the start of the trace (min)" if win.all() else "time since the start of the window (min)"); x.set_xlim(0, T / 60); x.legend(loc="upper left", frameon=False, fontsize=9)
cap(x, f"KV of the contexts, each 16-token block counted once (computed from the trace; 10,000 tokens = {10000 * GIB:.2f} GiB)")
fig.savefig(a.out, dpi=150, bbox_inches="tight")
print(f"{n} requests, {nsess} sessions, {T / 60:.1f} min; in flight mean {flight.mean():.1f} max {flight.max()}; in use GiB mean {use.mean():.1f} max {use.max():.1f}; "
      "held " + ", ".join(f"{lim:g}s: mean {h.mean():.0f} max {h.max():.0f}" for h, lim in zip(held, keeps))
      + f"; in use if blocks were not shared: mean {np.mean([(inp[(t <= g) & (end > g)].sum() + out[(t <= g) & (end > g)].sum()) * GIB for g in grid[::12]]):.1f}")
print("wrote", a.out)
