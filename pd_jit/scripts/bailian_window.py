#!/usr/bin/env python
"""Cut a load out of a Qwen-Bailian trace: keep one session in --keep, and one window of --minutes.

Sessions are kept whole (a session = the chain of parent_chat_id; kept when its root chat_id % keep == residue),
so every kept session has its own arrival times, gaps and sizes unchanged; only fewer sessions are present.
The window is the one whose load is closest to the load of the trace after --search-from minutes (the first
half hour of the trace has too few later turns, because no session in it began before the trace), measured on
the kept sessions by five numbers: requests/s, input tokens/s, share of later turns, share of input tokens that
are a prefix already seen, and tokens of the requests in flight (with an assumed service time). A window whose
first and second half differ much in request rate is marked down.

The output keeps the trace's fields. Timestamps are moved so that the window starts at 0; the kept sessions'
requests from before the window are in the file with negative timestamps: they are the history a server would
have had (earlier turns and seen prefixes), not part of the load.
  bailian_window.py <trace.jsonl> <out.jsonl> [--keep 4] [--residue 0] [--minutes 30] [--search-from 30]
The trace file is downloaded data: run this with `python -I`."""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("out")
ap.add_argument("--keep", type=int, default=4); ap.add_argument("--residue", type=int, default=0)
ap.add_argument("--minutes", type=float, default=30.0); ap.add_argument("--search-from", type=float, default=30.0)
ap.add_argument("--start", type=float, default=-1.0, help="window start in minutes; default: choose")
ap.add_argument("--ms-per-token", type=float, default=20.0); ap.add_argument("--fixed-s", type=float, default=0.1); ap.add_argument("--block", type=int, default=16)
a = ap.parse_args()

rows = sorted((json.loads(l) for l in open(a.trace)), key=lambda r: r["timestamp"])
byid = {r["chat_id"]: r for r in rows}
for r in rows:                                          # rows are in time order, so a parent is rooted before its child
    p = byid.get(r["parent_chat_id"]); r["_root"] = p["_root"] if p is not None else r["chat_id"]
END = rows[-1]["timestamp"]; W = a.minutes * 60


def metrics(sample):
    """per-request arrays of a sample of sessions, with the seen-prefix tokens counted inside the sample"""
    t = np.array([r["timestamp"] for r in sample]); inp = np.array([r["input_length"] for r in sample]); out = np.array([r["output_length"] for r in sample])
    later = np.array([r["turn"] > 1 for r in sample]); seen = set(); hit = np.zeros(len(sample))
    for i, r in enumerate(sample):
        k = 0
        for h in r["hash_ids"]:
            if h in seen: k += 1
            else: break
        seen.update(r["hash_ids"]); hit[i] = min(k * a.block, inp[i])
    return t, inp, out, later, hit, t + a.fixed_s + out * a.ms_per_token / 1000


def load(m, lo, hi):
    """(requests/s, input tokens/s, later-turn share, seen-prefix share, mean tokens in flight) in [lo, hi)"""
    t, inp, out, later, hit, end = m; w = (t >= lo) & (t < hi)
    fl = np.mean([(inp + out)[(t <= g) & (end > g)].sum() for g in np.arange(lo, hi, 10.0)])
    return np.array([w.sum() / (hi - lo), inp[w].sum() / (hi - lo), later[w].mean(), hit[w].sum() / inp[w].sum(), fl])


NAMES = ["requests/s", "input tokens/s", "later turns", "seen prefix", "tokens in flight"]
print(f"{a.trace.split('/')[-1]}: {len(rows):,} requests, {END / 60:.0f} min. One session in {a.keep}; reference = minutes {a.search_from:g} to {END / 60:.0f}.")
for res in range(a.keep):
    ref = load(metrics([r for r in rows if r["_root"] % a.keep == res]), a.search_from * 60, END)
    print(f"   residue {res}: " + ", ".join(f"{n} {v:,.3g}" for n, v in zip(NAMES, ref)) + ("   <- used" if res == a.residue else ""))
sample = [r for r in rows if r["_root"] % a.keep == a.residue]; m = metrics(sample)
ref = load(m, a.search_from * 60, END)
cands = []
for s in np.arange(a.search_from, END / 60 - a.minutes + 1e-9, 1.0):
    lo = s * 60; v = load(m, lo, lo + W); h1 = load(m, lo, lo + W / 2)[0]; h2 = load(m, lo + W / 2, lo + W)[0]
    cands.append((float(np.abs(v / ref - 1).sum() + abs(h2 - h1) / v[0]), s, v, (h2 - h1) / v[0]))
cands.sort(key=lambda c: c[0])
print(f"\n{len(cands)} windows of {a.minutes:g} min; a window's score = sum of |value / reference - 1| over the five numbers + |second half - first half| of the request rate")
print(f"{'start min':>9} {'score':>6} | " + " | ".join(f"{n:>16}" for n in NAMES) + " | 2nd half vs 1st")
for sc, s, v, tr in cands[:5] + cands[-2:]:
    print(f"{s:9.0f} {sc:6.3f} | " + " | ".join(f"{x:9,.3g} {(x / r - 1) * 100:+5.1f}%" for x, r in zip(v, ref)) + f" | {tr * 100:+.1f}%")
start = cands[0][1] if a.start < 0 else a.start
lo = start * 60; t, inp, out, later, hit, end = m; w = (t >= lo) & (t < lo + W)
print(f"\nwindow: minutes {start:g} to {start + a.minutes:g} of the trace" + (" (chosen: lowest score)" if a.start < 0 else " (given)"))
sess = {r["_root"] for r, k in zip(sample, w) if k}; before = {r["_root"] for r in sample if r["timestamp"] < lo}
back = [lo - max(x["timestamp"] for x in sample if x["_root"] == s and x["timestamp"] < lo) for s in sess & before]
pc = lambda x, ps=(10, 50, 90, 99, 100): " / ".join(f"{np.percentile(x, p):,.0f}" for p in ps)
print(f"   requests {w.sum():,} ({w.sum() / W:.2f} /s) of {len(sess):,} sessions; later turns {later[w].sum():,} ({later[w].mean() * 100:.0f} %)")
print(f"   input tokens p10/p50/p90/p99/max {pc(inp[w])}; output {pc(out[w])}")
print(f"   later turns: input {pc(inp[w & later])}; of it a seen prefix {pc(hit[w & later])}; new {pc((inp - hit)[w & later])}")
print(f"   first requests: input {pc(inp[w & ~later])}; of it a seen prefix {pc(hit[w & ~later])}")
print(f"   sessions of the window that began before it: {len(sess & before):,} of {len(sess):,}; their last request before the window was (s ago) p10/p50/p90/max {pc(back, (10, 50, 90, 100))}")
keep = [r for r in sample if r["timestamp"] < lo + W]
with open(a.out, "w") as f:
    for r in keep:
        o = {k: v for k, v in r.items() if k != "_root"}; o["timestamp"] = round(r["timestamp"] - lo, 3); o["session"] = r["_root"]
        f.write(json.dumps(o) + "\n")
print(f"wrote {a.out}: {len(keep):,} rows, {sum(1 for r in keep if r['timestamp'] >= lo):,} in the window and {sum(1 for r in keep if r['timestamp'] < lo):,} history rows with negative timestamps")
