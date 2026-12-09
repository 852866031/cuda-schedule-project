#!/usr/bin/env python
"""Where a request's time on decode goes before its first forward pass, from the time stamps written by
timed_lmc_connector.py (run_d15.sh copies them to results/d15/<tag>_timed_{scheduler,worker}.jsonl).

  d15_steps.py <tag> [--dir ../results/d15] [--from-s 90 --to-s 210]   (seconds after the first request; default = all)

Per request, the stages between these events (ms):
  arrive -> lookup_done     waiting for the LMCache lookup result (polls = scheduling attempts that found no result yet)
  lookup_done -> alloc      blocks allocated for the tokens to load (same scheduler step when there is something to load)
  alloc -> load_submit      until the worker hands the retrieve to the LMCache server (start of the next model step)
  load_submit -> load_done  until the worker reports it finished (end of a model step)
  load_done -> forward      until the scheduler gives the request tokens to compute
Requests with nothing to load go from lookup_done to forward directly. Also the length of a scheduler step."""
import argparse, json, glob
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--dir", default="../results/d15")
ap.add_argument("--from-s", type=float, default=None); ap.add_argument("--to-s", type=float, default=None)
a = ap.parse_args()
ev = []
for f in glob.glob(f"{a.dir}/{a.tag}_timed_*.jsonl"): ev += [json.loads(l) for l in open(f)]
ev.sort(key=lambda e: e["t"])
R = {}; steps = []
for e in ev:
    if e["ev"] == "step": steps.append(e); continue
    r = R.setdefault(e["req"], {"polls": 0})
    if e["ev"] == "lookup_poll": r["polls"] += 1; r.setdefault("first_poll", e["t"])
    else:
        r.setdefault(e["ev"], e["t"])
        for k in ("prompt", "max_tokens", "to_load", "local", "tokens"):
            if k in e and (e["ev"], k) not in r: r[(e["ev"], k)] = e[k]
R = [r for r in R.values() if "arrive" in r and "forward" in r]
t0 = min(r["arrive"] for r in R)
if a.from_s is not None: R = [r for r in R if a.from_s <= r["arrive"] - t0 < a.to_s]
st = np.array([s["t"] for s in steps]); busy = np.array([s["n"] for s in steps])
gaps = np.diff(st)[(busy[1:] > 0) & (busy[:-1] > 0)] * 1e3
f = lambda v: "n=0" if not len(v) else f"n={len(v):4d} mean {np.mean(v):6.1f} p50 {np.median(v):6.1f} p90 {np.percentile(v, 90):6.1f} max {np.max(v):6.1f}"
d = lambda rs, x, y: [(r[y] - r[x]) * 1e3 for r in rs if x in r and y in r]
print(f"{a.tag}: {len(R)} requests; scheduler step while requests run: {f(gaps)} ms")
load = [r for r in R if "alloc" in r]; noload = [r for r in R if "alloc" not in r]
for name, rs in (("requests that load from LMCache", load), ("requests with nothing to load", noload)):
    if not rs: continue
    print(f"  {name}: {len(rs)}; prompt tokens mean {np.mean([r[('arrive', 'prompt')] for r in rs]):.0f}, "
          f"held locally mean {np.mean([r.get(('lookup_done', 'local'), 0) for r in rs]):.0f}, to load mean {np.mean([r.get(('lookup_done', 'to_load'), 0) for r in rs]):.0f}, "
          f"computed in the first forward step mean {np.mean([r.get(('forward', 'tokens'), 0) for r in rs]):.0f}")
    print(f"    arrive -> forward          {f(d(rs, 'arrive', 'forward'))}")
    print(f"    arrive -> lookup_done      {f(d(rs, 'arrive', 'lookup_done'))}   polls without a result: mean {np.mean([r['polls'] for r in rs]):.2f}")
    if rs is load:
        print(f"    lookup_done -> alloc       {f(d(rs, 'lookup_done', 'alloc'))}")
        print(f"    alloc -> load_submit       {f(d(rs, 'alloc', 'load_submit'))}")
        print(f"    load_submit -> load_done   {f(d(rs, 'load_submit', 'load_done'))}")
        print(f"    load_done -> forward       {f(d(rs, 'load_done', 'forward'))}")
    else:
        print(f"    lookup_done -> forward     {f(d(rs, 'lookup_done', 'forward'))}")
