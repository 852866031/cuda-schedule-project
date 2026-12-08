#!/usr/bin/env python
"""Host RAM -> GPU memory to several GPUs at the same time (D13 addition). One pinned 2 GiB buffer per GPU;
each round starts one copy per GPU and waits for all of them. Total GiB/s = GPUs * 2 GiB / round time.
  bench_xfer_multi.py --sets "1;0,1;0,2;0,1,2,3" --secs 10 --out results/x.json"""
import argparse, json, statistics, time
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--sets", default="1;0,1;0,2;0,1,2,3"); ap.add_argument("--secs", type=float, default=10)
ap.add_argument("--gib", type=float, default=2.0); ap.add_argument("--out", required=True)
a = ap.parse_args()
S = int(a.gib * (1 << 30)); sets = [[int(x) for x in s.split(",")] for s in a.sets.split(";")]
gpus = sorted({g for s in sets for g in s})
src = {g: torch.empty(S, dtype=torch.uint8).pin_memory() for g in gpus}
dst = {g: torch.empty(S, dtype=torch.uint8, device=f"cuda:{g}") for g in gpus}
for g in gpus: src[g].fill_(g + 1); dst[g].fill_(0); torch.cuda.synchronize(g)
res = {"when": time.strftime("%F %T"), "args": vars(a), "sets": []}
for s in sets:
    tot, t_end = [], time.time() + a.secs
    while time.time() < t_end:
        t = time.perf_counter()
        for g in s: dst[g].copy_(src[g], non_blocking=True)
        for g in s: torch.cuda.synchronize(g)
        tot.append(len(s) * a.gib / (time.perf_counter() - t))
    r = {"gpus": s, "rounds": len(tot), "total_gib_per_s": round(statistics.median(tot), 2),
         "per_gpu": round(statistics.median(tot) / len(s), 2), "min": round(min(tot), 2), "max": round(max(tot), 2)}
    res["sets"].append(r); print(r, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
