#!/usr/bin/env python
"""Work done per second by one process (bench_xfer.py --busy --busy-only) inside each phase of the copies of
another (bench_xfer.py), against the no-copy phases (D13).   xfer_join.py <work json> <copies json>"""
import json, statistics, sys
w = json.load(open(sys.argv[1])); t = w["busy_times"]; ph = json.load(open(sys.argv[2]))["phases"]
rate = lambda p: sum(p["t0"] + 0.5 <= x < p["t1"] - 0.5 for x in t) / (p["t1"] - p["t0"] - 1.0)
base = statistics.mean(rate(p) for p in ph if p["name"] == "none")
print(f"work: {w['busy_kind']}; no-copy phases: " + " ".join(f"{rate(p):.1f}" for p in ph if p["name"] == "none") + f" per s, mean {base:.1f}")
for p in ph:
    if p["name"] != "none":
        print(f"{p['name']:9s} copy {p['median']:7.2f} GiB/s   work {rate(p):7.1f} per s   {(rate(p) / base - 1) * 100:+6.1f} %")

if w.get("lat_down"):                              # roundtrip work: time of each small copy, by phase
    import bisect
    print("small copies, median / p99 in ms:   host->GPU          GPU->host")
    for p in ph:
        i, j = bisect.bisect_left(t, p["t0"] + 0.5), bisect.bisect_left(t, p["t1"] - 0.5)
        f = lambda v: f"{statistics.median(v) * 1e3:6.3f} / {statistics.quantiles(v, n=100)[98] * 1e3:6.3f}"
        print(f"{p['name']:9s} {j - i:7d} samples   {f(w['lat_down'][i:j])}   {f(w['lat_up'][i:j])}")
