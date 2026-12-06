#!/usr/bin/env python
"""Logs the device-wide NVML GPM counters (GPU-memory bandwidth, SM use, power, clock) of one GPU to a CSV while something else runs.
  CUDA_VISIBLE_DEVICES=0 python gpm_log.py --out results_n22/<tag>_gpm.csv --duration 860 [--period 0.25]
Uses the Gpm sampler of bw_aggr.py; one row per period: t0,t1,bw_util,sm_util,sm_occ,tensor_util,power_w,clock_mhz,throttle."""
import argparse, signal, time
from bw_aggr import Gpm
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--duration", type=float, default=900); ap.add_argument("--period", type=float, default=0.25)
a = ap.parse_args(); g = Gpm(a.period, a.out); stop = {"f": False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(f=True)); t0 = time.time()
while not stop["f"] and time.time() - t0 < a.duration: time.sleep(0.2)
g.stop = True; time.sleep(a.period + 0.1)
