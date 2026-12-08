#!/usr/bin/env python
"""Cut a loadgen run into time windows and print, per window: requests sent per second, TTFT, the time
until prefill's response, the gap from prefill's response to the first token, TPOT with queue wait,
decode-only time per token (first token to last), and from the sampler CSVs the mean number of running
and waiting requests on D (and on P when a second CSV is given) and D's KV memory in use.
A request is put in the window in which it was sent (a failed row with no send time: when prefill answered).
  windows.py <run.jsonl> <sampler_d.csv> [window_s=30] [sampler_p.csv]"""
import csv, json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
W = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
for r in rows: r["_t"] = r["t_send"] or r["t_prefill_done"] or r["t_last"]
rows = [r for r in rows if r["_t"]]
t0 = min(r["_t"] for r in rows)
def f(x):
    try: return float(x)
    except Exception: return float("nan")
def load(path):
    s = list(csv.DictReader(open(path)))
    col = lambda k: np.array([f(x.get(k)) for x in s])
    return col("t") - t0, col("num_requests_running"), col("num_requests_waiting"), col("kvc_used") / 2**30
st, run, wait, kvu = load(sys.argv[2])
P = load(sys.argv[4]) if len(sys.argv) > 4 else None
def mean(a, m): return float(np.nanmean(a[m])) if m.any() and not np.all(np.isnan(a[m])) else float("nan")
def p(x, q): return float(np.percentile(x, q)) if len(x) else float("nan")
hdr = f"{'window':>11} {'req/s':>6} {'n':>4} {'err':>3} {'TTFT p50':>9} {'p90':>7} {'pref p50':>8} {'p90':>7} {'gap p50':>8} {'p90':>7} {'TPOT+q p50':>10} {'p90':>7} {'dec/tok':>8} {'D run':>5} {'D wait':>6} {'KV GiB':>7}"
if P: hdr += f" {'P run':>5} {'P wait':>6}"
print(hdr)
t = 0.0; tend = max(r["_t"] for r in rows) - t0
while t <= tend:
    w = [r for r in rows if t <= r["_t"] - t0 < t + W]
    ok = [r for r in w if not r["error"] and r["t_first"]]
    m = (st >= t) & (st < t + W)
    ttft = [r["t_first"] - r["t_send"] for r in ok]
    pref = [r["t_prefill_done"] - r["t_send"] for r in ok if r["t_prefill_done"]]
    gap = [r["t_first"] - r["t_prefill_done"] for r in ok if r["t_prefill_done"]]
    tpot = [(r["t_last"] - r["t_send"]) / r["n_out"] for r in ok if r["n_out"]]
    dec = [(r["t_last"] - r["t_first"]) / max(r["n_out"] - 1, 1) for r in ok if r["n_out"]]
    line = (f"{t:5.0f}-{t+W:<5.0f} {len(w)/W:6.2f} {len(w):4d} {len(w)-len(ok):3d} {p(ttft,50):9.2f} {p(ttft,90):7.2f} "
            f"{p(pref,50):8.2f} {p(pref,90):7.2f} {p(gap,50):8.2f} {p(gap,90):7.2f} {p(tpot,50)*1000:10.1f} {p(tpot,90)*1000:7.1f} "
            f"{p(dec,50)*1000:8.1f} {mean(run,m):5.1f} {mean(wait,m):6.1f} {mean(kvu,m):7.2f}")
    if P:
        mp = (P[0] >= t) & (P[0] < t + W)
        line += f" {mean(P[1],mp):5.1f} {mean(P[2],mp):6.1f}"
    print(line)
    t += W
