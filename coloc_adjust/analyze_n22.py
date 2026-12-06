#!/usr/bin/env python3
"""Night of Nov 22/23: one table of the runs in results_n22/ (run_eval9.sh), every number against the engine alone on the same night.
  python analyze_n22.py [--dir results_n22] [--rates 0.5,1]
Per run and arrival rate (phases of that rate, first 10 s of a phase left out; means over the phases):
  decode   TPOT with the queue wait in it, (last token - request sent) / output tokens: mean and p90 over requests, against the baseline
  tenant   tokens/s; share of the time it computes; GB/s by its own table (tokens/s x MB per token of the shape used)
  counter  the device's GPU-memory bandwidth counter (NVML GPM, % of the nominal 1.78 TB/s -> GB/s x 17.8). Decode's own traffic is modelled from the
           baseline runs as  a x decode steps/s + b x tokens/s  (a step = token times closer than 3 ms; fitted over the 11 phases of each baseline);
           "counter beyond decode" = counter - that model with the run's own steps and tokens: the traffic the second task adds (its own, plus any
           change in what a decode step moves); board power and clock
  second task (synthetic): achieved GB/s or calls/s from its own log
  feedback runs: the budget the loop published (mean GB/s)
Writes <dir>/n22_summary.csv and n22_summary.md."""
import argparse, csv, glob, json, os, re
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); H = os.path.dirname(os.path.abspath(__file__))
ap.add_argument("--dir", default=os.path.join(H, "results_n22")); ap.add_argument("--rates", default="0.5,1"); ap.add_argument("--base", default="adjust_notenant")
args = ap.parse_args(); D = args.dir; RATES = [float(x) for x in args.rates.split(",")]; K = 17.8
SCHED = [(0, 1), (90, 2), (180, 3), (270, 1), (360, 4), (420, 0.5), (480, 2), (510, 3), (540, 2), (570, 1), (600, 1)]; END = 660; SKIP = 10
PH = [(ta, tb, v) for (ta, v), tb in zip(SCHED, [t for t, _ in SCHED[1:]] + [END])]
BPT = json.load(open(os.path.join(H, "results_prof", "bytes_per_token_prof.json")))
def t0_of(tag): return float(open(f"{D}/{tag}_t0.txt").read().split()[0])
def variant(tag): return "cb_vocab4096f" if tag.startswith(("both", "slo", "sstep")) else "vocab4096" if tag.startswith("v_") else "base" if tag.startswith(("c1_", "usual")) else None
def windows(rate): return [(a + SKIP, b) for a, b, r in PH if r == rate]
def tpot(tag):
    t0 = t0_of(tag); rows = []
    for l in open(f"{D}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["rid"].startswith("w") or not r["tok_t"] or r["status"] != 200 or r["error"]: continue
        rows.append((r["t_send"] - t0, (r["t_done"] - r["t_send"]) / max(1, r["n_out"]) * 1e3))
    return np.array(rows)
def stat_by_rate(R, q):
    f = (lambda v: float(np.mean(v))) if q == "mean" else (lambda v: float(np.percentile(v, q))); out = {}
    for rate in RATES:
        v = [f(R[(R[:, 0] >= a) & (R[:, 0] < b), 1]) for a, b in windows(rate) if ((R[:, 0] >= a) & (R[:, 0] < b)).sum() > 3]
        out[rate] = float(np.mean(v)) if v else float("nan")
    return out
def in_windows(t, rate):
    m = np.zeros(len(t), bool)
    for a, b in windows(rate): m |= (t >= a) & (t < b)
    return m
def gpm(tag):
    p = f"{D}/{tag}_gpm.csv"
    if not os.path.exists(p): return None
    g = pd.read_csv(p); g["t"] = (g.t0 + g.t1) / 2 - t0_of(tag); return g
def tenant(tag):
    p = f"{D}/{tag}_ft.csv"; v = variant(tag)
    if not os.path.exists(p) or v is None: return None
    f = pd.read_csv(p); f["t"] = f.ts - t0_of(tag); out = {}
    for rate in RATES:
        tok = dur = busy = gb = 0.0
        for a, b in windows(rate):
            s = f[(f.t >= a) & (f.t < b)]; dur += b - a
            if not len(s): continue
            tok += 4096 * len(s); busy += (s.dt_ms - s.sleep_ms.fillna(0) - s.slice_sleep_ms.fillna(0)).clip(lower=0).sum() / 1e3
            for c, n in s.cfg.value_counts().items(): gb += n * 4096 * BPT.get(v, {}).get(str(int(c)), float("nan")) / 1e3
        out[rate] = (tok / dur / 1e3, busy / dur, gb / dur)
    return out
def steps_toks(tag):
    t0 = t0_of(tag); toks = []
    for l in open(f"{D}/{tag}_load.jsonl"):
        r = json.loads(l)
        if r["tok_t"] and r["status"] == 200: toks += [t - t0 for t in r["tok_t"]]
    toks = np.sort(np.array(toks)); return toks[np.concatenate([[True], np.diff(toks) > 0.003])], toks
def phase_rows(tag):
    st, tk = steps_toks(tag); g = gpm(tag); out = []
    for a, b, r in PH:
        a += SKIP; w = (g.t >= a) & (g.t < b); out.append((r, ((st >= a) & (st < b)).sum() / (b - a), ((tk >= a) & (tk < b)).sum() / (b - a), K * float(g.bw_util[w].mean())))
    return out
tags = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{D}/*_t0.txt")); base = [t for t in tags if t.startswith(args.base) and not t.endswith("end2")]   # end2: the drift check at the very end, reported as a run
if not base: raise SystemExit("no baseline run yet")
Rb = np.concatenate([tpot(t) for t in base]) if len(base) == 1 else None
bm = {r: float(np.mean([stat_by_rate(tpot(t), "mean")[r] for t in base])) for r in RATES}; b90 = {r: float(np.mean([stat_by_rate(tpot(t), 90)[r] for t in base])) for r in RATES}
gb_base = {}
for r in RATES:
    v = [float(g.bw_util[in_windows(g.t.values, r)].mean()) for g in (gpm(t) for t in base) if g is not None]; gb_base[r] = float(np.mean(v)) if v else float("nan")
def step_times(tag):
    """(start time, ms to the next step, tokens in the step) of the ordinary decode steps (8-20 ms: no admission, no double step)"""
    st, tk = steps_toks(tag); size = np.diff(np.concatenate([np.searchsorted(tk, st), [len(tk)]])); d = np.diff(st) * 1e3; ok = (d > 8) & (d < 20)
    return st[:-1][ok], d[ok], size[:-1][ok]
_ref = {}
for t in base:
    _, d, b = step_times(t)
    for bb in np.unique(b): _ref.setdefault(int(bb), []).extend(d[b == bb].tolist())
STEP_REF = {b: float(np.median(v)) for b, v in _ref.items() if len(v) >= 200}
def step_slow(tag, rate):
    """decode's ordinary step time against the baseline's, per number of requests in the step, weighted by the number of steps; percent"""
    t, d, b = step_times(tag); m = in_windows(t, rate); num = den = 0
    for bb in np.unique(b[m]):
        k = m & (b == bb)
        if int(bb) in STEP_REF and k.sum() >= 30: num += k.sum() * (np.median(d[k]) / STEP_REF[int(bb)] - 1); den += k.sum()
    return 100 * num / den if den else float("nan")
pb = [x for t in base if gpm(t) is not None for x in phase_rows(t)]; COEF = np.linalg.lstsq(np.array([[x[1], x[2]] for x in pb]), np.array([x[3] for x in pb]), rcond=None)[0]
FIT_ERR = float(np.sqrt(np.mean([(x[3] - COEF[0] * x[1] - COEF[1] * x[2]) ** 2 for x in pb])))
rows = []
for tag in tags:
    R = tpot(tag); m, p = stat_by_rate(R, "mean"), stat_by_rate(R, 90); ten = tenant(tag); g = gpm(tag); row = dict(run=tag)
    ag = pd.read_csv(f"{D}/{tag}_aggr.csv") if os.path.exists(f"{D}/{tag}_aggr.csv") else None; ctl = None
    if tag.startswith(("slo", "sstep")) and os.path.exists(f"{D}/{tag}_controller.csv"):
        ctl = pd.read_csv(f"{D}/{tag}_controller.csv"); tc = ctl.columns[0]; ctl["t"] = ctl[tc] - t0_of(tag)
    for r in RATES:
        k = f"{r:g}"; row[f"step_{k}"] = step_slow(tag, r); row[f"tpot_avg_{k}"] = (m[r] / bm[r] - 1) * 100; row[f"tpot_p90_{k}"] = (p[r] / b90[r] - 1) * 100; row[f"tpot_ms_{k}"] = m[r]
        if ten: row[f"ten_ktok_{k}"], row[f"ten_busy_{k}"], row[f"ten_table_gbps_{k}"] = ten[r]
        if g is not None:
            w = in_windows(g.t.values, r); row[f"bw_util_{k}"] = float(g.bw_util[w].mean()); row[f"bw_gbps_{k}"] = K * row[f"bw_util_{k}"]; row[f"bw_extra_gbps_{k}"] = K * (row[f"bw_util_{k}"] - gb_base[r])
            ex = [x[3] - COEF[0] * x[1] - COEF[1] * x[2] for x in phase_rows(tag) if x[0] == r]; row[f"bw_beyond_{k}"] = float(np.mean(ex))
            row[f"power_w_{k}"] = float(g.power_w[w].mean()); row[f"clock_{k}"] = float(g.clock_mhz[w].mean()); row[f"throttled_{k}"] = float(((g.throttle[w].astype(int) & 4) != 0).mean())      # bit 4: clock held down by the power cap
        if ag is not None:
            t0 = t0_of(tag); w = in_windows(((ag.t0 + ag.t1) / 2 - t0).values, r); d = (ag.t1 - ag.t0)[w].sum()
            row[f"aggr_gbps_{k}"] = float(ag.bytes[w].sum() / d / 1e9) if d > 0 else float("nan"); row[f"aggr_kcalls_{k}"] = float(ag.calls[w].sum() / d / 1e3) if d > 0 else float("nan")
        if ctl is not None and "gbps" in ctl.columns:
            w = in_windows(ctl.t.values, r); row[f"budget_gbps_{k}"] = float(pd.to_numeric(ctl.gbps, errors="coerce")[w].mean())
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv(f"{D}/n22_summary.csv", index=False)
def f(v, s="{:+.1f}"): return "" if v is None or (isinstance(v, float) and np.isnan(v)) else s.format(v)
with open(f"{D}/n22_summary.md", "w") as o:
    o.write(f"# Runs of {os.path.basename(D)}, against the engine alone the same night ({', '.join(base)})\n\nBaseline TPOT (queue wait included), mean: " + " / ".join(f"{bm[r]:.2f}" for r in RATES) + " ms at " + " / ".join(f"{r:g}" for r in RATES) +
            " req/s; p90: " + " / ".join(f"{b90[r]:.2f}" for r in RATES) + f" ms. Decode's own traffic: {COEF[0]:.2f} GB per step + {COEF[1]:.3f} GB per token (rms error over the baseline phases {FIT_ERR:.1f} GB/s); bandwidth counter of the baseline: " + " / ".join(f"{gb_base[r]:.2f} % = {K * gb_base[r]:.0f} GB/s" for r in RATES) + ".\nEvery cell: value at " + " / ".join(f"{r:g}" for r in RATES) + " req/s.\n\n")
    o.write("| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r_ in rows:
        c = lambda key, s: " / ".join(f(r_.get(f"{key}_{r:g}"), s) for r in RATES)
        o.write(f"| {r_['run']} | {c('step', '{:+.1f} %')} | {c('tpot_avg', '{:+.1f} %')} | {c('tpot_p90', '{:+.1f} %')} | {c('ten_ktok', '{:.2f}')} | {c('ten_busy', '{:.0%}')} | {c('ten_table_gbps', '{:.1f}')} | {c('bw_beyond', '{:+.1f}')} | "
                f"{c('aggr_gbps', '{:.1f}')} ({c('aggr_kcalls', '{:.1f}')}) | {c('budget_gbps', '{:.1f}')} | {c('power_w', '{:.0f}')} | {c('clock', '{:.0f}')} | {c('throttled', '{:.0%}')} |\n")
print(open(f"{D}/n22_summary.md").read())
