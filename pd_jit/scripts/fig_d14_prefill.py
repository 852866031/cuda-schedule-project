#!/usr/bin/env python
"""D14, the prefill engine's side of the 1 prefill + 3 decode baseline on the public trace (Qwen-Bailian coder
load): how many requests wait on prefill, how long, and how much of its GPU memory for KV is in use.

  fig_d14_prefill.py <out.png> [--prefix ../results/d14/base] [--from-s 0 --to-s 1800] [--bin-s 20]

Nothing is simulated. Sources:
  <prefix>.jsonl     the client's request log: t_send (sent to prefill), t_prefill_done (prefill's answer).
  <prefix>_p0.csv    the sampler on the prefill engine, every 0.5 s: vLLM's gauges num_requests_running,
                     num_requests_waiting, kv_cache_usage_perc, the counters request_queue_time_seconds_sum/_count,
                     and the GPU's used memory (nvidia-smi).
  <prefix>_p0_metrics_after.txt   cache_config_info: the KV pool in tokens.

Panels, all over trace time (0 = end of the warm-up):
  1  requests sent to prefill per second, in bins of --bin-s.
  2  time to first token per request = sent to prefill -> prefill's answer (client log; the client's first token
     comes from prefill), one dot per request at the time it was sent. Requests over --ttft-s (default 0.3 s) are
     counted as compute bound: 0.3 s is two steps of the engine's 2,048-token budget at about 150 ms each, the
     step in flight when the request arrives and the request's own.
  3  GPU memory for KV on prefill: held = the pool vLLM allocated at start; in use = kv_cache_usage_perc x pool,
     mean and highest sample of the bin."""
import argparse, csv, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--prefix", default="../results/d14/base")
ap.add_argument("--from-s", type=float, default=0.0); ap.add_argument("--to-s", type=float, default=1800.0)
ap.add_argument("--bin-s", type=float, default=20.0); ap.add_argument("--bytes-per-token", type=int, default=147456)
ap.add_argument("--ttft-s", type=float, default=0.3); ap.add_argument("--step-tokens", type=int, default=2048)
a = ap.parse_args()
GIB = 2 ** 30; F, T, B = a.from_s, a.to_s, a.bin_s
INK, INK2, GRID, RED, BLUE, ORANGE, FILL = "#191919", "#666666", "#e6e6e6", "#c0392b", "#257de0", "#f47230", "#8aa4c8"

R = [r for r in map(json.loads, open(a.prefix + ".jsonl")) if not r.get("error") and r.get("t_prefill_done")]
T0 = float(np.median([r["t_sched"] - r["timestamp"] for r in R]))          # wall-clock time of trace time 0
sent = np.array([r["t_send"] for r in R]) - T0; pre = np.array([r["t_prefill_done"] - r["t_send"] for r in R]) * 1e3
own = np.array([r["prompt_tokens"] - (r.get("p_cached") or 0) for r in R])   # tokens prefill computes for the request
S = [s for s in csv.DictReader(open(a.prefix + "_p0.csv")) if s["num_requests_running"] != ""]
col = lambda k: np.array([float(s[k]) for s in S])
st = col("t") - T0
tokens = int(re.search(r'kv_cache_size_tokens="(\d+)"', open(a.prefix + "_p0_metrics_after.txt").read()).group(1))
pool = tokens * a.bytes_per_token / GIB
edges = np.arange(F, T + 1e-9, B); mid = (edges[:-1] + edges[1:]) / 2


def per_bin(t, v, f):
    return np.array([f(v[(t >= x) & (t < x + B)]) if ((t >= x) & (t < x + B)).any() else np.nan for x in edges[:-1]])


rate = np.histogram(sent, edges)[0] / B
QS, QC = col("request_queue_time_seconds_sum"), col("request_queue_time_seconds_count")
qs, qc = np.interp(edges, st, QS), np.interp(edges, st, QC)
queue_ms = np.where(np.diff(qc) > 0, np.diff(qs) / np.maximum(np.diff(qc), 1e-9) * 1e3, np.nan)
dn, ds, dt = np.diff(QC), np.diff(QS), st[1:]; iv = (dt >= F) & (dt < T) & (dn > 0)      # sample intervals with requests
iv_ms = ds[iv] / dn[iv] * 1e3; n_one = int((dn[iv] == 1).sum())
qtot = (np.interp(T, st, QS) - np.interp(F, st, QS)) / (np.interp(T, st, QC) - np.interp(F, st, QC)) * 1e3
use = col("kv_cache_usage_perc") * pool
use_mean, use_max = per_bin(st, use, np.mean), per_bin(st, use, np.max)
m = (st >= F) & (st < T); w = (sent >= F) & (sent < T)
gpu = col("gpu0_used")[m] / GIB

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(3, 1, figsize=(11, 9.6), sharex=True, gridspec_kw={"hspace": 0.36, "height_ratios": [0.8, 1.5, 1]})
for x in axs:
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
ttl = lambda x, s: x.set_title(s, loc="left", fontsize=10.5, color=INK, weight="bold")

x = axs[0]; x.step(mid, rate, where="mid", color=INK, lw=1.4); x.set_ylabel("requests /s"); x.set_ylim(0)
ttl(x, f"Requests sent to prefill: {w.sum():,} in {T - F:.0f} s, {w.sum() / (T - F):.2f} /s on average")

x = axs[1]; lim = a.ttft_s * 1e3; over = w & (pre > lim); under = w & ~(pre > lim)
x.plot(sent[under], pre[under] / 1e3, color=INK2, lw=0, marker=".", ms=4, alpha=0.45, label=f"within {a.ttft_s:g} s: {under.sum():,} requests")
x.plot(sent[over], pre[over] / 1e3, color=ORANGE, lw=0, marker=".", ms=5, alpha=0.8,
       label=f"over {a.ttft_s:g} s, counted as compute bound: {over.sum():,} requests ({over.sum() / w.sum() * 100:.0f} %)")
x.axhline(a.ttft_s, color=INK, lw=1.4, zorder=5); x.text(T + 8, a.ttft_s, f"{a.ttft_s:g} s", ha="left", va="center", fontsize=9.5, color=INK, weight="bold", clip_on=False)
x.set_ylabel("seconds"); x.set_ylim(0, pre[w].max() / 1e3 * 1.22); x.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
ttl(x, "Time to first token per request (sent to prefill \u2192 prefill's answer)")

x = axs[2]
x.axhline(pool, color=RED, lw=1.8); x.text(F + 6, pool - 0.5, f"held: the KV pool, {pool:.1f} GiB (allocated by vLLM at start)", color=RED, fontsize=9, va="top", weight="bold")
x.fill_between(mid, 0, use_mean, step="mid", color=FILL, alpha=0.55, lw=0, label=f"in use, mean of the bin (mean {use[m].mean():.2f} GiB)")
x.plot(mid, use_max, color=INK, lw=0, marker=".", ms=4, label=f"in use, highest sample of the bin (highest {use[m].max():.1f} GiB)")
x.set_ylabel("GiB"); x.set_ylim(0, pool * 1.12); x.legend(frameon=False, fontsize=9, ncol=2, loc="center left", bbox_to_anchor=(0.0, 0.62))
ttl(x, f"GPU memory for KV on prefill (whole GPU in use: {gpu.min():.1f} GiB of 40, constant)")
x.set_xlabel(f"trace time, s ({B:.0f} s bins)"); x.set_xlim(F, T)
fig.suptitle("D14, the prefill engine in the 1 prefill + 3 decode baseline, public trace (Qwen3-8B, A100 40 GB)", x=0.125, y=0.95, ha="left", fontsize=12, color=INK)
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("wrote", a.out)
many = over & (own > 2 * a.step_tokens)
print(f"requests {w.sum()}, TTFT ms mean {pre[w].mean():.0f} p50 {np.median(pre[w]):.0f} p90 {np.percentile(pre[w], 90):.0f}; over {lim:.0f} ms: {over.sum()} ({over.sum() / w.sum() * 100:.1f} %), "
      f"of which their own prompt needs more than two steps (> {2 * a.step_tokens} tokens to compute): {many.sum()}; queue mean {qtot:.0f} ms; "
      f"KV in use mean {use[m].mean():.2f} GiB max {use[m].max():.2f} of {pool:.2f}; GPU used {gpu.min():.2f}-{gpu.max():.2f} GiB")
