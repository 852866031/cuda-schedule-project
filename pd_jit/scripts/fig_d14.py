#!/usr/bin/env python
"""D14: the measured baseline on 1 prefill + 3 decode engines (Qwen-Bailian coder load, LMCache multiprocess
connector) and, simulated from its request log, what just-in-time loading would hold. Same model as sim_jit.py
and the same panels as fig_sim_jit.py, with the three decode engines added up and then shown one by one.

  fig_d14.py <run.jsonl> <out.png> [--sampler-prefix results/d14/base] [--from-s 0 --to-s 1800]

  1  the load: requests sent per second, with and without earlier KV.
  2  decode GPU memory for KV, the three engines added: held by the baseline (the three KV pools, allocated by
     vLLM at start); in use by the requests being decoded (from the request log); the same read from vLLM's own
     gauge (kv_cache_usage_perc x pool); "JIT simulated" at each link speed = in use + the earlier KV, loaded
     from the moment the turn reaches prefill. Each engine's pool is a hard limit for its lines.
  3-5 the same for each decode engine.
  6  JIT simulated minus in use, the three engines added.
  7  every turn whose load would be longer than the time prefill took for it, and by how much, with the count.
Earlier KV of a turn = the part of its prompt's seen prefix (the longest prefix that an earlier replayed request
already had) that prefill reported as cached, i.e. KV that really existed when the turn arrived, rounded down to
whole 256-token chunks (what LMCache stores); under one chunk no early load is simulated. A seen prefix that had
been evicted from the host-RAM pool, or was not stored yet, was computed again by prefill and is not earlier KV.
Time 0 is trace time 0 (the end of the warm-up). Requests of the warm-up that are still decoding are counted."""
import argparse, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_jit import GIB, limit_line, lines, load_s

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--sampler-prefix", default="")
ap.add_argument("--links", default="11.5,23,46")
ap.add_argument("--names", help="one name per link, separated by ;",
                default="PCIe 3.0 (11.5 GiB/s, measured here);PCIe 4.0 (23 GiB/s, assumed: 2x);PCIe 5.0 (46 GiB/s, assumed: 4x)")
ap.add_argument("--pool-gib", type=float, default=20.0); ap.add_argument("--bytes-per-token", type=int, default=147456)
ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--decodes", type=int, default=3)
ap.add_argument("--from-s", type=float, default=0.0); ap.add_argument("--to-s", type=float, default=1800.0)
ap.add_argument("--bin-s", type=float, default=20.0); ap.add_argument("--dt", type=float, default=0.1)
ap.add_argument("--summary", default="", help="write the numbers as JSON here")
# load time of a turn's earlier KV = fixed + GiB * (1/link + other). Defaults: D5's fit (34 ms, 15 ms per GiB besides
# the copy), measured on an idle engine. --fixed-ms 0 --other-s-per-gib 0 = an ideal load: the copy at the link's speed only.
ap.add_argument("--fixed-ms", type=float, default=34.0); ap.add_argument("--other-s-per-gib", type=float, default=0.015)
# --limit draws the memory limit just-in-time loading would set for each decode engine (sim_jit.limit_line)
ap.add_argument("--limit", action="store_true"); ap.add_argument("--limit-margin", type=float, default=0.15)
ap.add_argument("--limit-hold-s", type=float, default=3.0)
# --no-link-lines: the memory panels do not draw one "JIT simulated" line per link speed (they lie on top of each other
# and on "in use"); the KV that is loaded and waits is drawn as one line. The link speed then appears only in the last panel.
ap.add_argument("--no-link-lines", action="store_true")
ap.add_argument("--note", default="", help="text added to the figure's first caption, e.g. the load-time assumption")
a = ap.parse_args()
BLUE, ORANGE, AQUA, VIOLET, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8e44ad", "#191919", "#666666", "#e6e6e6"
RED = "#c0392b"
COL = [ORANGE, AQUA, VIOLET]; LS = ["-", (0, (4, 2)), (0, (1, 2))]; LW = [2.2, 1.4, 1.4]
links = [float(x) for x in a.links.split(",")]; names = a.names.split(";"); short = [n.split(" (")[0] for n in names]
BPT = a.bytes_per_token / GIB; ND = a.decodes; F, T = a.from_s, a.to_s

allrows = [json.loads(l) for l in open(a.run)]
T0 = allrows[0]["t_sched"] - allrows[0]["timestamp"]
failed = [r for r in allrows if r.get("error") or not r.get("t_first") or not r.get("t_last")]
rows = [r for r in allrows if r not in failed]
for r in rows:
    r["trace_earlier"] = r["earlier_tokens"]
    r["earlier_tokens"] = min(r["earlier_tokens"], r.get("p_cached") or 0) // a.chunk * a.chunk
win = [r for r in rows if F <= r["timestamp"] < T]               # the measured requests
grid = np.arange(F - 5, T + a.dt, a.dt); gm = grid >= F
k = int(round(1 / a.dt)); sec = lambda y: y[gm][: gm.sum() // k * k].reshape(-1, k).mean(axis=1); ts = sec(grid)

use = []; jit = [[] for _ in links]; waits = [[] for _ in links]; need = []; lim = []
for d in range(ND):
    q = [r for r in rows if r["decode"] == d and r["t_last"] - T0 > F - 5 and r["t_send"] - T0 < T]
    if a.limit:
        n_, l_ = limit_line(q, grid, T0, BPT, a.pool_gib, a.limit_margin, a.limit_hold_s); need.append(n_); lim.append(l_)
    for i, link in enumerate(links):
        w = []; u, e = lines(q, grid, T0, link, BPT, a.fixed_ms, a.other_s_per_gib, pool=a.pool_gib, waits=w)
        jit[i].append(e); waits[i] += [x for x in w if F <= x[0] - T0 < T]
    use.append(u)
samp = []                                                          # vLLM's gauge per decode engine, on ts
for d in range(ND):
    p = f"{a.sampler_prefix}_d{d + 1}.csv"
    if not (a.sampler_prefix and os.path.exists(p)): samp = []; break
    s = [x for x in csv.DictReader(open(p)) if x["kv_cache_usage_perc"] not in ("", None)]
    st = np.array([float(x["t"]) for x in s]) - T0
    samp.append((np.interp(ts, st, np.array([float(x["kv_cache_usage_perc"]) for x in s]) * a.pool_gib),
                 np.interp(ts, st, np.array([float(x["num_requests_waiting"] or 0) for x in s])),
                 np.interp(ts, st, np.array([float(x["num_requests_running"] or 0) for x in s]))))

later = [r for r in win if r["earlier_tokens"]]
lead = np.array([(r["t_prefill_done"] - r["t_send"]) * 1000 for r in later])
lt = np.array([r["t_send"] - T0 for r in later])
LOAD = lambda r, link: load_s(r, link, BPT, a.fixed_ms, a.other_s_per_gib)[0] * 1000
late = [np.array([LOAD(r, link) for r in later]) - lead for link in links]

# ---- numbers
S = {"load_fixed_ms": a.fixed_ms, "load_other_s_per_gib": a.other_s_per_gib, "requests_sent": len([r for r in allrows if F <= r["timestamp"] < T]), "failed": len([r for r in failed if F <= r["timestamp"] < T]),
     "measured": len(win), "with_earlier_kv": len(later), "pool_gib_total": a.pool_gib * ND}
pt = sum(r["prompt_tokens"] for r in win)
S["decode_cached_share"] = sum(r["d_cached"] or 0 for r in win) / pt
S["prefill_cached_share"] = sum(r["p_cached"] or 0 for r in win) / pt
te = sum(r["trace_earlier"] for r in win)
S["trace_seen_prefix_share"] = te / pt
S["turns_seen_prefix_ge_chunk"] = sum(r["trace_earlier"] >= a.chunk for r in win)
S["turns_seen_prefix_ge_chunk_reused_under_90pct"] = sum(r["trace_earlier"] >= a.chunk and (r["p_cached"] or 0) < 0.9 * (r["trace_earlier"] // a.chunk * a.chunk) for r in win)
S["prefill_reused_of_seen_prefix"] = sum(min(r["p_cached"] or 0, r["trace_earlier"]) for r in win) / te
q = lambda x, p: float(np.percentile(x, p)) if len(x) else 0.0
S["prefill_ms"] = [q([(r["t_prefill_done"] - r["t_send"]) * 1000 for r in win], p) for p in (50, 90, 99)]
S["prefill_answer_to_first_token_ms"] = [q([(r["t_first"] - r["t_prefill_done"]) * 1000 for r in win], p) for p in (50, 90, 99)]
S["send_delay_after_trace_time_s"] = [q([r["t_send"] - r["t_sched"] for r in win], p) for p in (50, 90, 99)]
S["decode_ms_per_token"] = q([(r["t_last"] - r["t_first"]) / (r["n_out"] - 1) * 1000 for r in win if r["n_out"] > 50], 50)
S["lead_ms_later"] = [q(lead, p) for p in (10, 50, 90)]
S["earlier_gib_later"] = [q([r["earlier_tokens"] * BPT for r in later], p) for p in (10, 50, 90)]
S["per_decode"] = []
for d in range(ND):
    e = {"requests": sum(r["decode"] == d for r in win), "in_use_mean": float(sec(use[d]).mean()), "in_use_p95": q(sec(use[d]), 95),
         "in_use_max": float(use[d][gm].max()), "at_pool_share_of_time": float((use[d][gm] >= a.pool_gib - 1e-6).mean())}
    for i, n in enumerate(short): e[f"jit_mean {n}"] = float(sec(jit[i][d]).mean()); e[f"jit_max {n}"] = float(jit[i][d][gm].max())
    if samp: e.update(gauge_mean=float(samp[d][0].mean()), gauge_max=float(samp[d][0].max()), waiting_share_of_time=float((samp[d][1] > 0).mean()),
                      waiting_max=float(samp[d][1].max()), running_mean=float(samp[d][2].mean()))
    if a.limit:
        l_ = lim[d][gm]; dl = np.diff(l_)
        e.update(need_mean=float(need[d][gm].mean()), limit_mean=float(l_.mean()), limit_max=float(l_.max()), limit_min=float(l_.min()),
                 limit_at_pool_share_of_time=float((l_ >= a.pool_gib - 1e-6).mean()),
                 limit_raised_gib_per_min=float(dl[dl > 0].sum() / ((T - F) / 60)), limit_lowered_gib_per_min=float(-dl[dl < 0].sum() / ((T - F) / 60)))
    S["per_decode"].append(e)
S["in_use_sum_mean"] = sum(e["in_use_mean"] for e in S["per_decode"])
S["in_use_sum_max"] = float(sum(use)[gm].max())
if samp: S["gauge_sum_mean"] = sum(e["gauge_mean"] for e in S["per_decode"])
if a.limit:
    S["limit"] = {"margin": a.limit_margin, "hold_s": a.limit_hold_s, "sum_mean": sum(e["limit_mean"] for e in S["per_decode"]),
                  "sum_max": float(sum(lim)[gm].max()), "need_sum_mean": sum(e["need_mean"] for e in S["per_decode"]),
                  "not_held_mean": S["pool_gib_total"] - sum(e["limit_mean"] for e in S["per_decode"]),
                  "raised_gib_per_min": sum(e["limit_raised_gib_per_min"] for e in S["per_decode"])}
S["links"] = []
for i, n in enumerate(names):
    lm = late[i] > 0; w = waits[i]; held = [x[1] for x in w if x[1]]
    S["links"].append({"name": n, "jit_sum_mean": float(sum(sec(j).mean() for j in jit[i])), "jit_sum_max": float(sum(jit[i])[gm].max()),
                       "extra_mean": float(sum(sec(j).mean() for j in jit[i]) - S["in_use_sum_mean"]),
                       "load_ms_p50_p90": [q([LOAD(r, links[i]) for r in later], p) for p in (50, 90)],
                       "late": int(lm.sum()), "late_share": float(lm.mean()) if len(lm) else 0.0,
                       "late_by_ms_p50_p90_max": [q(late[i][lm], 50), q(late[i][lm], 90), float(late[i].max()) if len(lm) else 0.0],
                       "early_loads": len(w), "waited_for_room": len(held), "waited_ms_p50": q(held, 50) * 1000,
                       "not_loaded_early": sum(x[1] is None for x in w)})
print(json.dumps(S, indent=1))
if a.summary: json.dump(S, open(a.summary, "w"), indent=1)

# ---- figure
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig = plt.figure(figsize=(11, 19))
gs = fig.add_gridspec(8, 1, height_ratios=[1.4, 3.2, 1.5, 1.5, 1.5, 1.3, 0.25, 1.8], hspace=0.52 if a.limit else 0.38)
ax = [fig.add_subplot(gs[0])]; ax += [fig.add_subplot(gs[i], sharex=ax[0]) for i in (1, 2, 3, 4, 5, 7)]
for x in ax[:-1]: plt.setp(x.get_xticklabels(), visible=False)
for x in ax:
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
cap = lambda x, t, **kw: x.set_title(t, loc="left", fontsize=9.5, color=INK, **kw)

x = ax[0]
edges = np.arange(F, T + a.bin_s, a.bin_s); mid = (edges[:-1] + edges[1:]) / 2
h1 = np.histogram([r["timestamp"] for r in win if r["earlier_tokens"]], edges)[0] / a.bin_s
h0 = np.histogram([r["timestamp"] for r in win if not r["earlier_tokens"]], edges)[0] / a.bin_s
x.bar(mid, h1, a.bin_s * 0.9, color=BLUE, label="with earlier KV (a seen prefix of at least 256 tokens that prefill reused)")
x.bar(mid, h0, a.bin_s * 0.9, bottom=h1, color="#b9d6f5", label="without")
x.set_ylabel("requests / s"); x.set_ylim(0, (h0 + h1).max() * 1.35); x.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
cap(x, f"The load: Qwen-Bailian coder trace, one session in four, minutes 52-82. {len(win)} requests "
       f"({len(win) / (T - F):.2f} /s), {len(later)} with earlier KV. {a.bin_s:g}-s bins."
       + (f"\nSimulated load time of a turn's earlier KV: {a.note}" if a.note else ""))

LIMLAB = (f"just-in-time just-enough limit (simulated): predicted need\n"
          f"+ {a.limit_margin * 100:g} %, raised at once, lowered after {a.limit_hold_s:g} s")
def panel(x, u, js, g, pool, title, legend, lm=None):
    x.axhline(pool, color=INK, lw=1.6, label="held by the baseline (vLLM's KV pool, allocated at start)")
    if lm is not None: x.plot(ts, sec(lm), color=RED, lw=1.5, label=LIMLAB)
    x.fill_between(ts, 0, sec(u), color=BLUE, alpha=0.18, lw=0)
    x.plot(ts, sec(u), color=BLUE, lw=1.3, label="in use by the requests being decoded (from the request log)")
    if g is not None: x.plot(ts, g, color=INK2, lw=0.8, alpha=0.9, label="in use, read from vLLM's gauge (kv_cache_usage_perc x pool)")
    for i in range(0 if a.no_link_lines else len(links)):
        x.plot(ts, sec(js[i]), color=COL[i], lw=LW[i], ls=LS[i], label=f"JIT simulated, {names[i]}")
    x.set_ylim(0, pool * 1.22); x.set_ylabel("GiB"); cap(x, title)
    if legend: x.legend(frameon=False, fontsize=8.2, ncol=2, loc="upper left", bbox_to_anchor=(0, 0.985))

tot = S["pool_gib_total"]
panel(ax[1], sum(use), [sum(j) for j in jit], sum(s[0] for s in samp) if samp else None, tot,
      f"Decode GPU memory for KV, three decode engines added. Baseline holds {tot:g} GiB; in use mean {S['in_use_sum_mean']:.1f}"
      + (" GiB" if a.no_link_lines else f"; JIT simulated mean {S['links'][0]['jit_sum_mean']:.1f} GiB ({short[0]})")
      + (f"\nJust-in-time just-enough limit (simulated) mean {S['limit']['sum_mean']:.1f} GiB: {S['limit']['not_held_mean']:.1f} of the {tot:g} GiB are not held on average."
         "\nPredicted need = KV being decoded + the whole prompt KV of each request from the moment it reaches prefill." if a.limit else ""),
      True, sum(lim) if a.limit else None)
ax[1].set_ylim(0, tot * ((1.5 if a.no_link_lines else 1.75) if a.limit else 1.42))
for d in range(ND):
    e = S["per_decode"][d]
    panel(ax[2 + d], use[d], [j[d] for j in jit], samp[d][0] if samp else None, a.pool_gib,
          f"Decode {d} (sessions mod 3 = {d}, GPU {d + 1}): {e['requests']} requests; in use mean {e['in_use_mean']:.1f} GiB, "
          f"max {e['in_use_max']:.1f} GiB; at the {a.pool_gib:g} GiB pool {e['at_pool_share_of_time'] * 100:.1f} % of the time"
          + (f"; limit mean {e['limit_mean']:.1f} GiB" if a.limit else ""), False, lim[d] if a.limit else None)

x = ax[5]
if a.no_link_lines:
    xm = [l["extra_mean"] for l in S["links"]]
    x.plot(ts, sec(sum(jit[0]) - sum(use)), color="#1f5fae", lw=1.2)
    x.set_ylabel("GiB")
    cap(x, f"Simulated: KV loaded ahead and waiting, the three engines added: mean {xm[0]:.2f} GiB ({min(xm):.2f}-{max(xm):.2f} GiB at the three link speeds)\n"
           "= earlier KV already loaded into decode's GPU memory whose request has not started decoding yet (loading starts when the turn is sent to prefill)")
else:
    for i in range(len(links)):
        x.plot(ts, sec(sum(jit[i]) - sum(use)), color=COL[i], lw=LW[i], ls=LS[i],
               label=f"{short[i]}: mean {S['links'][i]['extra_mean']:.2f} GiB")
    x.set_ylabel("GiB"); x.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    cap(x, "JIT simulated minus in use, the three engines added: KV that is loaded and waits for its request to start decoding")

x = ax[6]
for i in range(len(links)):
    m = late[i] > 0
    x.scatter(lt[m], late[i][m], s=[16, 9, 9][i], color=COL[i], alpha=0.75, lw=0, marker=["o", "s", "^"][i],
              label=f"{short[i]}: {m.sum()} of {len(later)} late ({m.mean() * 100:.0f} %), by median {np.median(late[i][m]) if m.any() else 0:.0f} ms")
x.set_yscale("log"); x.set_ylabel("late by, ms"); x.set_xlabel("seconds from the start of the measured 30 minutes")
x.legend(frameon=False, fontsize=8.5, ncol=1, loc="upper left", bbox_to_anchor=(0, 1.42))
if a.fixed_ms == 0 and a.other_s_per_gib == 0: FORMULA = "load time = earlier KV (GiB) / link speed (GiB/s)"
else: FORMULA = f"load time = {a.fixed_ms:g} ms + earlier KV (GiB) x (1 / link speed (GiB/s) + {a.other_s_per_gib * 1000:g} ms)"
cap(x, ("The link speed matters only here. " if a.no_link_lines else "") +
       "Simulated late turns: a turn is late when loading its earlier KV would take longer than prefill took for it (one point per late turn)\n"
       f"Prediction: {FORMULA};  late by = load time - (prefill's answer - turn sent to prefill)", pad=58)
x.set_xlim(F, T)
if a.limit:
    ax[0].text(0, 1.62, "Measured: the baseline (held, in use).\nSIMULATED from its request log: the just-in-time just-enough limit, "
               "the KV loaded ahead, the late turns.", transform=ax[0].transAxes, fontsize=10.5, weight="bold", color=INK, va="bottom")
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("wrote", a.out)
