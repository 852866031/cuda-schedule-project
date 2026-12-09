#!/usr/bin/env python
"""Take one D15 run apart: is it valid (no error, no preemption, pool not reached, nothing sent late, nothing
evicted from host RAM), what did decode's KV pool hold at most, and the per-request times.

  d15_check.py <tag> [--pool-gib 20] [--margin 0.15] [--dir ../results/d15]

Reads <tag>.jsonl, <tag>_d1.csv, <tag>_{d1,lmc}_metrics_{before,after}.txt; prints a summary and writes
<tag>_check.json. `next pool` is what the "just enough" arms of the same segment get when this run is arm A:
the largest KV in use during the whole run (warm-up and cool-down included) * (1 + margin), rounded up to
0.1 GiB and never above the baseline's 20 GiB. KV in use is taken twice, and the larger one is used:
  gauge  vLLM's kv_cache_usage_perc * pool, sampled every 0.25 s (blocks held by running requests; blocks that
         are only kept in the prefix cache do not count);
  log    per request prompt tokens growing to prompt + output tokens between its first and last token."""
import argparse, csv, json, math, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--pool-gib", type=float, default=20.0, help="the KV pool decode had in this run")
ap.add_argument("--margin", type=float, default=0.15); ap.add_argument("--dir", default="../results/d15")
ap.add_argument("--cap-gib", type=float, default=20.0); ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
GIB = 2**30; BPT = 147456 / GIB
P = f"{a.dir}/{a.tag}"


def metric(path, name):
    tot = 0.0
    try:
        for l in open(path):
            if l.startswith(name + "{") or l.startswith(name + " "): tot += float(l.rsplit(" ", 1)[-1])
    except FileNotFoundError: return None
    return tot

delta = lambda eng, name: (metric(f"{P}_{eng}_metrics_after.txt", name) or 0.0) - (metric(f"{P}_{eng}_metrics_before.txt", name) or 0.0)
q = lambda v, p: float(np.percentile(v, p)) if len(v) else None
def stats(v, scale=1000.0):
    v = np.asarray([x for x in v if x is not None], float) * scale
    return {"n": int(len(v)), "p50": q(v, 50), "p90": q(v, 90), "p99": q(v, 99), "max": float(v.max()) if len(v) else None, "mean": float(v.mean()) if len(v) else None}

R = [json.loads(l) for l in open(f"{P}.jsonl")]
ok = [r for r in R if not r.get("error") and r.get("t_first") and r.get("t_last")]
for r in ok: r.setdefault("t_d_first", r["t_first"])      # runs before the first-token change: decode gave the first token
D2 = [r for r in ok if r["t_d_first"]]                    # requests that reached decode (all, except one-token requests)
M = [r for r in ok if r["measured"]]
S = list(csv.DictReader(open(f"{P}_d1.csv")))
S = [s for s in S if s["kv_cache_usage_perc"] != ""]
t = np.array([float(s["t"]) for s in S]); g = np.array([float(s["kv_cache_usage_perc"]) for s in S]) * a.pool_gib
wait = np.array([float(s["num_requests_waiting"] or 0) for s in S]); run = np.array([float(s["num_requests_running"] or 0) for s in S])
t_lo, t_hi = min(r["t_send"] for r in ok), max(r["t_last"] for r in ok)
grid = np.arange(t_lo, t_hi, 0.05); use = np.zeros_like(grid)
for r in D2:
    m = (grid >= r["t_d_first"]) & (grid < r["t_last"])
    use[m] += (r["prompt_tokens"] + r["n_out"] * (grid[m] - r["t_d_first"]) / max(r["t_last"] - r["t_d_first"], 1e-6)) * BPT
ms_lo, ms_hi = (min(r["t_sched"] for r in M), max(r["t_last"] for r in M)) if M else (t_lo, t_hi)
in_m = (t >= ms_lo) & (t <= ms_hi); in_g = (grid >= ms_lo) & (grid <= ms_hi)
peak = max(float(g.max()), float(use.max()))
pool_next = min(a.cap_gib, math.ceil(round(peak * (1 + a.margin) / 0.1, 6)) * 0.1)

later = [r for r in M if r["earlier_tokens"] >= 256]
first = [r for r in M if r["earlier_tokens"] < 256]
gap = lambda rs: stats([r["t_d_first"] - r["t_prefill_done"] for r in rs if r["t_d_first"]])
pre = [r for r in M if r.get("pre_send")]
out = {
    "tag": a.tag, "pool_gib": a.pool_gib, "requests": len(R), "measured": len([r for r in R if r["measured"]]), "errors": sum(1 for r in R if r.get("error")),
    "pre_errors": sum(1 for r in R if r.get("pre_error")),
    "kv_in_use_gib": {"gauge_peak_run": float(g.max()), "log_peak_run": float(use.max()), "gauge_peak_measured": float(g[in_m].max()) if in_m.any() else None,
                      "log_peak_measured": float(use[in_g].max()) if in_g.any() else None, "gauge_mean_measured": float(g[in_m].mean()) if in_m.any() else None,
                      "log_mean_measured": float(use[in_g].mean()) if in_g.any() else None},
    "peak_over_pool": peak / a.pool_gib, "next_pool_gib": round(pool_next, 1), "next_pool_bytes": int(round(pool_next * 10)) * GIB // 10,
    "preemptions": delta("d1", "vllm:num_preemptions_total"), "lmcache_evicted_chunks": delta("lmc", "lmcache_mp_l1_evicted_chunks_total"),
    "lmcache_l1_gib": (metric(f"{P}_lmc_metrics_after.txt", "lmcache_mp_l1_memory_usage_bytes") or 0) / GIB,
    "sent_late_s_max": max((r["t_send"] - r["t_sched"] for r in ok), default=None),
    "waiting_samples_share": float((wait[in_m] > 0).mean()) if in_m.any() else None, "running_max": float(run.max()) if len(run) else None,
    "prefill_answer_to_first_token_ms": {"all": gap(M), "turns_with_earlier_kv": gap(later), "turns_without": gap(first)},
    "send_to_first_token_ms": stats([r["t_first"] - r["t_send"] for r in M]),
    "send_to_last_token_ms": stats([r["t_last"] - r["t_send"] for r in M]),
    "decode_ms_per_token": stats([(r["t_last"] - r["t_d_first"]) / (r["n_out"] - 2 + (r["t_d_first"] == r["t_first"])) for r in M
                                  if r["t_d_first"] and r["n_out"] > 2]),
    "tpot_weighted_ms": 1e3 * sum(r["t_last"] - r["t_prefill_done"] for r in M if r["n_out"] > 1) / max(1, sum(r["n_out"] - 1 for r in M if r["n_out"] > 1)),
    "tpot_ms": stats([(r["t_last"] - r["t_prefill_done"]) / (r["n_out"] - 1) for r in M if r["n_out"] > 1]),
    "prefill_ms": stats([r["t_prefill_done"] - r["t_send"] for r in M]),
    "decode_cached_share": sum(r.get("d_cached") or 0 for r in M) / max(1, sum(r["prompt_tokens"] for r in M)),
    "decode_tokens_from_own_gpu_cache": delta("d1", "vllm:prefix_cache_hits_total"),
    "decode_tokens_from_lmcache": delta("d1", "vllm:external_prefix_cache_hits_total"),
    "decode_prompt_tokens": delta("d1", "vllm:prefix_cache_queries_total"),
    "preloads": {"turns_with_earlier_kv": len(later), "sent": len(pre), "skipped": sum(1 for r in later if r.get("pre_skip")),
                 "cached_share": sum(r.get("pre_cached") or 0 for r in pre) / max(1, sum(r.get("pre_tokens") or (r["earlier_tokens"] // 256 * 256) for r in pre)),
                 "duration_ms": stats([r["pre_done"] - r["pre_send"] for r in pre]),
                 "done_before_decode_send_ms": stats([r["t_d_send"] - r["pre_done"] for r in pre]),
                 "done_after_prefill_answer": sum(1 for r in pre if r["pre_done"] > r["t_prefill_done"]),
                 "late_after_prefill_answer_ms": stats([r["pre_done"] - r["t_prefill_done"] for r in pre if r["pre_done"] > r["t_prefill_done"]]),
                 "done_after_turn_sent": sum(1 for r in pre if r["pre_done"] > r["t_send"]),
                 "done_after_decode_send": sum(1 for r in pre if r["pre_done"] > r["t_d_send"])},
}
out["valid"] = bool(out["errors"] == 0 and out["preemptions"] == 0 and out["lmcache_evicted_chunks"] == 0 and float(g.max()) < 0.98 * a.pool_gib
                    and (out["sent_late_s_max"] or 0) < 1.0)
json.dump(out, open(f"{P}_check.json", "w"), indent=1)
if not a.quiet:
    f = lambda d, k="p50": "-" if d[k] is None else f"{d[k]:.0f}"
    k = out["kv_in_use_gib"]; pg = out["prefill_answer_to_first_token_ms"]
    print(f"{a.tag}: pool {a.pool_gib:g} GiB, {out['measured']} measured of {out['requests']}, errors {out['errors']}, valid {out['valid']}")
    print(f"  KV in use, GiB: gauge peak {k['gauge_peak_run']:.2f} (measured part {k['gauge_peak_measured']:.2f}, mean {k['gauge_mean_measured']:.2f}); "
          f"log peak {k['log_peak_run']:.2f} (measured part {k['log_peak_measured']:.2f}, mean {k['log_mean_measured']:.2f}); peak / pool {out['peak_over_pool']:.2f}")
    print(f"  next pool (peak + {a.margin * 100:.0f} %): {out['next_pool_gib']} GiB = {out['next_pool_bytes']} bytes")
    print(f"  preemptions {out['preemptions']:.0f}, LMCache evicted chunks {out['lmcache_evicted_chunks']:.0f} (pool holds {out['lmcache_l1_gib']:.1f} GiB), "
          f"sent late max {out['sent_late_s_max']:.2f} s, samples with waiting > 0: {out['waiting_samples_share'] * 100:.1f} %, running max {out['running_max']:.0f}")
    print(f"  prefill answer -> first token, ms p50/p90/max: all {f(pg['all'])}/{f(pg['all'], 'p90')}/{f(pg['all'], 'max')}; "
          f"with earlier KV (n={pg['turns_with_earlier_kv']['n']}) {f(pg['turns_with_earlier_kv'])}/{f(pg['turns_with_earlier_kv'], 'p90')}/{f(pg['turns_with_earlier_kv'], 'max')}; "
          f"without (n={pg['turns_without']['n']}) {f(pg['turns_without'])}/{f(pg['turns_without'], 'p90')}/{f(pg['turns_without'], 'max')}")
    d = out["decode_ms_per_token"]; e = out["send_to_first_token_ms"]; tp = out["tpot_ms"]
    print(f"  TPOT (prefill's answer -> last token, per token after the first; decode's load included), ms: mean {tp['mean']:.2f} p50 {tp['p50']:.2f} "
          f"p90 {tp['p90']:.2f} p99 {tp['p99']:.2f}; token-weighted {out['tpot_weighted_ms']:.2f}"); l = out["send_to_last_token_ms"]; pf = out["prefill_ms"]
    print(f"  decode ms/token p50 {d['p50']:.1f} p90 {d['p90']:.1f}; send -> first token ms p50 {f(e)} p90 {f(e, 'p90')}; "
          f"send -> last token ms p50 {f(l)} p90 {f(l, 'p90')}; prefill ms p50 {f(pf)} p90 {f(pf, 'p90')}")
    print(f"  decode: cached share of prompt tokens {out['decode_cached_share'] * 100:.1f} %; whole run: {out['decode_tokens_from_own_gpu_cache']:.0f} tokens from its own GPU cache, "
          f"{out['decode_tokens_from_lmcache']:.0f} from LMCache, of {out['decode_prompt_tokens']:.0f}")
    p = out["preloads"]
    if p["sent"]:
        print(f"  pre-loads: {p['sent']} sent for {p['turns_with_earlier_kv']} turns with earlier KV, {p['skipped']} skipped, errors {out['pre_errors']}; "
              f"cached share {p['cached_share'] * 100:.1f} %; duration ms p50 {f(p['duration_ms'])} p90 {f(p['duration_ms'], 'p90')} max {f(p['duration_ms'], 'max')}; "
              f"finished after the turn was sent: {p['done_after_turn_sent']}, after prefill's answer: {p['done_after_prefill_answer']} "
              f"(by ms p50 {f(p['late_after_prefill_answer_ms'])} max {f(p['late_after_prefill_answer_ms'], 'max')}), after decode got the turn: {p['done_after_decode_send']}")
