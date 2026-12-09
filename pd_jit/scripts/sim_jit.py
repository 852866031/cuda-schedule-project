#!/usr/bin/env python
"""How much decode GPU memory a run really needed, and whether a load started when the turn reaches prefill
would be on time. Offline, from a loadgen request log; nothing is run on a GPU. First version.

  sim_jit.py <run.jsonl> [--decodes 1] [--sampler d_sampler.csv] [--window 120] [--links 11.5,23,46,258]

Per decode engine (sessions are given to decode engines by session number modulo --decodes):
  in use   KV of the requests being decoded: prompt_tokens growing to prompt_tokens + n_out between the first
           and the last token. No policy can hold less. (An oracle that loads each turn's earlier KV to be
           ready exactly on arrival holds this plus the load's own duration.)
  early    in use + the earlier turns' KV from the moment the turn is sent to prefill (filled at the link's
           speed) until decode starts on it: the policy "start the load when the turn reaches prefill".
           The pool is a hard limit: a load starts at the first moment from which its KV fits in the pool until
           its request starts decoding, and is not done early at all if there is no such moment (the request is
           then waiting for room in the pool, as it did in the logged run). Loads are placed in send order.
  late     a turn is late when its load (--fixed-ms + earlier GiB * (1/link + --other-s-per-gib)) is longer
           than the time prefill took for it (send -> prefill's answer, queueing on prefill included); the
           transfer of the new turn's KV after prefill is not counted as lead, so this is conservative.
Open loop: a late turn does not delay the turns after it, and a load does not slow other requests."""
import argparse, csv, json
import numpy as np

GIB = 2**30


def read(path):
    """rows that finished, the first send time, and the run length"""
    rows = [r for r in map(json.loads, open(path)) if not r["error"] and r["t_first"] and r["t_last"]]
    t0 = min(r["t_send"] for r in rows)
    return rows, t0, max(r["t_last"] for r in rows) - t0


def load_s(r, link, bpt, fixed_ms=34.0, other=0.015):
    """(seconds to load the turn's earlier KV, its GiB): fixed part + GiB * (1/link + other)"""
    g = r["earlier_tokens"] * bpt
    return fixed_ms / 1000 + g * (1 / link + other), g


def lines(reqs, grid, t0, link, bpt, fixed_ms=34.0, other=0.015, pool=None, waits=None):
    """(in use, in use + early load) in GiB on the time grid for one decode engine. With pool (GiB) neither line
    goes above it: 'in use' is cut at the pool (it is an estimate; the logged run fitted in the pool) and an early
    load waits for room. waits, if a list, gets per load (send time, seconds waited for room or None = not loaded
    early, seconds between the end of the load and the logged first token; negative = the load ends after it)."""
    use = np.zeros_like(grid); pre = np.zeros_like(grid)
    for r in reqs:
        f, e = r["t_first"] - t0, r["t_last"] - t0
        m = (grid >= f) & (grid < e)
        use[m] += (r["prompt_tokens"] + r["n_out"] * (grid[m] - f) / max(e - f, 1e-6)) * bpt
    if pool is not None: use = np.minimum(use, pool)
    for r in sorted((r for r in reqs if r["earlier_tokens"]), key=lambda r: r["t_send"]):
        s, f = r["t_send"] - t0, r["t_first"] - t0
        L, g = load_s(r, link, bpt, fixed_ms, other)
        i0, i1 = np.searchsorted(grid, [s, f])
        if i1 <= i0: continue
        j = i0
        if pool is not None:                              # first moment from which the KV fits until decode starts
            tot = use[i0:i1] + pre[i0:i1]
            fits = np.maximum.accumulate(tot[::-1])[::-1] + g <= pool + 1e-9
            if not fits.any():
                if waits is not None: waits.append((r["t_send"], None, -L))
                continue
            j = i0 + int(np.argmax(fits))
        start = s if j == i0 else grid[j]
        if waits is not None: waits.append((r["t_send"], start - s, f - start - L))
        pre[j:i1] += np.minimum(1.0, (grid[j:i1] - start) / max(L - fixed_ms / 1000, 1e-6)) * g
    return use, use + pre


def limit_line(reqs, grid, t0, bpt, pool=None, margin=0.15, hold_s=3.0):
    """(predicted need, memory limit) in GiB on the time grid for one decode engine: just-in-time loading also sets
    how much GPU memory decode may use for KV.
    need   the KV of the requests being decoded (as 'in use') + the whole prompt KV of every request from the moment
           it is sent to prefill until decode starts on it. The prompt length is known on arrival: the earlier part
           is loaded from host RAM, the rest comes from prefill. Output tokens are counted as they are generated.
    limit  (1 + margin) x the largest need of the last hold_s seconds: raised at once when the predicted need
           rises, lowered only after the need has been lower for hold_s. Neither line goes above pool."""
    use = np.zeros_like(grid); ahead = np.zeros_like(grid)
    for r in reqs:
        s, f, e = r["t_send"] - t0, r["t_first"] - t0, r["t_last"] - t0
        m = (grid >= f) & (grid < e)
        use[m] += (r["prompt_tokens"] + r["n_out"] * (grid[m] - f) / max(e - f, 1e-6)) * bpt
        ahead[(grid >= s) & (grid < f)] += r["prompt_tokens"] * bpt
    need = use + ahead
    if pool is not None: need = np.minimum(need, pool)
    k = max(0, int(round(hold_s / (grid[1] - grid[0]))))
    held = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(k, need[0]), need]), k + 1).max(axis=1)
    lim = (1 + margin) * held
    if pool is not None: lim = np.minimum(lim, pool)
    return need, lim


def lateness_ms(rows, link, bpt, fixed_ms=34.0, other=0.015):
    """per turn with earlier KV: (send time, load ms - time prefill took in ms); positive = late"""
    later = [r for r in rows if r["earlier_tokens"]]
    return (np.array([r["t_send"] for r in later]),
            np.array([load_s(r, link, bpt, fixed_ms, other)[0] - (r["t_prefill_done"] - r["t_send"]) for r in later]) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--decodes", type=int, default=1); ap.add_argument("--sampler", default="")
    ap.add_argument("--window", type=float, default=120.0); ap.add_argument("--links", default="11.5,23,46,258")
    ap.add_argument("--pool-gib", type=float, default=20.0); ap.add_argument("--bytes-per-token", type=int, default=147456)
    ap.add_argument("--fixed-ms", type=float, default=34.0); ap.add_argument("--other-s-per-gib", type=float, default=0.015)
    ap.add_argument("--dt", type=float, default=0.05)
    a = ap.parse_args()
    BPT = a.bytes_per_token / GIB
    links = [float(x) for x in a.links.split(",")]

    rows, t0, T = read(a.run)
    grid = np.arange(0, T + a.dt, a.dt)

    print(f"{a.run}: {len(rows)} requests, {len({r['session'] for r in rows})} sessions, {T:.0f} s; decode engines {a.decodes}, "
          f"pool {a.pool_gib:g} GiB each; link for the 'early' line {links[0]:g} GiB/s")
    per = [[r for r in rows if r["session"] % a.decodes == d] for d in range(a.decodes)]
    waits = []
    L = [lines(p, grid, t0, links[0], BPT, a.fixed_ms, a.other_s_per_gib, a.pool_gib, waits) for p in per]
    samp = None
    if a.sampler:
        s = list(csv.DictReader(open(a.sampler)))
        f = lambda x: float(x) if x not in ("", None) else float("nan")
        samp = (np.array([f(x["t"]) for x in s]) - t0, np.array([f(x["kvc_used"]) for x in s]) / GIB)

    print(f"\n{'window s':>10} {'req/s':>6} | {'in use GiB: mean':>16} {'p95':>6} {'max':>6} {'mean % of pool':>15} | {'early: mean':>11} {'p95':>6} {'max':>6}"
          + (f" | {'mapped by kvcached, mean':>25}" if samp else ""))
    w = 0.0
    while w < T:
        m = (grid >= w) & (grid < w + a.window)
        n = sum(w <= r["t_send"] - t0 < w + a.window for r in rows) / a.window
        use = np.concatenate([u[m] for u, _ in L]); ear = np.concatenate([e[m] for _, e in L])
        line = (f"{w:4.0f}-{min(w + a.window, T):<5.0f} {n:6.2f} | {use.mean():16.2f} {np.percentile(use, 95):6.2f} {use.max():6.2f} "
                f"{use.mean() / a.pool_gib * 100:14.0f}% | {ear.mean():11.2f} {np.percentile(ear, 95):6.2f} {ear.max():6.2f}")
        if samp:
            sm = (samp[0] >= w) & (samp[0] < w + a.window); line += f" | {np.nanmean(samp[1][sm]):25.2f}"
        print(line); w += a.window
    use = np.concatenate([u for u, _ in L]); ear = np.concatenate([e for _, e in L])
    print(f"{'whole run':>10} {len(rows) / T:6.2f} | {use.mean():16.2f} {np.percentile(use, 95):6.2f} {use.max():6.2f} "
          f"{use.mean() / a.pool_gib * 100:14.0f}% | {ear.mean():11.2f} {np.percentile(ear, 95):6.2f} {ear.max():6.2f}")
    print(f"GiB-seconds per decode engine: pool {a.pool_gib * T:.0f}, in use {use.mean() * T:.0f}, early {ear.mean() * T:.0f}")
    wt = [w for _, w, _ in waits]; held = [w for w in wt if w]
    print(f"Early loads: {len(wt)}; waited for room in the pool {len(held)}"
          + (f" (by p50 {np.median(held) * 1000:.0f} ms, max {max(held) * 1000:.0f} ms; first at {min(t for t, w, _ in waits if w) - t0:.0f} s)" if held else "")
          + f"; no room before decode started, so not loaded early {sum(w is None for w in wt)}"
          + f"; of those that waited, load ends after the logged first token {sum(1 for _, w, k in waits if (w or w is None) and k < 0)}")

    later = [r for r in rows if r["earlier_tokens"]]
    print(f"\nTurns with earlier KV: {len(later)}. Lead = time prefill took (p10 / p50 / p90): "
          + " / ".join(f"{np.percentile([(r['t_prefill_done'] - r['t_send']) * 1000 for r in later], q):.0f}" for q in (10, 50, 90)) + " ms")
    print(f"{'link GiB/s':>10} {'load ms p50':>11} {'p90':>6} {'late turns':>11} {'late by ms p50':>14} {'p90':>6} {'max':>6}")
    for link in links:
        Ls = np.array([load_s(r, link, BPT, a.fixed_ms, a.other_s_per_gib)[0] for r in later]) * 1000
        lead = np.array([(r["t_prefill_done"] - r["t_send"]) for r in later]) * 1000
        late = Ls - lead; lm = late > 0
        q = lambda x, p: np.percentile(x, p) if len(x) else 0.0
        print(f"{link:10g} {np.percentile(Ls, 50):11.0f} {np.percentile(Ls, 90):6.0f} {lm.mean() * 100:10.0f}% {q(late[lm], 50):14.0f} {q(late[lm], 90):6.0f} {late.max():6.0f}")


if __name__ == "__main__":
    main()
