#!/usr/bin/env python
"""Replay a Qwen-Bailian load file (cut by bailian_window.py) against one prefill engine and N decode engines.

  replay_bailian.py <load.jsonl> --out run.jsonl [--p-url http://localhost:8100]
                    [--d-urls http://localhost:8201,http://localhost:8202,http://localhost:8203]
                    [--warmup-s 600] [--until-s 1800]

What is replayed
  - Rows with timestamp >= -warmup-s. Rows before 0 are the warm-up: they are sent and logged like the others
    but marked measured = false. Older history rows are not sent.
  - A request is sent at its trace time (open loop). A later turn also waits until its parent request has
    finished in this replay, if the parent is part of the replay (t_sched is the trace time, t_send the real one).
  - The prompt is built from the trace's hash ids: every 16-token block id becomes 16 fixed token ids, so two
    requests share a prefix here exactly where they share one in the trace. The output length is forced to the
    trace's (max_tokens = min_tokens = output_length).
  - Each request goes to prefill with max_tokens = 1, and when prefill has answered, the same prompt goes to the
    decode engine of its session (session number modulo N). The KV reaches decode through the engines' connector.
  - --first-from-prefill (D15, Experiment 2): the token prefill returns is the request's first token, so the
    client has its first token when prefill answers. Decode then gets prompt + that token and generates the other
    output_length - 1 tokens. t_first is then prefill's answer, t_d_first decode's first token (the request's
    second), and whatever decode does before it (loading KV) lies between the first and the second token.
Known difference from the trace: the previous turn's answer inside the next prompt is the trace's tokens, not
the tokens generated here, so decode's own KV of its answer is never reused; that part is prefilled again.

One JSON line per request: trace fields, decode index, t_sched, t_send, t_prefill_done, t_d_send, t_first,
t_last, n_out, prompt_tokens, earlier_tokens (tokens of the longest prefix of blocks that an earlier replayed
request already had), new_tokens, cached tokens reported by prefill and by decode, errors.

Segments (D15): --from-s F --until-s U replays trace time F - warmup .. U + cooldown and marks F <= time < U as
measured; --session-mod M --session-rem R keeps only the sessions with session % M == R (one decode engine's share).

--oracle (D15, arm C): the earlier KV of a turn is loaded into decode before the turn arrives. The tool knows the
trace, so for every turn whose seen prefix is at least one 256-token chunk it sends decode a request holding only
that prefix (whole chunks) with max_tokens = 1, timed to finish at the turn's trace time: sent at
trace time - lead_factor * (load_fixed_ms + GiB * load_ms_per_gib). Decode loads the prefix from the LMCache
server into its own GPU, and the blocks stay in its prefix cache for the turn. The pre-load is skipped when the
request that first had this prefix has not been answered by prefill at least --store-grace-s earlier (its KV may
not be stored yet, and decode would compute the prefix itself). Logged per turn: pre_send, pre_done, pre_cached
(tokens decode reported as cached for the pre-load), pre_skip, pre_error.

--jit (D15, arm D): the same request to decode, but sent at the moment the turn is sent to prefill (no knowledge of
the future). Decode is given the turn only when both prefill has answered and this load has finished, so a load
that takes longer than prefill delays the turn by the difference."""
import argparse, asyncio, json, sys, time
import numpy as np
import pdlib

ap = argparse.ArgumentParser()
ap.add_argument("load"); ap.add_argument("--out", required=True)
ap.add_argument("--p-url", default="http://localhost:8100")
ap.add_argument("--d-urls", default="http://localhost:8201,http://localhost:8202,http://localhost:8203")
ap.add_argument("--warmup-s", type=float, default=600.0)
ap.add_argument("--until-s", type=float, default=1800.0, help="last trace time to send")
ap.add_argument("--max-requests", type=int, default=0, help="for a smoke test: only the first k replayed rows")
ap.add_argument("--from-s", type=float, default=0.0, help="start of the measured part, trace time")
ap.add_argument("--cooldown-s", type=float, default=0.0, help="keep sending this long after --until-s, not measured")
ap.add_argument("--session-mod", type=int, default=0); ap.add_argument("--session-rem", type=int, default=0)
ap.add_argument("--jit", action="store_true", help="load each turn's earlier KV into decode starting when the turn is sent to prefill")
ap.add_argument("--oracle", action="store_true", help="pre-load each turn's earlier KV into decode, ready at its trace time")
ap.add_argument("--load-fixed-ms", type=float, default=100.0); ap.add_argument("--load-ms-per-gib", type=float, default=150.0)
ap.add_argument("--lead-factor", type=float, default=1.2); ap.add_argument("--store-grace-s", type=float, default=0.5)
ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--first-from-prefill", action="store_true")
ap.add_argument("--fill-s", type=float, default=0.0, help="before the clock starts, send the requests of this many seconds before "
                "the warm-up to prefill only (4 at a time), so that their prompts' KV is in the LMCache server as it would be "
                "in a longer run; they are not decoded and not logged")
a = ap.parse_args()
D = a.d_urls.split(",")
GIB_PER_TOKEN = pdlib.KV_BYTES_PER_TOKEN / 2**30

rows = [json.loads(l) for l in open(a.load)]
rows = sorted((r for r in rows if a.from_s - a.warmup_s - a.fill_s <= r["timestamp"] <= a.until_s + a.cooldown_s
               and (not a.session_mod or r["session"] % a.session_mod == a.session_rem)), key=lambda r: r["timestamp"])
fill = [r for r in rows if r["timestamp"] < a.from_s - a.warmup_s]
if a.max_requests: rows = rows[: len(fill) + a.max_requests]

J = np.arange(16, dtype=np.int64)
def tokens(r):
    """16 token ids per block id, the last block cut to the request's input length; ids in 1000..99999"""
    h = np.asarray(r["hash_ids"], dtype=np.int64)
    t = 1000 + ((h[:, None] * 16 + J[None, :]) * 2654435761 + 12345) % 99000
    return t.reshape(-1)[: r["input_length"]].tolist()

seen = {}                                        # block id -> chat id of the first replayed request that had it
for r in rows:                                   # trace order: what an earlier replayed request already had
    k = 0
    for h in r["hash_ids"]:
        if h not in seen: break
        k += 1
    r["_earlier"] = min(k * 16, r["input_length"])
    r["_pre_tokens"] = r["_earlier"] // a.chunk * a.chunk           # whole chunks: what a pre-load asks for
    r["_src"] = seen[r["hash_ids"][r["_pre_tokens"] // 16 - 1]] if r["_pre_tokens"] else None
    for h in r["hash_ids"]: seen.setdefault(h, r["chat_id"])
del seen
measured = lambda r: a.from_s <= r["timestamp"] < a.until_s
if a.dry_run:
    m = [r for r in rows if measured(r)]
    print(f"{len(fill)} fill + {len(rows) - len(fill)} replayed rows, {len(m)} measured, {sum(r['_pre_tokens'] > 0 for r in m)} of them with a seen prefix of >= {a.chunk} tokens "
          f"(median {np.median([r['_pre_tokens'] for r in m if r['_pre_tokens']] or [0]):.0f} tokens); "
          f"input tokens measured {sum(r['input_length'] for r in m)}, output {sum(r['output_length'] for r in m)}")
    sys.exit(0)
p_done = {}                                      # chat id -> wall time of prefill's answer
rows = rows[len(fill):]
by_id = {r["chat_id"]: r for r in rows}


async def preload(sess, r, T0, now=False):
    """arm C: load the turn's earlier KV into decode so that it is there at the turn's trace time"""
    out = {"pre_send": None, "pre_done": None, "pre_cached": None, "pre_skip": None, "pre_error": None}
    if not ((a.oracle or now) and r["_pre_tokens"]): return out
    lead = a.lead_factor * (a.load_fixed_ms + r["_pre_tokens"] * GIB_PER_TOKEN * a.load_ms_per_gib) / 1000
    if not now: await asyncio.sleep(max(0.0, T0 + r["timestamp"] - lead - time.time()))
    t = p_done.get(r["_src"])
    if t is None or time.time() - t < a.store_grace_s:
        out["pre_skip"] = "source not stored yet"; return out
    d = await pdlib.complete(sess, D[r["session"] % len(D)], tokens(r)[: r["_pre_tokens"]], 1, stream=False)
    out.update(pre_send=d["t_send"], pre_done=d["t_last"], pre_error=d["error"],
               pre_cached=((d["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"))
    return out


async def one(sess, r, T0, done, out):
    ev = done[r["chat_id"]]
    rec = {k: r[k] for k in ("chat_id", "parent_chat_id", "session", "turn", "timestamp", "input_length", "output_length")}
    rec.update(decode=r["session"] % len(D), measured=measured(r), t_sched=T0 + r["timestamp"],
               prompt_tokens=r["input_length"], earlier_tokens=r["_earlier"], new_tokens=r["input_length"] - r["_earlier"])
    pre = asyncio.create_task(preload(sess, r, T0))
    try:
        await asyncio.sleep(max(0.0, rec["t_sched"] - time.time()))
        parent = done.get(r["parent_chat_id"])
        if parent is not None: await parent.wait()
        prompt = tokens(r)
        if a.jit: pre = asyncio.create_task(preload(sess, r, T0, now=True))
        p = await pdlib.complete(sess, a.p_url, prompt, 1, stream=False, extra={"return_token_ids": True} if a.first_from_prefill else None)
        if not p["error"]: p_done[r["chat_id"]] = p["t_last"]
        rec.update(t_send=p["t_send"], t_prefill_done=p["t_last"], p_error=p["error"],
                   p_cached=((p["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"))
        n = max(1, r["output_length"])
        if a.jit: await pre
        if a.first_from_prefill and not p["error"]:
            tok = p.get("token_ids") or []
            if len(tok) != 1: raise RuntimeError(f"prefill returned token_ids {tok!r}")
            if n == 1: d = {"t_send": None, "t_first": None, "t_last": p["t_last"], "n_out": 0, "usage": None, "error": None}
            else: d = await pdlib.complete(sess, D[rec["decode"]], prompt + tok, n - 1, min_tokens=n - 1, extra={"ignore_eos": True})
            rec.update(t_d_first=d["t_first"]); d["t_first"] = p["t_last"]; d["n_out"] += 1
        else:
            d = await pdlib.complete(sess, D[rec["decode"]], prompt, n, min_tokens=n, extra={"ignore_eos": True})
            rec.update(t_d_first=d["t_first"])
        u = d["usage"] or {}
        rec.update(t_d_send=d["t_send"], t_first=d["t_first"], t_last=d["t_last"], n_out=d["n_out"],
                   d_prompt_tokens=u.get("prompt_tokens"), d_cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   error=p["error"] or d["error"], retried=bool(p.get("retried") or d.get("retried")))
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {e}"[:300])
        for k in ("t_send", "t_prefill_done", "t_first", "t_last"): rec.setdefault(k, None)
    finally:
        ev.set()
    rec.update(await pre)
    out.write(json.dumps(rec) + "\n"); out.flush()
    return rec


async def do_fill():
    if not fill: return
    t = time.time(); sem = asyncio.Semaphore(4); err = [0]
    async with pdlib.client_session(total_timeout=3600) as sess:
        async def f(r):
            async with sem:
                p = await pdlib.complete(sess, a.p_url, tokens(r), 1, stream=False)
                if p["error"]: err[0] += 1
                else: p_done[r["chat_id"]] = p["t_last"]
        await asyncio.gather(*(f(r) for r in fill))
    print(f"fill: {len(fill)} requests ({sum(r['input_length'] for r in fill)} tokens) through prefill only in {time.time() - t:.0f} s, "
          f"{err[0]} errors", flush=True)
    await asyncio.sleep(3)


async def main():
    await do_fill()
    T0 = time.time() + 3.0 - rows[0]["timestamp"]            # trace time 0 on the wall clock
    done = {r["chat_id"]: asyncio.Event() for r in rows}
    print(f"{len(rows)} requests ({sum(measured(r) for r in rows)} measured), trace time {rows[0]['timestamp']:.0f} .. "
          f"{rows[-1]['timestamp']:.0f} s; T0 = {T0:.3f}; decode engines {len(D)}", flush=True)
    with open(a.out, "w") as out:
        async with pdlib.client_session(total_timeout=3600) as sess:
            tasks = [asyncio.create_task(one(sess, r, T0, done, out)) for r in rows]
            n = len(tasks); last = time.time()
            while True:
                dn, pend = await asyncio.wait(tasks, timeout=30)
                fin = [t.result() for t in dn]
                print(f"  t = {time.time() - T0:7.0f} s  done {len(dn)}/{n}  errors {sum(1 for f in fin if f.get('error'))}", flush=True)
                if not pend: break
    recs = [t.result() for t in tasks]
    print(f"finished: {len(recs)} requests, {sum(1 for f in recs if f.get('error'))} with an error", flush=True)

asyncio.run(main())
