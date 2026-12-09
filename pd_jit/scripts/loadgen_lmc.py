#!/usr/bin/env python
"""Constructed load (the sessions of loadgen.py) at one arrival rate, through a prefill engine and a decode engine
that share an LMCache server (serve_lmc.sh), for D15.

  loadgen_lmc.py --rate 0.33 --out-file run.jsonl [--warmup-s 90 --measure-s 120 --cooldown-s 15] [--oracle]

Sessions are those of D10's loadgen.py: a first prompt of --first random token ids, then each later turn sends
earlier turns + the tokens decode returned + --new new tokens, --think seconds after the previous turn finished,
and asks for exactly --out tokens. New sessions start by a Poisson process at --rate for
warm-up + measure + cool-down seconds; no turn is started after that. A turn is `measured` when it is sent
inside the measured part. Fixed --seed -> the same start times and the same prompts in every arm (the returned
tokens are the model's, greedy, so they are the same too unless the engine's batching changes them).

Each turn goes to prefill with max_tokens = 1, and when prefill has answered, to decode. Prefill stores the
prompt's KV in the LMCache server; decode loads from there what it does not hold itself.

--oracle (arm C): a turn's send time is known as soon as the previous turn has finished (finish + think). The
tool then sends decode a request holding the previous turn's prompt (whole 256-token chunks) with
max_tokens = 1, timed to finish at the turn's send time: it is sent --lead-factor * (--load-fixed-ms +
GiB * --load-ms-per-gib) before it. Decode loads that KV into its own GPU, unless it still holds it, and the
blocks stay in its prefix cache for the turn. The previous turn's 256 generated tokens are left out of the
pre-load: their KV is not in the LMCache server (decode does not store what it generates; D15 smoke test), so
asking for them would make decode compute them. They reach decode with the new turn, after prefill, in every
arm. Logged per turn: pre_send, pre_done, pre_tokens, pre_cached.

--jit (arm D): the same request to decode, but sent at the moment the turn is sent to prefill (no knowledge of the
future). Decode is given the turn only when both prefill has answered and this load has finished, so a load that
takes longer than prefill delays the turn by the difference.

One JSON line per turn: session, turn, measured, t_sched (the planned send time), t_send, t_prefill_done,
t_d_send, t_first, t_last, n_out, prompt_tokens, earlier_tokens, new_tokens, p_cached, d_cached (cached tokens
reported by prefill and by decode), pre_* and error."""
import argparse, asyncio, json, random, time
import pdlib
from pdlib import VOCAB_LO, VOCAB_HI

ap = argparse.ArgumentParser()
ap.add_argument("--rate", type=float, required=True, help="new sessions per second")
ap.add_argument("--warmup-s", type=float, default=90.0); ap.add_argument("--measure-s", type=float, default=120.0)
ap.add_argument("--cooldown-s", type=float, default=15.0)
ap.add_argument("--p-url", default="http://localhost:8100"); ap.add_argument("--d-url", default="http://localhost:8201")
ap.add_argument("--turns", type=int, default=6); ap.add_argument("--first", type=int, default=4096)
ap.add_argument("--new", type=int, default=512); ap.add_argument("--out", type=int, default=256)
ap.add_argument("--think", type=float, default=5.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-sessions", type=int, default=0, help="for a smoke test")
ap.add_argument("--oracle", action="store_true"); ap.add_argument("--jit", action="store_true")
ap.add_argument("--load-fixed-ms", type=float, default=100.0); ap.add_argument("--load-ms-per-gib", type=float, default=150.0)
ap.add_argument("--lead-factor", type=float, default=1.2); ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--out-file", required=True)
a = ap.parse_args()
GIB_PER_TOKEN = pdlib.KV_BYTES_PER_TOKEN / 2**30
cached = lambda x: ((x["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
fout = open(a.out_file, "w")
counts = {"ok": 0, "err": 0}


async def preload(s, toks, n, t_turn):
    out = {"pre_send": None, "pre_done": None, "pre_cached": None, "pre_tokens": n, "pre_error": None}
    if not ((a.oracle or a.jit) and n): return out
    lead = 0.0 if a.jit else a.lead_factor * (a.load_fixed_ms + n * GIB_PER_TOKEN * a.load_ms_per_gib) / 1000
    await asyncio.sleep(max(0.0, t_turn - lead - time.time()))
    d = await pdlib.complete(s, a.d_url, toks[:n], 1, stream=False)
    out.update(pre_send=d["t_send"], pre_done=d["t_last"], pre_error=d["error"], pre_cached=cached(d))
    return out


async def run_session(s, sid, T0, t_end):
    srng = random.Random(a.seed * 1000003 + sid)
    toks = [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.first)]
    earlier = 0; in_store = 0; t_sched = time.time()
    for k in range(a.turns):
        if t_sched >= t_end: return
        pre = asyncio.create_task(preload(s, toks, in_store // a.chunk * a.chunk, t_sched))
        await asyncio.sleep(max(0.0, t_sched - time.time()))
        rec = {"session": sid, "turn": k, "measured": a.warmup_s <= t_sched - T0 < a.warmup_s + a.measure_s, "t_sched": t_sched,
               "prompt_tokens": len(toks), "earlier_tokens": earlier, "new_tokens": len(toks) - earlier}
        p = await pdlib.complete(s, a.p_url, toks, 1, stream=False)
        rec.update(t_send=p["t_send"], t_prefill_done=p["t_last"], p_cached=cached(p), error=p["error"])
        d = None
        if not p["error"]:
            if a.jit: await pre
            d = await pdlib.complete(s, a.d_url, toks, a.out, min_tokens=a.out, extra={"return_token_ids": True})
            rec.update(t_d_send=d["t_send"], t_first=d["t_first"], t_last=d["t_last"], n_out=d["n_out"], d_cached=cached(d),
                       error=d["error"], retried=bool(p.get("retried") or d.get("retried")))
        else:
            rec.update(t_d_send=None, t_first=None, t_last=None, n_out=0, d_cached=None)
        rec.update(await pre)
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        counts["err" if rec["error"] else "ok"] += 1
        if rec["error"]: return
        out_ids = d["out_token_ids"]
        if len(out_ids) != a.out:
            out_ids = [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.out)]; rec["out_ids_replaced"] = True
        in_store = len(toks)                              # the prompt prefill has just stored
        earlier = len(toks) + len(out_ids)
        toks = toks + out_ids + [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.new)]
        t_sched = d["t_last"] + a.think


async def main():
    rng = random.Random(a.seed); tasks = []
    async with pdlib.client_session() as s:
        T0 = time.time(); t_end = T0 + a.warmup_s + a.measure_s + a.cooldown_s; sid = 0
        print(f"rate {a.rate} /s, warm-up {a.warmup_s:g} s, measured {a.measure_s:g} s, cool-down {a.cooldown_s:g} s; T0 = {T0:.3f}; "
              f"oracle {a.oracle}, jit {a.jit}", flush=True)
        t = T0
        while True:
            t += rng.expovariate(a.rate)                 # start times on a fixed schedule: the same in every arm
            if t >= t_end or (a.max_sessions and sid >= a.max_sessions): break
            await asyncio.sleep(max(0.0, t - time.time()))
            tasks.append(asyncio.create_task(run_session(s, sid, T0, t_end))); sid += 1
        await asyncio.gather(*tasks)
    fout.close()
    print(f"finished: {sid} sessions, {counts['ok']} turns ok, {counts['err']} with an error, {time.time() - T0:.0f} s", flush=True)

asyncio.run(main())
