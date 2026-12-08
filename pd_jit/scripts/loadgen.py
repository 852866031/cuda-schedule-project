#!/usr/bin/env python
"""Constructed load: sessions of several turns sent through a prefill engine and a decode engine.

A session is a growing list of token ids. Turn k sends   earlier turns + new turn   and asks for
exactly --out tokens (min_tokens = max_tokens). The next turn's earlier turns are this turn's prompt
plus the tokens the model actually returned (if the engine returns token ids; otherwise pre-drawn
tokens stand in for them), so the next prompt extends what the engines already hold.

Sessions start by a Poisson process whose rate changes in phases (--phases "rate:seconds,..."), or
all at once (--sessions N with no --phases). Inside a session the next turn is sent --think seconds
after the previous one finished. Fixed seed -> the same sessions, lengths and start times.

One JSON line per request in --out-file:
  session, turn, prompt_tokens, earlier_tokens, new_tokens, t_send, t_prefill_done, t_first, t_last,
  n_out, error  (wall-clock seconds; t_prefill_done is None on the 'single' path)

--early (pull path only): every turn that has earlier turns is served by pd_request_early: the earlier
turns are loaded into decode starting when the request reaches prefill. t_send is then the moment the
early request is sent, and the line also has t_early_p_done, t_turn_p_send, t_early_d_done, early_error.
"""
import argparse, asyncio, json, random, time
from pdlib import make_tokens, client_session, VOCAB_LO, VOCAB_HI
from pd_client import pd_request, pd_request_early

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True, help="pull | push | p2p | single")
ap.add_argument("--p-url", default="http://localhost:8100"); ap.add_argument("--d-url", default="http://localhost:8200")
ap.add_argument("--sessions", type=int, default=0, help="closed set: this many sessions, started --stagger apart")
ap.add_argument("--stagger", type=float, default=0.5)
ap.add_argument("--phases", default="", help='open arrivals: "sessions_per_s:seconds,..."')
ap.add_argument("--turns", type=int, default=4)
ap.add_argument("--first", type=int, default=4096, help="tokens of a session's first prompt")
ap.add_argument("--new", type=int, default=512, help="tokens of each later new turn")
ap.add_argument("--out", type=int, default=128, help="output tokens per turn")
ap.add_argument("--think", type=float, default=2.0)
ap.add_argument("--duration", type=float, default=0, help="stop starting turns after this many seconds (0 = run all turns)")
ap.add_argument("--loop-sessions", action="store_true", help="closed set: a finished session is replaced by a new one until --duration")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--p2p-concurrent", action="store_true")
ap.add_argument("--early", action="store_true", help="pull path: early load of the earlier turns (arm C)")
ap.add_argument("--out-file", required=True)
a = ap.parse_args()
rng = random.Random(a.seed)
t_start = time.time()
fout = open(a.out_file, "w")
counts = {"ok": 0, "err": 0}


def expired():
    return a.duration > 0 and time.time() - t_start > a.duration


async def run_session(s, sid):
    srng = random.Random(a.seed * 1000003 + sid)
    toks = [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.first)]
    earlier = 0
    for k in range(a.turns):
        if expired():
            return
        if a.early and earlier:
            r = await pd_request_early(s, a.p_url, a.d_url, toks[:earlier], toks, a.out, min_tokens=a.out,
                                       d_body={"return_token_ids": True})
        else:
            r = await pd_request(s, a.path, a.p_url, a.d_url, toks, a.out, min_tokens=a.out,
                                 p2p_concurrent=a.p2p_concurrent, d_body={"return_token_ids": True})
        p, d = r.get("p"), r.get("d")
        rec = {"session": sid, "turn": k, "prompt_tokens": len(toks), "earlier_tokens": earlier,
               "new_tokens": len(toks) - earlier, "t_send": r.get("t0"),
               "t_prefill_done": p["t_last"] if p else None,
               "t_first": d["t_first"] if d else None, "t_last": d["t_last"] if d else None,
               "n_out": r.get("n_out"), "error": r.get("error"),
               "retried": bool((p or {}).get("retried") or (d or {}).get("retried"))}
        for k in ("t_early_p_done", "t_turn_p_send", "t_early_d_done", "early_error"):
            if k in r: rec[k] = r[k]
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        counts["err" if rec["error"] else "ok"] += 1
        if rec["error"]:
            return
        out_ids = (d or {}).get("out_token_ids")
        if not out_ids or len(out_ids) != a.out:
            out_ids = [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.out)]
        earlier = len(toks) + len(out_ids)
        toks = toks + out_ids + [srng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(a.new)]
        await asyncio.sleep(a.think)


async def main():
    tasks = []
    async with client_session() as s:
        if a.phases:
            sid = 0
            for ph in a.phases.split(","):
                rate, dur = [float(x) for x in ph.split(":")]
                t_end = time.time() + dur
                while True:
                    gap = rng.expovariate(rate) if rate > 0 else dur
                    if time.time() + gap >= t_end:
                        await asyncio.sleep(max(0, t_end - time.time())); break
                    await asyncio.sleep(gap)
                    tasks.append(asyncio.create_task(run_session(s, sid))); sid += 1
        else:
            next_id = [a.sessions]

            async def slot(sid):
                await run_session(s, sid)
                while a.loop_sessions and not expired():
                    sid = next_id[0]; next_id[0] += 1
                    await run_session(s, sid)
            for i in range(a.sessions):
                tasks.append(asyncio.create_task(slot(i)))
                await asyncio.sleep(a.stagger)
        await asyncio.gather(*tasks)
    fout.close()
    print(f"done: {counts['ok']} ok, {counts['err']} errors, {time.time() - t_start:.0f} s")

asyncio.run(main())
