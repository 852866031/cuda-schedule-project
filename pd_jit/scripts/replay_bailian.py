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
Known difference from the trace: the previous turn's answer inside the next prompt is the trace's tokens, not
the tokens generated here, so decode's own KV of its answer is never reused; that part is prefilled again.

One JSON line per request: trace fields, decode index, t_sched, t_send, t_prefill_done, t_d_send, t_first,
t_last, n_out, prompt_tokens, earlier_tokens (tokens of the longest prefix of blocks that an earlier replayed
request already had), new_tokens, cached tokens reported by prefill and by decode, errors."""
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
a = ap.parse_args()
D = a.d_urls.split(",")

rows = [json.loads(l) for l in open(a.load)]
rows = sorted((r for r in rows if -a.warmup_s <= r["timestamp"] <= a.until_s), key=lambda r: r["timestamp"])
if a.max_requests: rows = rows[: a.max_requests]
by_id = {r["chat_id"]: r for r in rows}

J = np.arange(16, dtype=np.int64)
def tokens(r):
    """16 token ids per block id, the last block cut to the request's input length; ids in 1000..99999"""
    h = np.asarray(r["hash_ids"], dtype=np.int64)
    t = 1000 + ((h[:, None] * 16 + J[None, :]) * 2654435761 + 12345) % 99000
    return t.reshape(-1)[: r["input_length"]].tolist()

seen = set()
for r in rows:                                   # trace order: what an earlier replayed request already had
    k = 0
    for h in r["hash_ids"]:
        if h not in seen: break
        k += 1
    r["_earlier"] = min(k * 16, r["input_length"])
    seen.update(r["hash_ids"])
del seen


async def one(sess, r, T0, done, out):
    ev = done[r["chat_id"]]
    rec = {k: r[k] for k in ("chat_id", "parent_chat_id", "session", "turn", "timestamp", "input_length", "output_length")}
    rec.update(decode=r["session"] % len(D), measured=r["timestamp"] >= 0, t_sched=T0 + r["timestamp"],
               prompt_tokens=r["input_length"], earlier_tokens=r["_earlier"], new_tokens=r["input_length"] - r["_earlier"])
    try:
        await asyncio.sleep(max(0.0, rec["t_sched"] - time.time()))
        parent = done.get(r["parent_chat_id"])
        if parent is not None: await parent.wait()
        prompt = tokens(r)
        p = await pdlib.complete(sess, a.p_url, prompt, 1, stream=False)
        rec.update(t_send=p["t_send"], t_prefill_done=p["t_last"], p_error=p["error"],
                   p_cached=((p["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"))
        n = max(1, r["output_length"])
        d = await pdlib.complete(sess, D[rec["decode"]], prompt, n, min_tokens=n, extra={"ignore_eos": True})
        u = d["usage"] or {}
        rec.update(t_d_send=d["t_send"], t_first=d["t_first"], t_last=d["t_last"], n_out=d["n_out"],
                   d_prompt_tokens=u.get("prompt_tokens"), d_cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   error=p["error"] or d["error"], retried=bool(p.get("retried") or d.get("retried")))
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {e}"[:300])
        for k in ("t_send", "t_prefill_done", "t_first", "t_last"): rec.setdefault(k, None)
    finally:
        ev.set()
    out.write(json.dumps(rec) + "\n"); out.flush()
    return rec


async def main():
    T0 = time.time() + 3.0 - rows[0]["timestamp"]            # trace time 0 on the wall clock
    done = {r["chat_id"]: asyncio.Event() for r in rows}
    print(f"{len(rows)} requests ({sum(r['timestamp'] >= 0 for r in rows)} measured), trace time {rows[0]['timestamp']:.0f} .. "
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
