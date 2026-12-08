#!/usr/bin/env python
"""Early load that touches decode only, one request at a time, on the host-RAM tier + peer tier path
(P on :8100, D on :8200 under kvcached; scripts/serve_8b_p2p.sh).

A session's next turn = E earlier tokens + N new tokens. Before each turn the earlier tokens are served
once through P and D, so P has them in its GPU cache and D has them in its own host RAM; then (except
in mode `hit`) fillers sent to D alone push them out of D's GPU cache.
  cold    the turn goes to P, then to D. D loads E from its own host RAM and N from P.        (arm B)
  wait    at the moment the turn goes to P, a request holding only E (max_tokens=1) goes to D alone,
          so D loads E from its own host RAM while P computes; D gets the turn when P has answered
          and that load is done. P receives one request, the same as in `cold`.              (arm C)
  nowait  the same, but D gets the turn as soon as P has answered.
  hit     E is still in D's GPU cache when the turn is sent.                                 (arm A on a hit)
Times are wall-clock from sending the turn to P. D's idle prefix cache is set to --retention tokens."""
import argparse, asyncio, json, statistics, time, uuid
from pdlib import make_tokens, client_session, scrape, diff, complete
from pd_client import P_P2P_PORT

ap = argparse.ArgumentParser()
ap.add_argument("--earlier", default="4096,7168,14336"); ap.add_argument("--new", default="768,4096")
ap.add_argument("--reps", type=int, default=5); ap.add_argument("--retention", type=int, default=16000)
ap.add_argument("--ipc", default="pd_d0"); ap.add_argument("--seed", type=int, default=61000)
ap.add_argument("--modes", default="cold,wait,nowait,hit")
ap.add_argument("--fillers", type=int, default=2); ap.add_argument("--filler-tokens", type=int, default=8192)
ap.add_argument("--out", required=True)
a = ap.parse_args()
P, D = "http://localhost:8100", "http://localhost:8200"
SRC = ("prompt_tokens_by_source",)
med = statistics.median


def short(m):
    return {k.split("source=")[-1].strip('"}'): int(v) for k, v in m.items() if v}


async def pd(s, prompt, n_out):
    """One request through P and then D on the peer-tier path. Returns (p, d)."""
    rid = str(uuid.uuid4())
    p = await complete(s, P, prompt, 1, stream=False, headers={"X-Request-Id": rid},
                       extra={"kv_transfer_params": {"remote_decoder": {"kv_request_id": rid}}})
    if p["error"]: raise RuntimeError("P: " + p["error"])
    d = await d_turn(s, prompt, n_out, rid)
    return p, d


async def d_turn(s, prompt, n_out, rid):
    d = await complete(s, D, prompt, n_out, min_tokens=n_out, headers={"X-Request-Id": rid},
                       extra={"kv_transfer_params": {"remote_prefiller": {"kv_request_id": rid, "remote_host": "localhost",
                                                                         "remote_port": P_P2P_PORT}}})
    if d["error"] or not d["t_first"]: raise RuntimeError("D: " + str(d["error"] or "no output"))
    return d


async def turn(s, mode, earlier, new):
    prompt = earlier + new
    rid = str(uuid.uuid4())
    t0 = time.time()
    early = None
    if mode in ("wait", "nowait"):
        early = asyncio.create_task(complete(s, D, earlier, 1))          # D alone: no request on P
    p = await complete(s, P, prompt, 1, stream=False, headers={"X-Request-Id": rid},
                       extra={"kv_transfer_params": {"remote_decoder": {"kv_request_id": rid}}})
    if p["error"]: raise RuntimeError("P: " + p["error"])
    e = None
    if mode == "wait":
        e = await early
    t_d = time.time()
    d = await d_turn(s, prompt, 16, rid)
    if mode == "nowait":
        e = await early
    if e and e["error"]: raise RuntimeError("early: " + e["error"])
    return {"ttft": d["t_first"] - t0, "prefill": p["t_last"] - t0, "gap": d["t_first"] - p["t_last"],
            "d_leg": d["t_first"] - t_d, "early": (e["t_last"] - e["t_send"]) if e else None}


async def main():
    import kvcached.control as ctl
    print("retention ->", a.retention, ctl.set_prefix_cache_retention_limit(a.retention, instance_name=a.ipc).get("status"), flush=True)
    res = {"when": time.strftime("%F %T"), "args": vars(a), "rows": []}
    seed = a.seed
    async with client_session(total_timeout=120) as s:
        for _ in range(3):                                   # warm both engines and the peer connection
            seed += 1
            await pd(s, make_tokens(seed, 2048), 4)
        for n_e in [int(x) for x in a.earlier.split(",")]:
            for n_new in [int(x) for x in a.new.split(",")]:
                for mode in a.modes.split(","):
                    runs = []; src = None
                    for _ in range(a.reps):
                        seed += 1
                        earlier, new = make_tokens(seed, n_e), make_tokens(seed + 500000, n_new)
                        await pd(s, earlier, 1)              # previous turn: E on P's GPU, in D's host RAM and GPU
                        await asyncio.sleep(0.5)
                        if mode != "hit":                    # push E out of D's GPU cache
                            for i in range(a.fillers):
                                f = await complete(s, D, make_tokens(seed + 700000 + i * 1000, a.filler_tokens), 1)
                                if f["error"]: raise RuntimeError("filler: " + f["error"])
                            await asyncio.sleep(0.5)
                        d0 = scrape(D, SRC)
                        runs.append(await turn(s, mode, earlier, new))
                        await asyncio.sleep(0.5)
                        src = short(diff(d0, scrape(D, SRC)))
                    row = {"earlier": n_e, "new": n_new, "mode": mode, "runs": runs, "d_tokens_by_source_last": src}
                    for k in ("ttft", "prefill", "gap", "d_leg", "early"):
                        v = [r[k] for r in runs if r.get(k) is not None]
                        row[k + "_med"] = med(v) if v else None
                        row[k + "_max"] = max(v) if v else None
                    res["rows"].append(row)
                    f = lambda v: f"{v*1000:7.1f}" if v is not None else "      -"
                    print(f"earlier {n_e:6d} + new {n_new:5d}  {mode:6s}  TTFT {f(row['ttft_med'])} ms (max {f(row['ttft_max'])})  prefill {f(row['prefill_med'])}  gap {f(row['gap_med'])}  turn on D {f(row['d_leg_med'])}  early load {f(row['early_med'])}   D last: {src}", flush=True)
                    json.dump(res, open(a.out, "w"), indent=1)
    res["d_limit"] = str(ctl.get_instance_memory_limit(a.ipc))[:600]
    json.dump(res, open(a.out, "w"), indent=1)

asyncio.run(main())
