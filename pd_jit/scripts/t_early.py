#!/usr/bin/env python
"""Early load on NIXL pull, one request at a time (P on :8100, D on :8200 under kvcached).

A session's next turn = E earlier tokens (P has their KV in its GPU cache; D has nothing) + N new tokens.
Four ways to serve it, each on fresh tokens:
  cold    P, then D; D pulls the whole prompt from P.                        (arm B)
  early1  at the moment the turn is sent to P, a second request holding only the E earlier tokens goes
          through P and D with max_tokens=1, so D pulls them early; D gets the turn as soon as P answers.
  early2  the same, but D gets the turn only after the early pull has finished.   (arm C)
  early3  the early request goes to P first; when P has answered it, the turn goes to P and the early
          request goes on to D at the same moment; D gets the turn after both are done. Time is counted
          from sending the early request.
  hit     D already has the E earlier tokens in its GPU cache before the turn is sent.  (arm A on a hit)
Times are wall-clock from sending the turn to P. D's idle prefix cache is set to --retention tokens."""
import argparse, asyncio, json, statistics, time
from pdlib import make_tokens, client_session, scrape, diff, complete
from pd_client import pd_request

ap = argparse.ArgumentParser()
ap.add_argument("--earlier", default="4096,7168,14336"); ap.add_argument("--new", default="768,4096")
ap.add_argument("--reps", type=int, default=5); ap.add_argument("--retention", type=int, default=16000)
ap.add_argument("--ipc", default="pd_d0"); ap.add_argument("--seed", type=int, default=41000)
ap.add_argument("--modes", default="cold,early1,early2,hit")
ap.add_argument("--out", required=True)
a = ap.parse_args()
P, D = "http://localhost:8100", "http://localhost:8200"
PKV = {"kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
                              "remote_block_ids": None, "remote_host": None, "remote_port": None}}
SRC = ("prompt_tokens_by_source",)
med = lambda x: statistics.median(x)


def short(m):
    return {k.split("source=")[-1].strip('"}'): int(v) for k, v in m.items() if v}


async def turn(s, mode, earlier, new):
    """Returns ttft, prefill, gap, early (duration of the early request, sent to finished) in seconds."""
    prompt = earlier + new
    if mode == "hit":
        w = await pd_request(s, "pull", P, D, earlier, 1)
        if w["error"]: raise RuntimeError(w["error"])
        await asyncio.sleep(0.3)
    t0 = time.time()
    early = None; legs = {}
    if mode == "early3":
        wp = await complete(s, P, earlier, 1, stream=False, extra=PKV)
        if wp["error"] or not wp.get("kv_transfer_params"):
            raise RuntimeError(wp["error"] or "no kv_transfer_params (early)")
        legs["early_p"] = wp["t_last"] - t0
        wd_task = asyncio.create_task(complete(s, D, earlier, 1, extra={"kv_transfer_params": wp["kv_transfer_params"]}))
        t1 = time.time()
        p = await complete(s, P, prompt, 1, stream=False, extra=PKV)
        wd = await wd_task
        if p["error"] or wd["error"] or not p.get("kv_transfer_params"):
            raise RuntimeError(p["error"] or wd["error"] or "no kv_transfer_params")
        legs["early_d"] = wd["t_last"] - t1
        d = await complete(s, D, prompt, 16, min_tokens=16, extra={"kv_transfer_params": p["kv_transfer_params"]})
        if d["error"] or not d["t_first"]:
            raise RuntimeError(d["error"] or "no output")
        return {"ttft": d["t_first"] - t0, "prefill": p["t_last"] - t1, "gap": d["t_first"] - max(p["t_last"], wd["t_last"]),
                "early": wd["t_last"] - t0, **legs}
    if mode in ("early1", "early2"):
        early = asyncio.create_task(pd_request(s, "pull", P, D, earlier, 1))
    p = await complete(s, P, prompt, 1, stream=False, extra=PKV)
    if p["error"] or not p.get("kv_transfer_params"):
        raise RuntimeError(p["error"] or "no kv_transfer_params")
    w = None
    if mode == "early2":
        w = await early
    d = await complete(s, D, prompt, 16, min_tokens=16, extra={"kv_transfer_params": p["kv_transfer_params"]})
    if mode == "early1":
        w = await early
    if d["error"] or not d["t_first"] or (w and w["error"]):
        raise RuntimeError(d["error"] or (w and w["error"]) or "no output")
    if w:
        legs = {"early_p": w["p"]["t_last"] - w["p"]["t_send"], "early_d": w["d"]["t_last"] - w["d"]["t_send"]}
    return {"ttft": d["t_first"] - t0, "prefill": p["t_last"] - t0, "gap": d["t_first"] - p["t_last"],
            "early": (w["d"]["t_last"] - t0) if w else None, **legs}


async def main():
    import kvcached.control as ctl
    print("retention ->", a.retention, ctl.set_prefix_cache_retention_limit(a.retention, instance_name=a.ipc).get("status"), flush=True)
    res = {"when": time.strftime("%F %T"), "args": vars(a), "rows": []}
    seed = a.seed
    async with client_session() as s:
        for _ in range(3):                                   # warm both engines and the NIXL connection
            seed += 1
            await pd_request(s, "pull", P, D, make_tokens(seed, 2048), 4, min_tokens=4)
        for n_e in [int(x) for x in a.earlier.split(",")]:
            for n_new in [int(x) for x in a.new.split(",")]:
                for mode in a.modes.split(","):
                    runs = []; src = None
                    for _ in range(a.reps):
                        seed += 1
                        earlier, new = make_tokens(seed, n_e), make_tokens(seed + 500000, n_new)
                        r0 = await complete(s, P, earlier, 1, stream=False)     # earlier turns into P's GPU cache
                        if r0["error"]: raise RuntimeError(r0["error"])
                        await asyncio.sleep(0.3)
                        d0 = scrape(D, SRC)
                        runs.append(await turn(s, mode, earlier, new))
                        await asyncio.sleep(0.5)
                        src = short(diff(d0, scrape(D, SRC)))
                    row = {"earlier": n_e, "new": n_new, "mode": mode, "runs": runs, "d_tokens_by_source_last": src}
                    for k in ("ttft", "prefill", "gap", "early", "early_p", "early_d"):
                        v = [r[k] for r in runs if r.get(k) is not None]
                        row[k + "_med"] = med(v) if v else None
                    res["rows"].append(row)
                    f = lambda v: f"{v*1000:7.1f}" if v is not None else "      -"
                    print(f"earlier {n_e:6d} + new {n_new:5d}  {mode:6s}  TTFT {f(row['ttft_med'])} ms  prefill {f(row['prefill_med'])}  gap {f(row['gap_med'])}  early done {f(row['early_med'])} (P leg {f(row['early_p_med'])}, D leg {f(row['early_d_med'])})   D last: {src}", flush=True)
    res["d_limit"] = str(ctl.get_instance_memory_limit(a.ipc))[:600]
    json.dump(res, open(a.out, "w"), indent=1)

asyncio.run(main())
