#!/usr/bin/env python
"""Step 0 item 3: the three times, one request at a time, on the host-RAM path (P on :8100, D on :8200,
D under kvcached as instance --ipc).

parts (run in this order in one engine session; --parts a,c,m,r):
  a  prefill of a new turn on P, on top of earlier turns P already holds in GPU memory.
  c  D loads earlier turns from its own host-RAM tier, pages already mapped: the prompt is pushed out
     of GPU memory by two 26,240-token fillers (also reloaded from host RAM), then sent to D alone.
  m  the same reload with kvcached's idle prefix cache set to 0, so the pages were unmapped when the
     previous request ended and have to be mapped again: reload + mapping.
  r  raising the limit: (idle) limit 1 GiB, raise to full, send the request 10 ms later;
     (waiting) limit 1 GiB, send the request, raise 2 s later; time from the raise to the first token.
Every timed request to D asks for 1 token. Times are wall-clock from send to first token."""
import argparse, asyncio, json, statistics, time
from pdlib import KV_BYTES_PER_TOKEN, make_tokens, client_session, scrape, diff, complete
from pd_client import pd_request

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="a,c,m,r"); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--sizes", default="6560,13120,26240,39360")
ap.add_argument("--ipc", default="pd_d0"); ap.add_argument("--full-gib", type=float, default=8.0)
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=20000)
a = ap.parse_args()
P, D = "http://localhost:8100", "http://localhost:8200"
GIB = 2**30
res = {"when": time.strftime("%F %T"), "args": vars(a)}
LOADKEYS = ("kv_offload_total_bytes", "kv_offload_total_time", "prompt_tokens_by_source")


def med(x): return statistics.median(x) if x else None
def show(label, ts): print(f"  {label}: median {med(ts)*1000:8.1f} ms   min {min(ts)*1000:8.1f}   max {max(ts)*1000:8.1f}   (n={len(ts)})", flush=True)


async def single(s, toks, max_tokens=1):
    r = await pd_request(s, "single", P, D, toks, max_tokens)
    if r["error"] or not r.get("n_out"):
        raise RuntimeError(f"request failed: {r['error']}")
    return r["ttft_s"]


async def part_a(s):
    print("part a: prefill of a new turn on P, earlier turns in P's GPU memory", flush=True)
    rows = []; seed = a.seed
    for n_e in (8192, 32768):
        for n_new in (256, 512, 1024, 2048, 4096):
            ts = []
            for _ in range(a.reps):
                seed += 1
                earlier = make_tokens(seed, n_e)
                r0 = await complete(s, P, earlier, 1, stream=False)           # earlier turns into P's cache
                r = await complete(s, P, earlier + make_tokens(seed + 500000, n_new), 1, stream=False)
                if r0["error"] or r["error"]:
                    raise RuntimeError(r0["error"] or r["error"])
                ts.append(r["t_last"] - r["t_send"])
            rows.append({"earlier_tokens": n_e, "new_tokens": n_new, "times_s": ts, "median_s": med(ts)})
            show(f"earlier {n_e:6d} + new {n_new:5d}", ts)
    res["a"] = rows


async def seed_prompts(s, sizes):
    """Put each prompt (and the two fillers) into D's host-RAM tier by serving it once through P."""
    prompts = {n: make_tokens(a.seed + 100 + i, n) for i, n in enumerate(sizes)}
    fillers = [make_tokens(a.seed + 200 + i, 26240) for i in range(2)]
    for toks in list(prompts.values()) + fillers:
        r = await pd_request(s, "p2p", P, D, toks, 1)
        if r["error"]:
            raise RuntimeError(r["error"])
    await asyncio.sleep(3)
    return prompts, fillers


async def part_c(s, prompts, fillers):
    print("part c: D reloads earlier turns from its own host RAM, pages already mapped", flush=True)
    rows = []
    for n, toks in prompts.items():
        ts = []; srcs = []
        for _ in range(a.reps):
            for f in fillers:
                await single(s, f)
            m0 = scrape(D, LOADKEYS)
            ts.append(await single(s, toks))
            await asyncio.sleep(0.3)
            srcs.append(diff(m0, scrape(D, LOADKEYS)))
        rows.append({"tokens": n, "kv_gib": n * KV_BYTES_PER_TOKEN / GIB, "times_s": ts, "median_s": med(ts), "d_metrics_last": srcs[-1]})
        show(f"{n:6d} tokens ({n*KV_BYTES_PER_TOKEN/GIB:.2f} GiB)", ts)
        print("    last run, D:", json.dumps(srcs[-1]), flush=True)
    res["c"] = rows


async def part_m(s, prompts, ctl):
    print("part m: the same reload with idle prefix cache = 0 (pages unmapped between requests)", flush=True)
    print("   set retention 0:", ctl.set_prefix_cache_retention_limit(0, instance_name=a.ipc).get("status"))
    await asyncio.sleep(2)
    rows = []
    for n, toks in prompts.items():
        await single(s, toks)                     # not timed: leaves the pool in the unmapped state
        ts = []; srcs = []
        for _ in range(a.reps):
            await asyncio.sleep(1.0)
            m0 = scrape(D, LOADKEYS)
            ts.append(await single(s, toks))
            await asyncio.sleep(0.3)
            srcs.append(diff(m0, scrape(D, LOADKEYS)))
        rows.append({"tokens": n, "kv_gib": n * KV_BYTES_PER_TOKEN / GIB, "times_s": ts, "median_s": med(ts), "d_metrics_last": srcs[-1]})
        show(f"{n:6d} tokens ({n*KV_BYTES_PER_TOKEN/GIB:.2f} GiB)", ts)
        print("    last run, D:", json.dumps(srcs[-1]), flush=True)
    res["m"] = rows


async def part_r(s, prompts, ctl):
    print("part r: raising the limit (idle prefix cache still 0)", flush=True)
    full = int(a.full_gib * GIB); low = 1 * GIB
    n = 13120; toks = prompts[n]
    rows = {"idle": [], "waiting": []}
    for _ in range(a.reps):
        ctl.set_instance_memory_limit(low, instance_name=a.ipc); await asyncio.sleep(2)
        t_r = time.time(); ctl.set_instance_memory_limit(full, instance_name=a.ipc); t_call = time.time() - t_r
        await asyncio.sleep(0.01)
        rows["idle"].append({"ttft_s": await single(s, toks), "call_s": t_call})
        await asyncio.sleep(1)
    show(f"idle: raise, then {n} tokens 10 ms later, send -> first token", [x["ttft_s"] for x in rows["idle"]])
    show("idle: the raise call itself", [x["call_s"] for x in rows["idle"]])
    for _ in range(a.reps):
        ctl.set_instance_memory_limit(low, instance_name=a.ipc); await asyncio.sleep(2)
        t_send = time.time()
        task = asyncio.create_task(pd_request(s, "single", P, D, toks, 1))
        await asyncio.sleep(2.0)
        early = task.done()
        t_r = time.time(); await asyncio.to_thread(ctl.set_instance_memory_limit, full, instance_name=a.ipc)
        r = await task
        if r["error"] or not r.get("n_out"):
            print("   waiting request failed:", r["error"]); rows["waiting"].append({"error": str(r["error"])}); continue
        rows["waiting"].append({"raise_to_first_s": r["t0"] + r["ttft_s"] - t_r, "finished_before_raise": early,
                                "send_to_first_s": r["ttft_s"]})
        await asyncio.sleep(1)
    ok = [x for x in rows["waiting"] if "raise_to_first_s" in x]
    if ok:
        show(f"waiting: {n} tokens sent under a 1 GiB limit, raise 2 s later, raise -> first token", [x["raise_to_first_s"] for x in ok])
        print("   finished before the raise:", [x["finished_before_raise"] for x in ok])
    res["r"] = rows


async def main():
    parts = a.parts.split(",")
    ctl = None
    if "m" in parts or "r" in parts:
        from kvcached import control as ctl
    sizes = [int(x) for x in a.sizes.split(",")]
    async with client_session() as s:
        try:
            if "a" in parts: await part_a(s)
            if set(parts) & {"c", "m", "r"}:
                prompts, fillers = await seed_prompts(s, sorted(set(sizes) | {13120}))
                run = {n: prompts[n] for n in sizes}
                if "c" in parts: await part_c(s, run, fillers)
                if "m" in parts: await part_m(s, run, ctl)
                if "r" in parts: await part_r(s, prompts, ctl)
        finally:
            json.dump(res, open(a.out, "w"), indent=1)
asyncio.run(main())
