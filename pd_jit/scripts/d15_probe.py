#!/usr/bin/env python
"""Smoke test for D15 on the engines of serve_lmc.sh (1 prefill + 1 decode), one request at a time:
  1. how long decode takes to load a prompt's KV from the LMCache server, by size (for the oracle's lead);
  2. whether the KV of the tokens decode generated is in the LMCache server afterwards;
  3. whether a turn that follows a pre-load of its earlier KV is served from decode's own GPU cache.
  d15_probe.py [--p-url ...] [--d-url ...] --out probe.json"""
import argparse, asyncio, json
import numpy as np
import pdlib

ap = argparse.ArgumentParser()
ap.add_argument("--p-url", default="http://localhost:8100"); ap.add_argument("--d-url", default="http://localhost:8201")
ap.add_argument("--out", required=True)
a = ap.parse_args()
GIB = pdlib.KV_BYTES_PER_TOKEN / 2**30
cached = lambda x: ((x["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
hits = lambda: pdlib.scrape(a.d_url, contains=("prefix_cache",))
def moved(b, c):
    """tokens decode took from its own GPU cache and from the LMCache server between two scrapes"""
    d = pdlib.diff(b, c); g = lambda k: next((v for n, v in d.items() if n.startswith(k)), 0.0)
    return {"own_gpu_cache": g("vllm:prefix_cache_hits_total"), "lmcache": g("vllm:external_prefix_cache_hits_total")}
ms = lambda r, k="t_last": (r[k] - r["t_send"]) * 1e3


async def main():
    res = {"load": [], "generated": [], "preload": []}
    async with pdlib.client_session() as s:
        await pdlib.complete(s, a.p_url, pdlib.make_tokens(1, 512), 1, stream=False)          # first-request costs
        await pdlib.complete(s, a.d_url, pdlib.make_tokens(1, 512), 1, stream=False)
        seed = 100
        for n in (1024, 2048, 4096, 8192, 16384, 32768):       # 1: load time by size
            for rep in range(3):
                seed += 1; toks = pdlib.make_tokens(seed, n)
                p = await pdlib.complete(s, a.p_url, toks, 1, stream=False); await asyncio.sleep(1.0)
                b = hits(); d = await pdlib.complete(s, a.d_url, toks, 1, stream=False); m = moved(b, hits())
                b = hits(); d2 = await pdlib.complete(s, a.d_url, toks, 1, stream=False); m2 = moved(b, hits())
                r = {"tokens": n, "gib": n * GIB, "prefill_ms": ms(p), "load_ms": ms(d), "load_cached": cached(d), "from": m,
                     "again_ms": ms(d2), "again_cached": cached(d2), "again_from": m2, "error": p["error"] or d["error"] or d2["error"]}
                res["load"].append(r); print(r, flush=True)
        x = np.array([r["gib"] for r in res["load"]]); y = np.array([r["load_ms"] for r in res["load"]])
        k, c = np.polyfit(x, y, 1)
        res["fit"] = {"fixed_ms": float(c), "ms_per_gib": float(k), "worst_over_fit": float((y / (c + k * x)).max())}
        print("fit:", res["fit"], flush=True)

        for rep in range(3):                                   # 2: generated tokens
            seed += 1; toks = pdlib.make_tokens(seed, 4096)
            await pdlib.complete(s, a.p_url, toks, 1, stream=False)
            d = await pdlib.complete(s, a.d_url, toks, 256, min_tokens=256, extra={"return_token_ids": True}); await asyncio.sleep(2.0)
            nxt = toks + d["out_token_ids"]
            p = await pdlib.complete(s, a.p_url, nxt, 1, stream=False)       # prefill holds the 4,096 itself; more = from LMCache
            r = {"prompt": 4096, "generated": len(d["out_token_ids"]), "prefill_cached_of_prompt_plus_generated": cached(p),
                 "error": d["error"] or p["error"]}
            res["generated"].append(r); print(r, flush=True)

        for n in (4096, 8192, 16384):                          # 3: pre-load, then the turn
            seed += 1; toks = pdlib.make_tokens(seed, n + 512)
            await pdlib.complete(s, a.p_url, toks[:n], 1, stream=False); await asyncio.sleep(1.0)       # the earlier turn's KV reaches host RAM
            b = hits(); pre = await pdlib.complete(s, a.d_url, toks[:n], 1, stream=False); m_pre = moved(b, hits())
            await pdlib.complete(s, a.p_url, toks, 1, stream=False)
            b = hits(); d = await pdlib.complete(s, a.d_url, toks, 16, min_tokens=16); m = moved(b, hits())
            seed += 1; toks = pdlib.make_tokens(seed, n + 512)                                          # the same without the pre-load
            await pdlib.complete(s, a.p_url, toks[:n], 1, stream=False); await asyncio.sleep(1.0)
            await pdlib.complete(s, a.p_url, toks, 1, stream=False)
            b = hits(); d0 = await pdlib.complete(s, a.d_url, toks, 16, min_tokens=16); m0 = moved(b, hits())
            r = {"earlier_tokens": n, "preload_ms": ms(pre), "preload_from": m_pre,
                 "turn_first_token_ms_after_preload": ms(d, "t_first"), "turn_from": m, "turn_cached": cached(d),
                 "turn_first_token_ms_no_preload": ms(d0, "t_first"), "no_preload_from": m0, "no_preload_cached": cached(d0)}
            res["preload"].append(r); print(r, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)

asyncio.run(main())
