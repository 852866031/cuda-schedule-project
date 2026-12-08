#!/usr/bin/env python
"""Does the decode engine's own host-RAM tier hold a prompt after it was served once?
  A via <path>; a fresh filler via <path> pushes A out of D's GPU prefix cache; A again to D alone, max_tokens=1.
A reload from host RAM is fast; a recompute takes the prefill time of A."""
import argparse, asyncio, json, sys
from pdlib import make_tokens, client_session, scrape, diff
from pd_client import pd_request
ap = argparse.ArgumentParser()
ap.add_argument("--path", default="p2p"); ap.add_argument("--n", type=int, default=16384)
ap.add_argument("--filler", type=int, default=32768); ap.add_argument("--seed", type=int, default=9000)
ap.add_argument("--gen", type=int, default=16); ap.add_argument("--fillers", type=int, default=2)
a = ap.parse_args()
P, D = "http://localhost:8100", "http://localhost:8200"
KEYS = ("kv_offload_load_bytes", "kv_offload_store_bytes", "kv_offload_total_bytes", "cpu_cache_usage", "prefix_cache_hits", "prefix_cache_queries", "tiering_read_bytes", "tiering_chunk_hits", "prompt_tokens_total", "prompt_tokens_by_source")
async def main():
    A = make_tokens(a.seed, a.n); F = make_tokens(a.seed + 1, a.filler)
    async with client_session() as s:
        m0 = scrape(D, KEYS)
        r = await pd_request(s, a.path, P, D, A, a.gen, min_tokens=a.gen)
        await asyncio.sleep(2); m1 = scrape(D, KEYS)
        print(f"1. A ({a.n} tok) via {a.path}: ttft {r['ttft_s']:.3f}s err={r['error']}"); print("   D metrics:", json.dumps(diff(m0, m1)))
        for i in range(a.fillers):
            F = make_tokens(a.seed + 1 + i, a.filler)
            r = await pd_request(s, a.path, P, D, F, a.gen, min_tokens=a.gen)
            print(f"2. filler {i} ({a.filler} tok) via {a.path}: ttft {r['ttft_s']:.3f}s err={r['error']}")
        await asyncio.sleep(2); m2 = scrape(D, KEYS)
        r = await pd_request(s, "single", P, D, A, 1)
        await asyncio.sleep(2); m3 = scrape(D, KEYS)
        print(f"3. A again, D alone: ttft {r['ttft_s']:.3f}s err={r['error']}"); print("   D metrics:", json.dumps(diff(m2, m3)))
asyncio.run(main())
