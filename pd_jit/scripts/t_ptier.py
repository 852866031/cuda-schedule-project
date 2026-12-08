#!/usr/bin/env python
"""NIXL pull with a host-RAM tier on the prefill side: does prefill reload evicted earlier turns from
its host RAM, and how long does the whole request then take?
  1. A (earlier turns) through P and D.   2. fresh fillers through P and D push A out of both GPU caches.
  3. A + a new turn through P and D: prefill time, gap, and where each engine got its prompt tokens."""
import argparse, asyncio, json
from pdlib import make_tokens, client_session, scrape, diff
from pd_client import pd_request
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=16384); ap.add_argument("--new", type=int, default=512)
ap.add_argument("--filler", type=int, default=39360); ap.add_argument("--fillers", type=int, default=4)
ap.add_argument("--seed", type=int, default=31000); ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
P, D = "http://localhost:8100", "http://localhost:8200"
KEYS = ("prompt_tokens_by_source", "kv_offload_total_bytes")
async def main():
    async with client_session() as s:
        for rep in range(a.reps):
            A = make_tokens(a.seed + 100 * rep, a.n)
            r = await pd_request(s, "pull", P, D, A, 16, min_tokens=16)
            print(f"rep {rep}: 1. A ({a.n} tok) uncached: prefill {r['prefill_s']:.3f}s gap {r['gap_s']:.3f}s err={r['error']}")
            for i in range(a.fillers):
                f = await pd_request(s, "pull", P, D, make_tokens(a.seed + 100 * rep + 1 + i, a.filler), 4, min_tokens=4)
                if f["error"]: print("   filler error", f["error"])
            await asyncio.sleep(2)
            p0, d0 = scrape(P, KEYS), scrape(D, KEYS)
            r = await pd_request(s, "pull", P, D, A + make_tokens(a.seed + 100 * rep + 50, a.new), 16, min_tokens=16)
            await asyncio.sleep(1)
            short = lambda m: {k.split("{")[-1].rstrip("}").replace('source=', '').replace('transfer_type=', 'bytes ').replace('"', ''): int(v) for k, v in m.items()}
            print(f"       3. A + {a.new} new after eviction: prefill {r['prefill_s']:.3f}s gap {r['gap_s']:.3f}s ttft {r['ttft_s']:.3f}s n_out={r.get('n_out')} err={r['error']}")
            print("          P:", short(diff(p0, scrape(P, KEYS))), " D:", short(diff(d0, scrape(D, KEYS))))
asyncio.run(main())
