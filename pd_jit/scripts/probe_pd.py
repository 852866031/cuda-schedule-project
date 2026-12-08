#!/usr/bin/env python
"""One request at a time through P and D on one transfer path, fresh random prompts.
  probe_pd.py --path pull --lengths 1024,4096,16384,32768 --reps 3 --max-tokens 16 --out results/x.json"""
import argparse, asyncio, json, statistics, time
from pdlib import KV_BYTES_PER_TOKEN, make_tokens, client_session
from pd_client import pd_request

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True); ap.add_argument("--p-url", default="http://localhost:8100")
ap.add_argument("--d-url", default="http://localhost:8200")
ap.add_argument("--lengths", default="1024,4096,16384,32768"); ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=16); ap.add_argument("--seed0", type=int, default=5000)
ap.add_argument("--p2p-concurrent", action="store_true"); ap.add_argument("--out", required=True)
ap.add_argument("--pause", type=float, default=1.0)
a = ap.parse_args()

def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

async def main():
    rows = []; seed = a.seed0
    async with client_session() as s:
        w = await pd_request(s, a.path, a.p_url, a.d_url, make_tokens(seed, 512), 4, p2p_concurrent=a.p2p_concurrent)
        print("warm-up:", "ERROR " + str(w["error"]) if w["error"] else f"ok, {w.get('n_out')} tokens, text={w.get('text')!r}")
        for n in [int(x) for x in a.lengths.split(",")]:
            rs = []
            for _ in range(a.reps):
                seed += 1
                r = await pd_request(s, a.path, a.p_url, a.d_url, make_tokens(seed, n), a.max_tokens,
                                     min_tokens=a.max_tokens, p2p_concurrent=a.p2p_concurrent)
                if not r["error"] and not r.get("n_out"):
                    r["error"] = "no output token (the engine failed the request)"
                if r["error"]:
                    print("ERROR", n, r["error"])
                rs.append({k: r.get(k) for k in ("prompt_tokens", "error", "ttft_s", "total_s", "prefill_s", "gap_s", "n_out")})
                await asyncio.sleep(a.pause)
            ok = [r for r in rs if not r["error"]]
            row = {"prompt_tokens": n, "kv_gib": n * KV_BYTES_PER_TOKEN / 2**30, "n_ok": len(ok), "runs": rs,
                   "ttft_s": med([r["ttft_s"] for r in ok]), "prefill_s": med([r["prefill_s"] for r in ok]),
                   "gap_s": med([r["gap_s"] for r in ok])}
            rows.append(row)
            f = lambda x: "   n/a" if x is None else f"{x*1000:7.0f}"
            print(f"{n:6d} tok ({row['kv_gib']:.2f} GiB KV): ok {len(ok)}/{len(rs)}  TTFT {f(row['ttft_s'])} ms  prefill {f(row['prefill_s'])} ms  gap(prefill end -> first token) {f(row['gap_s'])} ms")
    json.dump({"path": a.path, "rows": rows, "when": time.strftime("%F %T"), "args": vars(a)}, open(a.out, "w"), indent=1)
asyncio.run(main())
