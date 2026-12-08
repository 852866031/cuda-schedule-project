#!/usr/bin/env python
"""A steady decode load on one engine, with the arrival time of every output token (D13).
  decode_load.py --url http://localhost:8200 --streams 16 --prompt 1024 --out-tokens 5500 --out results/x.jsonl
Each stream is one request (random token prompt, max_tokens = min_tokens = --out-tokens). One line per
stream: {"i", "t_send", "tok_t": [time.time() of each streamed chunk], "error"}.
With --phases <bench json> --summary: token rate and gaps between tokens inside each phase of bench_xfer.py."""
import argparse, asyncio, json, os, statistics, sys, time
import aiohttp
from pdlib import make_tokens

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8200"); ap.add_argument("--streams", type=int, default=16)
ap.add_argument("--prompt", type=int, default=1024); ap.add_argument("--out-tokens", type=int, default=5500)
ap.add_argument("--out", required=True); ap.add_argument("--phases", default=""); ap.add_argument("--summary", action="store_true")
ap.add_argument("--control", default="", help="summary: a run without copies; compare the gaps before the same token positions")
ap.add_argument("--ref", default="", help="summary: shift the phases by (first request of --out) - (first request of --ref)")
a = ap.parse_args()


def summary():
    rows = [json.loads(x) for x in open(a.out)]
    phases = json.load(open(a.phases))["phases"]
    if a.ref:                                        # a run without copies, cut at the same offsets
        d = min(r["t_send"] for r in rows) - min(json.loads(x)["t_send"] for x in open(a.ref))
        phases = [{"name": ph["name"], "t0": ph["t0"] + d, "t1": ph["t1"] + d} for ph in phases]
    print(f"{'phase':10s} {'copies':>6s} {'copy GiB/s med (p5-p95)':>26s} {'tokens/s':>9s} {'ms/token per stream':>20s} {'gap p50':>8s} {'p99':>7s} {'max':>7s}")
    for ph in phases:
        gaps, n = [], 0
        for r in rows:
            t = r["tok_t"]
            n += sum(ph["t0"] <= x < ph["t1"] for x in t)
            gaps += [(y - x) * 1000 for x, y in zip(t, t[1:]) if ph["t0"] <= y < ph["t1"]]
        if not gaps:
            print(f"{ph['name']:10s} no tokens in this phase"); continue
        rate = n / (ph["t1"] - ph["t0"]); q = statistics.quantiles(gaps, n=100)
        sp = f"{ph['median']:.1f} ({ph['p5']:.1f}-{ph['p95']:.1f})" if ph.get("copies") else "-"
        print(f"{ph['name']:10s} {ph.get('copies', 0):6d} {sp:>26s} {rate:9.1f} {len(rows) / rate * 1000:20.2f} {statistics.median(gaps):8.1f} {q[98]:7.1f} {max(gaps):7.1f}")


async def one(s, i, model):
    row = {"i": i, "t_send": time.time(), "tok_t": [], "error": None}
    body = {"model": model, "prompt": make_tokens(880000 + i, a.prompt), "max_tokens": a.out_tokens,
            "min_tokens": a.out_tokens, "stream": True, "temperature": 0}
    try:
        async with s.post(a.url + "/v1/completions", json=body) as r:
            if r.status != 200:
                row["error"] = f"HTTP {r.status}: {(await r.text())[:200]}"; return row
            async for line in r.content:
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    row["tok_t"].append(time.time())
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        async with s.get(a.url + "/v1/models") as r:
            model = (await r.json())["data"][0]["id"]
        rows = await asyncio.gather(*[one(s, i, model) for i in range(a.streams)])
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("streams", len(rows), "errors", sum(bool(r["error"]) for r in rows), "tokens", sum(len(r["tok_t"]) for r in rows))

def by_position():
    """Mean gap before the tokens that arrived inside each phase, against the mean gap before the same token
    positions of the same streams in a run without copies (decode slows as the output grows, so the
    comparison has to be at equal output length, not at equal time)."""
    rows = {r["i"]: r["tok_t"] for r in map(json.loads, open(a.out))}
    ctl = {r["i"]: r["tok_t"] for r in map(json.loads, open(a.control))}
    print(f"{'phase':10s} {'tokens':>7s} {'position (median)':>18s} {'ms/token':>9s} {'control':>8s} {'diff ms':>8s} {'diff %':>7s}")
    for ph in json.load(open(a.phases))["phases"]:
        g, c, pos = [], [], []
        for i, t in rows.items():
            for k in range(1, len(t)):
                if ph["t0"] <= t[k] < ph["t1"] and k < len(ctl[i]):
                    g.append(t[k] - t[k - 1]); c.append(ctl[i][k] - ctl[i][k - 1]); pos.append(k)
        m, mc = statistics.mean(g) * 1000, statistics.mean(c) * 1000
        print(f"{ph['name']:10s} {len(g):7d} {int(statistics.median(pos)):18d} {m:9.2f} {mc:8.2f} {m - mc:8.2f} {(m / mc - 1) * 100:6.1f}%")


if a.summary and a.control:
    by_position()
elif a.summary:
    summary()
else:
    asyncio.run(main())
