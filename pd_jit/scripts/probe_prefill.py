#!/usr/bin/env python
"""Time the prefill of prompts no cache can serve (fresh random tokens each call), one request at a
time: max_tokens=1, non-streaming, wall time from send to response. Also records the peak GPU memory
(NVML, 50 ms samples) seen during the whole probe.
  probe_prefill.py --url http://localhost:8200 --gpu 1 --lengths 256,1024,4096,16384,32768 --reps 5 --out results/x.json"""
import argparse, asyncio, json, statistics, threading, time
import pynvml
from pdlib import make_tokens, complete, client_session

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--lengths", default="256,1024,4096,16384,32768"); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--out", required=True); ap.add_argument("--seed0", type=int, default=1000)
a = ap.parse_args()
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(a.gpu)
peak = [pynvml.nvmlDeviceGetMemoryInfo(h).used]; stop = threading.Event()
def watch():
    while not stop.is_set():
        peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(h).used); stop.wait(0.05)
threading.Thread(target=watch, daemon=True).start()

async def main():
    rows = []; seed = a.seed0
    async with client_session() as s:
        await complete(s, a.url, make_tokens(1, 512), 1, stream=False)   # warm-up, not recorded
        for n in [int(x) for x in a.lengths.split(",")]:
            ts = []
            for _ in range(a.reps):
                seed += 1
                r = await complete(s, a.url, make_tokens(seed, n), 1, stream=False)
                if r["error"]:
                    print("ERROR", n, r["error"]); continue
                ts.append(r["t_last"] - r["t_send"])
            if ts:
                rows.append({"prompt_tokens": n, "times_s": ts, "median_s": statistics.median(ts),
                             "min_s": min(ts), "max_s": max(ts), "tok_per_s_median": n / statistics.median(ts)})
                print(f"{n:6d} tokens: median {statistics.median(ts)*1000:8.1f} ms  min {min(ts)*1000:8.1f}  max {max(ts)*1000:8.1f}  -> {n/statistics.median(ts):8.0f} tok/s")
    stop.set()
    json.dump({"rows": rows, "peak_gpu_used_bytes": peak[0], "url": a.url, "gpu": a.gpu, "when": time.strftime("%F %T")}, open(a.out, "w"), indent=1)
    print(f"peak GPU memory used during probe: {peak[0]/2**30:.3f} GiB")
asyncio.run(main())
