#!/usr/bin/env python
"""Sample at a fixed interval and write one CSV row per sample:
  - GPU memory in use per GPU (NVML), for the GPUs given with --gpus;
  - kvcached's own accounting of one instance (limit / used / preallocated bytes, read from its
    shared segment the way `kvctl list` reads it), if --ipc is given;
  - host RAM: MemAvailable and Unevictable from /proc/meminfo;
  - a few vLLM Prometheus gauges/counters from --metrics-url, if given.
Runs for --duration seconds or until SIGTERM/SIGINT."""
import argparse, csv, signal, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--interval", type=float, default=0.1)
ap.add_argument("--duration", type=float, default=1e9)
ap.add_argument("--gpus", default="0,1")
ap.add_argument("--ipc", default="")
ap.add_argument("--metrics-url", default="")
ap.add_argument("--metrics-interval", type=float, default=0.5)
args = ap.parse_args()

import pynvml
pynvml.nvmlInit()
gpus = [int(g) for g in args.gpus.split(",")]
handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in gpus]

get_kv_cache_limit = None
if args.ipc:
    try:
        from kvcached.cli.utils import get_kv_cache_limit
    except Exception as e:
        print("kvcached CLI utils unavailable:", e, file=sys.stderr)

WANT = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
        "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
        "vllm:request_success_total")
metrics = {k: "" for k in WANT}
lock = threading.Lock()
stop = threading.Event()


def scrape():
    while not stop.is_set():
        vals = {}
        try:
            body = urllib.request.urlopen(args.metrics_url, timeout=0.4).read().decode()
            for line in body.splitlines():
                for k in WANT:
                    if line.startswith(k + "{") or line.startswith(k + " "):
                        # counters with several label sets (e.g. request_success): add them up
                        try:
                            vals[k] = vals.get(k, 0.0) + float(line.rsplit(" ", 1)[-1])
                        except ValueError:
                            pass
        except Exception:
            pass
        with lock:
            for k in WANT:
                metrics[k] = vals.get(k, "")
        stop.wait(args.metrics_interval)


if args.metrics_url:
    threading.Thread(target=scrape, daemon=True).start()
signal.signal(signal.SIGTERM, lambda *a: stop.set())
signal.signal(signal.SIGINT, lambda *a: stop.set())


def meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemAvailable", "Unevictable", "Shmem"):
                out[k] = int(v.split()[0]) * 1024
    return out


with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t"] + [f"gpu{g}_used" for g in gpus] + ["kvc_limit", "kvc_used", "kvc_prealloc",
               "host_available", "host_unevictable", "host_shmem"] + [k.replace("vllm:", "") for k in WANT])
    t_end = time.time() + args.duration
    nxt = time.time()
    while not stop.is_set() and time.time() < t_end:
        t = time.time()
        used = [pynvml.nvmlDeviceGetMemoryInfo(h).used for h in handles]
        lim = usd = pre = ""
        if get_kv_cache_limit is not None:
            try:
                info = get_kv_cache_limit(args.ipc)
                if info is not None:
                    lim, usd, pre = info.total_size, info.used_size, info.prealloc_size
            except Exception:
                pass
        mi = meminfo()
        with lock:
            m = [metrics[k] for k in WANT]
        w.writerow([f"{t:.3f}", *used, lim, usd, pre, mi.get("MemAvailable", ""),
                    mi.get("Unevictable", ""), mi.get("Shmem", ""), *m])
        f.flush()
        nxt += args.interval
        d = nxt - time.time()
        if d > 0:
            stop.wait(d)
        else:
            nxt = time.time()
