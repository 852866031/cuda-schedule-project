#!/usr/bin/env python
"""Raw copy speeds on this machine (D13): host RAM <-> GPU memory and GPU -> GPU, without a vLLM engine
doing the copies. The host-RAM side is prepared the way vLLM's host-RAM tier prepares it (a file in
/dev/shm, mapped, populated, registered with cudaHostRegister), and the batched copies go through the same
call vLLM uses (vllm._custom_ops.swap_blocks_batch -> cuMemcpyBatchAsync).

  bench_xfer.py --out results/x.json [--dst 1] [--src 0] [--gib 2] [--suite] [--busy]
     --suite  also run the one-off comparisons (pageable / pinned / registered, descriptor sizes, memcpy)
     --busy   keep the destination GPU computing in this same process (a matmul loop on its own stream)
  The timed phases (always run): 15 s nothing, 15 s host->GPU in 64 KiB pieces, 5 s nothing, 15 s GPU->GPU
  one copy, 5 s nothing, 15 s GPU->host in 64 KiB pieces, 10 s host->GPU one copy, 5 s nothing, 15 s GPU->GPU
  in the other direction (--dst is the source), 5 s nothing. Each copy moves --gib.
     --busy-kind memcpy   the work is a 4 GiB copy inside the destination GPU's memory instead
     --busy-only N        only do the work for N s and write its timestamps (copies come from another process)
  Phase start/end times (time.time()) are written out so a decode load measured elsewhere can be cut by them.
"""
import argparse, ctypes, json, mmap, os, statistics, threading, time
import torch
from vllm import _custom_ops as ops

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dst", type=int, default=1); ap.add_argument("--src", type=int, default=0)
ap.add_argument("--gib", type=float, default=2.0)
ap.add_argument("--suite", action="store_true"); ap.add_argument("--busy", action="store_true")
ap.add_argument("--busy-kind", default="matmul", choices=["matmul", "memcpy", "small", "roundtrip"],
                help="work on the destination GPU: matrix products, or a 4 GiB copy inside its own memory")
ap.add_argument("--busy-only", type=float, default=0, help="do only the work for this many seconds, no copies")
ap.add_argument("--plan", default="full", choices=["full", "part3"], help="part3: the seven phases of D13 part 3")
ap.add_argument("--scale", type=float, default=1.0, help="multiply every phase length")
a = ap.parse_args()

GIB = 1 << 30
S = int(a.gib * GIB)
DST, SRC = torch.device(f"cuda:{a.dst}"), torch.device(f"cuda:{a.src}")
res = {"when": time.strftime("%F %T"), "args": vars(a), "suite": {}, "phases": []}

# ---- buffers -------------------------------------------------------------------------------------------
g_dst = torch.empty(S, dtype=torch.uint8, device=DST); g_dst.fill_(1)
g_src = torch.empty(S, dtype=torch.uint8, device=SRC); g_src.fill_(2)
torch.cuda.synchronize(DST); torch.cuda.synchronize(SRC)

path = f"/dev/shm/d13_bench_{os.getpid()}.mmap"
fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
os.ftruncate(fd, S)
mm = mmap.mmap(fd, S, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
os.unlink(path)                                    # the mapping stays valid; nothing is left behind
mm.madvise(getattr(mmap, "MADV_POPULATE_WRITE", 23), 0, S)
h_shm = torch.frombuffer(memoryview(mm), dtype=torch.uint8)
with torch.cuda.device(DST):
    rc = torch.cuda.cudart().cudaHostRegister(h_shm.data_ptr(), S, 0)
res["cudaHostRegister_rc"] = int(getattr(rc, "value", rc))
cs = torch.cuda.Stream(device=DST)                 # every copy runs on this stream, as vLLM uses its own


def sync():
    cs.synchronize(); torch.cuda.default_stream(SRC).synchronize()


def descs(src_base, dst_base, piece, shuffle_dst=True):
    n = S // piece
    idx = torch.arange(n, dtype=torch.int64)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)) if shuffle_dst else idx
    return (src_base + idx * piece), (dst_base + perm * piece), torch.full((n,), piece, dtype=torch.int64)


def batch(src_base, dst_base, piece, any_order):
    sp, dp, sz = descs(src_base, dst_base, piece)

    def f():
        with torch.cuda.device(DST), torch.cuda.stream(cs):
            ops.swap_blocks_batch(sp, dp, sz, is_src_access_order_any=any_order)
    return f


def big(dst, src):
    def f():
        with torch.cuda.stream(cs):
            dst.copy_(src, non_blocking=True)
    return f


def timed(f, reps=5):
    out = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); f(); sync(); out.append(a.gib / (time.perf_counter() - t))
    return out


def rec(name, v):
    res["suite"][name] = {"gib_per_s": [round(x, 2) for x in v], "median": round(statistics.median(v), 2)}
    print(f"{name:46s} median {statistics.median(v):7.2f} GiB/s   min {min(v):7.2f}  max {max(v):7.2f}", flush=True)


K64, M1 = 64 << 10, 1 << 20
COPIES = {
    "h2d_64k": batch(h_shm.data_ptr(), g_dst.data_ptr(), K64, True),
    "d2h_64k": batch(g_dst.data_ptr(), h_shm.data_ptr(), K64, False),
    "h2d_one": batch(h_shm.data_ptr(), g_dst.data_ptr(), S, True),
    "p2p_one": big(g_dst, g_src),
    "p2p_out": big(g_src, g_dst),                  # the destination GPU is the source here
}

# ---- one-off comparisons (idle only) -------------------------------------------------------------------
if a.suite:
    h_page = torch.empty(S, dtype=torch.uint8); h_page.fill_(3)
    h_pin = torch.empty(S, dtype=torch.uint8).pin_memory(); h_pin.fill_(4)
    h_page2 = torch.empty(S, dtype=torch.uint8); h_page2.fill_(5)

    def memmove(dst, src):
        return lambda: ctypes.memmove(dst.data_ptr(), src.data_ptr(), S)
    rec("host memcpy, ordinary -> ordinary, 1 thread", timed(memmove(h_page2, h_page)))
    rec("host memcpy, /dev/shm -> ordinary, 1 thread", timed(memmove(h_page2, h_shm)))
    rec("host->GPU one copy, pageable host RAM", timed(big(g_dst, h_page)))
    rec("host->GPU one copy, pinned (cudaHostAlloc)", timed(big(g_dst, h_pin)))
    rec("host->GPU one copy, /dev/shm registered", timed(COPIES["h2d_one"]))
    rec("host->GPU 1 MiB pieces, /dev/shm registered", timed(batch(h_shm.data_ptr(), g_dst.data_ptr(), M1, True)))
    rec("host->GPU 64 KiB pieces, /dev/shm registered", timed(COPIES["h2d_64k"]))
    rec("host->GPU 64 KiB pieces, pinned (cudaHostAlloc)", timed(batch(h_pin.data_ptr(), g_dst.data_ptr(), K64, True)))
    rec("GPU->host one copy, pinned (cudaHostAlloc)", timed(big(h_pin, g_dst)))
    rec("GPU->host one copy, /dev/shm registered", timed(batch(g_dst.data_ptr(), h_shm.data_ptr(), S, False)))
    rec("GPU->host 64 KiB pieces, /dev/shm registered", timed(COPIES["d2h_64k"]))
    rec("GPU->GPU one copy", timed(COPIES["p2p_one"]))
    try:
        rec("GPU->GPU 64 KiB pieces (same batched call)", timed(batch(g_src.data_ptr(), g_dst.data_ptr(), K64, False)))
    except Exception as e:                           # the batched call may not accept two devices
        res["suite"]["GPU->GPU 64 KiB pieces"] = {"error": repr(e)[:300]}; print("GPU->GPU 64 KiB pieces failed:", repr(e)[:200])
    del h_page, h_pin, h_page2

# ---- timed phases --------------------------------------------------------------------------------------
busy_times, stop = [], threading.Event()
lat_down, lat_up = [], []                          # roundtrip only: seconds per small copy, host->GPU and GPU->host
if a.busy:
    def work():
        bs = torch.cuda.Stream(device=DST)
        with torch.cuda.stream(bs):
            if a.busy_kind == "memcpy":
                x = torch.empty(4 * GIB, dtype=torch.uint8, device=DST); x.fill_(7); y = torch.empty_like(x)
                while not stop.is_set():
                    y.copy_(x); bs.synchronize(); busy_times.append(time.time())
            if a.busy_kind == "roundtrip":           # small copies both ways, as a decode step makes
                c = torch.zeros(4096, dtype=torch.uint8); g = torch.zeros(4096, dtype=torch.uint8, device=DST)
                while not stop.is_set():
                    t0 = time.perf_counter(); g.copy_(c); bs.synchronize()
                    t1 = time.perf_counter(); c2 = g.cpu()
                    t2 = time.perf_counter()
                    busy_times.append(time.time()); lat_down.append(t1 - t0); lat_up.append(t2 - t1)
                    time.sleep(0.0002)
            if a.busy_kind == "small":               # many small operations: 1,000 per round
                x = torch.zeros(1024, device=DST)
                while not stop.is_set():
                    for _ in range(1000): x.add_(1.0)
                    bs.synchronize(); busy_times.append(time.time())
            x = torch.randn(8192, 8192, device=DST, dtype=torch.float16)
            y = torch.randn(8192, 8192, device=DST, dtype=torch.float16)
            while not stop.is_set():
                (x @ y).sum(); bs.synchronize(); busy_times.append(time.time())
    threading.Thread(target=work, daemon=True).start()
    time.sleep(3)

if a.busy_only:
    time.sleep(a.busy_only); stop.set()
    res["busy_kind"] = a.busy_kind; res["busy_times"] = busy_times; res["lat_down"] = lat_down; res["lat_up"] = lat_up
    json.dump(res, open(a.out, "w")); raise SystemExit(0)
PLAN = [("none", 15), ("h2d_64k", 15), ("none", 5), ("p2p_one", 15), ("none", 5), ("d2h_64k", 15), ("h2d_one", 10),
        ("none", 5), ("p2p_out", 15), ("none", 5)]
if a.plan == "part3":
    PLAN = PLAN[:7]
for name, secs in PLAN:
    secs *= a.scale
    t0 = time.time(); speeds = []
    if name == "none":
        time.sleep(secs)
    else:
        f = COPIES[name]
        while time.time() - t0 < secs:
            sync(); t = time.perf_counter(); f(); sync(); speeds.append(a.gib / (time.perf_counter() - t))
    t1 = time.time()
    ph = {"name": name, "t0": t0, "t1": t1, "copies": len(speeds)}
    if speeds:
        q = statistics.quantiles(speeds, n=20) if len(speeds) >= 20 else [min(speeds)] * 19
        ph.update(median=round(statistics.median(speeds), 2), p5=round(q[0], 2), p95=round(q[-1], 2),
                  min=round(min(speeds), 2), max=round(max(speeds), 2))
    if a.busy:
        n = sum(t0 <= t < t1 for t in busy_times); ph["work_per_s"] = round(n / (t1 - t0), 2)
    res["phases"].append(ph)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in ph.items() if k not in ("t0", "t1")}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
stop.set()
with torch.cuda.device(DST):
    torch.cuda.cudart().cudaHostUnregister(h_shm.data_ptr())
json.dump(res, open(a.out, "w"), indent=1)
