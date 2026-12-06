#!/usr/bin/env python
"""How many GPU kernels a tenant launches per step, and how much of their time is matrix products (Nov 22/23 night).
Each case runs ft_worker.py alone on a 32-SM green context under Nsight Systems with the CUDA trace on, marks at step begin and end.
  SCRIPT=kernel_count.py GPU=1 ./run_knee_corun.sh [--cases base:2,cb_vocab4096f:1,...]     case = <tenant variant>:<shape index>
Writes results_prof/kernel_count.csv / .md: kernels per step and per 1,000 tokens, kernel time per step, share of kernels and of kernel
time that are matrix products (names with gemm / cutlass / gemv / sgemm), and the 12 kernels that take most time."""
import argparse, collections, csv, os, re, sqlite3, subprocess, sys
import nsys_tools
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--cases", default="base:2,vocab4096:2,cb_vocab4096f:2,cb_vocab4096f:1"); ap.add_argument("--sms", type=int, default=32)
ap.add_argument("--seconds", type=float, default=10.0); ap.add_argument("--out", default=os.path.join(HERE, "results_prof", "kernel_count")); args = ap.parse_args()
def flags_of(v):
    m = re.fullmatch(r"(cb_)?vocab(\d+)(f?)", v); f = []
    if m: f += (["--compile-blocks", "--no-slow-shapes"] if m.group(1) else []) + ["--head", "vocab", "--vocab-block", m.group(2)] + (["--head-fused"] if m.group(3) else [])
    elif v != "base": raise SystemExit(f"unknown variant {v}")
    return f
rows = []
for case in args.cases.split(","):
    v, tier = case.split(":"); tag = f"{v}_t{tier}"; comp = v.startswith("cb") or v.endswith("f"); ftcsv = f"{args.out}_{tag}_ft.csv"
    if os.path.exists(ftcsv): os.remove(ftcsv)
    cmd = [sys.executable, os.path.join(HERE, "ft_worker.py"), "--nvtx-steps", "--out", ftcsv, "--fresh", "--fixed-budget-gib", "20", "--fixed-tier", tier, "--duration", str(args.seconds + (180 if comp else 0)),
           "--snapshot", "/dev/shm/tenant_bytes_kc_snapshot.pt", "--snapshot-every", "100000000", "--state-file", "/dev/shm/tenant_bytes_kc_state", "--green-sms", str(args.sms)] + flags_of(v)
    rep = f"{args.out}_{tag}.nsys-rep"; db = f"{args.out}_{tag}.sqlite"
    for f in (rep, db):
        if os.path.exists(f): os.remove(f)
    full = [nsys_tools.NSYS, "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx", "-o", rep[:-9]] + ([f"--delay={150}"] if comp else []) + cmd
    with open(f"{args.out}_{tag}.log", "w") as log:
        subprocess.call(full, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, COLOC_XFER_DIR="/dev/shm/pace_check_xfer"))
        subprocess.call([nsys_tools.NSYS, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep], stdout=log, stderr=subprocess.STDOUT)
    c = sqlite3.connect(db).cursor(); strs = dict(c.execute("select id, value from StringIds").fetchall())
    marks = [(s, t or strs.get(i) or "") for s, t, i in c.execute("select start, text, textId from NVTX_EVENTS order by start")]
    begins = sorted((int(m.group(1)), s) for s, t in marks for m in [re.fullmatch(r"s(\d+)begin", t)] if m)
    if len(begins) < 5: print(f"{tag}: only {len(begins)} steps in the capture; see {args.out}_{tag}.log"); continue
    a, b = begins[2][1], begins[-1][1]; nsteps = len(begins) - 3
    cols = [r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]; name_col = "demangledName" if "demangledName" in cols else "shortName"
    ks = c.execute(f"select start, end, {name_col} from CUPTI_ACTIVITY_KIND_KERNEL where start >= ? and start < ?", (a, b)).fetchall()
    cfg = [r["cfg"] for r in csv.DictReader(open(ftcsv))][-1] if os.path.exists(ftcsv) else ""
    is_mm = lambda n: bool(re.search(r"gemm|cutlass|gemv|sgemm|matmul|magma_|Kernel2", n, re.I))
    by = collections.Counter(); tm = collections.Counter(); n_mm = t_mm = 0; t_all = 0
    for s, e, nid in ks:
        n = strs.get(nid, str(nid)); by[n] += 1; tm[n] += e - s; t_all += e - s
        if is_mm(n): n_mm += 1; t_mm += e - s
    period = (b - a) / 1e9 / nsteps
    rows.append(dict(case=tag, cfg=cfg, steps=nsteps, step_ms=round(period * 1e3, 1), tok_s=round(4096 / period), kernels_per_step=round(len(ks) / nsteps), kernels_per_ktok=round(len(ks) / nsteps / 4.096),
                     kernel_ms_per_step=round(t_all / 1e6 / nsteps, 1), mm_share_of_kernels=round(n_mm / max(1, len(ks)), 3), mm_share_of_time=round(t_mm / max(1, t_all), 3), mm_ms_per_step=round(t_mm / 1e6 / nsteps, 1),
                     top="; ".join(f"{n[:60]} x{by[n] // nsteps} {tm[n] / 1e6 / nsteps:.1f}ms" for n, _ in tm.most_common(12))))
    print(rows[-1], flush=True)
    for f in (rep, db):
        try: os.remove(f)
        except OSError: pass
if rows:
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(args.out + ".md", "w") as f:
        f.write("# Kernels a tenant launches per step (tenant alone on 32 SMs, Nsight Systems CUDA trace)\n\n| case | shape | step ms | tok/s | kernels per step | per 1,000 tokens | kernel time per step ms | matrix products: share of kernels | share of kernel time | ms per step |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows: f.write(f"| {r['case']} | {r['cfg']} | {r['step_ms']} | {r['tok_s']} | {r['kernels_per_step']} | {r['kernels_per_ktok']} | {r['kernel_ms_per_step']} | {r['mm_share_of_kernels']:.0%} | {r['mm_share_of_time']:.0%} | {r['mm_ms_per_step']} |\n")
    print(open(args.out + ".md").read())
