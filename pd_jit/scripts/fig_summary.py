#!/usr/bin/env python
"""Figures for the stages of the decision log (PLAN.md) that had tables only. All read the result files.

  fig_summary.py [--results ../results]        writes into <results>/

  fig_step0.png        D1, D3, D4, D5, D8: prefill time, the three transfer paths, load from host RAM, lead
  fig_queue_point.png  D6, D8: the rate at which decode starts to queue, Qwen3-14B and Qwen3-8B
  fig_d9_early.png     D9: ways to trigger the early load on NIXL pull
  fig_d13_copy.png     D13: copy speeds on this machine and what a copy costs a decoding engine
  fig_d15_stages.png   D15: a request's wait on decode before and after each of the three changes

One panel uses numbers as recorded in PLAN.md instead of recomputing them: D13's decode slowdown (same output
positions against a control run without copies). It is marked LOGGED below."""
import argparse, json, os, re, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="../results"); a = ap.parse_args()
R = a.results; HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GREY, BLUE, ORANGE, GREEN, VIOLET, RED = "#4d4d4d", "#257de0", "#f47230", "#1a9a58", "#8e44ad", "#c0392b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
J = lambda f: json.load(open(f"{R}/{f}"))


def style(x, title, grid="y"):
    x.grid(axis=grid, color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
    x.set_title(title, loc="left", fontsize=9.5, color=INK)


def save(fig, name, head):
    fig.text(0.125, 1.0, head, fontsize=11.5, color=INK, ha="left", va="bottom")
    fig.savefig(f"{R}/{name}", dpi=130, bbox_inches="tight"); plt.close(fig); print("wrote", f"{R}/{name}")


# ---------------------------------------------------------------- step 0 (D1, D3, D4, D5, D8)
def step0():
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"wspace": 0.3})
    x = ax[0]
    for f, lab, c in (("d1_stock_prefill.json", "Qwen3-14B (D1)", GREY), ("d8_stock_prefill_8b.json", "Qwen3-8B (D8)", BLUE)):
        r = J(f)["rows"]; t = [q["prompt_tokens"] for q in r]; v = [q["median_s"] * 1e3 for q in r]
        x.plot(t, v, "o-", color=c, lw=1.8, ms=5, label=f"{lab}: {v[2] / 1e3:.2f} s at {t[2]:,},\n{v[-1] / 1e3:.2f} s at {t[-1]:,} tokens")
    x.set_xscale("log", base=2); x.set_yscale("log"); x.set_xticks(t); x.set_xticklabels([f"{q:,}" for q in t], fontsize=8.5, rotation=30, ha="right")
    x.minorticks_off(); x.set_xlabel("prompt tokens, nothing cached"); x.set_ylabel("ms"); x.set_ylim(None, 40000); x.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(x, "Prefill time of one request, stock vLLM 0.30.0,\none A100, median of 5", "both")

    x = ax[1]; PATHS = (("pull", "NIXL pull (GPU to GPU)", BLUE), ("push", "NIXL push (GPU to GPU)", ORANGE), ("p2p", "host-RAM tier + peer tier", GREEN))
    for path, lab, c in PATHS:
        for f, ls in ((f"d3_{path}_stock{'_seq' if path == 'p2p' else ''}.json", "-"), (f"d4_{path}_kvcached.json", (0, (4, 2)))):
            r = [q for q in J(f)["rows"] if q.get("gap_s")]
            x.plot([q["kv_gib"] for q in r], [q["gap_s"] * 1e3 for q in r], "o", ls=ls, color=c, lw=1.6, ms=4.5)
    x.set_xscale("log", base=2); x.set_yscale("log"); x.set_ylim(25, 1.5e6); x.set_xlabel("KV of the prompt, GiB"); x.set_ylabel("ms")
    x.set_xticks([0.15625, 0.625, 2.5, 5]); x.set_xticklabels(["0.16", "0.63", "2.5", "5"]); x.minorticks_off()
    x.legend(handles=[Line2D([], [], color=c, lw=1.8, label=lab) for _, lab, c in PATHS] +
             [Line2D([], [], color=INK2, lw=1.6, label="stock decode engine"), Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="decode engine under kvcached")],
             frameon=False, fontsize=8, loc="upper left")
    style(x, "Prefill's answer -> decode's first token, by transfer path.\nQwen3-14B, one request at a time, median of 3 (D3, D4)", "both")

    x = ax[2]
    c5 = J("d5_times_a_c.json"); m5 = J("d5_times_m_r.json")
    k, b = np.polyfit([q["kv_gib"] for q in c5["c"]], [q["median_s"] * 1e3 for q in c5["c"]], 1)
    gg = np.array([0, 6.3]); x.plot(gg, b + k * gg, color=BLUE, lw=1.2, label=f"line through the round points:\n{b:.0f} ms + {k:.0f} ms per GiB")
    for rows, lab, c, mk in ((c5["c"], "pages already mapped", BLUE, "o"), (m5["m"], "pages unmapped after each request\n(kvcached)", ORANGE, "s")):
        x.plot([q["kv_gib"] for q in rows], [q["median_s"] * 1e3 for q in rows], mk, color=c, ms=6, label=lab)
    x.set_xlim(0, 6.5); x.set_ylim(0, 900); x.set_xlabel("earlier KV loaded, GiB"); x.set_ylabel("ms, send to first token")
    x.legend(frameon=False, fontsize=8, loc="upper left")
    style(x, "Decode loads earlier KV from its own host RAM.\nQwen3-14B, idle engine, median of 5 (D5)")

    x = ax[3]
    for e, c in ((8192, BLUE), (32768, ORANGE)):
        r = [q for q in c5["a"] if q["earlier_tokens"] == e]; kv = e * 163840 / 2**30
        x.plot([q["new_tokens"] for q in r], [q["median_s"] * 1e3 for q in r], "o-", color=c, lw=1.8, ms=5, label=f"prefill of the new turn, {e:,} earlier tokens cached")
        x.axhline(b + k * kv, color=c, lw=1.2, ls=(0, (4, 2)), label=f"load of those {e:,} tokens ({kv:.2f} GiB) from host RAM")
    x.set_xscale("log", base=2); x.set_xticks([256, 512, 1024, 2048, 4096]); x.set_xticklabels(["256", "512", "1,024", "2,048", "4,096"]); x.minorticks_off()
    x.set_ylim(0, 1900); x.set_xlabel("new tokens in the turn"); x.set_ylabel("ms"); x.legend(frameon=False, fontsize=7.6, loc="upper left")
    style(x, "Is prefill long enough to hide the load? Yes where a solid\nline is above its dashed line. Qwen3-14B (D5)")
    save(fig, "fig_step0.png", "Step 0 on the A100 machine (Dec 6 2026): what one engine and one request cost, before any comparison")


# ---------------------------------------------------------------- queue point (D6, D8)
def windows(run, samp, psamp=None):
    cmd = [sys.executable, f"{HERE}/windows.py", f"{R}/{run}", f"{R}/{samp}", "30"] + ([f"{R}/{psamp}"] if psamp else [])
    rows = []
    for line in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines():
        p = line.split()
        if len(p) >= 16 and re.fullmatch(r"\d+-\d+", p[0]):
            f = lambda s: float(s) if s not in ("nan", "-") else float("nan")
            rows.append(dict(t=float(p[0].split("-")[0]) + 15, rate=f(p[1]), n=int(p[2]), ttft=f(p[4]), dec=f(p[12]), run=f(p[13]), wait=f(p[14]),
                             pwait=f(p[17]) if len(p) > 17 else None))
    return [r for r in rows if r["n"] >= 5]


def queue_point():
    W = [(windows("d6_queue.jsonl", "d6_queue_sampler.csv"), "Qwen3-14B, decode KV pool 8 GiB (D6)"),
         (windows("d8_queue_8b.jsonl", "d8_queue_8b_sampler.csv", "d8_queue_8b_sampler_p.csv"), "Qwen3-8B, decode KV pool 20 GiB (D8)")]
    fig, ax = plt.subplots(2, 4, figsize=(19, 7.2), gridspec_kw={"wspace": 0.22, "hspace": 0.5})
    for ri, (rows, name) in enumerate(W):
        t = [r["t"] for r in rows]
        q = next(i for i in range(len(rows) - 2) if all(rows[j]["wait"] >= 0.5 for j in (i, i + 1, i + 2)))     # queue start, rule in the header
        col = lambda k: [r[k] for r in rows]
        P = ((("rate", GREY, "sent"),), "requests /s", f"{name}\nRequests sent per second"), \
            ((("run", BLUE, "running on decode"), ("wait", ORANGE, "waiting on decode")) + ((("pwait", VIOLET, "waiting on prefill"),) if rows[0]["pwait"] is not None else ()),
             "requests", "Requests on the engines (mean of the window)"), \
            ((("ttft", GREY, ""),), "s (log scale)", "Time to first token, median"), ((("dec", GREY, ""),), "ms", "Decode time per output token, median")
        for ci, (series, yl, title) in enumerate(P):
            x = ax[ri, ci]
            for k, c, lab in series: x.plot(t, col(k), "o-", color=c, lw=1.6, ms=3.5, label=lab)
            x.axvline(rows[q]["t"] - 15, color=RED, lw=1.1, ls=(0, (4, 2)))
            if yl.startswith("s "): x.set_yscale("log")
            else: x.set_ylim(0, None)
            if len(series) > 1: x.legend(frameon=False, fontsize=8.5, loc="upper left")
            x.set_xlabel("seconds since the load started"); x.set_ylabel(yl); style(x, title, "both")
        ax[ri, 0].annotate(f"queue starts:\n{rows[q]['rate']:.1f} requests /s,\n{rows[q]['run']:.0f} running", (rows[q]["t"] - 15, 0.04), xycoords=("data", "axes fraction"),
                           textcoords="offset points", xytext=(5, 0), fontsize=8.5, color=RED, va="bottom")
    save(fig, "fig_queue_point.png", "Where decode starts to queue (Dec 6 2026): 1 prefill + 1 decode, sessions of 6 turns (4,096 tokens + 512 per turn, 256 output), rate raised in steps, "
                                     "30 s windows.\nRed dashed line: the first window from which the mean number waiting on decode stays at 0.5 or more for three windows.")


# ---------------------------------------------------------------- D9
def d9():
    r1 = J("d9_early.json")["rows"]; r2 = J("d9_early_run2.json")["rows"]
    get = lambda rows, e, n, m: next((q["ttft_med"] * 1e3 for q in rows if q["earlier"] == e and q["new"] == n and q["mode"] == m), None)
    MODES = [("cold", r1, GREY, "cold: no early load (arm B)"), ("early1", r1, BLUE, "early load sent with the turn; the turn does not wait for it"),
             ("early2", r1, ORANGE, "early load sent with the turn; the turn waits for it"),
             ("early3", r2, GREEN, "early load sent to prefill first; time counted from it (used as arm C in D10)"),
             ("hit", r1, VIOLET, "earlier KV already in decode's GPU cache (arm A on a hit)")]
    cells = [(e, n) for n in (768, 4096) for e in (4096, 7168, 14336)]
    fig, x = plt.subplots(figsize=(15, 4.6)); W = 0.16
    for mi, (m, rows, c, lab) in enumerate(MODES):
        for ci, (e, n) in enumerate(cells):
            v = get(rows, e, n, m)
            if v is None: continue
            xc = ci + (mi - 2) * W
            x.bar(xc, v, W - 0.02, color=c, lw=0, label=lab if ci == 0 else None)
            x.text(xc, v, f" {v:.0f}", rotation=90, ha="center", va="bottom", fontsize=8, color=INK)
    x.set_xticks(range(len(cells))); x.set_xticklabels([f"{e:,} earlier\n+ {n:,} new tokens" for e, n in cells]); x.tick_params(axis="x", length=0)
    x.set_ylabel("time to first token, ms"); x.set_ylim(0, 1350); x.legend(frameon=False, fontsize=8.8, loc="upper left")
    style(x, "Qwen3-8B, 1 prefill + 1 decode on NIXL pull, idle engines, one request at a time, median of 5")
    save(fig, "fig_d9_early.png", "D9 (Dec 6 2026): triggering the early load with an extra request on NIXL pull is not faster than no early load")


# ---------------------------------------------------------------- D13
def d13():
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.0), gridspec_kw={"wspace": 0.5, "width_ratios": [1.25, 0.8, 1.3]})
    x = ax[0]; s = J("d13/idle.json")["suite"]; names = list(s)[::-1]
    col = lambda n: GREY if n.startswith("host memcpy") else BLUE if n.startswith("host->GPU") else ORANGE if n.startswith("GPU->host") else GREEN
    v = [s[n]["median"] for n in names]
    x.barh(range(len(names)), v, 0.72, color=[col(n) for n in names], lw=0)
    for i, q in enumerate(v): x.text(q * 1.06, i, f"{q:.1f}", va="center", fontsize=8.5, color=INK)
    x.set_yticks(range(len(names))); x.set_yticklabels(names, fontsize=8.3); x.set_xscale("log"); x.set_xlim(2, 600); x.tick_params(axis="y", length=0)
    x.set_xlabel("GiB/s (log scale)"); style(x, "Copy speed, idle GPUs, no engine, 2 GiB per copy, median of 5", "x")

    x = ax[1]; sets = J("d13/multi.json")["sets"][:-1]
    lab = [("GPU " + "+".join(map(str, q["gpus"]))) if len(q["gpus"]) < 4 else "all four" for q in sets]; v = [q["total_gib_per_s"] for q in sets]
    x.bar(range(len(sets)), v, 0.62, color=BLUE, lw=0)
    for i, q in enumerate(v): x.text(i, q, f"{q:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    x.set_xticks(range(len(sets))); x.set_xticklabels(lab, fontsize=8.3, rotation=30, ha="right"); x.tick_params(axis="x", length=0)
    x.set_ylabel("GiB/s, total over the GPUs"); x.set_ylim(0, 27)
    style(x, "Host RAM -> several GPUs at once:\nGPUs 0+1 share one path, GPUs 2+3 the other")

    x = ax[2]                                                  # LOGGED: PLAN.md D13, part 3 and sixth addition
    kinds = ["host -> GPU,\n64 KiB pieces", "host -> GPU,\none copy", "GPU -> host", "GPU -> GPU\ninto it"]
    rows = [("copies to / from GPU 1 (decode's GPU), first run", GREY, [15.4, 13.9, 1.9, 28.0]), ("the same, repeat", BLUE, [13.1, 12.2, 1.6, 27.8]),
            ("copies to / from GPU 0 (same path to the host)", ORANGE, [0.2, 0.2, 0.2, 0.0]), ("copies to / from GPU 2 (other path)", GREEN, [0.0, 0.1, 0.1, 0.1])]
    W = 0.2
    for ri, (lab, c, v) in enumerate(rows):
        for ki, q in enumerate(v):
            xc = ki + (ri - 1.5) * W; x.bar(xc, q, W - 0.02, color=c, lw=0, label=lab if ki == 0 else None)
            x.text(xc, q, f" {q:.1f}", rotation=90, ha="center", va="bottom", fontsize=8, color=INK)
    x.set_xticks(range(4)); x.set_xticklabels(kinds, fontsize=8.5); x.tick_params(axis="x", length=0)
    x.set_ylabel("decode ms per token against the same run without copies, %"); x.set_ylim(0, 36); x.legend(frameon=False, fontsize=8.2, loc="upper left")
    style(x, "What a continuous copy from a second process costs a Qwen3-8B engine\ndecoding 16 streams on GPU 1 (15 s per copy kind)")
    save(fig, "fig_d13_copy.png", "D13 (Dec 8 2026): raw copy speeds on this VM. Host RAM <-> GPU is 11.5 GiB/s per pair of GPUs (the speed of PCIe 3.0 x16); GPU -> GPU is 258 GiB/s")


# ---------------------------------------------------------------- D15 stages
def d15_stages():
    RUNS = [("e033_off", "no\nchange"), ("f033_lookup", "+ waits\n5 ms for\nthe lookup"), ("f033_promote", "+ takes a\nfinished copy\nat once"),
            ("f033_store", "+ waits for\nprefill's\nstore")]
    D = []
    for tag, _ in RUNS:
        out = subprocess.run([sys.executable, f"{HERE}/d15_steps.py", tag, "--from-s", "90", "--to-s", "210"], capture_output=True, text=True, check=True).stdout
        g = lambda pat: [float(v) for v in re.search(pat, out).groups()]
        st = lambda name: g(re.escape(name) + r"\s+n=\s*\d+ mean\s+([\d.]+) p50\s+([\d.]+) p90\s+([\d.]+)")
        first = {}
        for l in open(f"{R}/d15/{tag}_timed_scheduler.jsonl"):
            e = json.loads(l)
            if e["ev"] == "forward" and e["req"] not in first: first[e["req"]] = e.get("tokens", 0)
        c = J(f"d15/{tag}_check.json")
        D.append(dict(fw=st("arrive -> forward"), lk=st("arrive -> lookup_done"), step_max=g(r"scheduler step while requests run:.*max\s+([\d.]+) ms")[0],
                      recompute=sum(q >= 1024 for q in first.values()), nreq=len(first), tpot=c["tpot_ms"], gap=c["prefill_answer_to_first_token_ms"]["turns_with_earlier_kv"]))
    fig, ax = plt.subplots(1, 5, figsize=(21, 4.5), gridspec_kw={"wspace": 0.3}); xs = range(len(RUNS))
    def bars(x, series, fmt, title, ylabel):
        W = 0.8 / len(series)
        for si, (lab, c, v) in enumerate(series):
            for i, q in enumerate(v):
                xc = i + (si - (len(series) - 1) / 2) * W; x.bar(xc, q, W - 0.03, color=c, lw=0, label=lab if i == 0 else None)
                x.text(xc, q, " " + fmt.format(q), rotation=90 if len(series) > 1 else 0, ha="center", va="bottom", fontsize=8.5, color=INK)
        x.set_xticks(list(xs)); x.set_xticklabels([l for _, l in RUNS], fontsize=8); x.tick_params(axis="x", length=0)
        x.set_ylim(0, max(max(v) for _, _, v in series) * (1.42 if len(series) > 1 else 1.15) + 1e-9); x.set_ylabel(ylabel); style(x, title)
        if len(series) > 1: x.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3, columnspacing=0.9, handlelength=1.2)
    S3 = lambda key: [("mean", GREY, [d[key][0] for d in D]), ("median", BLUE, [d[key][1] for d in D]), ("90th pct", ORANGE, [d[key][2] for d in D])]
    bars(ax[0], S3("fw"), "{:.0f}", "Request arrives on decode ->\nfirst scheduled with tokens", "ms")
    bars(ax[1], S3("lk"), "{:.0f}", "Request arrives on decode ->\nlookup result from LMCache", "ms")
    bars(ax[2], [("", GREY, [d["recompute"] for d in D])], "{:.0f}", f"Requests whose first step computes 1,024 or\nmore prompt tokens on decode (of {D[0]['nreq']})", "requests")
    bars(ax[3], [("", GREY, [d["step_max"] for d in D])], "{:.0f}", "Longest scheduler step on decode\n(every running request waits for it)", "ms")
    bars(ax[4], [("mean", GREY, [d["tpot"]["mean"] for d in D]), ("median", BLUE, [d["tpot"]["p50"] for d in D]), ("90th pct", ORANGE, [d["tpot"]["p90"] for d in D])],
         "{:.2f}", "TPOT over the measured requests", "ms")
    save(fig, "fig_d15_stages.png", "D15 (Dec 9 2026): the wait around a KV load on decode, with the three changes added one at a time. "
                                    "Constructed load at 0.33 new sessions /s, decode KV pool 20 GiB, no early load")


for f in (step0, queue_point, d9, d13, d15_stages):
    f()
