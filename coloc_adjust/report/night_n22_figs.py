#!/usr/bin/env python3
"""Figures of the night of Nov 22/23 (reports/night_2026-11-23*.md). Runs nothing: reads results_n22/n22_summary.csv (analyze_n22.py),
results_prof/pace*_summary.csv and the pace traces.   python3 coloc_adjust/report/night_n22_figs.py  ->  coloc_adjust/report/figures/n22_*.png"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, ".."); F = os.path.join(H, "figures")
INK, MUTE, ORG = "#202124", "#5f6368", "#e37400"; C_USUAL, C_BOTH, C_BW, C_CMP, C_ONE = "#E69F00", "#0072B2", "#5f6368", "#009E73", "#56B4E9"
S = pd.read_csv(os.path.join(C, "results_n22", "n22_summary.csv")).set_index("run"); RATES = ["0.5", "1"]
def v(run, key): return [float(S.loc[run, f"{key}_{r}"]) for r in RATES] if run in S.index else None
def head(fig, title, sub, y=0.905): fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold"); fig.text(0.02, y, sub, ha="left", va="center", fontsize=9, color=MUTE, linespacing=1.4)
def style(a): a.grid(True, axis="y", alpha=0.25); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
def save(fig, name): out = os.path.join(F, name); fig.savefig(out, dpi=140); plt.close(fig); print(out)

# ---------------------------------------------------------------- 1. traffic by the tenant's table against traffic measured next to decode
def fig_traffic():
    runs = [("c1_fix", "usual tenant,\nbudget 50 GB/s", C_USUAL), ("both_b50_step", "tenant with changes ① ②,\nbudget 50 GB/s", C_BOTH), ("both_b19.2_step", "tenant with changes ① ②,\nbudget 19.2 GB/s", C_BOTH)]
    bw = [("bw20", 20), ("bw50", 50), ("bw100", 100)]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw=dict(width_ratios=[1, 1.25])); fig.subplots_adjust(top=0.76, bottom=0.27, left=0.065, right=0.985, wspace=0.18)
    head(fig, "GPU internal bandwidth a second task adds next to decode: what was set or expected, and what the counter shows",
         "vLLM decode on the 11-minute load, phases at 0.5 and 1 req/s; measured = the device's bandwidth counter minus decode's own traffic (15.05 GB per decode step + 0.889 GB per token,\n"
         "fitted on the run with no second task); the measured value also holds any change in what a decode step itself moves")
    w = 0.26
    for a, items, exp_name, title in ((ax[0], [(r, f"{g} GB/s", C_BW, [g, g]) for r, g in bw], "set", "Check of the method: the bandwidth workload"),
                                      (ax[1], [(r, n, c, v(r, "ten_table_gbps")) for r, n, c in runs], "by the tenant's table (measured alone)", "The tenants (one pause after each step)")):
        for i, (run, name, col, exp) in enumerate(items):
            m = v(run, "bw_beyond")
            for j in range(2):
                x0 = i * 1.55 + (j - 0.5) * (2 * w + 0.10)
                a.bar(x0 - w / 2, exp[j], w, color="white", edgecolor=col, lw=1.4, hatch="////", zorder=2); a.bar(x0 + w / 2, m[j], w, color=col, lw=0, zorder=2)
                a.text(x0 - w / 2, exp[j] + 1.2, f"{exp[j]:.0f}", ha="center", va="bottom", fontsize=9, color=INK); a.text(x0 + w / 2, m[j] + 1.2, f"{m[j]:.0f}", ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
                a.text(x0, -0.03, ["0.5 req/s", "1 req/s"][j], transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=MUTE)
        a.set_xticks([i * 1.55 for i in range(len(items))]); a.set_xticklabels([n for _, n, _, _ in items], fontsize=9.5); a.tick_params(axis="x", pad=20, length=0); a.set_ylim(0, 115 if a is ax[0] else 85)
        a.set_ylabel("GB/s", fontsize=9.5); a.set_title(title, loc="left", fontsize=10.5, fontweight="bold"); style(a)
    fig.legend(handles=[Patch(facecolor="white", edgecolor=INK, hatch="////", label="set (bandwidth workload) / by the tenant's own table (tenants)"), Patch(color=INK, label="measured next to decode")],
               loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.01), columnspacing=2.5)
    save(fig, "n22_traffic.png")

# ---------------------------------------------------------------- 2. decode's slowdown against the traffic measured
def fig_line(extra=()):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True); fig.subplots_adjust(top=0.78, bottom=0.27, left=0.065, right=0.985, wspace=0.07)
    head(fig, "Decode's slowdown against the GPU internal bandwidth the second task adds (measured)",
         "vLLM decode, TPOT with the queue wait in it, against decode alone on the same night; second task on 32 SMs; x = the bandwidth counter minus decode's own traffic", y=0.915)
    pts = [("bw20", "bandwidth workload, 20 / 50 / 100 GB/s", C_BW, "o"), ("bw50", None, C_BW, "o"), ("bw100", None, C_BW, "o"), ("c1_fix", "usual tenant, budget 50 GB/s", C_USUAL, "s"),
           ("both_b50_step", "tenant with changes ① ②, budget 50 GB/s", C_BOTH, "s"), ("both_b19.2_step", "tenant with changes ① ②, budget 19.2 GB/s", C_BOTH, "D"),
           ("both_b0.25_step", "tenant with changes ① ②, present but hardly training", C_BOTH, "v"), ("compute_max", "a task that only computes (no data to GPU memory)", C_CMP, "^")] + list(extra)
    hs = []
    for j, a in enumerate(ax):
        xs = [v(r, "bw_beyond")[j] for r in ("bw20", "bw50", "bw100")]; ys = [v(r, "tpot_avg")[j] for r in ("bw20", "bw50", "bw100")]; k, b = np.polyfit(xs, ys, 1)
        xx = np.array([0, 110]); a.plot(xx, k * xx + b, color=C_BW, lw=1.3, ls="--", zorder=1)
        a.text(108, 0.35, f"dashed: line through the bandwidth workload,\n{b:+.1f} % at no traffic, {k * 100:+.1f} % per 100 GB/s", ha="right", va="bottom", fontsize=8.5, color=MUTE, linespacing=1.3)
        for run, name, col, mk in pts:
            if run not in S.index: continue
            x, y = max(v(run, "bw_beyond")[j], 1.5), v(run, "tpot_avg")[j]; a.plot([x], [y], marker=mk, ms=9, color=col, ls="", zorder=3, markeredgecolor="white", markeredgewidth=1.0, clip_on=False)
            if not run.startswith("bw") and y - (k * x + b) > 0.3: a.plot([x, x], [k * x + b, y], color=col, lw=1.2, zorder=2); left = run.startswith(("c1", "usual")); a.text(x + (-2 if left else 2), (k * x + b + y) / 2, f"+{y - (k * x + b):.1f}", ha="right" if left else "left", va="center", fontsize=9, color=col, fontweight="bold")
            if j == 0 and name: hs.append(Line2D([], [], marker=mk, ms=9, color=col, ls="", label=name))
        a.set_title(f"Decode at {['0.5', '1'][j]} req/s", loc="left", fontsize=11, fontweight="bold"); a.set_xlim(0, 110); a.set_ylim(-0.4, 9); a.set_xlabel("traffic the second task adds, measured (GB/s)", fontsize=9.5); style(a); a.grid(True, axis="x", alpha=0.25)
    ax[0].set_ylabel("decode TPOT against decode alone (%)", fontsize=9.5)
    hs.append(Line2D([], [], color=INK, lw=1.2, label="above the line (points of slowdown)"))
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.005), columnspacing=1.8)
    save(fig, "n22_line.png")
# ---------------------------------------------------------------- 3. the budget as an upper bound: the tenant's traffic alone, present rule against the strict rule
def fig_strict():
    P = os.path.join(C, "results_prof"); ROWS = [(50, "pace"), (30, "pace_b30"), (19.2, "pace_b19")]; COLS = [("w12", "present rule: the average is kept"), ("s12", "strict rule: at most budget × 12 ms in any 12 ms")]
    fig, ax = plt.subplots(3, 2, figsize=(13.0, 7.6), sharex=True, sharey=True); fig.subplots_adjust(top=0.845, bottom=0.115, left=0.185, right=0.985, hspace=0.42, wspace=0.07)
    head(fig, "The budget as an upper bound: traffic of the tenant with changes ① ②, alone on 32 SMs",
         "GPU internal bandwidth it uses, hardware counter sampled 10,000 times a second; the counter reads about 7 GB/s while the tenant sleeps, so every value carries that floor", y=0.925)
    for i, (g, pre) in enumerate(ROWS):
        Sm = pd.read_csv(os.path.join(P, pre + "_summary.csv")).set_index("case")
        for j, (mode, cname) in enumerate(COLS):
            a = ax[i][j]; d = pd.read_csv(os.path.join(P, f"{pre}_cb_vocab4096f_{mode}_trace.csv")); r = d.gbps.rolling(12, center=True, min_periods=1).mean()
            a.fill_between(d.t_ms, 0, d.gbps, step="mid", color=ORG, lw=0, alpha=0.55); a.plot(d.t_ms, r, color="#5b2e00", lw=1.2); a.axhline(g, color=INK, lw=1.3, ls="--", zorder=5)
            row = Sm.loc[f"cb_vocab4096f_{mode}"]; a.set_xlim(0, 900); a.set_ylim(0, 130); style(a)
            a.text(1.0, 1.04, f"highest 12 ms window {row.w12_max:.0f} GB/s = {row.w12_max / g:.1f} × budget   ·   p90 {row.w12_p90:.0f}   ·   tenant {row.tok_s / 1e3:.1f}k tok/s", transform=a.transAxes, ha="right", va="bottom", fontsize=9, color=INK)
            if j == 0: a.set_ylabel("GB/s", fontsize=9); a.text(-0.29, 0.5, f"budget\n{g:g} GB/s", transform=a.transAxes, ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK, linespacing=1.3)
            if i == 0: a.text(0.0, 1.21, cname, transform=a.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")
            if i == 2: a.set_xlabel("time (ms)", fontsize=9.5)
    fig.legend(handles=[Patch(color=ORG, alpha=0.55, label="traffic in 1 ms bins"), Line2D([], [], color="#5b2e00", lw=1.2, label="the same, 12 ms average"), Line2D([], [], color=INK, lw=1.3, ls="--", label="the budget")],
               loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.01), columnspacing=2.5)
    save(fig, "n22_strict_alone.png")
# ---------------------------------------------------------------- 4. does decode share the second task's SMs? default engine, eager engine on all SMs, eager engine confined to the other 138 SMs
def summ(d):
    p = os.path.join(C, d, "n22_summary.csv"); return pd.read_csv(p).set_index("run") if os.path.exists(p) else None
def fig_confined():
    SETS = [("results_n22", "default engine, all 170 SMs", "#9aa0a6"), ("results_n22e", "eager engine, all 170 SMs", "#56B4E9"), ("results_n22d", "eager engine, confined to the 138 SMs\nthe second task does not have", "#0072B2")]
    TASKS = [("compute_max", "task that only computes"), ("bw50", "bandwidth workload,\n50 GB/s"), ("both_b50_step", "tenant with changes ① ②,\nbudget 50 GB/s")]
    T = [(n, c, summ(d)) for d, n, c in SETS]; T = [x for x in T if x[2] is not None]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True); fig.subplots_adjust(top=0.76, bottom=0.26, left=0.065, right=0.985, wspace=0.07)
    head(fig, "The same second task on 32 SMs, with decode sharing those SMs or not",
         "vLLM decode; time of an ordinary decode step (median, steps with the same number of requests compared) against the engine alone in the same mode on the same night;\n"
         "the eager engine alone is 5–6 % slower than the default engine alone", y=0.905)
    w = 0.25
    for j, a in enumerate(ax):
        for i, (run, tname) in enumerate(TASKS):
            for k, (n, c, df) in enumerate(T):
                if run not in df.index: continue
                y = float(df.loc[run, f"step_{RATES[j]}"]); x = i + (k - (len(T) - 1) / 2) * (w + 0.02); a.bar(x, y, w, color=c, lw=0, zorder=2); a.text(x, y + 0.12, f"{y:+.1f} %", ha="center", va="bottom", fontsize=9, color=INK)
        a.set_xticks(range(len(TASKS))); a.set_xticklabels([t for _, t in TASKS], fontsize=9.5); a.set_title(f"Decode at {RATES[j]} req/s", loc="left", fontsize=11, fontweight="bold"); a.set_ylim(0, 10); style(a)
    ax[0].set_ylabel("decode step time against\nthe engine alone in the same mode (%)", fontsize=9.5)
    fig.legend(handles=[Patch(color=c, label=n.replace("\n", " ")) for n, c, _ in T], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.01), columnspacing=1.8)
    save(fig, "n22_confined.png")

# ---------------------------------------------------------------- 5. what a small slowdown of decode leaves the tenant: fixed budgets, and the two feedback loops
def fig_slo():
    CH = [("both_b2.5_w12", 2.5), ("both_b5_w12", 5), ("both_b19.2_w12", 19.2)]; ST = [("both_b0.25_step", 0.25), ("both_b2.5_step", 2.5), ("both_b19.2_step", 19.2)]
    OLD = ["slo1_w12", "slo2_w12", "slo3_w12", "slo5_w12"]; NEW = [("sstep1_w12", 1), ("sstep2_w12", 2)]; C_ST, C_OLD, C_NEW = "#56B4E9", "#E69F00", "#D55E00"
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True); fig.subplots_adjust(top=0.79, bottom=0.30, left=0.065, right=0.985, wspace=0.07)
    head(fig, "Decode's slowdown against the tenant's training progress, at small budgets",
         "tenant with changes ① ② on 32 SMs; vLLM decode, TPOT with the queue wait in it, against decode alone on the same night; each point one run of 11 minutes, its phases at this arrival rate", y=0.915)
    for j, a in enumerate(ax):
        for runs, col, ls, mfc, dy in ((CH, C_BOTH, "-", C_BOTH, -1), (ST, C_ST, "--", "white", +1)):
            pts = [(v(r, "ten_ktok")[j], v(r, "tpot_avg")[j], g) for r, g in runs if r in S.index]
            a.plot([x for x, _, _ in pts], [y for _, y, _ in pts], color=col, lw=1.3, ls=ls, marker="o", ms=7.5, mfc=mfc, mec=col, mew=1.6, zorder=2)
        o = [(v(r, "ten_ktok")[j], v(r, "tpot_avg")[j]) for r in OLD if r in S.index]
        if o:
            a.plot([x for x, _ in o], [y for _, y in o], marker="s", ms=7, color=C_OLD, ls="", zorder=3, markeredgecolor="white", markeredgewidth=0.8)
            a.annotate("targets 1, 2, 3, 5 %:\nall four here", (np.mean([x for x, _ in o]), min(y for _, y in o)), xytext=(1.25, 0.45), textcoords="data", ha="left", va="center", fontsize=8.5, color="#8a5a00",
                       arrowprops=dict(arrowstyle="-", color=C_OLD, lw=0.9, shrinkA=2, shrinkB=6), linespacing=1.25)
        for r, tgt in NEW:
            if r not in S.index: continue
            x, y = v(r, "ten_ktok")[j], v(r, "tpot_avg")[j]; a.plot([x], [y], marker="*", ms=14, color=C_NEW, ls="", zorder=4, markeredgecolor="white", markeredgewidth=0.8)
            a.annotate(f"target {tgt} %", (x, y), xytext=(0, 13) if tgt == 2 else (8, 30), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=C_NEW, fontweight="bold",
                       arrowprops=None if tgt == 2 else dict(arrowstyle="-", color=C_NEW, lw=0.9, shrinkA=1, shrinkB=7))
        for tgt in (1, 2): a.axhline(tgt, color=MUTE, lw=0.8, ls=":", zorder=1)
        a.set_title(f"Decode at {RATES[j]} req/s", loc="left", fontsize=11, fontweight="bold"); a.set_xlim(0, 4.5); a.set_ylim(0, 4.6); a.set_xlabel("tenant progress (thousand tokens/s)", fontsize=9.5); style(a); a.grid(True, axis="x", alpha=0.25)
    ax[0].set_ylabel("decode TPOT against decode alone (%)", fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=C_BOTH, lw=1.3, marker="o", ms=7.5, label="fixed budget of 2.5, 5, 19.2 GB/s (left to right), pauses inside the step (chunks of 12 ms)"),
                        Line2D([], [], color=C_ST, lw=1.3, ls="--", marker="o", ms=7.5, mfc="white", mec=C_ST, mew=1.6, label="fixed budget of 0.25, 2.5, 19.2 GB/s (left to right), one pause after each step"),
                        Line2D([], [], marker="s", ms=7, color=C_OLD, ls="", label="budget from feedback on the TPOT of finished requests (loop of step 7.1)"),
                        Line2D([], [], marker="*", ms=16, color=C_NEW, ls="", label="budget from feedback on decode's step time (new)")], loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.005), columnspacing=1.5)
    save(fig, "n22_slo.png")

# ---------------------------------------------------------------- 6. the strict budget next to decode
def fig_strict_vllm():
    G = [(19.2, [("both_b19.2_step", "one pause after each step"), ("both_b19.2_w12", "pauses inside the step, average kept (step 13)"), ("both_b19.2_strict", "strict upper bound")]),
         (50, [("both_b50_step", "one pause after each step"), ("both_b50_strict", "strict upper bound")])]
    COL = {"one pause after each step": "#9aa0a6", "pauses inside the step, average kept (step 13)": "#56B4E9", "strict upper bound": "#0072B2"}
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 5.0)); fig.subplots_adjust(top=0.74, bottom=0.25, left=0.06, right=0.985, wspace=0.26)
    head(fig, "The budget as an upper bound, next to decode on vLLM",
         "tenant with changes ① ② on 32 SMs; decode at 1 req/s (0.5 req/s in the report's table); TPOT with the queue wait in it, against decode alone on the same night;\n"
         "the run with pauses inside the step at 50 GB/s is from the evening before and has no counter log, so it is not drawn", y=0.9)
    for a, key, name, yl, top in zip(ax, ("tpot_avg", "bw_beyond", "ten_ktok"), ("Decode TPOT, average", "Traffic the tenant adds, measured", "Tenant progress"), ("against decode alone (%)", "GB/s", "thousand tokens/s"), (9.5, 85, 11)):
        x = 0; ticks = []
        for g, runs in G:
            x0 = x
            for r, lab in runs:
                if r in S.index:
                    y = v(r, key)[1]; a.bar(x, y, 0.8, color=COL[lab], lw=0, zorder=2); ins = key == "bw_beyond"; a.text(x, y - top * 0.02 if ins else y + top * 0.012, f"{y:+.1f} %" if key == "tpot_avg" else f"{y:.0f}" if ins else f"{y:.1f}k", ha="center", va="top" if ins else "bottom", fontsize=9.5 if ins else 9, color="white" if ins else INK, fontweight="bold" if ins else "normal")
                x += 0.9
            if key == "bw_beyond": a.plot([x0 - 0.5, x - 0.4], [g, g], color=INK, lw=1.3, ls="--", zorder=4)
            ticks.append(((x0 + x - 0.9) / 2, f"budget {g:g} GB/s")); x += 0.7
        a.set_xticks([t for t, _ in ticks]); a.set_xticklabels([n for _, n in ticks], fontsize=10); a.set_title(name, loc="left", fontsize=11, fontweight="bold"); a.set_ylabel(yl, fontsize=9.5); style(a); a.set_ylim(0, top); a.tick_params(axis="x", length=0)
    fig.legend(handles=[Patch(color=c, label=n) for n, c in COL.items()] + [Line2D([], [], color=INK, lw=1.3, ls="--", label="the budget (middle panel)")], loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.01), columnspacing=1.8)
    save(fig, "n22_strict_vllm.png")
# ---------------------------------------------------------------- 7. decode's step time around one step of the tenant (runs with one pause after each step)
def fig_after():
    import runpy, io, contextlib, sys
    argv = sys.argv; sys.argv = ["analyze_n22.py"]
    with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(os.path.join(C, "analyze_n22.py"))
    sys.argv = argv; D = g["D"]
    RUNS = [("both_b0.25_step", "budget 0.25 GB/s: one step about every 82 s", "#0072B2"), ("both_b2.5_step", "budget 2.5 GB/s: one step about every 8 s", "#D55E00")]
    RUNS = [r for r in RUNS if os.path.exists(f"{D}/{r[0]}_ft.csv")]
    fig, a = plt.subplots(figsize=(11.5, 5.0)); fig.subplots_adjust(top=0.78, bottom=0.25, left=0.075, right=0.975)
    head(fig, "Decode's step time around one training step of the tenant",
         "vLLM decode, all phases of the 11-minute load; tenant with changes ① ② on 32 SMs, one pause after each step; median over all steps of the tenant, in bins of 0.25 s;\n"
         "each decode step against the engine alone at the same number of requests in the step", y=0.905)
    w = 0.25; dur = []
    for tag, name, col in RUNS:
        t, d, n = g["step_times"](tag); ok = np.array([int(x) in g["STEP_REF"] for x in n]); t, d, n = t[ok], d[ok], n[ok]; r = 100 * (d / np.array([g["STEP_REF"][int(x)] for x in n]) - 1)
        f = pd.read_csv(f"{D}/{tag}_ft.csv"); tt = f.ts - g["t0_of"](tag); st = (tt - f.dt_ms / 1e3).values[1:]; en = (tt - f.sleep_ms.fillna(0) / 1e3).values[1:]; dur.append(float(np.nanmedian(en - st)))
        i = np.searchsorted(en, t, side="right") - 1; rel = np.where(i >= 0, t - en[np.clip(i, 0, None)], np.nan)            # seconds since the end of the last step
        j = np.searchsorted(en, t, side="left"); pre = np.where(j < len(en), t - en[np.clip(j, 0, len(en) - 1)], np.nan)      # seconds to the end of the next step (negative)
        gap = float(np.nanpercentile(np.diff(st), 5)); xs, ys = [], []
        for x0 in np.arange(-2.0, min(8.0, gap - dur[-1] - 1.0) - 1e-9, w):
            k = ((pre >= x0) & (pre < x0 + w)) if x0 < 0 else ((rel >= x0) & (rel < x0 + w))
            if k.sum() >= 25: xs.append(x0 + w / 2); ys.append(float(np.median(r[k])))
        a.plot(xs, ys, color=col, lw=1.6, marker="o", ms=4, label=name, zorder=3)
    a.axvspan(-float(np.nanmean(dur)), 0, color=ORG, alpha=0.18, lw=0, zorder=1); a.axhline(0, color=INK, lw=0.8, zorder=2)
    a.set_xlim(-2, 8); a.set_ylim(-0.5, 7.5); a.set_xlabel("time since the tenant finished its step (s)", fontsize=9.5); a.set_ylabel("decode step time against\nthe engine alone (%)", fontsize=9.5); style(a); a.grid(True, axis="x", alpha=0.25)
    fig.legend(handles=a.get_legend_handles_labels()[0] + [Patch(color=ORG, alpha=0.18, label="the tenant computes (about 0.5 s)")], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.01), columnspacing=2.0)
    save(fig, "n22_after.png")
if __name__ == "__main__":
    fig_strict()
    for f in (fig_confined, fig_slo, fig_strict_vllm, fig_after):
        try: f()
        except Exception as e: print(f.__name__, "not drawn yet:", repr(e)[:120])

    fig_traffic(); fig_line()
