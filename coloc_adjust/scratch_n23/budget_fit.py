"""Mean decode step-time slowdown against the share of the time the tenant computes; runs of results_n22 (tenant with both changes, shared SMs,
one run per setting, two arrival rates per run). Input: scratch_n23/mean_fit.csv (mean_fit.py). Line: least squares without the two long-pause runs."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = "/home/jiaxuan/Documents/Projects/kvcache-vram_size/coloc_adjust"; d = pd.read_csv(f"{C}/scratch_n23/mean_fit.csv"); d = d[d.p.notna()]
LONG = ["both_b0.25_step", "both_b2.5_step"]
fam = [("pause after each whole step", d.run.str.endswith("_step") & d.run.str.startswith("both") & ~d.run.isin(LONG), "#0072B2", "o", True),
       ("same, pauses of 8 s and 82 s (not in the fit)", d.run.isin(LONG), "#0072B2", "o", False),
       ("pause every 12 ms", d.run.str.startswith("both") & d.run.str.endswith("_w12"), "#D55E00", "s", True),
       ("pause every 12 ms, budget as upper bound", d.run.str.endswith("_strict"), "#009E73", "^", True),
       ("pause every 12 ms, budget set by the feedback loop", d.run.str.startswith(("slo", "sstep")), "#CC79A7", "D", True)]
fig, ax = plt.subplots(figsize=(11.2, 4.4)); fig.subplots_adjust(right=0.57, left=0.07, bottom=0.14, top=0.93)
fit = d[~d.run.isin(LONG)]; c = np.linalg.lstsq(np.c_[np.ones(len(fit)), fit.p], fit["mean"], rcond=None)[0]; xx = np.linspace(0, 1, 50)
ax.plot(100 * xx, c[0] + c[1] * xx, color="#444444", lw=1.5, zorder=1, label=f"fit: {c[0]:.1f} % + {c[1]:.1f} % x share (26 points, rms 0.09)")
for lab, m, col, mk, full in fam:
    ax.plot(100 * d.p[m], d["mean"][m], mk, color=col if full else "white", mec="white" if full else col, mew=1.2 if full else 1.6, ms=7, label=lab, zorder=3)
ax.set_xlabel("share of the time the tenant computes, %"); ax.set_ylabel("decode step time vs engine alone, mean, %")
ax.set_xlim(0, 100); ax.set_ylim(0, 7); ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5, labelspacing=1.0)
ax.set_title("Decode's mean slowdown is linear in the time the tenant computes (vLLM service, shared SMs)", fontsize=9.5, loc="left")
fig.savefig(f"{C}/report/figures/n23_budget_fit.png", dpi=170); print("saved", np.round(c, 2))
