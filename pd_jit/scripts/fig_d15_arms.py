#!/usr/bin/env python
"""D15: arms A, B, C, D side by side as mean, median and 90th percentile. No timeline.

  fig_d15_arms.py <out.png> [--dir ../results/d15]

Constructed load, 1 prefill + 1 decode engine, at 0.17 and 0.33 new sessions per second. Numbers are read from
<run>_check.json (written by d15_check.py), over the measured requests.

Arms: A = decode's KV pool is 20 GiB; B = pool is the peak KV in use of A + 15 %; C = pool of B + early load by an
oracle; D = pool of B + early load sent when the turn reaches prefill, over PCIe 3.0.

All runs are the ones with the three changes on decode (timed_lmc_connector.py: decode waits up to 5 ms for the
lookup's answer instead of one step, takes a finished copy at once instead of two steps later, and waits for
prefill's store instead of computing prompt tokens itself). The runs before these changes (s017_*, s033_*) are not
drawn.

Columns: TPOT = (last token - prefill's answer) / (output tokens - 1) per request, at each rate; and prefill's
answer -> decode's first token for the turns that have earlier KV, at each rate."""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--dir", default="../results/d15")
a = ap.parse_args()

ARMS = [("A", "#4d4d4d"), ("B", "#257de0"), ("C", "#f47230"), ("D", "#1a9a58")]
RUNS = {"0.17": dict(A="g017_A", B="g017_B", C="g017_C", D="g017_D"),
        "0.33": dict(A="f033_store", B="g033_B", C="g033_C", D="g033_D")}
STATS = [("mean", "mean"), ("p50", "median"), ("p90", "90th pct")]
COLS = [("tpot", "0.17"), ("tpot", "0.33")]      # the wait for decode's first token ("gap") is inside TPOT and no longer drawn
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(tag):
    p = f"{a.dir}/{tag}_check.json"
    if not os.path.exists(p): return None
    c = json.load(open(p))
    assert c["valid"], tag
    return {"tpot": c["tpot_ms"], "gap": c["prefill_answer_to_first_token_ms"]["turns_with_earlier_kv"], "pool": c["pool_gib"]}


D = {(rate, arm): load(tag) for rate, m in RUNS.items() for arm, tag in m.items()}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(1, len(COLS), figsize=(4.6 * len(COLS), 2.7), gridspec_kw={"wspace": 0.22})
W = 0.2
for ci, (metric, rate) in enumerate(COLS):
    x = axs[ci]; top = 0
    for ai, (arm, col) in enumerate(ARMS):
        d = D.get((rate, arm))
        if d is None: continue
        for si, (key, _) in enumerate(STATS):
            v = d[metric][key]; xc = si + (ai - 1.5) * W; top = max(top, v)
            x.bar(xc, v, W - 0.025, color=col, lw=0)
            x.text(xc, v, f" {v:.2f}" if metric == "tpot" else f" {v:.0f}", rotation=90, ha="center", va="bottom", fontsize=8, color=INK)
            if arm == "D" and D.get((rate, "A")):          # D against A, above D's value
                x.annotate(f"{(v / D[(rate, 'A')][metric][key] - 1) * 100:+.1f} %", (xc, v), xytext=(0, 31), textcoords="offset points",
                           ha="center", va="bottom", fontsize=8.5, color=col, weight="bold")
    x.set_xticks(range(len(STATS))); x.set_xticklabels([s[1] for s in STATS]); x.tick_params(axis="x", length=0)
    x.set_ylim(0, top * 1.75); x.set_xlim(-0.55, len(STATS) - 0.45)
    x.grid(axis="y", color=GRID, lw=0.8); x.set_axisbelow(True)
    for sp in ("top", "right"): x.spines[sp].set_visible(False)
    what = "TPOT, ms" if metric == "tpot" else "prefill's answer -> decode's first token,\nturns with earlier KV, ms"
    x.set_title(f"{what}\n{rate} new sessions /s; pool of B, C, D: {D[(rate, 'B')]['pool']:.1f} GiB", loc="left", fontsize=9.3, color=INK)

lab = {"A": "A: decode's KV pool is 20 GiB", "B": "B: pool = peak KV in use of A + 15 %", "C": "C: pool of B + early load by an oracle",
       "D": "D: pool of B + early load when the turn reaches prefill"}
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in ARMS], [lab[k] for k, _ in ARMS], frameon=False, fontsize=9.3, ncol=2,
           loc="upper left", bbox_to_anchor=(0.105, 1.3))
fig.text(0.125, 1.32, "D15, constructed load, 1 prefill + 1 decode engine (Qwen3-8B, A100 40 GB):\narms A-D as mean, median and 90th percentile over the measured requests; green %: D against A",
         fontsize=11.5, color=INK, ha="left", va="bottom")
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("wrote", a.out)
