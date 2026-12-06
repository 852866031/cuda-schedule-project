# Runs of results_n22c, against the engine alone the same night (adjust_notenant)

Baseline TPOT (queue wait included), mean: 13.61 / 14.61 ms at 0.5 / 1 req/s; p90: 15.31 / 16.34 ms. Decode's own traffic: 14.84 GB per step + 0.880 GB per token (rms error over the baseline phases 2.6 GB/s); bandwidth counter of the baseline: 47.35 % = 843 GB/s / 57.41 % = 1022 GB/s.
Every cell: value at 0.5 / 1 req/s.

| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | +0.0 % / -0.0 % | +0.0 % / +0.0 % | +0.0 % / +0.0 % |  /  |  /  |  /  | +0.8 / -0.8 |  /  ( / ) |  /  | 276 / 321 | 2704 / 2751 | 0% / 2% |
| both_b50_step | +6.4 % / +6.8 % | +7.2 % / +8.5 % | +8.2 % / +9.7 % | 9.18 / 9.39 | 91% / 96% | 45.9 / 46.9 | +64.3 / +76.1 |  /  ( / ) |  /  | 339 / 386 | 2749 / 2788 | 37% / 31% |
| bw50 | +2.5 % / +2.5 % | +2.7 % / +2.8 % | +2.7 % / +2.7 % |  /  |  /  |  /  | +49.8 / +48.9 | 50.0 / 50.0 (0.7 / 0.7) |  /  | 293 / 329 | 2723 / 2756 | 1% / 2% |
| compute_max | +3.9 % / +4.5 % | +5.3 % / +5.8 % | +5.3 % / +5.4 % |  /  |  /  |  /  | +21.1 / +28.9 | 0.0 / 0.0 (13.3 / 12.3) |  /  | 361 / 380 | 2744 / 2768 | 38% / 28% |
