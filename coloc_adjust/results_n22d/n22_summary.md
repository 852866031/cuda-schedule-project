# Runs of results_n22d, against the engine alone the same night (adjust_notenant)

Baseline TPOT (queue wait included), mean: 13.53 / 14.58 ms at 0.5 / 1 req/s; p90: 15.27 / 16.45 ms. Decode's own traffic: 14.87 GB per step + 0.873 GB per token (rms error over the baseline phases 5.1 GB/s); bandwidth counter of the baseline: 47.39 % = 844 GB/s / 57.57 % = 1025 GB/s.
Every cell: value at 0.5 / 1 req/s.

| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | +0.0 % / -0.0 % | +0.0 % / +0.0 % | +0.0 % / +0.0 % |  /  |  /  |  /  | -1.8 / -0.6 |  /  ( / ) |  /  | 276 / 318 | 2705 / 2748 | 1% / 1% |
| both_b50_step | +6.0 % / +6.7 % | +6.0 % / +7.1 % | +6.5 % / +7.4 % | 8.85 / 9.87 | 75% / 84% | 44.2 / 49.3 | +60.8 / +74.8 |  /  ( / ) |  /  | 347 / 390 | 2742 / 2778 | 34% / 46% |
| bw50 | +3.4 % / +3.4 % | +6.2 % / +3.5 % | +6.7 % / +3.4 % |  /  |  /  |  /  | +48.6 / +49.0 | 50.0 / 50.0 (0.7 / 0.7) |  /  | 308 / 329 | 2732 / 2753 | 1% / 1% |
| compute_max | +2.0 % / +2.0 % | +5.0 % / +2.4 % | +5.7 % / +2.6 % |  /  |  /  |  /  | +1.3 / +0.7 | 0.0 / 0.0 (19.7 / 19.9) |  /  | 391 / 424 | 2739 / 2760 | 64% / 77% |
