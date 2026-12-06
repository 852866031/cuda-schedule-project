# Runs of results_n22e, against the engine alone the same night (adjust_notenant)

Baseline TPOT (queue wait included), mean: 13.62 / 14.62 ms at 0.5 / 1 req/s; p90: 15.32 / 16.35 ms. Decode's own traffic: 14.88 GB per step + 0.870 GB per token (rms error over the baseline phases 3.2 GB/s); bandwidth counter of the baseline: 47.32 % = 842 GB/s / 57.50 % = 1023 GB/s.
Every cell: value at 0.5 / 1 req/s.

| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | +0.1 % / +0.0 % | +0.0 % / +0.0 % | +0.0 % / +0.0 % |  /  |  /  |  /  | -1.6 / -0.6 |  /  ( / ) |  /  | 276 / 320 | 2706 / 2750 | 0% / 3% |
| both_b50_step | +6.3 % / +6.8 % | +7.1 % / +8.3 % | +7.9 % / +9.5 % | 9.26 / 9.37 | 92% / 96% | 46.3 / 46.9 | +66.2 / +76.4 |  /  ( / ) |  /  | 342 / 390 | 2751 / 2785 | 32% / 31% |
| bw50 | +2.4 % / +2.5 % | +2.6 % / +2.8 % | +2.5 % / +2.6 % |  /  |  /  |  /  | +50.2 / +47.9 | 50.0 / 50.0 (0.7 / 0.7) |  /  | 298 / 328 | 2724 / 2755 | 1% / 2% |
| compute_max | +3.9 % / +4.5 % | +5.2 % / +5.7 % | +5.5 % / +5.3 % |  /  |  /  |  /  | +19.0 / +28.8 | 0.0 / 0.0 (13.3 / 12.3) |  /  | 361 / 386 | 2742 / 2766 | 38% / 26% |
