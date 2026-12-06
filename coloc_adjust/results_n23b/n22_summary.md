# Runs of results_n23b, against the engine alone the same night (adjust_notenant)

Baseline TPOT (queue wait included), mean: 12.99 / 14.08 ms at 0.5 / 1 req/s; p90: 14.84 / 16.06 ms. Decode's own traffic: 14.94 GB per step + 0.910 GB per token (rms error over the baseline phases 10.5 GB/s); bandwidth counter of the baseline: 48.38 % = 861 GB/s / 58.53 % = 1042 GB/s.
Every cell: value at 0.5 / 1 req/s.

| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | +0.0 % / +0.0 % | +0.0 % / +0.0 % | +0.0 % / +0.0 % |  /  |  /  |  /  | -2.6 / -5.3 |  /  ( / ) |  /  | 282 / 326 | 2717 / 2757 | 0% / 1% |
| both_b50_step | +7.1 % / +7.4 % | +7.6 % / +8.5 % | +8.0 % / +8.3 % | 9.50 / 9.76 | 83% / 83% | 47.5 / 48.8 | +61.9 / +75.4 |  /  ( / ) |  /  | 372 / 410 | 2749 / 2780 | 57% / 63% |
| bw50 | +3.6 % / +3.6 % | +4.1 % / +4.0 % | +3.7 % / +3.7 % |  /  |  /  |  /  | +50.0 / +48.4 | 50.0 / 50.0 (0.7 / 0.7) |  /  | 308 / 328 | 2740 / 2760 | 2% / 2% |
| compute_max | +2.0 % / +2.2 % | +3.2 % / +2.9 % | +3.3 % / +3.2 % |  /  |  /  |  /  | -5.0 / -3.6 | 0.0 / 0.0 (24.5 / 24.8) |  /  | 386 / 421 | 2725 / 2749 | 66% / 74% |
