# Runs of results_n23a, against the engine alone the same night (adjust_notenant)

Baseline TPOT (queue wait included), mean: 12.92 / 13.81 ms at 0.5 / 1 req/s; p90: 14.47 / 15.43 ms. Decode's own traffic: 15.03 GB per step + 0.900 GB per token (rms error over the baseline phases 9.1 GB/s); bandwidth counter of the baseline: 48.52 % = 864 GB/s / 59.21 % = 1054 GB/s.
Every cell: value at 0.5 / 1 req/s.

| run | decode step time | TPOT mean | TPOT p90 | tenant k tok/s | computing | GB/s by its table | counter beyond decode GB/s | second task GB/s (k calls/s) | loop budget GB/s | power W | clock MHz | at the power cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | +0.0 % / +0.0 % | +0.0 % / +0.0 % | +0.0 % / +0.0 % |  /  |  /  |  /  | -5.5 / -5.2 |  /  ( / ) |  /  | 288 / 326 | 2714 / 2755 | 1% / 4% |
| both_b50_step | +6.4 % / +6.7 % | +7.2 % / +8.7 % | +9.6 % / +10.9 % | 9.01 / 8.57 | 91% / 87% | 45.1 / 42.8 | +56.4 / +76.0 |  /  ( / ) |  /  | 364 / 410 | 2745 / 2781 | 60% / 70% |
| bw50 | +3.3 % / +3.3 % | +3.3 % / +3.7 % | +3.5 % / +4.5 % |  /  |  /  |  /  | +46.8 / +44.0 | 50.0 / 50.0 (0.7 / 0.7) |  /  | 290 / 336 | 2722 / 2757 | 0% / 2% |
| compute_max | +4.4 % / +5.0 % | +5.5 % / +6.6 % | +7.7 % / +9.1 % |  /  |  /  |  /  | -0.2 / +1.5 | 0.0 / 0.0 (16.4 / 14.9) |  /  | 360 / 384 | 2735 / 2761 | 36% / 34% |
