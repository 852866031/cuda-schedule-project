# The paced tenant alone: bytes against the budget (2026-11-22)

Tenant alone on a green context of 32 SMs; memory read + write throughput from Nsight Systems at 10 kHz (1 % = 17.63 GB/s).
Case = variant_mode: free = no budget; step = byte ledger, one pause after the step; wN = byte ledger, chunks of budget x N ms; blockN = the pacer of Nov 16.

| case | budget GB/s | period ms | expected ms | GB per step | mean GB/s | tok/s | 12 ms windows: p50 / p90 / p99 / max GB/s | 100 ms windows: p50 / p90 / max | time over 200 / 500 GB/s | pauses per step | late per step (max ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cb_vocab4096f_w12 | 19.2 | 1139.9 | 1139.3 | 28.65 | 25.1 | 3593 | 25 / 31 / 34 / 39 | 25 / 27 / 29 | 0.9 % / 0.00 % | 94 | 0.0 (0.0) |
| cb_vocab4096f_s12 | 19.2 | 1707.6 | 1139.3 | 32.19 | 18.8 | 2399 | 19 / 25 / 31 / 34 | 19 / 22 / 24 | 0.6 % / 0.00 % | 152 | 0.0 (0.0) |
