# The paced tenant alone: bytes against the budget (2026-11-22)

Tenant alone on a green context of 32 SMs; memory read + write throughput from Nsight Systems at 10 kHz (1 % = 17.63 GB/s).
Case = variant_mode: free = no budget; step = byte ledger, one pause after the step; wN = byte ledger, chunks of budget x N ms; blockN = the pacer of Nov 16.

| case | budget GB/s | period ms | expected ms | GB per step | mean GB/s | tok/s | 12 ms windows: p50 / p90 / p99 / max GB/s | 100 ms windows: p50 / p90 / max | time over 200 / 500 GB/s | pauses per step | late per step (max ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cb_vocab4096f_w12 | 30 | 735.4 | 729.1 | 25.16 | 34.2 | 5569 | 34 / 43 / 51 / 58 | 34 / 37 / 39 | 1.4 % / 0.00 % | 57 | 3.0 (363.8) |
| cb_vocab4096f_s12 | 30 | 890.9 | 729.1 | 27.35 | 30.7 | 4597 | 31 / 37 / 41 / 46 | 31 / 33 / 35 | 1.1 % / 0.00 % | 182 | 0.0 (0.0) |
