# R4: schemes on the reference schedule against the baseline of the same night (results_n21)

## 1. Per-request TPOT, median and p90 (ms; change against the no-tenant run)

| scheme | p50 @0.5 | p50 @1 | p50 @2 | p90 @0.5 | p90 @1 | p90 @2 |
|---|---|---|---|---|---|---|
| adjust_notenant | 12.0 | 12.7 | 16.3 | 13.3 | 14.1 | 19.0 |
| c1_fix | 12.8 (+7 %) | 13.6 (+7 %) | 17.7 (+8 %) | 14.1 (+5 %) | 15.1 (+7 %) | 20.6 (+9 %) |
| v_step | 12.7 (+6 %) | 13.4 (+6 %) | 17.5 (+7 %) | 14.2 (+6 %) | 15.1 (+7 %) | 20.5 (+8 %) |
| v_w12 | 12.7 (+5 %) | 13.4 (+6 %) | 17.5 (+7 %) | 14.2 (+6 %) | 15.1 (+7 %) | 20.3 (+7 %) |

## 2. Token gaps against the baseline's same phases, and the tenant

Tenant tokens/s over the phases of that rate; share = part of the time it was computing. The split needs at least 300 gaps and 5 % of the row's gaps per state; it is not made where the tenant pauses inside a step.

| scheme | req/s | tenant tok/s | share computing | gap mean | gap p90 | gap p99 | mean while tenant computes | while it does not | per 1 k tok/s |
|---|---|---|---|---|---|---|---|---|---|
| c1_fix | 0.5 | 3,524 | 54 % | +5.4 % | +8.8 % | +8.3 % | +6.9 % | +1.2 % | 1.53 % |
| c1_fix | 1 | 3,599 | 63 % | +6.7 % | +14.5 % | +1.9 % | +8.1 % | +2.3 % | 1.87 % |
| c1_fix | 2 | 1,809 | 54 % | +8.0 % | +10.6 % | +3.9 % | +7.1 % | +8.2 % | 4.40 % |
| v_step | 0.5 | 3,359 | 61 % | +5.1 % | +6.6 % | +8.6 % | +5.9 % | +0.1 % | 1.51 % |
| v_step | 1 | 3,508 | 72 % | +6.1 % | +10.0 % | +2.0 % | +5.9 % | +2.1 % | 1.73 % |
| v_step | 2 | 1,878 | 57 % | +7.7 % | +6.9 % | +3.2 % | +3.4 % | +11.5 % | 4.10 % |
| v_w12 | 0.5 | 3,440 | 65 % | +5.1 % | +6.0 % | +7.6 % | +5.3 % | – | 1.49 % |
| v_w12 | 1 | 3,455 | 74 % | +6.2 % | +11.6 % | +2.3 % | +5.8 % | – | 1.78 % |
| v_w12 | 2 | 1,843 | 56 % | +7.6 % | +3.8 % | +2.7 % | +3.4 % | +11.6 % | 4.15 % |

## 3. Load served within the SLO (TPOT <= 20 ms and TTFT <= 500 ms per request)

Per rate: share of requests within both targets (requests/s within them). Last columns: the whole schedule.

| scheme | 0.5 req/s | 1 | 2 | 3 | 4 | all requests | req/s within the SLO | failed | tenant tok/s over the run |
|---|---|---|---|---|---|---|---|---|---|
| adjust_notenant | 100 % (0.50) | 100 % (1.00) | 91 % (1.83) | 34 % (1.01) | 0 % (0.00) | 57.7 % | 1.06 | 0 | 0 |
| c1_fix | 100 % (0.50) | 100 % (1.00) | 82 % (1.63) | 30 % (0.89) | 0 % (0.00) | 54.1 % | 0.99 | 0 | 2,123 |
| v_step | 100 % (0.50) | 100 % (1.00) | 84 % (1.67) | 30 % (0.89) | 0 % (0.00) | 54.6 % | 1.00 | 0 | 2,079 |
| v_w12 | 100 % (0.50) | 100 % (1.00) | 85 % (1.71) | 31 % (0.93) | 0 % (0.00) | 55.4 % | 1.01 | 0 | 2,060 |
