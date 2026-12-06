# Kernels a tenant launches per step (tenant alone on 32 SMs, Nsight Systems CUDA trace)

| case | shape | step ms | tok/s | kernels per step | per 1,000 tokens | kernel time per step ms | matrix products: share of kernels | share of kernel time | ms per step |
|---|---|---|---|---|---|---|---|---|---|
| base_t2 | 2 | 358.3 | 11432 | 18540 | 4526 | 321.4 | 22% | 76% | 242.7 |
| base_t3 | 3 | 439.3 | 9324 | 38400 | 9375 | 368.8 | 22% | 71% | 262.8 |
| vocab4096_t2 | 2 | 407.9 | 10042 | 24504 | 5982 | 363.2 | 18% | 74% | 270.7 |
| cb_vocab4096f_t2 | 2 | 343.2 | 11936 | 11636 | 2841 | 299.8 | 39% | 91% | 272.0 |
| cb_vocab4096f_t1 | 1 | 287.1 | 14266 | 5630 | 1375 | 271.4 | 40% | 91% | 248.1 |
