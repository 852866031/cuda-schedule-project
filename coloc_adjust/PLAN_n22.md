# Night of Nov 22/23 2026: plan and decision log

Written at 23:00 on Nov 22, before any result of the night. Predictions are not rewritten afterwards; outcomes are added under them.
Reader is assumed to know `storyline/storyline_zh.md` (steps 0–14) and nothing else.

## What Jiaxuan asked for (sign-off message, Nov 22 evening)

1. Why did decode not get faster when the tenant moved less data (storyline 14.1)? Is the data moved really less? After a new profile, can the bandwidth be held tighter?
2. A budget set from decode's measured slowdown (the feedback of storyline 7.1): with a target of 1 % or 2 %, does the tenant still make progress? What is the lowest target at which it does?
3. A report, and a presentation of the current storyline (`storyline/slides/`).

Standing rule for the night: stay on the storyline's main line (GPU internal bandwidth; a budget; the changed tenant; results next to decode on
vLLM). Anything new must be introduced from what the storyline already says.

## Set-up common to all runs

vLLM decode engine with the 11-minute reference load, GPU 0, 500 W, through `run_eval9.sh` (= `run_eval8.sh` + the device's bandwidth
counter logged in every run + a feedback scheme with any target + a synthetic second task). Results in `results_n22/`.
Numbers: TPOT with the queue wait in it, at 0.5 and 1 req/s, against the engine alone of the same night.

## Part A: why fewer bytes did not make decode faster

The storyline's claim under test: decode's slowdown is set by how much GPU internal bandwidth the second task uses.

| Step | Run(s) | What it answers | Prediction (written before the run) |
|---|---|---|---|
| A0 | engine alone (start and end of the night) | baseline; drift over the night | TPOT 12.9 / 13.8 ms as on Nov 21 and 22; drift under 0.3 % |
| A1 | usual tenant, 50 GB/s (`c1_fix`); tenant with both changes, 50 GB/s and 19.2 GB/s, pause after the step | same-night repeat of storyline 14.1 and 14.2 | usual +5.4 / +6.8 %; changed at 50: +6.7 / +7.8 %; changed at 19.2: +3.5 / +3.8 % (within 0.5 points) |
| A2 | the bandwidth counter in the runs of A1 | does the tenant next to decode move what its table says? | I expect the excess over the engine alone to match the table for the usual tenant (50 GB/s) and to be HIGHER than the table for the changed tenant (table 43–46 GB/s; guess 55–70), because its saving relies on the shared cache. Confidence low. |
| A3 | the bandwidth workload of storyline 8.5 on 32 SMs at 20, 50, 100 GB/s, next to vLLM decode | what a steady stream of X GB/s costs decode on vLLM (8.5 was measured on a simulated decode step) | close to 8.5: about +1.3, +3.2, +6 %. If the vLLM line is much steeper, the tenants may simply lie on it. |
| A4 | tenant with both changes present, budget 0.25 GB/s (it trains about 50 tok/s) | what the mere presence of the tenant costs | about +0.5 to +1.3 % (the straight line of storyline 14.2 extrapolated to no progress gives +1.3 %) |
| A5 | a second task that only computes: matrix products small enough to stay in the cache, as fast as 32 SMs go, moving almost no data to GPU memory | does computing next to decode cost anything on vLLM when no data is moved? | +2 to +6 %, by the simulated-decode measurement of report 2 (+1.4–6.9 % on 8 SMs) |
| A6 | kernels launched per step by each tenant (alone, GPU 1, `kernel_count.py`) | how much more often the changed tenant starts a kernel at its speed next to decode | fewer kernels per token after torch.compile, but 2.5 times the tokens: roughly the same or more per second |

How the outcomes will be read:
- A2 excess ≫ table for the changed tenant → the bandwidth account holds; the table measured alone is wrong next to decode. Next: budget by the measured traffic.
- A2 excess ≈ table and the tenants lie above the A3 line → bandwidth does not explain all of the tenant's cost; A4, A5, A6 say what else the tenant does.

## Part B: budget from decode's slowdown

| Step | Run(s) | Prediction |
|---|---|---|
| B1 | = A4, the floor: what decode pays with the tenant present and not training | +0.5 to +1.3 %; this is the lowest target that can be met |
| B2 | feedback with targets 1, 2, 3, 5 % (tenant with both changes, chunks of 12 ms, budget between 1 and 60 GB/s) | 5 %: decode about +2 %, tenant 1.8–2.6k tok/s (as on Nov 21). 2 %: about +1.5–2 %, tenant near 1k tok/s. 1 %: the loop sits at the lowest budget most of the time, tenant under 0.3k tok/s. The loop's signal (10 s median TPOT against a reference per arrival rate) may be noisier than 1 %. |

## Part C: the budget as an upper bound (storyline to-do; Jiaxuan: "what we want is not the average but an upper bound")

`pacing.BytePacer(strict=True)`: over any 12 ms the tenant may move at most budget × 12 ms; before each segment it waits until the bytes
of the last 12 ms plus the next segment fit. Nothing is made up after a slow part.

| Step | Run(s) | Prediction |
|---|---|---|
| C1 | tenant alone, GPU 1, budgets 50 / 30 / 19.2 GB/s, strict against the present rule (`pace_check.py`, case `_s12`) | simulation from the tables: highest 12 ms window = 1.00 × budget (now 1.8–1.9 ×); mean traffic and tenant progress fall to 65–80 % of what the budget allows |
| C2 | next to decode: tenant with both changes, same budget, strict against chunks | decode's slowdown falls roughly in proportion to the traffic actually moved; single slow decode steps fewer |

## Decision log

(entries added during the night)

### 23:19 — C1, strict budget, tenant with both changes alone on 32 SMs (GPU 1; `results_prof/pace_summary.md`, `pace_b19_summary.md`, `pace_b30_summary.md`)

| budget | rule | mean GB/s (counter) | 12 ms windows p50 / p90 / p99 / max | 100 ms windows max | tenant tok/s | GB per step (counter) |
|---|---|---|---|---|---|---|
| 50 | chunks (average) | 51.1 | 51 / 71 / 91 / 96 | 55 | 9,300 | 22.5 |
| 50 | strict | 43.6 | 45 / 52 / 56 / 59 | 49 | 7,447 | 24.0 |
| 30 | chunks (average) | 34.2 | 34 / 43 / 51 / 58 | 39 | 5,569 | 25.2 |
| 30 | strict | 30.7 | 31 / 37 / 41 / 46 | 35 | 4,597 | 27.4 |
| 19.2 | chunks (average) | 25.1 | 25 / 31 / 34 / 39 | 29 | 3,593 | 28.7 |
| 19.2 | strict | 18.8 | 19 / 25 / 31 / 34 | 24 | 2,399 | 32.2 |

Outcome against the prediction: tenant progress as simulated (7,447 / 4,597 / 2,399 against 7,496 / 4,681 / 2,434 tok/s). The highest 12 ms window fell
(96 → 59, 58 → 46, 39 → 34) but not to 1.00 × budget as simulated: 1.2 × at 50 GB/s, 1.5 × at 30, 1.8 × at 19.2.
Two things the simulation did not have: (1) the counter reads about 7 GB/s while the tenant sleeps (GB per step grows with the time slept: 21.3 with no
pause, 28.7 and 32.2 at 19.2 GB/s; the extra divided by the time slept is 5–8 GB/s in every case, also in the runs of Nov 21), so every mean and window
above carries that floor; (2) within a layer the counter's 1 ms readings reach 113–118 GB/s where the table's average for the layer is 90 GB/s.
Over 100 ms the strict rule holds the budget once the floor is taken off (24 − 7 = 17 against 19.2). Not checked: whether the floor is real traffic of the sleeping process or the counter's resolution.
Decision: use the strict rule next to decode at 19.2 and 50 GB/s (C2) as planned.

### 23:29 — A6, kernels launched per step (tenant alone on 32 SMs, GPU 1; `results_prof/kernel_count.md`)

| tenant, step shape | kernels per step | per 1,000 tokens | matrix products: share of kernel time | matrix-product time per step |
|---|---|---|---|---|
| usual, 4 batches | 18,540 | 4,526 | 76 % | 243 ms |
| usual, 8 batches | 38,400 | 9,375 | 71 % | 263 ms |
| change 1 only, 4 batches | 24,504 | 5,982 | 74 % | 271 ms |
| both changes, 4 batches | 11,636 | 2,841 | 91 % | 272 ms |
| both changes, 2 batches (the shape it mostly uses next to decode) | 5,630 | 1,375 | 91 % | 248 ms |

Outcome against the prediction ("the same or more kernel launches per second"): wrong, it is fewer. At the speeds of storyline 14.1 (budget 50 GB/s) the usual
tenant launches about 3.6k tok/s × 4.5 = 16k kernels/s (more when it uses the 8-batch shape), the tenant with both changes about 8.9k × 1.4 = 12k kernels/s.
So launch frequency cannot be why decode was not faster. What did grow is the computing itself: matrix-product kernel time per second of wall time is about
243 ms × 0.88 steps/s = 0.21 s/s for the usual tenant and 248 ms × 2.17 steps/s = 0.54 s/s for the changed one (kernel times as measured alone).
Side result: the generated code is now seen, not assumed: one kernel `triton_poi_fused__to_copy_arange_eq_exp_mul_sub_...` per vocabulary block in the second pass
(152 per step = 4 batches × 38 blocks) and one `triton_red_fused_..._logaddexp_...` per block in the first pass.
Decision: keep A5 (a second task that only computes) as the test of the remaining candidate; no run for kernel launches is needed.

### 23:50 — A0, A1, A2: the same-night repeat and the bandwidth counter (`results_n22/n22_summary.md`)

Engine alone tonight: TPOT 12.93 / 13.79 ms at 0.5 / 1 req/s (Nov 21: 12.92 / 13.81). As predicted.

How the counter is read. It is device-wide, so decode's own traffic has to be taken off. In the run with no tenant, the counter over the 11 phases is
described by 15.05 GB per decode step + 0.889 GB per token (rms error 6.9 GB/s, under 1 %); a decode step is found from the token times of the
load generator (tokens closer than 3 ms belong to one step). The simulated decode step of storyline 8.4 reads 15.0 GB + 0.82 GB per request, so the model
is what one expects. "Counter beyond decode" = the counter in a run minus this model with that run's own steps and tokens. It contains the second task's
traffic and any change in what a decode step itself moves; the counter cannot tell those two apart.

| run (pause after each step) | TPOT mean, 0.5 / 1 req/s | tenant tok/s | computing | GB/s by the tenant's table | counter beyond decode, GB/s |
|---|---|---|---|---|---|
| usual tenant, budget 50 GB/s | +5.5 % / +6.6 % | 3.52k / 3.67k | 54 % / 63 % | 49.1 / 52.0 | 57.8 / 65.3 |
| both changes, budget 50 GB/s | +6.6 % / +7.9 % | 8.85k / 9.24k | 90 % / 96 % | 44.2 / 46.2 | 61.1 / 70.8 |
| both changes, budget 19.2 GB/s | +3.3 % / +3.9 % | 3.69k / 3.83k | 38 % / 40 % | 18.4 / 19.1 | 19.0 / 26.9 |

Outcome against the predictions.
- A1: the three slowdowns repeat the earlier nights within 0.2 points (+5.4 / +6.8, +6.7 / +7.8, +3.5 / +3.8 before).
- A2: next to decode both tenants add more traffic than their tables say: the usual tenant 18–26 % more, the tenant with both changes 38–53 % more at
  50 GB/s (prediction for it: 55–70 GB/s; measured 61–71). I had expected the usual tenant to match its table; it does not.
  At the same nominal budget of 50 GB/s the changed tenant adds slightly MORE traffic than the usual one (61–71 against 58–65 GB/s), not about 10 % less as
  the tables say. So the premise of storyline 14.1, "it moves less data", does not hold next to decode.
- Power cap: checked inside each run. Decode steps of the same batch size take the same time whether or not the driver reports the clock held by the power
  cap at that moment (differences under 0.05 ms in the run alone and in the changed tenant's run at 50 GB/s), and the clock is not lower then. Not the cause.

Decision: A3 as planned (does a steady stream of the same GB/s cost decode the same on vLLM?). If the bandwidth workload at about 60–70 GB/s costs about what
the tenants cost, the storyline's bandwidth account holds and the fix is to budget by the traffic measured next to decode, not by the table measured alone.

### 00:28 — A3: the bandwidth workload of storyline 8.5 next to vLLM decode (32 SMs, steady stream)

| bandwidth workload | TPOT mean, 0.5 / 1 req/s | TPOT p90 | counter beyond decode, GB/s |
|---|---|---|---|
| 20 GB/s | +2.0 % / +2.4 % | +2.0 % / +2.6 % | 16 / 13 |
| 50 GB/s | +3.0 % / +3.4 % | +3.1 % / +3.5 % | 47 / 43 |
| 100 GB/s | +5.0 % / +5.7 % | +5.1 % / +6.2 % | 99 / 96 |

Outcome against the prediction (about +1.3, +3.2, +6 %): 50 and 100 GB/s as predicted and as on the simulated decode step (storyline 8.5: +3.0–3.5 % and +5.7–6.5 %);
20 GB/s is higher than a line through zero would give (+2.0–2.4 %). The three points lie on a line with about +1.2–1.5 % at zero traffic and +0.04 % per GB/s.
Two more things this run shows:
- the "counter beyond decode" reading recovers the workload's known traffic to within 1–7 GB/s (16/13 for 20, 47/43 for 50, 99/96 for 100). So the method measures
  what a second task adds, and a decode step does not move more data when a neighbour streams data;
- the vLLM line is the same as the simulated-decode line, which closes the storyline's to-do "8.5 was measured on a simulated decode step".

The tenants against this line, with their measured traffic (the line read at the tenant's "counter beyond decode"):

| tenant run | measured traffic, GB/s | the line at that traffic | measured slowdown | above the line by | tenant computing |
|---|---|---|---|---|---|
| usual, budget 50 | 58 / 65 | +3.4 % / +4.2 % | +5.5 % / +6.6 % | 2.1 / 2.4 points | 54 % / 63 % |
| both changes, budget 50 | 61 / 71 | +3.5 % / +4.4 % | +6.6 % / +7.9 % | 3.1 / 3.5 points | 90 % / 96 % |
| both changes, budget 19.2 | 19 / 27 | +2.0 % / +2.6 % | +3.3 % / +3.9 % | 1.3 / 1.3 points | 38 % / 40 % |

So with the traffic measured next to decode, the bandwidth account explains 3.4–4.4 points of the 5.5–7.9, not all of it. What is left over grows with how much of
the time the tenant is computing: divided by the computing share it is 3.3–3.9 points in all six cells. A4 (tenant present, hardly training) and A5 (a task that only
computes) are the runs that test this; no extra run is needed yet.

### 00:55 — A4, A5: the tenant present but hardly training; a second task that only computes

| second task on 32 SMs | TPOT mean, 0.5 / 1 req/s | TPOT p90 | counter beyond decode, GB/s | note |
|---|---|---|---|---|
| tenant with both changes, budget 0.25 GB/s (50–80 tok/s) | +0.1 % / +0.2 % | −0.3 % / +0.1 % | 4 / −8 | computing 1–2 % of the time |
| only computes: 512 × 512 matrix products that stay in the cache, as fast as 32 SMs go (10–13 thousand a second), no data to GPU memory | +5.2 % / +6.7 % | +7.4 % / +7.8 % | 21 / 22 | board power 366 / 386 W, clock unchanged |

Decode's ordinary steps (median, by number of requests in the step, against decode alone): bandwidth workload 50 GB/s +3.1 / +3.1 / +3.0 %; 100 GB/s +5.6 / +4.9 / +4.7 %;
compute-only +3.0 / +6.5 / +7.0 %; usual tenant at 50 +3.6 / +5.6 / +5.1 %; both changes at 50 +5.7 / +6.8 / +6.1 %; both changes at 19.2 +2.2 / +2.2 / +1.8 %; idle tenant 0.0 / +0.1 / +0.1 %.

Outcome against the predictions.
- A4 (predicted +0.5 to +1.3 %): wrong, the presence of the tenant costs nothing measurable. The +1.2–1.8 % "at no traffic" of the bandwidth-workload line is therefore not a cost of
  presence; it appears as soon as the second task does any work (already at 20 GB/s).
- A5 (predicted +2 to +6 %): at the upper end, +5.2 / +6.7 %. A task that moves no data to GPU memory slows vLLM decode as much as the tenants do. While it runs, decode's own traffic is
  about 21 GB/s (2 %) higher than its steps explain.

Reading. The bandwidth account (A3) leaves 1.3–3.5 points of the tenants' cost unexplained, and those points go with the time the tenant computes; a task that only computes costs 5–7 points.
So there is a cost of computing next to decode that is not the data the second task moves. The storyline already names the candidate: in 8.1 the decode engine was NOT confined to the
138 SMs the tenant leaves; in default mode (CUDA graphs) a green context does not confine it (storyline 7.0), so its kernels run on all 170 SMs, the tenant's 32 included. On the simulated
decode step of 8.5 decode was confined to its own SMs, and there the line starts at zero and a second task that is present but idle costs nothing.

Decision: second batch (`run_n22_batch2.sh`). The engine in eager mode (the only mode in which a green context confines it), once on all SMs and once confined to the 138 SMs the second
task does not have; in each: engine alone, compute-only task, bandwidth workload at 50 GB/s, tenant with both changes at 50 GB/s.
Predictions, written before the runs. Eager, all SMs: the same costs as in default mode (compute-only +5–7 %, bandwidth workload +3–3.4 %, tenant +6.6–7.9 %); decode alone somewhat
slower than in default mode (not known by how much). Eager, decode confined to 138 SMs: if sharing the 32 SMs is the cause, compute-only falls to under +1 %, the bandwidth workload to
about +2 % (the line without its offset), the tenant to about +3.5–4.5 % (its measured traffic on the line); if the cause is something both tasks share whatever SMs they are on, little changes.
Then, default engine again: the strict budget next to decode at 19.2 and 50 GB/s (C2), change 1 only at 50 GB/s, the engine alone once more.

### 00:58 — B: how noisy the feedback loop's own signal is (from tonight's run with no tenant, before the feedback runs are read)

The loop of storyline 7.1 compares, every 2 s, the median TPOT of the requests finished in the last 10 s with a reference for the present arrival rate. With no tenant at all
this signal is not zero: at 1 req/s its standard deviation is 6.6 % (5th to 95th percentile −9 % to +12 %), at 0.5 req/s 18 % (only about 5 requests finish in 10 s).
So a target of 1–5 % is inside the signal's own noise; the loop cannot hold it by measuring, it will wander. By contrast the median time of decode's ordinary steps of one
batch size, over the same 10 s, repeats to 0.01–0.02 ms between runs (tonight: 10.66 / 11.91 / 12.27 ms alone, 10.66 / 11.92 / 12.28 ms with the idle tenant), i.e. 0.1 %.
Decision: besides the four feedback runs, measure directly what a tight target would leave the tenant: two more fixed budgets below 9.6 GB/s, 5 and 2.5 GB/s
(tenant with both changes, chunks of 12 ms), added to the second batch. With the idle-tenant run (0.25 GB/s: +0.1 / +0.2 %) and the earlier 9.6 GB/s (+2.4 / +2.7 %)
they give decode's slowdown against the budget near zero, from which the progress at a 1 % or 2 % slowdown can be read.
Prediction: 5 GB/s (about 1.0k tok/s): +1.2 to +1.8 %; 2.5 GB/s (about 0.5k tok/s): +0.6 to +1.2 %.

### 01:47 — B2: the feedback loop of storyline 7.1 with targets 1, 2, 3, 5 % (tenant with both changes, chunks of 12 ms, budget between 1 and 60 GB/s)

| target | TPOT mean, 0.5 / 1 req/s | TPOT p90 | tenant tok/s | the loop's budget at its floor (1 GB/s) | tenant tok/s over the whole 11 minutes |
|---|---|---|---|---|---|
| 1 % | +1.5 % / +1.8 % | +1.6 % / +1.9 % | 0.90k / 0.43k | 56 % of the time | 521 |
| 2 % | +1.4 % / +1.6 % | +1.5 % / +1.9 % | 0.90k / 0.57k | 40 % | 546 |
| 3 % | +1.3 % / +1.7 % | +1.6 % / +2.1 % | 0.98k / 0.57k | 30 % | 565 |
| 5 % | +1.4 % / +1.8 % | +1.5 % / +2.2 % | 0.82k / 0.73k | 22 % | 627 |

Outcome against the prediction: not as predicted. I expected the targets to give different results (5 %: about +2 %, 1.8–2.6k tok/s as on Nov 21; 1 %: under 0.3k tok/s).
All four give the same: decode +1.3–1.8 %, the tenant 0.4–1.0k tok/s, the loop's budget near its floor most of the time. The Nov 21 result for 5 % (1.8–2.6k tok/s) was the
loop sitting at its floor of then (4 GB/s); with the floor at 1 GB/s it sits lower. The loop does not tell these targets apart, as the noise of its signal suggested.
The tenant's progress here comes mostly from the moments with no request in the engine, when the loop publishes its ceiling.

Decision: a second loop with a quieter signal, in a copy of the scheduler (`controller2.py`, scheme `gen_slo2` of `run_eval11.sh`); everything else as before.
Signal: decode's own step time. The scheduler already forwards every token; tokens that arrive within 3 ms of each other are one decode step; the time from one step to the
next, for steps with the same number of requests, is compared with a table from tonight's run with no tenant (`results_n22/step_ref.json`: 10.66 ms with 1 request,
11.91 with 2, 12.27 with 3, ...); median over the last 10 s. Replayed over tonight's runs (`step_ref.py --check`): with no tenant the signal is +0.01 % with a standard
deviation of 0.06 % (the old signal: 6.6 % at 1 req/s); with the tenant at 19.2 GB/s +2.1 / +2.3 %, at 50 GB/s +5.5 / +6.3 %, bandwidth workload at 50 GB/s +3.1 / +3.1 %.
Runs (third batch, after the second): targets 2 % and 1 %, budget between 0.5 and 20 GB/s, gain 8.
Prediction: the loop holds decode's step time at the target within 0.3 points in the phases long enough to settle; TPOT mean about +2 % and +1 %;
tenant about 1.2–1.6k tok/s at 2 % and 0.4–0.8k tok/s at 1 %. Risk: the code path is new and could only be replayed, not run, before its slot.

### 02:48 — A0 (end of the first batch) and the eager engine on all SMs (`results_n22e/`)

Drift: the engine alone at the end of the first batch (01:43) against the start (22:57): TPOT 0.0 % / 0.0 % apart. Runs of the night can be compared directly.

Engine in eager mode, not confined (all 170 SMs). Alone it is slower than the default engine: TPOT 13.62 / 14.62 ms against 12.93 / 13.79 (+5.3 % / +6.0 %);
its own traffic 14.88 GB per step + 0.870 GB per token.

| second task on 32 SMs | default engine (first batch) | eager engine, all SMs | traffic the second task adds, eager |
|---|---|---|---|
| only computes | +5.2 % / +6.7 % | +5.2 % / +5.7 % | 19 / 29 GB/s |
| bandwidth workload, 50 GB/s | +3.0 % / +3.4 % | +2.6 % / +2.8 % | 50 / 48 |
| tenant with both changes, budget 50 GB/s | +6.6 % / +7.9 % | +7.1 % / +8.3 % | 66 / 76 |

Outcome against the prediction (the same costs as in default mode): yes, within 1 point. Eager mode by itself does not change what a second task costs decode,
so the next set (eager, decode confined to the 138 SMs the second task does not have) differs from this one in one thing only: whether decode shares the 32 SMs.

### 03:15 — the "confined" set of the second batch was not confined; queue rebuilt

The run with the engine "confined to 138 SMs" (`results_n22c/`) gave the same baseline as the eager engine on all SMs to the last digit (TPOT 13.61 / 14.61 ms against 13.62 / 14.62;
step time with 1 request 11.2824 against 11.2832 ms) and the same cost of the compute-only task (+5.3 % / +5.8 %). The engine's log has no line "engine steps on a green context".
Cause: `hp_patch/sitecustomize.py` installs its patches of the engine's model runner one after another, and only the one installed last takes effect. The busy-signal patch
(`COLOC_HP_SIGNAL=1`, used by the idle gate, on in every run script) is installed after the green-context patch, so with it on the engine is never put on a green context.
This also holds for the earlier schemes `engine_green` and `green_split` (run_eval3 to 8): besides the CUDA-graph reason of storyline 7.0, their engine was not on a green context at all.
The test of 7.0 itself (`run_sm_quick.sh`) did not set the busy signal and did print the green-context line, so 7.0 stands.
`results_n22c/` is therefore a second, independent repeat of the eager set on all SMs, not a confined set.

Decision: `run_eval12.sh` drops the busy signal when the engine is to be confined; `run_n22_batch4.sh` waits for the two runs still going, then runs, in this order:
the confined set again (`results_n22d/`; the driver checks the engine's log for "green context of 138 SMs" after the engine-alone run and skips the set otherwise),
the two runs of the feedback loop on decode's step time, the two small fixed budgets, the strict budget next to decode, change 1 only at 50 GB/s, the engine alone.
Predictions for the confined set unchanged (see 00:55).

### 04:06 — the confined set, first results (`results_n22d/`): engine on a green context of 138 SMs (line present in its log), second task on the other 32

Engine alone, confined: TPOT 13.53 / 14.58 ms (eager on all SMs: 13.62 / 14.62); ordinary step with 1 / 2 / 3 requests 11.29 / 12.13 / 12.88 ms (all SMs: 11.29 / 12.51 / 13.03),
i.e. the same with one request and about 3 % faster with more, as in storyline 7.0.
The unintended repeat of the eager set on all SMs (`results_n22c/`) agrees with the first (`results_n22e/`) within 0.2 points in every cell (compute-only +5.3 / +5.8 against +5.2 / +5.7;
bandwidth workload +2.7 / +2.8 against +2.6 / +2.8; tenant +7.2 / +8.5 against +7.1 / +8.3), so differences of 1 point between sets are real.

Compute-only task (as fast as its 32 SMs go):

| | decode shares the 32 SMs (eager, all SMs) | decode confined to the other 138 |
|---|---|---|
| TPOT mean, 0.5 / 1 req/s | +5.2 % / +5.7 % | +5.0 % / +2.4 % |
| ordinary decode step, 1 / 2 / 3 requests in the step | +2.2 % / +6.6 % / +6.0 % | +1.3 % / +2.8 % / +2.3 % |
| decode's traffic beyond what its steps explain | +19 / +29 GB/s | +1 / +1 GB/s |
| matrix products the task gets done | 13.3k / 12.3k per second | 19.7k / 19.9k per second |
| board power; share of samples with the clock held by the power cap | 361 / 386 W; 38 % / 26 % | 391 / 424 W; 64 % / 77 % |

Outcome against the prediction ("under +1 % if sharing the SMs is the cause, little change otherwise"): in between, nearer the first. With decode off the task's SMs the cost of
a decode step falls by more than half (to +1.3–2.8 %), decode stops moving extra data, and the task itself gets 50–60 % more work done (decode had been slowing it too).
What is left (about 2.5 % per step) comes with a task that now does 1.5 times the work and holds the board near its power cap most of the time; not separated tonight.
At 0.5 req/s the TPOT mean (+5.0 %) does not follow the step time: 32 requests only, the mean first-token time is 142 → 164 ms; I trust the step time there.

### 04:32 — the confined set, complete (`results_n22d/`)

| second task on 32 SMs | decode shares the 32 SMs (eager, all SMs; two sets) | decode confined to the other 138 |
|---|---|---|
| only computes: TPOT mean; ordinary step with 1 / 2 / 3 requests | +5.2–5.3 % / +5.7–5.8 %; +2.2 / +6.6 / +6.0 % | +5.0 % / +2.4 %; +1.3 / +2.8 / +2.3 % |
| bandwidth workload 50 GB/s | +2.6–2.7 % / +2.8 %; +2.3 / +2.7 / +2.5 % | +6.2 % / +3.5 %; +2.9 / +4.0 / +3.4 % |
| tenant with both changes, budget 50 GB/s | +7.1–7.2 % / +8.3–8.5 %; +5.7 / +6.9 / +7.9 % | +6.0 % / +7.1 %; +4.7 / +8.4 / +7.7 % |
| the tenant: tok/s; computing; traffic it adds | 9.26k / 9.37k; 92 % / 96 %; 66 / 76 GB/s | 8.85k / 9.87k; 75 % / 84 %; 61 / 75 GB/s |

Outcome against the predictions (compute-only under +1 %, bandwidth workload about +2 %, tenant about +3.5–4.5 %):
- compute-only: falls by more than half, not to under 1 % (see 04:06);
- bandwidth workload: does not fall, it is about 1 point higher per step with decode confined;
- tenant: does not fall. A decode step costs about the same with decode confined (+4.7 / +8.4 / +7.7 %) as with decode on all SMs (+5.7 / +6.9 / +7.9 %). What changes is the tenant:
  it needs 75–84 % of the time for the same progress instead of 92–96 %, so it is no longer slowed by decode's kernels on its SMs.
My prediction for the tenant was wrong. Sharing the 32 SMs is a real cost for a task that only computes, but taking it away does not make the real tenant cheaper for decode.
In the confined set the three numbers add up roughly: the tenant's +7.1 % at 1 req/s is about the bandwidth workload scaled to the tenant's 75 GB/s (3.5 % × 1.5 ≈ 5 %) plus the compute-only task (+2.4 %).
The 0.5 req/s TPOT means of the confined set (+5.0, +6.2, +6.0 %) are higher than the step times explain in all three runs; that phase has 32 requests and their first-token time grows; not looked into.

Decision: no further run on this tonight; the remaining slots go to the feedback loop, the small budgets and the strict budget as queued.

### 04:57 — B2': the feedback loop on decode's step time (`controller2.py`), targets 2 % and 1 %, budget between 0.5 and 20 GB/s

| target | the loop's own signal, 0.5 / 1 / 2 req/s | decode step time | TPOT mean, 0.5 / 1 req/s | the loop's budget, 0.5 / 1 req/s | tenant tok/s over the 11 minutes |
|---|---|---|---|---|---|
| 2 % | +2.6 % / +2.3 % / +1.9 % | +2.6 % / +2.2 % | +2.7 % / +2.7 % | 9.3 / 6.9 GB/s | 1,427 |
| 1 % | +1.3 % / +1.5 % / +1.0 % | +1.4 % / +1.5 % | +1.3 % / +1.8 % | 0.6 / 1.2 GB/s (floor 0.5) | 403 |

Outcome against the prediction (holds the target within 0.3 points; tenant 1.2–1.6k tok/s at 2 % and 0.4–0.8k at 1 %):
- 2 %: the loop works on its first run. The signal sits at +2.3–2.6 % in the phases at 0.5 and 1 req/s (0.3–0.6 above the target), the budget settles at 7–9 GB/s, the tenant trains 1.4k tok/s over the run. As predicted, slightly high.
- 1 %: not reached. The budget goes to its floor and decode is still +1.3–1.5 % slower. The earlier loop sat at the same level (+1.4–1.5 % at a floor of 1 GB/s), while the tenant held at a
  fixed 0.25 GB/s costs +0.1 %. Both loops publish their ceiling whenever no request is in the engine; the tenant then runs at 20 (60) GB/s until the next request arrives.
  The two fixed budgets now running (5 and 2.5 GB/s, no ceiling when idle) show whether that rule is what keeps decode at +1.4 %.

### 05:14 — fixed 5 GB/s in chunks, and what the logs show about the time after the tenant stops (no new GPU run)

`both_b5_w12` (fixed 5 GB/s, chunks of 12 ms): decode step time +1.7 % / +1.8 %, TPOT +1.9 % / +2.1 %, tenant 0.90k / 1.00k tok/s, computing 11–12 % of the time.
So three ways of running the tenant at a low level all cost decode 1.3–1.8 %: the two loops at their floor (0.25–0.9k tok/s), the fixed 5 GB/s (0.9–1.0k tok/s), and also the bandwidth workload at 20 GB/s (+2.0 %).
The tenant held at 0.25 GB/s with one pause after each step costs +0.1 %. The cost is not in proportion to what the tenant does.

Looked at the distribution of decode's step times (steps with one request): with the 1 % loop the whole distribution moves by +1.0–1.3 %, the fastest tenth of the steps too, although the tenant computes only 3–5 % of the time.
Then, in the two runs with one pause after each step, decode's step time against the time since the tenant last stopped computing (median, against the engine alone):

| time since the tenant stopped | budget 0.25 GB/s (pause ≈ 81 s) | budget 19.2 GB/s (pause ≈ 0.8 s) |
|---|---|---|
| while the tenant computes | +5.7 % | +6.1 % |
| 0–1 s after | +1.1 to +1.5 % | +1.2 to +1.3 % |
| 1–2 s | +1.2 % | – |
| 2–3 s / 3–4 s / 4–5 s | +0.8 % / +0.4 % / +0.1 % | – |
| 5 s and later | 0.0 % | – |

**After the tenant stops, every decode step stays about 1.3 % slower for about 2 s and is back to normal after 4–5 s.** A tenant that does a little work every few tens of milliseconds (chunks, small budget) keeps decode in that state all the time.
Not the cause: the GPU clock (2713 / 2753 MHz for the engine alone, 2715–2730 / 2756–2764 in these runs) and the power cap (290–330 W). Both processes run under MPS, so it is not time slicing between two processes. Cause not known.

**Run added (replaces `v_b50_step`, change ① only at 50 GB/s, which the storyline's figure no longer shows):** `both_b2.5_step` — the same 2.5 GB/s as `both_b2.5_w12`, the only difference is where the pauses are
(one pause after each step instead of chunks of 12 ms). One variable.
Prediction, from the table above: one step of 0.47 s about every 8 s; decode pays +6 % for 0.47 s, about +1.3 % for the next 2 s, falling to 0 by 5 s, nothing for the rest →
mean TPOT **+0.7 to +1.0 %** (median step time +0.3 to +0.6 %), tenant ≈ 0.5k tok/s. The same budget in chunks (`both_b2.5_w12`, running): **+1.4 to +1.9 %** at the same 0.5k tok/s.
If both come out the same, the "after the tenant stops" reading is wrong.

### 05:34 — fixed 2.5 and 19.2 GB/s in chunks

| run | decode step time (median) | TPOT mean | tenant tok/s | computing |
|---|---|---|---|---|
| `both_b2.5_w12` | +1.5 % / +1.5 % | +1.5 % / +1.8 % | 0.41k / 0.50k | 5–6 % |
| `both_b19.2_w12` | +3.3 % / +3.3 % | +3.4 % / +4.0 % | 3.69k / 3.81k | 41–43 % |
| `both_b19.2_step` (22:57 batch) | +2.3 % / +2.1 % | +3.4 % / +3.9 % | 3.69k / 3.83k | 38–40 % |

- 2.5 GB/s in chunks: as predicted at 05:14 (+1.4 to +1.9 %).
- 19.2 GB/s: where the pauses are makes no difference to TPOT (+3.4 / +4.0 against +3.4 / +3.9). The median step time differs (3.3 against 2.3) only because with one pause after each step
  the step times fall into two groups (tenant computing: +5 to +6 %, tenant pausing: +1.2 %) and the median sits in the lower one; the mean step time is +2.8 to +2.9 % for the step run.
  With pauses of 0.8 s the tenant never stays off long enough for decode to recover, so this agrees with the 05:14 table. The test of that reading is `both_b2.5_step` (pauses of about 8 s).

### 05:36 — check of the 05:14 table against the scheduler's own actions

The 05:14 table rests on 7 steps of the tenant, and after two of them the VRAM scheduler happened to raise decode's KV limit several times (load rising). Checked whether such a change alone slows decode:
in the run with no tenant, decode steps within 0.25 s / 1 s / 4 s after a change of the KV limit are −0.2 % / 0.0 % / 0.0 % against the rest. Not the cause.
One thing does not fit yet: in `both_b19.2_step` the few long stops of the tenant show only +0.4 % at 1–2 s after it stopped (253 steps), against +1.2 % in `both_b0.25_step`. `both_b2.5_step` (about 80 steps of the tenant,
8 s apart) gives the curve with enough steps.

### 06:00 — the strict budget next to decode (`both_b19.2_strict`, `both_b50_strict`)

| budget | rule | TPOT mean | TPOT p90 | traffic the tenant adds (counter beyond decode) | tenant tok/s |
|---|---|---|---|---|---|
| 19.2 | one pause after each step | +3.4 % / +3.9 % | +3.8 % / +5.2 % | 19 / 27 GB/s | 3.69k / 3.83k |
| 19.2 | chunks, average kept | +3.4 % / +4.0 % | +4.0 % / +5.3 % | 25 / 29 | 3.69k / 3.81k |
| 19.2 | strict | +2.6 % / +3.1 % | +2.9 % / +4.0 % | 11 / 14 | 2.29k / 2.42k |
| 50 | one pause after each step | +6.6 % / +7.9 % | +8.6 % / +9.8 % | 61 / 71 | 8.85k / 9.24k |
| 50 | strict | +4.7 % / +5.4 % | +5.4 % / +6.9 % | 33 / 40 | 5.73k / 5.86k |

No prediction had been written for these two runs beyond "the highest window comes down; the tenant loses 20–30 %" (23:19, tenant alone). Next to decode: the measured traffic is now under the budget,
decode is 0.8–0.9 (19.2) and 1.9–2.5 (50) points faster, the tenant does 35–38 % less (more than the 20–30 % alone). The strict run at 50 lies on the line between the non-strict runs at 19.2 and 50
(progress against slowdown): the strict rule acts like a lower budget, it does not change the trade.
`v_b50_step` not run (replaced by `both_b2.5_step`, 05:14).

### 06:15 — `both_b2.5_step`: the test of the 05:14 reading

| budget 2.5 GB/s | decode step time (median) | TPOT mean | TPOT p90 | tenant tok/s |
|---|---|---|---|---|
| chunks of 12 ms (`both_b2.5_w12`) | +1.5 % / +1.5 % | +1.5 % / +1.8 % | +1.6 % / +2.2 % | 0.41k / 0.50k |
| one pause after each step (`both_b2.5_step`) | +0.7 % / +0.6 % | +0.7 % / +1.0 % | −0.3 % / +0.9 % | 0.41k / 0.50k |

Prediction (05:14): TPOT +0.7 to +1.0 % for the step run, +1.4 to +1.9 % for chunks; median step time +0.3 to +0.6 %. Outcome: TPOT as predicted; the median step time is at the top of the range or 0.1 above it.
The curve with 63 steps of the tenant (decode step time against the time since the tenant stopped): +6.3 % while it computes; +1.1 to +1.2 % up to 1.5 s; +0.8 % at 2–3 s; +0.5 % at 3.5–4 s; +0.3 % at 4–5 s;
+0.2 % at 5–6 s; +0.06 % at 6–8 s. It agrees with the 7 steps of `both_b0.25_step`; the return to normal takes 5–6 s, not 4 s as first read from 7 steps.
GPU clock around these 63 steps: within −6 to +15 MHz of the clock before the step, no drop. So the clock is ruled out with enough data.
Consequence for the second question: a target of 1 % is reachable with tenant progress (0.41k–0.50k tok/s) if the tenant computes a whole step and then stays off for seconds; it is not reachable with chunks.
Not done: the loop on decode's step time drives a tenant in chunks only; it does not yet set the pause between whole steps.

## Nov 23, afternoon — can a default-mode (CUDA graph) engine be kept off the second task's SMs (Jiaxuan: "先试这个")

Why: the confined engine of the night was an eager engine (5–6 % slower by itself), so "what does sharing SMs cost" had no number for the default engine.
Setup of every run below: one plain vLLM engine (no kvcached, no host-RAM KV tier), closed-loop decode load (4, then 8 requests in flight, 20 s each),
first alone, then next to the compute-only task (512 × 512 matrix products, no pacing). One run each. Scripts `run_confine_batch.sh`, `run_confine_batch2.sh`,
`run_confine_pair.sh`; results `results_sm/gcap_*`, `mps5_*`, `pair_*`.

Does the limit bind on a default-mode engine alone (ms per token at 1 / 4 / 8 in flight):
| engine | ms per token | reading |
|---|---|---|
| not limited | 9.90 / 10.51 / 10.93 | |
| green context of 8 SMs, graphs recorded on its stream (new `COLOC_ENGINE_GREEN_CAPTURE=1`) | 12.72 / 14.47 / 14.97 | same as without the change (12.72 / 14.49 / 14.99 on Nov 22): **does not bind** |
| MPS active thread percentage 5 % (about 8 SMs) | 53.4 / 52.4 / 54.7 | 5 times slower: **binds** |

Prediction before the run: recording on the green stream would bind (8 SMs below 20 % of full speed). Wrong. Where graph kernels run is not decided by the
stream they are recorded or launched on; not investigated further (next candidate: the thread's current CUDA context).

Is decode off the task's SMs (the task's own rate: thousand matrix products per second with the engine idle / 4 in flight / 8 in flight; decode's slowdown next to the task):
| engine | compute-only task | task's rate | decode slower by |
|---|---|---|---|
| default, not limited | green context, first 32 SMs | 22.2 / 8.7 / 13.8 | +9.1 % / +4.3 % |
| default, green context of the other 138 SMs, graphs recorded on its stream | green context, first 32 SMs | 22.2 / 9.8 / 15.1 | +8.9 % / +4.0 % |
| default, MPS 81 % | green context, first 32 SMs | 22.2 / 17.2 / 16.9 | +8.5 % / +9.3 % |
| default, MPS 81 % | MPS 19 % | 28.8 / 28.4 / 28.3 | **+2.8 % / +3.2 %** |
| eager, green context of the other 138 SMs (control, the night's confined engine) | green context, first 32 SMs | 22.2 / 21.9 / 22.2 | +2.9 % / +2.2 % |

- MPS percentages on both processes: the task's rate does not change when decode runs, as in the control. So decode and the task do not share SMs in effect
  (inferred from this; NVIDIA's documentation does not promise disjoint SMs for percentage limits).
- MPS 81 % on the engine with the task on a green context: they still overlap (the task loses a quarter of its rate), decode not better.
- The engine alone at MPS 81 % is not slower than unlimited (10.64 / 10.69 against 10.69 / 11.13 ms).
- Open: the task alone runs at 28.8k/s under MPS 19 % and 22.2k/s on the 32-SM green context, so the two ways of giving it "32 SMs" are not the same thing.
- Mistakes of mine in this batch: the first control run had no task (the eager engine left < 2 GB of GPU memory, the task's 2 GB buffer did not fit);
  my first fix (2 chunks) crashed the task (its warm-up indexes 4 chunks). Final: `--chunk-mb 4 --chunks 32`.

Same afternoon, from the night's logs (no GPU): the counter per tenant step while decode is idle (no token during the step and 0.15 s around it).
| run | table, GB per step | counter with decode idle (steps) | counter beyond decode's own with decode running, phase means at 0.5 / 1 req/s |
|---|---|---|---|
| both changes, 50 GB/s, default engine | 20.6 | 18.9 (89) | 28.3 / 31.3 |
| both changes, 50 GB/s, eager engine | 21.0 | 19.0 (83) | 30.6 / 33.4 |
| both changes, 50 GB/s, eager engine off the tenant's SMs | 21.0 | 18.8 (86) | 28.1 / 31.0 |
| usual tenant, 50 GB/s | 58.9 | 60.6 (17) | 67.3 / 72.8 |
| both changes, 19.2 GB/s | 20.6 | 18.1 (21) | 21.1 / 29.0 |
The tenant's table is right when decode is idle (within 10 %); the 7–12 GB more per step appear only while decode runs, and keeping decode off the tenant's
SMs does not remove them. Compute-only task: 0.0–0.3 GB/s with decode idle; with decode running on its SMs +19–29 GB/s = 1.5–2.3 MB per matrix product
(its input and output are 1 MB each); with decode off its SMs 0.05 MB per product. Bandwidth workload: no extra (−3 to −7 GB/s).
Scratch scripts: extra.py, perstep.py (scratchpad, not in the repo).

## Nov 24 — the comparison set on the full vLLM service with MPS percentages (default-mode engine)

Question: does keeping a default-mode (CUDA graph) engine off the second task's SMs, with MPS percentages on both processes, change what each
second task costs decode on the full service (kvcached, host-RAM KV tier, the 11-minute schedule)? `run_n23_batch.sh` → `run_eval11.sh`, GPU 0, 8 runs,
one run per setting. Two sets, each against its own engine alone; the only difference between them is the engine's limit.
- set a (`results_n23a`): engine unlimited, second task under MPS 19 % (no green context).
- set b (`results_n23b`): engine under MPS 81 %, second task under MPS 19 %.
The night's columns (`results_n22`: default engine, task on a 32-SM green context; `results_n22d`: eager engine on the other 138 SMs) are repeated for reference.

Decode's ordinary step time against the engine alone of the same set, at 0.5 / 1 req/s:
| second task | n22: engine all SMs, task green 32 | set a: engine all SMs, task MPS 19 % | set b: engine MPS 81 %, task MPS 19 % | n22d: eager engine, 138 SMs |
|---|---|---|---|---|
| compute-only, full speed | +4.5 % / +5.1 % | +4.4 % / +5.0 % | **+2.0 % / +2.2 %** | +2.0 % / +2.0 % |
| bandwidth workload, 50 GB/s | +3.1 % / +3.0 % | +3.3 % / +3.3 % | +3.6 % / +3.6 % | +3.4 % / +3.4 % |
| tenant with both changes, 50 GB/s | +6.1 % / +6.3 % | +6.4 % / +6.7 % | +7.1 % / +7.4 % | +6.0 % / +6.7 % |
TPOT p90 (queue wait included), set a → set b: compute-only +7.7 / +9.1 % → +3.3 / +3.2 %; bandwidth workload +3.5 / +4.5 % → +3.7 / +3.7 %;
tenant +9.6 / +10.9 % → +8.0 / +8.3 %. Step-time p99: compute-only +3.6 / +4.8 % → +1.0 / +2.0 %; tenant +5.4 / +13.5 % → +8.5 / +9.8 %.

Checks that the limits took effect:
- Compute-only task's own rate, decode idle / decode running (k products/s): set a 28.5 / 12.4 (ratio 0.44), set b 28.6 / 25.0 (0.87). Night: n22 0.46,
  n22e 0.50, n22d 0.91. So in set b decode is mostly off the task's SMs; the task still loses 13 % while decode runs (plain-engine pair test: 1 %). Not explained.
- Engine alone at MPS 81 % against unlimited (set b's baseline against set a's): step time −0.2 % / +0.4 %; per requests in the step within 0.7 % except
  3 requests (12.82 against 12.28 ms) and 8 requests (14.60 against 14.94 ms). TPOT mean 12.99 / 14.08 against 12.92 / 13.81 ms. One run each.
- Set b against set a's engine alone: compute-only +2.1 / +2.6 %, bandwidth workload +3.5 / +4.1 %, tenant +7.0 / +7.9 %. Same picture.
- Tenant: 933 steps in set a (9.01 / 8.57k tokens/s, computing 91 / 87 % of the time), 1076 in set b (9.50 / 9.76k, 83 %): with decode off its SMs the
  tenant reaches its 50 GB/s budget (table traffic 47.5 / 48.8 against 45.1 / 42.8 GB/s).

What it says:
1. Shared SMs are a factor only for the compute-only task: 2.4–2.8 points at full speed, removable in default mode with MPS percentages on both processes.
   This repeats the night's eager result (+2.0 %) without `--enforce-eager`.
2. The bandwidth workload's cost does not depend on where decode runs (+3.3 → +3.6 %).
3. The tenant's cost is not lower with decode off its SMs (+6.4 / +6.7 → +7.1 / +7.4 %; the tenant also did 5–14 % more work in set b; rerun spread of
   this number the night before 0.2–0.5 points). So shared SMs are not what separates the tenant from "traffic alone".
4. A task that only computes, on its own SMs, with no traffic to GPU memory, still costs decode about 2 %. Cause not known (clock unchanged: 2725 / 2749
   against 2717 / 2757 MHz; decode's own traffic by the counter not higher: −5.0 / −3.6 GB/s beyond the model).

The counter (extra traffic next to decode):
| run | set a | set b | n22 | n22d |
|---|---|---|---|---|
| compute-only: counter beyond decode's own, GB/s | −0.2 / +1.5 | −5.0 / −3.6 | +20.6 / +21.9 | +1.3 / +0.7 |
| tenant: table, GB per step | 20.6 | 20.6 | 20.6 | 21.0 |
| tenant: counter with decode idle, GB per step (steps) | 18.9 (90) | 19.0 (93) | 18.9 (89) | 18.8 (86) |
| tenant: counter beyond decode's own with decode running, GB per step | 25.6 / 36.3 | 26.7 / 31.6 | 28.3 / 31.3 | 28.1 / 31.0 |
- The compute-only task's extra traffic when it shares SMs with decode (+20 GB/s in n22) is absent in set a, where it also shares SMs (rate ratio 0.44) and
  costs decode the same (+4.4 / +5.0 %). The difference between n22 and set a is how the task is limited (32-SM green context against MPS 19 %). So that
  extra traffic goes with the green context, not with sharing SMs as such, and it is not what makes sharing cost decode 2.4–2.8 points.
- The tenant's extra traffic next to decode (5–16 GB per step above its table) is there in both sets, with no green context on the tenant and with
  decode off its SMs. So it is not a green-context effect and not an effect of shared SMs.

Scripts used for these checks (copied from the scratchpad, which a reboot emptied): `scratch_n23/detect.py`, `perstep.py`, `extra.py`, `cross.py`.

## Nov 25 — is decode's slowdown linear in the budget? (existing logs of results_n22 only, no GPU)

Jiaxuan asked for a model of step time against the budget, then whether it has to be linear. Scripts: `scratch_n23/response.py`, `mean_fit.py`,
`budget_fit.py`; figure `report/figures/n23_budget_fit.png`.

1. Decode's ordinary step time folded on the tenant's step timing (tenant pausing after each whole step; against the engine alone per number of
   requests in the step, medians per bin):
   - while the tenant computes (0.43 s per step): +5.3 to +7.0 %, the same at budgets 2.5, 19.2 and 50 GB/s;
   - after it stops: +1.4 % falling to +1.0 % over the first 2 s, +0.8 % at 2–3 s, +0.6 % at 3–4 s, +0.4 % at 4–5 s, +0.2 % at 5–6 s, then 0
     (budget 2.5, pauses of 7.8 s; budget 0.25 agrees). In the 0.64 s pauses of budget 19.2: +1.2 to +1.5 %.
2. So the budget changes how long the tenant computes, not how much a decode step is slowed while it computes. Two-state model for the mean:
   slowdown = r + (A − r) × p, p = share of the time the tenant computes, as long as the pauses are shorter than about 2 s.
   Least squares over the 26 points of all pausing schemes (whole step, every 12 ms, 12 ms with the budget as upper bound, feedback loop), two
   arrival rates each, leaving out the two runs with pauses of 8 s and 82 s: **mean slowdown = 1.06 % + 4.97 % × p** (rms 0.09, largest error 0.28);
   at p = 1 that is 6.0 %, the value read independently in point 1. A quadratic term adds nothing (coefficient 0.2, same rms). With GB/s by the
   tenant's table as x (all 30 points): 0.91 + 0.111 x, rms 0.31. The two long-pause runs lie below the line (0.06 and 0.72 % against 1.1–1.3 %)
   because the after-effect has faded before the next step.
3. **Correction of a metric.** The "decode step time" column of `analyze_n22.py` is a median per number of requests in the step. With a tenant
   that pauses after each whole step the step times are bimodal, and the median is not the mean: budget 19.2: column +2.3 / +2.1 %, mean
   +2.97 / +3.00 %; budget 50: column +6.1 / +6.3 %, mean +5.60 / +5.83 %. For the 12 ms schemes and the synthetic tasks the two agree within 0.2.
   Two things I told Jiaxuan on Nov 25 from the median column were artefacts: "the curve bends upward" and "other pausing schemes lie 0.6–1.1
   points above the whole-step line". TPOT mean was never affected.
4. Upper bound: per-step p90 with whole-step pauses is +7.3 / +7.7 % at budget 19.2 and +8.8 / +9.3 % at 50 (engine alone 1.6 %); with 12 ms pauses at
   19.2 it is +5.3 %. The budget lowers how often a decode step is slowed, not by how much.
Not done: the same check for the usual tenant, for disjoint SMs, and what sets A (about 6 %) for this tenant.
