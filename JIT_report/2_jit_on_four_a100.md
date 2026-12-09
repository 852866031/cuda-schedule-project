# 2. Just-enough decode GPU memory with just-in-time KV loading: first run on four A100s

Dec 9 2026. Written from the decision log `pd_jit/PLAN.md` (sections D13, D14, D15), which has every
prediction written before its run and the raw outcome. Data in `pd_jit/results/`.

Machine: GCP `a2-highgpu-4g`, 4× A100-SXM4-40GB with NVLink, 48 vCPUs, 334 GiB host RAM.

Where each statement comes from is marked:

- **[D*n*]** measured on this machine, section D*n* of `pd_jit/PLAN.md`.
- **[sim]** computed offline from a measured run's request log; no engine ran under the simulated policy.
- **[5090]** measured earlier on another machine (RTX 5090); the documents are named where it is used.
- **[inference]** my reading of the measurements, not tested on its own.

## 1. Short answers

1. **Is the unused decode GPU memory there under a production trace with real prefill/decode separation?**
   Yes on average, and unevenly. With one prefill engine and three decode engines on a public production
   trace, the decode engines hold 60 GiB of GPU memory for KV and use 32.2 GiB of it on average [D14]. A
   memory limit that follows the need with a 15 % margin would hold 38.4 GiB on average, 36 % less [sim].
   One of the three decode engines was at its pool limit for a quarter of the run with a queue that kept
   growing, and has nothing to give.
2. **Does decode with just enough GPU memory perform like the baseline in the real environment?**
   On the constructed load, yes: with the KV pool cut to the load's peak need plus 15 % (8.2 GiB instead
   of 20 GiB at the lower rate, 17.6 GiB instead of 20 GiB at the higher), the time per output token is
   within 0.8 % of the baseline and the time to first token a client sees is the same [D15]. The
   just-in-time load is not there yet: it takes 124 ms where prefill takes 99 ms
   at the higher rate. On two 120 s segments of the public trace (pool 10.9 and 15.5 GiB instead of 20) the
   same holds: the time per output token is within 0.4 % of the baseline at the median and a client's first
   token comes within 13 ms of the baseline's [D15].
3. **What is not shown.** The two halves never ran together: the memory saving is simulated with a limit
   that moves every few seconds, and the performance is measured with a pool that is fixed for each run.
   No run changed decode's GPU memory while serving, and the freed memory was not given to another
   workload.

## 2. Starting point: the finding on the RTX 5090

[5090; `coloc_adjust/DESIGN.md` and `reports/1_kv_budget_and_schemes.md`, not measured again here.]

![The 5090 test: decode only](figures/7a_5090_setup.png)

One RTX 5090 ran the decode side only: a decode engine (Llama-3-8B, vLLM 0.30.0 under kvcached), with every
prompt's KV coming from host RAM in place of a prefill GPU. The load was constructed: 32 sessions, a
6,144-token context plus 128 new tokens per request, 128 output tokens, the request rate changed in steps.
Stock vLLM allocates its whole KV pool at start, so the part not in use is still held. kvcached moved the
engine's KV limit while it served and released the rest, at no measurable cost against restarting the engine
at each limit.

The definition that came out of it:

![Just enough](figures/7b_just_enough.png)

![Just in time](figures/7c_just_in_time.png)

- **Just enough:** the decode GPU holds memory for the KV being decoded plus a margin, not a pool sized for
  the worst case.
- **Just in time:** between turns a session's KV is in host RAM. When the next turn reaches the router,
  decode starts loading it while prefill computes the new part, so decode does not wait.

The claim is that both can be had without slowing decode.

## 3. The two questions

![Two questions](figures/8_two_questions.png)

1. Under a real production trace, with prefill and decode on separate GPUs, is the unused decode GPU memory
   really there?
2. In that environment, does decode with just enough GPU memory and just-in-time loading keep its
   performance?

## 4. Loads

Both loads are drawn the same way below: requests arriving, split into later turns and first requests of a
session, and input tokens arriving, split into a prefix an earlier request already had and new tokens.

### 4.1 Constructed load

A session is 6 turns. Each prompt is everything before it plus 512 new tokens (4,096 tokens in turn 1, up to
7,936 in turn 6), with 256 output tokens per turn and 5 s between turns. New sessions arrive by a Poisson
process with a fixed seed, so every arm sees the same start times.

Two rates are used, each as its own run: 0.17 and 0.33 new sessions per second. A run is 90 s of warm-up and
120 s measured. The measured part has 85 requests (0.71 per second) at the lower rate and 200 requests
(1.67 per second) at the higher [D15].

![Constructed load](../pd_jit/results/fig_load_constructed.png)

### 4.2 Public trace

![Choosing the public trace](figures/9a_trace_choice.png)

Three public traces were checked on their data.

- **BurstGPT v2.0:** only one of its files has a session id, on 4.7 % of its rows.
- **AgentX:** recorded on the client side, one file per session with no common clock, so it gives no
  arrival rate to scale down to four GPUs. Input length is 142,016 tokens at the median; 13.9 % of its
  requests fit the model's 40,960-token context.
- **Qwen-Bailian coder:** requests as a serving cluster received them over 120 minutes: 43,011 requests
  (5.97 per second) in 26,406 sessions. Every prompt fits the context (4,540 tokens at the median, 25,777
  at most). Each request carries the ids of its 16-token blocks, so the reused prefix is known: 66.5 % of
  the input tokens.

![Scaling the trace](figures/9b_trace_scaling.png)

The rate is scaled, not the sizes: one session in four is kept with all its requests unchanged, and 30
minutes are replayed: 2,866 requests, 1.59 per second, 1,936 sessions [D14].

![Public trace as replayed](../pd_jit/results/fig_load_public.png)

## 5. Setups

<p>
<img src="figures/5_setup_1p3d_lmcache.png" width="49%" alt="1P3D">
<img src="figures/6_setup_1p1d_lmcache.png" width="49%" alt="1P1D">
</p>

Both run Qwen3-8B on stock vLLM 0.30.0. KV is in two places: each engine's KV pool in GPU memory, and one
LMCache server (lmcache 0.5.5) that keeps KV in host RAM and is shared by all engines. The router sends a
request to prefill, which stores the prompt's KV in LMCache, then to a decode engine, which gets that KV
from LMCache and generates the output.

| setup | load | what ran |
|---|---|---|
| 1P3D (left) | public trace, 30 minutes | the baseline, once; the rest is simulated from its log |
| 1P1D (right) | constructed, two rates | arms A, B, C, D |
| 1P1D (right) | public trace as one decode engine of 1P3D saw it, two 120 s segments | arms A, B, C, D |

Host RAM is assumed unlimited: the LMCache pool is 256 GiB, and a 1P1D run counts only if nothing was evicted
from it [D15].

## 6. Question 1: is the unused decode GPU memory there?

### 6.1 Method

The baseline was run once on 1P3D for the 30 minutes of the public trace [D14]. Just-in-time just-enough is
SIMULATED from that run's request log [sim]; no engine ran under it.

![SIMULATED just-in-time just-enough limit](figures/10_jit_limit_method.png)

- **Held by the baseline (measured):** each decode engine's 20 GiB KV pool, allocated at start.
- **In use (measured):** the KV of the requests being decoded. No policy can hold less.
- **Just-in-time just-enough (SIMULATED):** a limit that follows the predicted need. A prompt counts from the
  moment its request reaches prefill. The limit is the need plus 15 %, raised at once and lowered after 3 s.

### 6.2 Result

![1P3D on the public trace: held, in use, and the simulated limit](../pd_jit/results/fig_d14_jit_limit.png)

| | decode 0 | decode 1 | decode 2 | sum |
|---|---|---|---|---|
| requests | 915 | 1,041 | 910 | 2,866 |
| held by the baseline, GiB | 20 | 20 | 20 | 60 |
| in use, mean, GiB | 11.7 | 14.2 | 6.4 | 32.2 |
| just-in-time just-enough limit (SIMULATED), mean, GiB | 13.8 | 15.9 | 8.6 | 38.4 |
| share of the time in use is at the 20 GiB pool | 12.0 % | 26.5 % | 0.4 % | |
| requests waiting in the engine, most | 17 | 66 | 7 | |

1. **The baseline holds 60 GiB and uses 32.2 GiB on average.** The simulated limit holds 38.4 GiB, so
   21.6 GiB (36 %) are not held.
2. **The unused memory is uneven.** Decode 1 was at its pool for a quarter of the run with a queue that kept
   growing, while decode 2 used 8.7 of its 20 GiB in the last 15 minutes. A limit saves nothing on an
   engine that is full.
3. **KV loaded ahead and waiting is small:** 0.34 GiB on average for the three engines together.
4. **Late turns depend on the link** (last panel). Of the 1,357 turns with earlier KV, 170 (12.5 %) would be
   late at this machine's 11.5 GiB/s, by 55 ms at the median; 41 (3.0 %) at twice that speed and none at
   four times, both assumed speeds. This counts the copy only; with the fixed time today's load path adds
   (about 90 ms, my estimate from section 7.5), 35 % would be late.

Not shown: an engine running under the limit, the time a change of the limit takes, a second run of the
baseline.

### 6.3 The prefill engine in the same run

Measured in the same baseline run, trace time 0–1,800 s, 2,858 requests (1.59 per second) [D14]. Nothing
here is simulated.

![The prefill engine in the 1P3D baseline](../pd_jit/results/fig_d14_prefill.png)

1. **45 % of the requests are compute bound on prefill:** 1,285 of 2,858 get their first token more than
   0.3 s after they were sent. 0.3 s is two steps of the engine: a step computes at most 2,048 prompt
   tokens (vLLM's default) and takes about 150 ms, so a request that fits in one step waits for the step
   in flight and then runs its own. Of the 1,285, 681 have more than 4,096 tokens to compute and are over
   0.3 s on an idle engine too. vLLM's queue time is 138 ms per request on average.
2. **Prefill's KV pool is 20.1 GiB, and the requests being computed use 0.42 GiB of it on average**
   (highest sample 4.9 GiB). vLLM allocates the pool at start; the whole GPU shows 38.5 GiB in use for
   the whole run.
3. **The rest of the pool is not idle:** it keeps KV of earlier requests, and prefill took 27.5 % of its
   prompt tokens from there (24.4 % from host RAM, 48.1 % computed). How small the pool could be without
   losing this was not measured.

**Why so little is in use on prefill:** a request stays on prefill for 0.42 s on average (median 0.25 s)
and on its decode engine for 33.9 s (median 16.1 s), queues included. So 0.67 requests are on prefill at
a time on average, and 49 on the three decode engines together [D14, request log].

![How long a request stays on prefill and on decode](../pd_jit/results/fig_d14_stay.png)

## 7. Question 2: does decode keep its performance with just enough GPU memory?

### 7.1 Why a static limit per segment

The direct test would change decode's GPU memory limit while it serves. That is not available together with
host-RAM KV that all engines share:

| | limit can change while serving | host-RAM KV shared by all engines |
|---|---|---|
| stock vLLM + LMCache (used here) | no | yes |
| kvcached + vLLM's own host-RAM tier | yes | no, one copy per engine |
| kvcached + LMCache | the LMCache mode used here does not start [5090] | |

So the load is cut into segments, and each segment runs on its own with a limit fixed for the run. This
tests decode under a small limit. It does not test the change itself.

### 7.2 Arms

| arm | GPU memory for decode's KV | loading of a turn's earlier KV |
|---|---|---|
| A | 20 GiB | default behaviour |
| B | limit = the segment's peak + 15 % | default behaviour |
| C | limit, as B | oracle load: done before the turn is sent |
| D | limit, as B | just-in-time load: started when the turn reaches prefill |

Default behaviour: vLLM keeps a finished request's KV in GPU memory until the room is needed; what is
missing at the next turn is loaded from host RAM when the turn reaches decode.

The load of C and D is a one-token request to decode (the dashed line in the 1P1D diagram), because vLLM has
no call that loads KV without a request.

The number reported is the time per output token: TPOT = (last token − prefill's answer) / (output
tokens − 1). The wait on decode before its first token (queue, load from host RAM) is inside it.

### 7.3 Result on the constructed load

All runs below have the two fixes and the lookup wait of section 7.5. In each, no request failed, decode preempted nothing
and nothing was evicted from host RAM [D15].

![Constructed load, arms A–D](../pd_jit/results/fig_d15_arms.png)

![Constructed load, arms A–D over time](../pd_jit/results/fig_d15_arms_timeline.png)

*Second figure: one row per arm, the run at 0.17 new sessions/s followed by the run at 0.33. Points are
requests; the red line is the KV pool decode was given; the shaded area is the KV in use.*

| | A | B | C | D |
|---|---|---|---|---|
| **0.17 new sessions/s:** pool, GiB | 20 | 8.2 | 8.2 | 8.2 |
| TPOT, mean / 90th percentile, ms | 15.80 / 16.80 | 15.85 / 16.88 | 15.88 / 16.89 | 15.88 / 16.92 |
| request sent to first token, median / 90th percentile, ms | 203 / 476 | 205 / 483 | 202 / 482 | 206 / 482 |
| prefill's answer to decode's first token, turns with earlier KV, median / 90th percentile, ms | 97 / 109 | 99 / 110 | 97 / 105 | 97 / 114 |
| **0.33 new sessions/s:** pool, GiB | 20 | 17.6 | 17.6 | 17.6 |
| TPOT, mean / 90th percentile, ms | 20.19 / 22.35 | 20.35 / 22.66 | 20.38 / 22.61 | 20.48 / 22.75 |
| request sent to first token, median / 90th percentile, ms | 228 / 505 | 232 / 504 | 231 / 499 | 266 / 509 |
| prefill's answer to decode's first token, turns with earlier KV, median / 90th percentile, ms | 121 / 142 | 123 / 202 | 124 / 149 | 143 / 217 |

"Request sent to first token" is what a client sees and includes prefill. Its 90th percentile is set by
the first turns of sessions, where prefill computes 4,096 new tokens.

"Prefill's answer to decode's first token" is part of TPOT and is not drawn on its own. Every answer has
256 tokens, so this wait is spread over 255: at 0.33 /s it is 135 ms (A) to 158 ms (D) on average over all
measured requests, 0.5 to 0.6 ms of the 20 ms.

1. **Cutting the pool does not change what a client sees.** TPOT of B is 0.3 % (0.17 /s) and 0.8 %
   (0.33 /s) above A. The time from sending a request to its first token is the same in A and B (228 and
   232 ms at the median, 505 and 504 ms at the 90th percentile, 0.33 /s). No arm was run twice with the
   fixes, so differences of this size are not attributed to the arms.
2. **The smaller pool does cause more loads from host RAM, and at the higher rate they are visible on
   decode.** Over the whole run at 0.33 /s decode loaded 610,318 prompt tokens from LMCache in B against
   402,910 in A. For the turns that have to load, decode's first token comes later: the 90th percentile of
   prefill's answer to decode's first token is 202 ms in B against 142 ms in A; the median is unchanged. At
   0.17 /s B also loads more (326,108 against 189,900 tokens), but decode's first token is not later (110
   against 109 ms at the 90th percentile).
3. **The oracle load removes that** (C: 149 ms). All of C's early loads finished before prefill's
   answer, about 0.4 s before it at the median.
4. **The just-in-time load does not, yet** (D: 217 ms). Its load takes 124 ms at
   the median while prefill takes 99 ms for the same turns, so 134 of 164 loads finished after prefill's
   answer, by 28 ms at the median. Decode is given the turn only when both are done, so in D the client's
   first token is also later at the median: 266 ms against 228 ms in A. At 0.17 /s the load takes 99 ms
   against prefill's 106 ms, 23 of 72 are late by 7 ms, and the client's first token is as in A.
5. **On this load there is little for an early load to improve.** B is already at the baseline in the
   client's numbers. Earlier KV here is 0.6–1.1 GiB and every answer has 256 tokens, so one load is spread
   over many tokens. On the public trace the earlier KV is 1.65 GiB at the 90th percentile [D14], and in
   the segments used a tenth of the answers have fewer than 33–59 tokens [D15]; a difference between B, C
   and D is more likely to show there [inference]. Section 7.4: it shows in decode's wait before its first
   token, not in TPOT.

### 7.4 Result on the public trace

Arms A, B, C, D with the fixes of section 7.5, on two 120 s segments of the public trace as decode 2 of the
1P3D run saw it (trace time 1,080–1,200 s and 1,200–1,320 s). 46 and 75 requests are measured; 16 and 38 of
them are turns with earlier KV. All eight runs are valid: no failed request, no preemption, nothing evicted
from host RAM [D15].

![Public trace, arms A–D](../pd_jit/results/fig_d15_arms_trace.png)

![Public trace, arms A–D over time](../pd_jit/results/fig_d15_arms_trace_timeline.png)

*Second figure: as in section 7.3, one row per arm, the two segments one after the other.*

| | A | B | C | D |
|---|---|---|---|---|
| **Trace time 1,080–1,200 s:** pool, GiB | 20 | 10.9 | 10.9 | 10.9 |
| TPOT, median / 90th percentile, ms | 19.61 / 24.39 | 19.67 / 24.45 | 19.54 / 23.77 | 19.54 / 23.73 |
| request sent to first token, median / 90th percentile, ms | 233 / 896 | 246 / 909 | 228 / 906 | 238 / 894 |
| prefill's answer to decode's first token, turns with earlier KV, median / 90th percentile, ms | 226 / 277 | 216 / 296 | 155 / 218 | 187 / 275 |
| **Trace time 1,200–1,320 s:** pool, GiB | 20 | 15.5 | 15.5 | 15.5 |
| TPOT, median / 90th percentile, ms | 22.62 / 26.34 | 22.72 / 26.63 | 22.68 / 25.36 | 22.67 / 25.97 |
| request sent to first token, median / 90th percentile, ms | 234 / 865 | 233 / 863 | 233 / 866 | 236 / 857 |
| prefill's answer to decode's first token, turns with earlier KV, median / 90th percentile, ms | 244 / 318 | 258 / 328 | 163 / 285 | 192 / 292 |

Answers here have 1 to 9,882 tokens (median about 600), so the median is used; the mean is in the first
figure.

1. **Cutting the pool does not change what a client sees here either.** TPOT of B is 0.3 % and 0.4 % above A
   at the median. The client's first token is 246 against 233 ms at the median in the first segment and 233
   against 234 ms in the second. No arm was run twice, so differences of this size are not attributed to
   the arms.
2. **TPOT does not tell the four arms apart.** The medians of B, C, D are within 0.4 % of A in both
   segments. The 90th percentile of C and D is 1.4–3.7 % below A, on 45 and 75 requests.
3. **Here the early load does shorten decode's wait before its first token.** Median for turns with earlier
   KV: A 226 and 244 ms, C 155 and 163 ms, D 187 and 192 ms. Unlike on the constructed load, decode with a
   20 GiB pool still takes most prompt tokens from host RAM (second segment, A: 698,944 of 897,067 from
   LMCache, 178,240 from its own GPU memory), so there is KV to load ahead even in A. Why: much of what a
   turn reuses was last seen by prefill only; this is a reading of the replay, not checked per request.
4. **The just-in-time load is late for under half of the turns.** 7 of 16 and 17 of 38 loads of D finish
   after prefill's answer, by 58 and 32 ms at the median. All of C's finish before decode gets the turn.
5. **Fix 2 has a cost on this trace.** For 20 of 142 and 14 of 147 requests on decode (arm A) the wait for
   prefill's store runs its full 200 ms and gains nothing: the prompt's last full chunk never arrives and
   decode computes it. Prefill seems to store one chunk less when it starts computing in the middle of a
   chunk; inferred from these runs, not read in LMCache's code.

Before the fixes, arm A's wait before decode's first token was 295 and 328 ms at the median (now 226 and
244 ms) [D15].

### 7.5 What had to be worked around in vLLM and LMCache

The figures show one request as the decode engine (vLLM) sees it: from its arrival at the engine to its
first scheduling (constructed load, 0.33 new sessions/s, 20 GiB pool, no early load, requests of the
measured 120 s) [D15]. One row per component, so parts that run at the same time are one above the other.

- ①, ②, ④, ⑤ are timers added to the engine's scheduler and worker. ③ is the LMCache server's own copy
  timer; it happens somewhere inside ④, where is not known.
- The strip under the worker: meanwhile the worker runs decode steps for the 9 requests already running, on
  the GPU the load is copied to. One step is issued per scheduler pass, and two are kept in flight, so the
  GPU runs a step about one step after it is issued (from vLLM's code, not measured).
- The figures draw the most common case, the requests that go through the same sequence of scheduler
  passes (about three in four), with means over those requests. Means over all requests are given next to
  them.

Stock, this wait is 153 ms on average over all requests, and 43 ms of it are ①: the scheduler looks for
LMCache's lookup answer once per step. In every run shown here the scheduler waits for that answer for up
to 5 ms instead (① = 4 ms). That blocks the scheduler, so it is a setting of these runs and not a fix. The
figures start from there.

**Before the fixes: the copy itself (③) is 15 of 103 ms** (151 of 205 requests; all requests: 113 ms).

<img src="../pd_jit/results/fig_d15_wait_0.png" width="100%" alt="Before the fixes">

**Problem 1 (⑤).** After the worker reports the load done, the request is not taken by the next scheduler
pass but by the one after it (205 of 205 requests): 37 ms (all requests: 41 ms).

**Fix 1.** In each pass the scheduler checks itself whether the load is done and schedules the request in
that pass: ⑤ 37 → 0 ms, total 103 → 64 ms (148 of 204 requests; all requests: 113 → 78 ms). The check
costs 0.5 ms. The fix misses 15 of 204 requests: the worker reports them before the scheduler's check sees
them, and they wait two passes as before.

<img src="../pd_jit/results/fig_d15_wait_1.png" width="100%" alt="After fix 1">

**Problem 2.** Prefill's answer can come before its KV is in host RAM. Decode then computes the prompt
again, in one long step that holds up every request being decoded: 53 requests of 338.

**Fix 2.** Decode asks again for up to 200 ms: 53 → 0 requests, longest scheduler step 186 → 31 ms, TPOT
21.37 → 20.19 ms (−5.5 %). On the public trace the wait runs its full 200 ms without gain for 10–14 % of
the requests (section 7.4).

<img src="../pd_jit/results/fig_d15_wait_2.png" width="70%" alt="Before and after fix 2">

**What is left:** 74 ms after the two fixes (mean of all requests), of which 64 ms are ④. The copy inside
it (③) is 19 ms in that run, so the engine waits 45 ms longer for LMCache's "load done" than the copy takes. Taken apart from the same logs (`scripts/d15_load_seen.py`):

- **It does not depend on the size loaded.** Most loads are 0.07 GiB, 6 ms at the link's speed, and are seen
  finished 53–62 ms after the hand-over. Loads of 0.56 GiB take about 45 ms longer, which is the link's speed.
- **It follows the scheduler's passes.** The scheduler looks once per pass, 21 ms apart. A 0.07 GiB load is
  seen in the third pass after the hand-over (154 of 154 after fix 2), a 0.56 GiB load in the fifth (32 of 32).
- **It is not there when decode is idle.** With nothing else running, a 0.14 GiB load added 10 ms to a
  request (44 against 34 ms) [D15 smoke test].

Why a 6 ms copy is not finished two passes (33 ms at the median) after the hand-over while decode is busy is
not known. It needs time stamps inside the LMCache server.

Worked around, not fixed:

- **The lookup answer is looked for once per scheduler step** (①, above).
- **No load without a request.** The early load is a request for one output token (section 7.2).
- **KV loaded early is not held** until the turn arrives.
- **Only full 256-token chunks of the prompt are stored;** the previous answer's KV is computed again.
- **The KV pool cannot be changed while serving** (section 7.1).

## 8. What is missing for just-in-time loading to run as intended

From the workarounds above. Each item is something the available software does not offer today.

| missing | what it would replace | what is measured about it |
|---|---|---|
| A load call that takes a session's tokens, copies them into decode's GPU memory and holds them until the turn arrives, with no forward pass | the one-token request | the one-token request takes 99–124 ms under load; a load of the same KV with nothing else running is 31 ms + 103 ms per GiB [D15] |
| A store that knows sessions: which KV belongs to a session, where it is, and that it is wanted until the session ends | a hash lookup per request, and least-recently-used eviction | lookup 3–4 ms per request when the scheduler waits for it [D15]; in the 1P3D run KV idle for more than 300 s was almost never still there (1–4 % reused) [D14] |
| A KV limit that can be changed while serving and works with a host-RAM store shared by all engines | one static pool per run | usable about 10 ms after the limit is raised, under kvcached with its own host-RAM tier [D5]; not available together with the shared store |
| A signal from prefill to decode when a prompt's KV is in the store | polling for up to 200 ms | removes the recomputation on decode: TPOT −5.5 % [D15] |
| KV of generated tokens and of partial chunks in the store | prefill computing the last answer again | 256 tokens per turn in the constructed load [D15] |
| The scheduler taking a request as soon as its copy is done | two scheduler steps, about 40 ms | fix 1 [D15] |

The first three decide whether the idea can run as designed; the others are smaller.

## 9. Limits of this machine

1. **The link from host RAM to the GPUs runs at PCIe 3.0 speed.** Host RAM to GPU is 11.5 GiB/s whatever
   is done in software [D13]. The host CPU has PCIe 3.0 only; this was not known before the measurements.
   On the public trace this link makes 12.5 % of the turns late even with an ideal load path (section 6.2).
2. **Two GPUs share one link.** GPUs 0 and 1 together get 11.5 GiB/s, and so do GPUs 2 and 3; all four
   together get 23.0 GiB/s [D13]. Prefill and decode therefore sit on GPUs 0 and 3. In 1P3D, decode 1 and
   decode 2 (GPUs 2 and 3) share a link, and so do prefill and decode 0 (GPUs 0 and 1).
3. **A copy from host RAM into decode's own GPU slows decode by 12–15 % while it runs.** Measured twice;
   a copy to the other GPU of the same pair costs decode 0.2 %. The cause is not found, and nothing
   published measures it; whether it is specific to this VM is not known [D13]. Inside the engine, with
   copies of about 0.13 GiB, a decode step was at most 3 % longer while a copy was in flight (18.2 against
   17.7 ms in one run, 17.5 against 17.7 ms in the next); copies of several GiB were not measured this way
   [D15].
4. **A copy over NVLink slows decode by 28 % while it runs.** NVLink carries 258 GiB/s, 22 times the host
   link [D13]. The copy and decode both use the GPU's memory bandwidth; published measurements on other
   machines show about 20 % (GPUWeaver and others; references in report 1).
5. **One prefill engine serves three decode engines.** On the public trace prefill took 244 ms at the
   median and 1,019 ms at the 90th percentile for turns with earlier KV; over all requests 138 of 419 ms
   on average are waiting behind other requests (section 6.3) [D14]. A longer prefill gives the early load more time, so the late-turn numbers
   depend on it.

## 10. Where this stands

Answers:

- **Question 1:** on this trace and this machine, 21.6 of the 60 GiB the baseline holds for decode KV would
  not be held on average by a just-in-time just-enough limit [sim, from one measured baseline run]. The saving is
  uneven across engines and falls as the load rises.
- **Question 2:** on the constructed load a pool cut to peak + 15 % performs like the 20 GiB baseline [D15].
  The early load matters only on decode's side there, and the version that needs no knowledge of the future
  is still slower than prefill by 28 ms at the median at the higher rate. On two segments of the public
  trace the smaller pool also performs like the baseline; there the early load shortens decode's wait
  before its first token (median 226 → 155 ms with the oracle, 187 ms just in time) with no change in TPOT.

Not shown:

- A limit that moves while the engine serves. Question 1's limit moves every few seconds; question 2's pool
  is fixed per run and sized from that run's own peak.
- The freed GPU memory used by a second workload.
- The run-to-run spread of the runs with the fixes; no arm was run twice.
- Rates above 0.33 new sessions/s with the fixes.
- A second run of the 1P3D baseline.

Next:

1. Run arm A twice at one rate for the run-to-run spread.
2. Decide how to get a limit that changes while serving together with the shared host-RAM store
   (section 8, third row); until then the two halves cannot run together.
