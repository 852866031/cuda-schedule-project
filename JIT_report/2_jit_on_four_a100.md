# 2. Just-enough decode GPU memory with just-in-time KV loading: first run on four A100s

Dec 9 2026. Written from the decision log `pd_jit/PLAN.md` (sections D13, D14, D15), which has every
prediction written before its run and the raw outcome. Data in `pd_jit/results/`.

Machine: GCP `a2-highgpu-4g`, 4× A100-SXM4-40GB with NVLink, 48 vCPUs, 334 GiB host RAM.

**Not finished:** the performance runs on the public trace with the changed load path (section 7.4) are
running while this is written. Their figures and numbers are to be added.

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
   of 20 GiB at 1 request/s, 17.6 GiB instead of 20 GiB at 2 requests/s), the time per output token is
   within 0.8 % of the baseline and the time to first token a client sees is the same [D15]. The early
   load that needs no knowledge of the future is not there yet: it takes 124 ms where prefill takes 99 ms
   at 2 requests/s. On the public trace the runs are in progress.
3. **What is not shown.** The two halves never ran together: the memory saving is simulated with a limit
   that moves every few seconds, and the performance is measured with a pool that is fixed for each run.
   No run changed decode's GPU memory while serving, and the freed memory was not given to another
   workload.

## 2. Starting point: the finding on the RTX 5090

[5090; `coloc_adjust/DESIGN.md` and `reports/1_kv_budget_and_schemes.md`, not measured again here.]

The idea was first tested on one RTX 5090 with only the decode side on a GPU. A decode engine (Llama-3-8B,
vLLM 0.30.0 under kvcached) kept in GPU memory only the KV of the requests it was decoding; every prompt's
KV came from a host-RAM store that stood in for the prefill GPU. The load was constructed: 32 sessions, a
6,144-token context plus 128 new tokens per request, 128 output tokens, with the request rate changed in
steps. kvcached changed the engine's KV memory limit while it served, and that report found no measurable
cost against restarting the engine at each limit.

From it, the definition used here:

- **Just enough:** the decode GPU holds memory for the KV of the requests it is decoding, plus a margin,
  not a pool sized for the worst case.
- **Just in time:** a session's KV from earlier turns stays in host RAM between turns and is loaded into
  decode's GPU memory when the next turn arrives, early enough that decode does not wait for it.

The claim is that both can be had without slowing decode. On the 5090 this was checked with a simulated
prefill and a constructed load.

## 3. The two questions

1. Under a real production trace, with prefill and decode on separate GPUs, is the unused decode GPU memory
   that the idea counts on really there?
2. In that real environment, does decode with just enough GPU memory and just-in-time loading keep its
   performance?

## 4. Loads

### 4.1 Constructed load

A session is 6 turns. Each prompt is everything before it plus 512 new tokens: 4,096, 4,864, 5,632, 6,400,
7,168 and 7,936 tokens. Each turn has 256 output tokens, and the next turn is sent 5 s after the previous
one ends. New sessions arrive by a Poisson process with a fixed seed, so every arm sees the same start
times.

Two rates are used in this report: 0.17 and 0.33 new sessions per second, which is about 1.0 and 2.0
requests per second once sessions overlap. One run is 90 s of warm-up, 120 s measured and 15 s more in
which turns are still started: 29 sessions and 164 requests at 0.17 /s (85 measured), 63 sessions and 338
requests at 0.33 /s (200 measured) [D15].

![Constructed load](../pd_jit/results/fig_trace.png)

*Top left: one session. Top right: sessions overlapping in time. Bottom right: the four rate steps the load
was designed with; this report uses the first two, each as its own run. Bottom left is an earlier run with
other rates and is not used here.*

### 4.2 Public trace

Three public traces were looked at. The properties below were checked on the data on Dec 8 2026.

| trace | what it has | decision |
|---|---|---|
| BurstGPT v2.0 | requests with arrival times and lengths. Only the third file has a session id, on 4.7 % of its rows. No information on which part of a prompt was seen before. | Not used: without sessions there are no earlier turns to load. |
| AgentX | coding-agent sessions with real reuse of earlier turns. Recorded on the client side: one file per session, no common clock. Input length 142,016 tokens at the median. | Not used: only 13.9 % of its requests fit the model's 40,960-token context, and without a common clock the trace does not say how many requests per second a server received, so there is no rate to scale down to four GPUs. |
| Qwen-Bailian coder | requests as a serving cluster received them over 120 minutes, with a common clock. Per request: session and parent request, arrival time, input and output length, and the ids of the prompt's 16-token blocks, so the reused prefix is known. | Used. |

The Qwen-Bailian coder file has 43,011 requests (5.97 per second) in 26,406 sessions; 54 % of the requests
are in sessions of more than one request. Input length is 4,540 tokens at the median, 12,776 at the 90th
percentile and 25,777 at most, so every prompt fits the context unscaled. Output length is 469 tokens at the
median and 1,789 at the 90th percentile. 66.5 % of the input tokens are a prefix seen before. The time
between two turns of a session is 118 s at the median and 942 s at the 90th percentile.

Scaling for four GPUs changes the rate and not the sizes: one session in four is kept, with all its
requests unchanged. The run uses 30 minutes of it (trace minutes 52–82): 2,866 requests, 1.59 per second,
1,936 sessions, 39 % later turns [D14].

![Public trace, the 30 minutes used](../pd_jit/results/fig_bailian_coder_q4_30min.png)

*The 30 minutes used, computed from the trace before any run. The third and fourth panels assume a service
time, because the trace has no request end times.*

## 5. Setups

Both setups run Qwen3-8B on stock vLLM 0.30.0 (1.37 GiB of KV per 10,000 tokens). KV is in two places: each
engine's KV pool in GPU memory, and one LMCache server process (lmcache 0.5.5) that keeps KV in host RAM in
256-token chunks and is shared by all engines.

A request takes two steps. The router sends it to the prefill engine, which computes the prompt's KV and
stores it in the LMCache server. The router then sends it to a decode engine, which looks the prompt up; the
LMCache server copies the KV it has into that engine's KV pool, and decode computes the rest and generates
the output. In the runs the load tool is the router.

**1P3D**, for question 1: prefill on GPU 0, decode on GPUs 1–3, each with a 20 GiB KV pool. A session always
goes to the same decode engine (session number modulo 3).

![1P3D](figures/5_setup_1p3d_lmcache.png)

**1P1D**, for question 2: prefill on GPU 0, decode on GPU 3. The decode KV pool is 20 GiB or just enough,
set per run. The dashed line is the early load of section 7.2.

![1P1D](figures/6_setup_1p1d_lmcache.png)

Which load ran where:

| setup | load | what ran |
|---|---|---|
| 1P3D | public trace, 30 minutes | the baseline only, once; just-in-time is simulated from its log |
| 1P1D | constructed, 0.17 and 0.33 new sessions/s | arms A, B, C, D |
| 1P1D | public trace as one decode engine of 1P3D saw it, 120 s segments | arms A, B, C before the changes of section 7.5; arms A–D with them are running |

**Host RAM is assumed unlimited.** The LMCache pool is 256 GiB of the machine's 334 GiB. In every 1P1D run
the LMCache server evicted nothing; a run that evicted would not have counted [D15]. In the 1P3D run the
pool was full and kept KV for about five minutes; a prefix evicted before its reuse was computed again by
prefill [D14]. That changes prefill's work, not the KV decode holds while decoding.

## 6. Question 1: is the unused decode GPU memory there?

### 6.1 Method

The baseline was run once on 1P3D for the 30 minutes of the public trace: 2,866 measured requests, none
failed [D14]. Everything else is computed from that run's request log [sim]:

- **Held by the baseline:** each decode engine's 20 GiB KV pool, allocated at start. GPU memory in use on
  each decode GPU was 38.3–38.4 GiB from start to end.
- **In use:** the KV of the requests being decoded. A request counts from its first token on decode to its
  last, growing from its prompt length to prompt plus output. This agrees with vLLM's own usage gauge
  within 0.1 GiB per engine. No policy can hold less; a policy that knew the future and loaded each turn's
  earlier KV to be ready exactly when decode starts on it would hold this.
- **Just-in-time limit**, with no knowledge of the future. A prompt's length is known when the request
  arrives at prefill. Predicted need of a decode engine = the KV of the requests it is decoding + the whole
  prompt KV of each request from the moment it is sent to prefill until decode starts on it. Limit = 1.15 ×
  the largest predicted need of the last 3 s, never above the 20 GiB pool. So the limit is raised at once
  and lowered after 3 s.
- **Late turn:** a turn whose earlier KV takes longer to load than prefill took for that turn. The load
  starts when the turn is sent to prefill and takes its size divided by the link speed, with no fixed
  part.

The simulation is open loop: a late turn delays nothing after it, and a load slows nothing.

### 6.2 Result

![1P3D on the public trace: held, in use, and the just-in-time limit](../pd_jit/results/fig_d14_jit_limit.png)

*Black: held by the baseline. Blue: in use. Red: the just-in-time limit. Top panel: the load. Second panel:
the three decode engines added. Then one panel per engine, the KV that is loaded and waiting for its
request, and the late turns at three link speeds.*

| | decode 0 | decode 1 | decode 2 | sum |
|---|---|---|---|---|
| requests | 915 | 1,041 | 910 | 2,866 |
| held by the baseline, GiB | 20 | 20 | 20 | 60 |
| in use, mean, GiB | 11.7 | 14.2 | 6.4 | 32.2 |
| just-in-time limit, mean, GiB | 13.8 | 15.9 | 8.6 | 38.4 |
| share of the time in use is at the 20 GiB pool | 12.0 % | 26.5 % | 0.4 % | |
| share of the time the limit is at the 20 GiB pool | 26 % | 50 % | 3 % | |
| requests waiting in the engine, most | 17 | 66 | 7 | |

1. **The baseline holds 60 GiB and uses 32.2 GiB on average.** The just-in-time limit holds 38.4 GiB on
   average, so 21.6 GiB (36 %) are not held. The limit is 6.1 GiB above what is in use: the 15 % margin,
   the 3 s before it is lowered, and the prompts counted ahead.
2. **The unused memory is not spread evenly, and not constant.** In use was 23.1 GiB on average in the
   first 15 minutes and 41.2 GiB in the last 15. Decode 1 was at its pool for a quarter of the run with a
   queue that kept growing; its requests needed 504 output tokens per second and it delivered about 440
   [inference]. In the last 15 minutes decode 2 used 8.7 of its 20 GiB. A just-in-time limit saves nothing on
   an engine that is full.
3. **KV loaded early and waiting is small:** 0.34 GiB on average for the three engines together.
4. **Late turns depend on the link.** Of the 1,357 turns with earlier KV, 170 (12.5 %) would be late at
   this machine's 11.5 GiB/s, by 55 ms at the median and 92 ms at most; 41 (3.0 %) at twice that speed;
   none at four times. The faster speeds are assumed, not measured. With the fixed time today's load path
   adds (about 90 ms, my estimate from section 7.5), 35 % would be late at 11.5 GiB/s.

What this does not show: any engine running under the limit; the time a change of the limit takes; what
another workload does when memory is taken back; a second run of the baseline.

## 7. Question 2: does decode keep its performance with just enough GPU memory?

### 7.1 Why a static pool per segment

The direct test would change decode's GPU memory limit while it serves. The software at hand does not
allow that together with a shared host-RAM store:

- Stock vLLM fixes the KV pool at start.
- kvcached changes a running engine's KV limit. The host-RAM store that works with it is vLLM's own
  host-RAM tier, which belongs to one engine. With several engines the same KV is then kept once per
  engine, and moving it from prefill's tier to decode's costs 0.36 s per GiB [D3].
- The LMCache server is the store all engines share. In the mode used here the server copies KV straight
  into an engine's GPU memory (31 ms + 103 ms per GiB, one request at a time [D15]). That mode does not
  start with kvcached, because of how kvcached maps the KV tensor. LMCache's other mode, in which the
  engine does the copy, crashed with kvcached 0.1.6 and ran without error with a later kvcached, but in
  that mode a load moved about 5,900 tokens per second and stalled the other requests for over a second
  [5090; `kvcached_validation/DECISIONS.md`, `coloc_adjust/report/DECISIONS.md`]. Neither mode was tried
  with kvcached on this machine.

So the load is cut into segments, and each segment is run on its own with a pool that is fixed for the run
and sized for that segment. Put one after the other, the runs stand in for a pool that is changed between
segments. This tests whether decode is as fast with a small pool. It does not test the change itself, nor a
limit that moves every few seconds as in section 6.

### 7.2 Arms

| arm | decode KV pool | when the turn's earlier KV is loaded into decode |
|---|---|---|
| A, baseline | 20 GiB | when the turn reaches decode, if it is no longer in decode's GPU memory |
| B | peak KV in use in A's run of the segment + 15 % | as A |
| C | as B | before the turn is sent, by a tool that knows the load file (oracle) |
| D | as B | started when the turn is sent to prefill; no knowledge of the future |

A to B changes the pool only. B to C and B to D change the moment of the load only.

What the pool changes in stock vLLM: the KV of a finished request stays in decode's GPU memory until the
pool needs the room. With 20 GiB most sessions find their earlier turns still there at the next turn. With
a smaller pool more of it has been dropped, and decode loads it from host RAM when the turn arrives.

vLLM has no call that loads KV without a request. The early load of C and D is therefore a request of its
own, sent to decode with the turn's earlier tokens and one output token.

Every process is restarted for every run. A run counts only if no request failed, decode preempted
nothing, KV in use stayed under 98 % of the pool, and the LMCache server evicted nothing.

The number reported is the time per output token (TPOT), from prefill's answer to the last token, so that
whatever decode does before its first token is inside it.

### 7.3 Result on the constructed load

All runs below have the three changes of section 7.5 and are valid [D15].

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

1. **Cutting the pool does not change what a client sees.** TPOT of B is 0.3 % (0.17 /s) and 0.8 %
   (0.33 /s) above A. The time from sending a request to its first token is the same in A and B (228 and
   232 ms at the median, 505 and 504 ms at the 90th percentile, 0.33 /s). No arm was run twice with the
   changes, so differences of this size are not attributed to the arms.
2. **The smaller pool does cause more loads from host RAM, and at the higher rate they are visible on
   decode.** Over the whole run at 0.33 /s decode loaded 610,318 prompt tokens from LMCache in B against
   402,910 in A. For the turns that have to load, decode's first token comes later: the 90th percentile of
   prefill's answer to decode's first token is 202 ms in B against 142 ms in A; the median is unchanged. At
   0.17 /s B also loads more (326,108 against 189,900 tokens), but decode's first token is not later (110
   against 109 ms at the 90th percentile).
3. **Loading ahead of time removes that** (C: 149 ms). All of C's early loads finished before prefill's
   answer, about 0.4 s before it at the median.
4. **The early load without knowledge of the future does not, yet** (D: 217 ms). Its load takes 124 ms at
   the median while prefill takes 99 ms for the same turns, so 134 of 164 loads finished after prefill's
   answer, by 28 ms at the median. Decode is given the turn only when both are done, so in D the client's
   first token is also later at the median: 266 ms against 228 ms in A. At 0.17 /s the load takes 99 ms
   against prefill's 106 ms, 23 of 72 are late by 7 ms, and the client's first token is as in A.
5. **On this load there is little for an early load to improve.** B is already at the baseline in the
   client's numbers. Earlier KV here is 0.6–1.1 GiB and every answer has 256 tokens, so one load is spread
   over many tokens. On the public trace the earlier KV is 1.65 GiB at the 90th percentile [D14], and in
   the segments used a tenth of the answers have fewer than 33–59 tokens [D15]; a difference between B, C
   and D is more likely to show there [inference].

### 7.4 Result on the public trace

*To be added when the runs finish:* arms A, B, C, D with the three changes on two 120 s segments of the
public trace as decode 2 of the 1P3D run saw it (trace time 1,080–1,200 s and 1,200–1,320 s; pools of B, C,
D 10.9 and 15.5 GiB), as bars and over time, like the two figures above. The prediction is written in
`pd_jit/PLAN.md` (D15, last entry).

Arms A, B, C were run on these segments before the changes of section 7.5; those numbers are in D15 and are
not repeated here, because the load path has changed since.

### 7.5 What had to be worked around in vLLM and LMCache

Arm D was first slower than B by about 1 %. Taking a request's time on decode apart showed that most of
the wait before its first scheduling was not the copy: of 153 ms on average, the copy itself was about
14 ms by the LMCache server's timers [D15]. (As the engine sees it the copy takes about 55 ms; where the
other 40 ms go is not known.) Three changes were made on the decode engine, one at a time,
on the same load (constructed, 0.33 /s, 20 GiB pool, no early load):

![Decode-side wait, before and after the three changes](../pd_jit/results/fig_d15_stages.png)

| | before | 1: wait for the lookup | 2: schedule when the copy is seen finished | 3: wait for prefill's store |
|---|---|---|---|---|
| request arrives at decode to first scheduling, mean, ms | 153 | 113 | 78 | 74 |
| of which the lookup, ms | 43 | 3.8 | 4.7 | 7.1 |
| requests that compute 1,024 or more prompt tokens on decode (of 338) | 50 | 50 | 53 | 0 |
| longest scheduler step, ms | 165 | 163 | 186 | 31 |
| TPOT, ms | 21.61 | 21.52 | 21.37 | 20.19 |

What each one works around, and the others that remain:

1. **The lookup result is polled once per scheduler step.** A step is about 19 ms under this load and two
   polls come back empty, so the lookup cost 43 ms. Change 1 waits up to 5 ms inside the call; the lookup
   then takes 3.8 ms. LMCache finds KV by hashing the prompt's 256-token chunks; it has no notion of a
   session.
2. **A finished copy is usable only two steps later,** because the engine keeps two steps in flight and
   waits for a worker's report. Change 2 lets the scheduler take the request in the first pass that sees
   the copy finished.
3. **Prefill's store is asynchronous.** Its answer can reach the router before the second half of a
   4,096-token prompt is in host RAM; decode then computes 2,048 tokens itself, in one long step that holds
   up every request being decoded. Change 3 has decode ask again for up to 200 ms. This is the change that
   moved TPOT (−5.5 %).
4. **No load without a request.** The connector loads only into blocks the scheduler has allocated for a
   request, and vLLM rejects a request for zero output tokens. The early load is a one-token request: it
   queues, runs a forward pass and returns a token nobody needs. Of its 124 ms at the median, the lookup is
   3 ms, lookup to first scheduling 57 ms and the forward pass 38 ms; the rest is between the load tool and
   the engine.
5. **A loaded block is not held.** After the one-token request ends, its KV can be dropped again before the
   turn arrives.
6. **The KV of generated tokens is not stored.** The previous answer's KV is computed again by prefill with
   the next turn.
7. **Only full 256-token chunks are stored.** A prompt's last partial chunk is computed by decode.
8. **A full hit still goes through the copy path.** 233 of the 275 one-token requests at 0.33 /s loaded 15
   tokens or fewer because the KV was still on the GPU, and each still paid about 55 ms. Not fixed.
9. **The KV pool cannot be changed while serving** (section 7.1).
10. **Version lock.** The latest lmcache (0.5.9) crashes with vLLM 0.30.0's torch on this machine; 0.5.5 is
    used [D14].

LMCache's own option that submits the lookup when the request enters the queue (`eager_prefetch`) was
tried and changed nothing: queue time 148.0 against 149.3 ms [D15].

## 8. What is missing for just-in-time loading to run as intended

From the workarounds above. Each item is something the available software does not offer today.

| missing | what it would replace | what is measured about it |
|---|---|---|
| A load call that takes a session's tokens, copies them into decode's GPU memory and holds them until the turn arrives, with no forward pass | the one-token request | the one-token request takes 99–124 ms under load; a load of the same KV with nothing else running is 31 ms + 103 ms per GiB [D15] |
| A store that knows sessions: which KV belongs to a session, where it is, and that it is wanted until the session ends | a hash lookup per request, and least-recently-used eviction | lookup 3–4 ms per request after change 1 [D15]; in the 1P3D run KV idle for more than 300 s was almost never still there (1–4 % reused) [D14] |
| A KV limit that can be changed while serving and works with a host-RAM store shared by all engines | one static pool per run | usable about 10 ms after the limit is raised, under kvcached with its own host-RAM tier [D5]; not available together with the shared store |
| A signal from prefill to decode when a prompt's KV is in the store | polling for up to 200 ms | removes the recomputation on decode: TPOT −5.5 % [D15] |
| KV of generated tokens and of partial chunks in the store | prefill computing the last answer again | 256 tokens per turn in the constructed load [D15] |
| The scheduler taking a request as soon as its copy is done | two scheduler steps, about 40 ms | change 2 [D15] |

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
   median and 1,019 ms at the 90th percentile for turns with earlier KV, part of it waiting behind other
   requests [D14, inference]. A longer prefill gives the early load more time, so the late-turn numbers
   depend on it.

## 10. Where this stands

Answers:

- **Question 1:** on this trace and this machine, 21.6 of the 60 GiB the baseline holds for decode KV would
  not be held on average by a just-in-time limit [sim, from one measured baseline run]. The saving is
  uneven across engines and falls as the load rises.
- **Question 2:** on the constructed load a pool cut to peak + 15 % performs like the 20 GiB baseline [D15].
  The early load matters only on decode's side there, and the version that needs no knowledge of the future
  is still slower than prefill by 28 ms at the median at 2 requests/s. The public trace is pending.

Not shown:

- A limit that moves while the engine serves. Question 1's limit moves every few seconds; question 2's pool
  is fixed per run and sized from that run's own peak.
- The freed GPU memory used by a second workload.
- The run-to-run spread of the runs with the three changes; no arm was run twice.
- Rates above 0.33 new sessions/s with the changes.
- A second run of the 1P3D baseline.

Next:

1. Add the public-trace arms A–D (section 7.4).
2. Run arm A twice at one rate for the run-to-run spread.
3. Decide how to get a limit that changes while serving together with the shared host-RAM store
   (section 8, third row); until then the two halves cannot run together.
