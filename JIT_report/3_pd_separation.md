# 3. When should we disaggregate prefill and decode?

[Motivation](#motivation) · [Cache delivery](#11-deliver-the-whole-prompt-cache) · [Transfer](#12-choose-a-transfer-method) · [Routing](#13-choose-where-each-request-runs) · [GPU allocation](#14-allocate-four-gpus) · [Selected configurations](#15-choose-the-two-configurations-for-comparison)

## Motivation

Eight users are reading replies as they stream. A ninth sends a long prompt. **Can we keep the eight replies moving without making the ninth user wait longer?** With four GPUs, where should that prompt go?

A model reads the prompt during **prefill** and returns the first token. It saves the attention keys and values for the input in a **KV cache**. During **decode**, the model uses that cache to generate the rest of the reply, one step at a time.

![GPU assignments for Uniform, Disaggregate 1P3D and Disaggregate 2P2D](figures/pd_setup/roles.png)

**Uniform** can use any GPU for either task. A long prompt can share a step with ongoing replies and delay their next tokens. Splitting prompt work into smaller chunks may shorten each interruption but take more steps to return the first token.

In the **Disaggregate** setup, dedicated GPUs handle prefill. For a reply longer than one token, the new request has to find space on a decode GPU and move its cache there. That delay can appear **between the first two tokens**, even when the first token arrives quickly. A fixed split also leaves fewer GPUs available when one stage gets busy.

We use three client-side latency metrics to assess the trade-offs between Uniform and Disaggregate. We measure all three in milliseconds. Lower is better.

| SLO metric | How we measure it | What it reveals |
|---|---|---|
| **Time to first token (TTFT)** | From sending the request to receiving token 1 | Startup delay, including queueing and prefill |
| **First-to-second token gap** | From receiving token 1 to receiving token 2 | The pause after the reply starts. In Disaggregate this includes waiting for decode space, transferring KV and generating token 2 |
| **Streaming latency (TPOT / TPIL)** | **TPOT** averages all gaps in one reply, including the first. **TPIL** measures individual gaps from token 2 → 3 onward | TPOT shows average generation speed per reply. P99 TPIL exposes long pauses that the average can hide |

For a reply of *N* tokens, TPOT is the time from token 1 to token *N* divided by (*N* − 1). The logs call the individual gaps after the first one `later_itl`. We pool those gaps across replies to compute the 99th percentile (P99).

## Part 1. Choosing a configuration for the comparison

We first check whether decode really avoids prompt work. We then choose how to move the cache, route requests and divide four GPUs. Finally, we tune the Uniform baseline for the same goal of reducing long pauses.

| Fixed setting | Value |
|---|---|
| Hardware | Four A100-SXM4 40 GB GPUs connected by NVLink |
| Model | Qwen3-8B in BF16, one full replica per GPU, no tensor parallelism |
| Serving | Four independent vLLM 0.30.0 servers, prefix caching and chunked prefill enabled, 40,960-token context limit, GPU memory utilization setting 0.90 |
| Prefix storage | LMCache 0.5.5 multiprocess server, 256 GiB of host RAM, 256-token chunks |
| Scheduling | 2,048 tokens per step, with a second Uniform setting of 512. This budget covers all requests in the step |

### 1.1 Deliver the whole prompt cache

In our first 30-minute 1P3D replay of the Bailian Coder trace, decode reported the entire prompt cached in [only **4 of 2,848** handoffs](figures/pd_setup/cache_audit.csv). Most misses were small. In 2,294 cases, fewer than 256 positions were missing. In another 550, at least 256 were missing.

Two things went wrong. The original host cache stored complete chunks, leaving out a short final chunk. Even a perfectly aligned prompt could arrive on decode while prefill was still writing the cache. In six of eight immediate lookup probes, the last eight chunks were locked for writing.

![How a 4,138-token prompt fits into host chunks and physical GPU pages](figures/pd_setup/handoff.png)

**Why it matters to the other users.** We kept eight replies running on GPU 3 and sent a fresh 8,192-token prompt to a dedicated prefill GPU. In seven trials, GPU 3 had to recompute 2,048 prompt tokens. In the other seven it only processed the token returned by prefill.

![With 2,048 missing positions the typical peak pause was 152 ms, against 20 ms with full coverage](figures/pd_setup/coverage.png)

For each ongoing reply we took its longest pause in the two seconds after arrival, then the median across eight replies. The figure groups 14 original trials by observed coverage. The [trial records](figures/pd_setup/coverage.csv) also include both reruns with full transfers. Some trials delayed submission by 100 ms, so this is a diagnosis of the original path. We excluded those early replays from the final comparison.

**The fix.** LMCache still handles prefix reuse. A separate transfer path holds the source pages on prefill, reserves destination pages and copies all valid positions, including the short last page. The destination confirms completion before the scheduler can run the new request. Prefill releases its references after acknowledgment. Existing replies continue throughout.

In each subsequent full split replay, all **2,848 measured handoffs** passed the length and ordering checks. The first decode step processed exactly one new token to produce token 2, with zero prompt recomputation. The other 18 requests ended at token 1.

### 1.2 Choose a transfer method

We compared three ways to move the same cache. Only the third deliberately pauses ongoing generation.

![Host staging, asynchronous NVLink and paused NVLink, showing what happens to existing replies](figures/pd_setup/paths.png)

**First, isolate the copy.** With idle GPUs and contiguous buffers equivalent to 8,192 input tokens, the median transfer took 195.67 ms through host RAM, 99.34 ms if the data was already on the host, and 4.40 ms directly between GPUs. These [225 timings across five sizes](figures/pd_setup/isolated.csv) give a reference for bandwidth. Serving also involves scattered KV pages and concurrent computation.

**Then run the model.** Eight replies on GPU 3 each generate 320 tokens. Once all eight reach token 40, GPU 0 prefills a prompt for an eight-token reply. We test three lengths and three transfer methods, with five repetitions per combination. The 4,138-token case includes a partial final page. We excluded an early pilot because buffer setup prevented the intended overlap with ongoing replies.

![Device copy, incoming first gap and existing pauses at three prompt lengths](figures/pd_setup/transfer.png)

At 8,192 tokens, asynchronous NVLink reduced the new reply's first gap from **325.4 to 95.7 ms** compared with host staging. The typical peak pause for ongoing replies stayed near 20 ms. Pausing decode saved the new reply another 5.9 ms, but the peak pause for existing replies rose from **19.9 to 32.5 ms**.

**We chose asynchronous NVLink with one paged copy kernel.** At the same input length, replacing batched memory copies with one kernel across all 36 layers reduced median asynchronous copy time from 23.56 to 4.99 ms. The two [45-trial series](figures/pd_setup/transfer.csv) used separate launches, so page fragmentation could also differ. Each series passed nine output checks against a fresh Uniform run.

### 1.3 Choose where each request runs

**Replay for the rest of Part 1.** We kept one in four root sessions from [Qwen Bailian Coder](../pd_jit/traces/bailian_coder_q4_30min.jsonl). Each run warmed up for ten minutes with 859 requests, then replayed the same 2,866 arrivals from minutes 52–82. We reconstructed shared input blocks, preserved parent dependencies and forced reply lengths. A child could send later than scheduled. We followed measured requests through completion, including those finishing after minute 30.

Both policies ran in the benchmark client. Each vLLM server scheduled the requests it received. This comparison covers two client policies only. Native vLLM data-parallel routing is outside these measurements.

![Session Pin Routing chooses a fixed decode GPU at arrival. Dynamic Routing checks the pool after prefill](figures/pd_setup/routing.png)

- **Session Pin Routing** keeps a session on one GPU per role. This can help with repeated prefixes. On decode, every transfer used its own cache key, so pinning brought no cross-request KV reuse there.
- **Dynamic Routing** chooses a Uniform or prefill GPU using estimated prefix reuse, unfinished prompt work, active requests, queues and KV occupancy. After prefill it checks which decode GPUs have enough space and chooses the least loaded eligible one. A shared queue holds requests that cannot fit yet.

<details>
<summary>How the dynamic policy estimates work and reserves space</summary>

The router estimates reuse from consecutive matching 16-token blocks in a per-GPU prefix index. For a prompt of length <em>n</em> with <em>h</em> estimated hits, it scores the new work as <code>(n − h) × (1 + (n + h) / 65,536)</code>. It adds pending work and penalties for active streams, queue length and cache occupancy. The estimate can differ from actual hits after eviction or host reuse.

The decode router uses the larger of reported cache usage and its own live reservations. It requires the prompt plus token 1 rounded to 16-token pages, with 8,192 tokens of headroom per GPU and 384 per live stream including the new one. It immediately records a reservation, even if the engine counters have yet to update. The router checks those counters every 0.5 seconds and tracks observed output progress. Future output lengths never enter the dynamic score or reservation.

A smaller request can pass a larger one that does not fit. This can leave a large request waiting under sustained load.

</details>

#### Did the routing change help across the whole run?

![Per-GPU engine queues and distribution of the wait for decode space in 1P3D](figures/pd_setup/routing_results.png)

For 1P3D, the median time from the prompt being ready to reserving decode space changed by only 1.5 ms. The **mean fell from 4.60 s to 52.3 ms** because the longest waits shrank. The actual copy averaged 3.61 ms in both runs. The large saving came before the copy started.

The mean wait inside the 1P3D prefill engine fell from **4.81 s to 135 ms**. This average uses engine counters for all 3,725 requests including warm-up. It is already part of the first-token delay.

The table follows all measured arrivals. Each pair shows **Session Pin Routing → Dynamic Routing**. The first gap uses the 2,848 replies that continued past token 1.

| Layout | Mean time to first token | Mean first gap | Mean time to last token |
|---|---:|---:|---:|
| Uniform 2,048 | 675 → 387 ms | 19.7 → 16.9 ms | 20.28 → 18.94 s |
| Uniform 512 | 917 → 486 ms | 22.1 → 15.6 ms | 20.98 → 18.85 s |
| Disaggregate 1P3D | 6.51 → 0.42 s | 4.72 → 0.17 s | 30.19 → 19.77 s |
| Disaggregate 2P2D | 117.80 → 92.79 s | 38.31 → 24.16 s | 181.87 → 145.03 s |

**We chose Dynamic Routing for both architectures.** Average completion improved in all four layouts. Some requests still lost ground. For 2P2D the median time to first token rose from 37.8 to 44.1 seconds.

**What changed together.** The pinned policy reserved space for the declared output cap, which revealed the final length in this replay. The dynamic policy changed both placement and reservations. We also extended the maximum host cache read lease from 300 to 5,400 seconds for Uniform and 1P3D. Both accepted 2P2D runs already used 5,400 seconds. There was one full replay per configuration. These [eight runs](figures/pd_setup/replays.csv) measure the combined change and cannot isolate the contribution of each adjustment.

### 1.4 Allocate four GPUs

Adding a second prefill GPU leaves only two GPUs to finish the replies. Does the extra prefill capacity help on this trace?

![Per-GPU busy time, active KV memory and waiting requests for the two splits](figures/pd_setup/balance.png)

The surprising result is on the two **prefill** GPUs in 2P2D. They were busy only 16–18% of the time, yet each held about 17.7 GiB of active KV in a pool of roughly 19.4 GiB. To see why, follow the shared queue and the cache that prefill must retain.

#### Disaggregate 1P3D

![1P3D workload, per-GPU active KV, waiting requests, source holds and time to first token](figures/pd_setup/timeline_1p3d.png)

At 1P3D, the shared queue was nonempty at 46 of 1,800 one-second samples. It peaked at six requests. GPU 0 averaged 0.94 GiB of active KV. The three decode GPUs absorbed most of the growth in cache demand during the replay.

#### Disaggregate 2P2D

![2P2D on the same axes with a sustained decode queue, retained prefill cache and rising first-token delay](figures/pd_setup/timeline_2p2d.png)

At 2P2D, requests were already waiting for decode when measurement began. The shared queue was nonempty at **all 1,800 samples**. Until a transfer finishes, prefill has to keep the source pages. As those pages fill the pool, less space remains for incoming prompts. Around minute 13 the prefill engine queues begin to grow persistently, and time to first token climbs with them.

The two decode engines themselves show almost no queued requests because the router holds requests **before** sending them to an engine. Looking only at engine queues would hide the bottleneck.

| Dynamic Routing on the same 30 minutes | 1P3D | 2P2D |
|---|---:|---:|
| Median time to first token | 249 ms | 44.14 s |
| Median gap between tokens 1 and 2 | 138 ms | 8.11 s |
| Output tokens delivered per second | 1,274 | 1,075 |
| Time to finish outstanding work after minute 30 | 183 s | 624 s |

**We selected 1P3D for this trace.** Two decode GPUs could not keep up with the offered load. The low busy time on prefill suggests a question for later work. Could we use some of that compute for generation while keeping enough space for prompt caches?

<details>
<summary>How to read the workload and GPU timelines</summary>

The top three rows show scheduled arrivals and requested input and output tokens per second. Output demand can differ from tokens delivered in the same interval. Each line below uses 20-second bins. The first-token line groups by scheduled arrival, measures from actual send, and uses a logarithmic scale in seconds. Latency includes completions after the window.

GPU busy time measures the fraction of time with a kernel active. Active KV is the vLLM cache pool size multiplied by reported occupancy. The allocated pool can stay large even when few pages are active. The [device table](figures/pd_setup/devices.csv) also records total GPU memory. We sampled the shared queue and retained prompts at one-second midpoints from logged events. A request can appear in both counts. The prefill queue sums the prefill engines. [Timeline data](figures/pd_setup/timeline.csv)

</details>

### 1.5 Choose the two configurations for comparison

Uniform has a way to reduce interference without moving the cache. A smaller scheduling budget limits how much prompt work can enter any one step. On this replay the smaller budget reduced the 99th percentile of later gaps from 127.0 to 72.4 ms, while median time to first token increased by 44 ms.

![Uniform 2,048 and 512 under Dynamic Routing, showing both startup cost and later pauses](figures/pd_setup/uniform.png)

We chose **Uniform 512** as the stronger of the two tested Uniform settings for protecting an ongoing stream. **Uniform 2,048** remains the faster-starting alternative and the equal-budget control. The choice depends on which delay matters most.

| Setting carried forward | Uniform 512 | Disaggregate 1P3D |
|---|---|---|
| GPU roles | Four mixed replicas | One prefill, three decode |
| Scheduling budget | 512 tokens per step | 2,048 tokens per step |
| Request placement | Dynamic Routing | Dynamic Routing |
| Prompt cache | Stays on the selected GPU | Full asynchronous NVLink transfer |
| Work on the first decode step | Continue locally | Process token 1, recompute zero prompt tokens |

The next comparison asks what a dedicated prefill GPU buys **after Uniform has already reduced its interruptions**, and what the incoming user pays to move the cache.

---

The [figure directory](figures/pd_setup/) contains the measured summaries and the [CPU plotting script](figures/pd_setup/render.py). Run it with Python, NumPy and Matplotlib to redraw the figures from the included CSVs.
