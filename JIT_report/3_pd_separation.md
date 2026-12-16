# 3. When should we disaggregate prefill and decode?

[Motivation](#motivation) · [KV cache](#how-to-transfer-the-kv-cache) · [Recomputation](#11-avoid-prompt-recomputation) · [Transfer](#12-choose-a-transfer-method) · [Routing](#13-choose-where-each-request-runs) · [GPU allocation](#14-allocate-four-gpus) · [Selected configurations](#15-choose-the-two-configurations-for-comparison)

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

## Part 1. Find the optimal config

Our goal is to reduce long pauses in ongoing replies while tracking what the incoming user pays. We select among the configurations tested on four GPUs with this workload.

| Fixed setting | Value |
|---|---|
| Hardware | Four A100-SXM4 40 GB GPUs connected by NVLink |
| Model | Qwen3-8B in BF16, one full replica per GPU, no tensor parallelism |
| Serving | Four independent vLLM 0.30.0 servers, prefix caching and chunked prefill enabled, 40,960-token context limit, GPU memory utilization setting 0.90 |
| Prefix storage | LMCache 0.5.5 multiprocess server, 256 GiB of host RAM, 256-token chunks |
| Scheduling | 2,048 tokens per step, with a second Uniform setting of 512. This budget covers all requests in the step |

### How to transfer the KV cache

A handoff has three decisions. **What must reach decode?** Every prompt position, including a partial last page. **How should it get there?** We compare host memory and direct GPU copies. **Which GPU should receive it?** We compare two routing policies.

#### 1.1 Avoid prompt recomputation

**How vLLM stores KV in this experiment.** Each GPU runs its own vLLM engine. The engine stores keys and values for all 36 model layers in GPU memory. A physical page covers 16 token positions. A request keeps an ordered list of page IDs, so the pages need not be adjacent. vLLM can reuse matching prefix blocks that are already on the same GPU.

For reuse across engines, our original LMCache MP connector also stored KV in host RAM. It grouped 16 GPU pages into one **256-token chunk** and published only complete chunks. That storage rule belonged to this connector configuration. vLLM could still represent a partly filled page on the GPU.

![A 4,138-token prompt fits on the GPU but the original host store leaves out the last 42 tokens](figures/pd_setup/storage.png)

**Why decode recomputed input tokens.** The original client sent the prompt and token 1 to decode. Decode looked for a matching prefix locally and in LMCache, then computed the missing suffix. Two failures mattered.

- **Incomplete last chunk.** With 4,138 fresh input tokens, the host store covered 4,096. Without a local hit, decode had to compute at least 42 prompt positions again. Waiting longer could not fill that chunk.
- **Write still in progress.** Even with 8,192 tokens, an exact multiple of 256, six of eight immediate lookups found the last eight chunks locked for writing. That left 2,048 positions to recompute.

In the [first 30-minute 1P3D replay](figures/pd_setup/cache_audit.csv), only **4 of 2,848** handoffs reported complete coverage. Of the others, 2,294 missed fewer than 256 positions and 550 missed at least 256. We use this run only to diagnose the original path.

**What we changed.** We kept LMCache for prefix reuse and added a direct handoff for the current request. Prefill holds its source pages until the transfer is acknowledged. Decode reserves destination pages but keeps the new request out of its compute batch until the device confirms completion.

![Prefill sends all 259 pages over NVLink, including the last 42 tokens. Only the new request waits for completion.](figures/pd_setup/handoff.png)

For 4,138 tokens we copy 259 physical pages. The last page carries ten valid positions. Decode counts all 4,138 prompt positions as cached and processes only token 1 to produce token 2. That first decode step is ordinary generation.

**Did it work?** We kept eight replies running on GPU 3 and injected an 8,192-token prompt on a prefill GPU. If GPU 3 must redo input work, all eight replies can pause.

![Peak pauses for the original partial and full hits and two reruns with complete transfers](figures/pd_setup/coverage.png)

In the [original 14 trials and two 14-trial reruns](figures/pd_setup/coverage.csv), the typical longest pause was 152 ms with partial coverage and about 20 ms with full coverage. The original rows group trials by observed coverage. Some trials added a 100 ms submission delay, so the original grouping is diagnostic.

Both reruns delivered the full cache every time. In each subsequent full split replay, all **2,848 measured handoffs** passed the cache-length and admission-order checks with zero prompt recomputation. The 18 remaining requests ended at token 1.

#### 1.2 Choose a transfer method

**Where does earlier KV come from?** Consider a second turn in a conversation. The prompt contains an earlier prefix and new input. The prefix may already be on the selected prefill GPU, available in host RAM, or absent from both. In the final replay, **decode always receives the complete prompt cache from the prefill GPU**, regardless of how prefill assembled it.

![A local or host prefix joins newly computed KV on prefill before the whole prompt is copied to decode](figures/pd_setup/history.png)

| Input at this turn | What prefill does | How the KV reaches decode in the final replay |
|---|---|---|
| Earlier prefix on the selected GPU | Reuse local pages | Prefill → decode over NVLink |
| Earlier prefix available only in host RAM | Restore matching chunks from LMCache | Host → prefill, then prefill → decode |
| New input or an earlier prefix missing from cache | Compute the missing positions | Prefill → decode over NVLink |

Each decode request uses a private cache key. An earlier turn on that decode GPU cannot supply a local hit. For example, in one 1P3D replay request, prefill reported **6,656 cached positions out of 7,673**. It computed the remaining 1,017, then sent all 7,673 valid positions to GPU 3. The counters do not distinguish local and host hits for that request.

Across the [2,848 measured 1P3D transfers](figures/pd_setup/handoffs.csv), prefill reported 8.43 million cached positions out of 16.38 million. Those positions still crossed the link. Prefix reuse saved prefill computation while leaving the handoff size unchanged.

**Could decode load earlier KV directly from host RAM?** That would let prefill send only the new portion if both sources had matching, complete data. We measured the host read alone with a preloaded buffer. We did not run an end-to-end test combining a host prefix and a fresh GPU suffix. The host staging test below makes a new host copy of the **entire prompt** on every trial.

##### Three paths tested during generation

![Full-cache host staging and direct NVLink copies, with existing decode streams running or paused](figures/pd_setup/paths.png)

1. **Host staging.** Copy all pages from GPU 0 to a pinned host buffer, then from that buffer to GPU 3. A worker waits for the two copies while existing replies continue.
2. **Asynchronous NVLink.** GPU 3 reads GPU 0's pages directly on a dedicated CUDA stream. Existing generation can overlap the copy.
3. **Paused NVLink.** Use the same direct path but stop existing decode work at a step boundary until the copy finishes. This tests the cost of giving the transfer exclusive time.

<details>
<summary>Reference measurements with idle GPUs and contiguous buffers</summary>

We timed 15 copies per size and path, including host submission and waiting for completion. Each column shows median milliseconds. The middle column measures just the second leg of a host transfer with the data already staged.

| Input equivalent (tokens) | GPU → host → GPU (ms) | Host → GPU only (ms) | GPU → GPU (ms) |
|---:|---:|---:|---:|
| 512 | 13.23 | 6.76 | 0.36 |
| 2,048 | 50.86 | 25.60 | 1.17 |
| 4,138 | 100.53 | 50.79 | 2.28 |
| 8,192 | 195.67 | 99.34 | 4.40 |
| 16,384 | 386.47 | 197.11 | 8.71 |

[225 isolated timings summarized by transfer path](figures/pd_setup/isolated.csv). These tests exclude model work, cache lookup and queueing.

</details>

##### What the new user and the eight existing users experience

GPU 3 runs eight replies of 320 tokens each. Once all eight reach token 40, GPU 0 reads a fresh prompt for an eight-token reply. Each group of three rows below holds the prompt length fixed and changes only the transfer method. We excluded a pilot in which buffer setup prevented the intended overlap.

| Figure column | What the clock measures |
|---|---|
| **KV copy (ms)** | GPU time spent moving KV. Host staging sums both copies |
| **First gap (ms)** | The new user's wait from token 1 to token 2, including the copy, dispatch, scheduling and generation |
| **Peak pause (ms)** | The longest gap in each existing reply around the transfer, summarized by the median across eight replies |

**We chose Async NVLink.** At all three input sizes it delivered token 2 sooner than host staging and kept peak pauses shorter than pausing decode. The green rows show our choice. A diamond marks the lowest median for each metric and input size.

![Async NVLink is selected. Paused NVLink gives the new user the shortest first gap but causes the longest pauses for existing replies.](figures/pd_setup/transfer.png)

At **8,192 input tokens**, asynchronous NVLink reduced the first gap from **325.4 to 95.7 ms** compared with host staging. The existing replies' typical peak pause stayed near 20 ms. Pausing decode saved the new user another 5.9 ms, but the peak pause for existing users rose from **19.9 to 32.5 ms**.

**Why use one paged copy kernel?** At the same input length, replacing batched memory copies with one kernel across all 36 layers reduced median asynchronous copy time from 23.56 to 4.99 ms. The two [45-trial series](figures/pd_setup/transfer.csv) used different launches, so page fragmentation could also differ. Each series passed nine output checks against a fresh Uniform run.

#### 1.3 Choose where each request runs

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

##### Did the routing change help across the whole run?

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

**Why did a second prefill GPU make the first token slower?** On four GPUs, moving from 1P3D to 2P2D took one GPU away from decode. The two remaining decode GPUs could not accept completed prompts fast enough. Prefill had to hold those prompts’ KV, leaving little room to start new requests. Median TTFT rose from **249 ms to 44.14 s**.

![Per-GPU busy time, active KV memory and waiting requests for the two splits](figures/pd_setup/balance.png)

The two prefill GPUs in 2P2D were busy only 16–18% of the time, yet each held about 17.7 GiB of active KV in a pool of roughly 19.4 GiB. A GPU can have idle compute and still lack enough free cache pages for the next prompt.

#### The same workload, side by side

Read across each row. The top bars show scheduled requests per second. Dark blue counts requests where prefill reused at least 256 previously seen prefix tokens. Total demand is identical, while actual reuse differs. The bottom rows show median TTFT, median first gap and mean time per output token (TPOT).

![Side-by-side workload, GPU cache, queue pressure, TTFT, first gap and average TPOT for 1P3D and 2P2D](figures/pd_setup/timeline_compare.png)

[Enlarge 1P3D](figures/pd_setup/timeline_1p3d.png) · [Enlarge 2P2D](figures/pd_setup/timeline_2p2d.png) · [20-second data](figures/pd_setup/timeline.csv)

#### How an earlier reply delays the next request

![A holds KV pages while waiting for decode, blocking B’s prefill. The dashed, untested alternative moves A’s KV to host RAM so B can start. A still needs free decode memory for token 2.](figures/pd_setup/backpressure.png)

Waiting for decode lengthens **A’s first gap**. If A’s KV pages leave too little space for B to start prefill, the same bottleneck also increases **B’s TTFT**.

**Untested alternative (dashed).** Prefill could copy A’s KV to host RAM before decode reserves space, then release the GPU pages so B can start. This could protect B’s TTFT while host capacity and copy bandwidth suffice. A still waits between tokens 1 and 2 for decode memory and the copy back to the GPU.

In 2P2D, about 31 prompts on average still held pages on prefill, compared with fewer than one in 1P3D. The router holds requests outside the decode engines, so their own queues look nearly empty. In the 2P2D timeline, the prefill queue grows steadily from around minute 13 and averages about 345 requests in the last minute.

**Almost all the extra time came before prefill started.** The mean queue time grew by **71 seconds**. The mean time from the first prefill step to token 1 grew by **51 milliseconds**.

The [server averages in the diagram](figures/pd_setup/prefill_wait.csv) cover all 3,725 requests per run, including warm-up and late completions. They exclude client and network overhead. The timelines and client results below use the 2,866 measured arrivals.

| Dynamic Routing on the same 30 minutes | 1P3D | 2P2D |
|---|---:|---:|
| Median time to first token | 249 ms | 44.14 s |
| Median gap between tokens 1 and 2 | 138 ms | 8.11 s |
| Mean TPOT per reply | 24.75 ms | 282.92 ms |
| Output tokens delivered per second | 1,274 | 1,075 |
| Time to finish outstanding work after minute 30 | 183 s | 624 s |

**We selected 1P3D for this trace.** Two decode GPUs could not keep up with the offered load. The low busy time on prefill suggests a question for later work. Could we use some of that compute for generation while keeping enough space for prompt caches?

<details>
<summary>How to read the workload and GPU timelines</summary>

Each column uses the same 20-second bins and axis ranges. Following [D14](../pd_jit/results/fig_d14_jit_limit.png), the dark segment requires both a prefix seen earlier in replay order, including warm-up, and at least 256 cached input tokens reported by prefill. We counted 1,338 such arrivals for 1P3D and 1,381 for 2P2D. The other arrivals appear in light blue.

The three latency rows use logarithmic scales. We group by scheduled arrival and include late completions. TTFT starts at actual send. The first gap and TPOT exclude one-token replies. For each bin we take the arithmetic mean of per-reply TPOT values, weighting short and long replies equally. A long first gap can therefore push the mean up even if later tokens arrive regularly.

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
