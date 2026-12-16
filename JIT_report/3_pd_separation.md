# 3. When should we disaggregate prefill and decode?

![Table of contents. Motivation and demonstration of why we disaggregate, choosing a PD setup, full workload replay and measurement, then workload comparisons.](figures/pd_setup/contents.png)

[1. Motivation](#part-1-motivation) · [Demonstration](#why-disaggregate-prefill-and-decode) · [The 93.8 ms first gap](#why-did-token-2-take-another-938-ms) · [2. PD setup](#part-2-find-the-optimal-config) · [3. Full workload replay](#part-3-full-workload-replay-and-measurement) · [4. Explore workload shape for Uniform/Disaggregate](#part-4-explore-workload-shape-for-uniformdisaggregate)

<a id="motivation"></a>

## Part 1. Motivation

Eight users are reading replies as they stream. A ninth sends a long prompt. **Can we keep the eight replies moving without making the ninth user wait longer?** With four GPUs, where should that prompt go?

A model reads the prompt during **prefill** and returns the first token. It saves the attention keys and values for the input in a **KV cache**. During **decode**, the model uses that cache to generate the rest of the reply, one step at a time.

![GPU assignments for Uniform, Disaggregate 1P3D and Disaggregate 2P2D](figures/pd_setup/roles.png)

In **Uniform**, each GPU handles both stages. In **Disaggregate 1P3D**, one GPU reads prompts and three generate replies. In **Disaggregate 2P2D**, two GPUs handle each stage.

### Where the user waits

![A five-token reply with 100 ms TTFT and a 60 ms first gap. P90 and P99 TPOT use the green gaps of 30, 40 and 30 ms pooled across replies. Avg TPOT includes all four gaps and equals 40 ms per token.](figures/pd_setup/slo_metrics.png)

**Time to first token (TTFT)** includes queueing and prefill. The **first gap** runs from token 1 to token 2. In Disaggregate it includes waiting for decode space, transferring KV and generating token 2.

**We focus on P90 and P99 time per output token (TPOT)** to find long pauses during generation. We pool individual gaps across replies starting with token 2 → 3. P99 is the time at or below which 99% of those gaps fall.

**Avg TPOT** averages all gaps within one reply, including the first gap. In the example above, the 60 ms first gap counts toward Avg TPOT. Only the three green gaps count toward P90 and P99 TPOT.

### Why disaggregate prefill and decode?

#### How chunked prefill shares a batch with decode

GPU 3 is generating eight replies when request 9 arrives with **8,192 fresh input tokens**. In Uniform, **chunked prefill** splits that prompt into smaller pieces. The scheduler puts one piece in the same batch as the eight ongoing requests.

![Each batch contains eight decode tokens and one chunk from request 9. Four chunks of 2,040 tokens and a final chunk of 32 cover the prompt.](figures/pd_setup/mixed_batch.png)

Each column shows one [measured scheduling step](figures/pd_setup/prefill_steps.csv). Requests 1–8 each advance one token per step, but they have to wait for the whole batch to finish. Request 9 gets its first token after all five chunks.

#### One new prompt can interrupt eight replies

![Nine requests on one clock. The first eight pause together for 180 ms. Request 9 starts prefill scheduling at 35.4 ms and receives token 1 at 714.6 ms.](figures/pd_setup/stream_pause.png)

Read the bottom row first. Request 9 arrives at **0 ms**. Its first prefill step is scheduled at **35.4 ms**, and the client receives token 1 at **714.6 ms**. In the eight rows above, tokens initially arrive about **13 ms** apart. While request 9 is in prefill, all eight replies pause together for about **180 ms**. [Client timestamps for all nine requests](figures/pd_setup/token_arrivals.csv)

#### Smaller chunks shorten each interruption

Reducing the step budget from 2,048 to 512 leaves 504 positions for the new prompt after the eight decode tokens. The batch now processes less input before the next decode tokens can arrive.

![The same prompt takes five mixed steps at a budget of 2,048 and seventeen at 512. Each box shows the number of prompt tokens processed in that step.](figures/pd_setup/chunking.png)

Across three trials, the typical longest pause fell from **179.9 to 53.6 ms**. The ninth user waited **109 ms longer** for token 1 because the prompt took 17 steps instead of five.

#### A dedicated prefill GPU removes most of the interruption

Now the new prompt goes to a different GPU. GPU 3 keeps generating the eight replies while the prefill GPU reads the input and sends the full KV cache asynchronously. The new request joins decode only when the cache is ready. GPU 3 never has to process the prompt itself.

![Four grouped bar charts compare the eight replies’ peak pause and request 9’s TTFT, first gap and total time to the second token across prompt lengths.](figures/pd_setup/isolation.png)

Read down one prompt length. The top chart follows requests 1–8. The other three follow request 9. **Total time to the second token** runs from sending the request to receiving token 2. It includes both TTFT and the first gap.

**For the eight existing users**, the 1P3D peak pause was **14.1 ms** with no new prompt and **18.6 ms** with 8,192 input tokens. Even Uniform 512 reached **53.6 ms**.

**For the new user**, the first gap grew from **8.8 ms** on Uniform 512 to **93.8 ms** on 1P3D. But prefill finished early enough that token 2 still arrived **45 ms sooner** on 1P3D. Uniform 2,048 delivered token 2 fastest and caused the longest interruption.

<details>
<summary>How we measured peak pauses and what this test can tell us</summary>

We ran Qwen3-8B on four A100s. Eight requests each generated 256 tokens on GPU 3. Once all eight had received at least 40 tokens, we sent one fresh prompt requesting eight output tokens, or sent nothing for the control. Both Disaggregate layouts used a 2,048-token budget and one active prefill GPU. All 30 transfers delivered the complete prompt cache.

For each reply we took the longest gap ending in the next two seconds, then the median across eight replies. Each chart value is the median across three trials. We calculated time to token 2 directly in each trial, so the reported median can differ from the sum of the two median waits. [All 72 trials and Uniform chunk sizes](figures/pd_setup/interference.csv)

We fixed GPU placement to isolate interference. The other replicas were idle. Comparing 1P3D and 2P2D under sustained demand requires the [full replay](#24-allocate-four-gpus).

</details>

#### Why did token 2 take another 93.8 ms?

The 8,192-token 1P3D bar above comes from three trials. Here is the [trial with the median first gap](figures/pd_setup/first_gap.csv). Time zero is when the client received token 1. Each green tick shows a token that one of the other eight users received while request 9 waited.

![During the 93.8 ms first gap, GPU 3 schedules seven batches. The NVLink copy takes 4.97 ms. Request 9 first joins batch 5, and the client receives token 2 after batch 7 has been scheduled.](figures/pd_setup/first_gap.png)

**Why did request 9 miss batches 3 and 4?** The transfer thread finished at **23.4 ms**. The decode worker checked for completed transfers during batch 3 and saw the result at **32.2 ms**. By then batch 3 was already set. The worker passes that signal back with the batch result. In this run vLLM scheduled batch 4 before processing that result, so request 9 joined **batch 5**.

**Why another 37.3 ms after admission?** Batch 5 scheduling started at 55.7 ms and recorded admission at 56.5 ms. Its GPU forward pass took **15.2 ms**. The rest includes work in flight and returning the result to the client. The logs do not isolate those costs. Batches 6 and 7 were already scheduled when token 2 arrived. Request 9 only needed **one** decode step to produce it.

<details>
<summary>How we matched the copy, scheduling and client clocks</summary>

We matched request 9 across the client, GPU 3 scheduler, worker and transfer logs by request key. The top two rows use client receive times. Batch numbers count scheduler calls starting after token 1. The colored intervals use host timestamps. The 4.97 ms copy and 15.2 ms forward pass use GPU events and fall inside those intervals.

The connector checks transfer completion in <code>get_finished()</code>. vLLM 0.30.0 returns the result through <code>update_from_output()</code>. With asynchronous scheduling, <code>step_with_batch_queue()</code> can submit another batch before consuming that result. The trace records the worker check and admission. The order of the scheduler updates between them follows from that code path. The number of intervening batches depends on timing.

</details>

#### Why we use Uniform 512

We chose **Uniform with chunked prefill and a 512-token step budget** because it better protects ongoing replies. We keep Uniform 2,048 as the faster-starting alternative and the equal-budget control.

<details>
<summary>Does the smaller budget also help on the 30-minute Bailian Coder replay?</summary>

With [Dynamic Routing](#23-choose-where-each-request-runs), **P99 TPOT fell from 127.0 to 72.4 ms**. P90 TPOT rose slightly from 26.5 to 27.3 ms, and median TTFT rose by 44 ms. Both settings delivered about 1,277 output tokens per second.

![Uniform 2,048 and 512 under Dynamic Routing, showing both startup cost and later pauses](figures/pd_setup/uniform.png)

</details>

<a id="part-1-find-the-optimal-config"></a>

## Part 2. Find the optimal config

[Recomputation](#21-avoid-prompt-recomputation) · [Transfer](#22-choose-a-transfer-method) · [Routing](#23-choose-where-each-request-runs) · [GPU allocation](#24-allocate-four-gpus) · [Selected configurations](#25-configurations-for-the-main-comparison)

Can Disaggregate keep that advantage under sustained load? We need to move the full prompt cache without interrupting decode, decide where to send each request and choose how many GPUs to give each stage.

| Fixed setting | Value |
|---|---|
| Hardware | Four A100-SXM4 40 GB GPUs connected by NVLink |
| Model | Qwen3-8B in BF16, one full replica per GPU, no tensor parallelism |
| Serving | Four independent vLLM 0.30.0 servers, prefix caching and chunked prefill enabled, 40,960-token context limit, GPU memory utilization setting 0.90 |
| Prefix storage | LMCache 0.5.5 multiprocess server, 256 GiB of host RAM, 256-token chunks |
| Scheduling | 2,048 tokens per step, with a second Uniform setting of 512. This budget covers all requests in the step |

### How to transfer the KV cache

A handoff has three decisions. **What must reach decode?** Every prompt position, including a partial last page. **How should it get there?** We compare host memory and direct GPU copies. **Which GPU should receive it?** We compare two routing policies.

<a id="11-avoid-prompt-recomputation"></a>

#### 2.1 Avoid prompt recomputation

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

<a id="12-choose-a-transfer-method"></a>

#### 2.2 Choose a transfer method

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

<a id="13-choose-where-each-request-runs"></a>

#### 2.3 Choose where each request runs

**Main replay for Part 2.** We kept one in four root sessions from [Qwen Bailian Coder](../pd_jit/traces/bailian_coder_q4_30min.jsonl). The main runs warmed up for ten minutes with 859 requests, then replayed the same 2,866 arrivals from minutes 52–82. The three-way 2P2D routing comparison uses a shorter window, marked below. We reconstructed shared input blocks, preserved parent dependencies and forced reply lengths. A child could send later than scheduled. We followed measured requests through completion, including those finishing after minute 30.

##### Uniform · How the three policies choose a GPU

One decision places the entire request. The selected GPU reads the prompt and generates every output token. Follow [three consecutive turns of session 18376](figures/pd_setup/routing_example.csv) through the three Uniform 512 runs.

![Session Pin keeps all three requests on GPU 2. vLLM Default selects GPUs 1, 2 and 1. Dynamic selects GPUs 3, 3 and 1. The score breakdown shows why Dynamic switches GPUs on the last turn.](figures/pd_setup/uniform_policies.png)

**Session Pin Routing** maps the session ID to one of four GPU endpoints. Every turn returns to GPU 2 in this example. That can preserve the prompt prefix in GPU memory, but the client keeps sending work there even when another GPU is idle.

**vLLM Default** exposes one endpoint. The API process handling the request compares all four replicas using running, waiting and locally outstanding requests. A queue on a GPU with high KV occupancy increases its score. The lowest score wins. This policy checks how full the cache is without estimating how much of the incoming prompt it contains.

**Dynamic Routing** lets our client choose among four endpoints. It estimates the work left after prefix reuse, adds unfinished prompt work and accounts for active requests, queue length and KV pressure. For request 18864, GPU 3 had an estimated **992 reusable tokens** and won. For request 19015, GPU 3 still had the longest matching prefix, but the orange bar shows enough unfinished work to make **GPU 1** the better choice by this rule.

<details>
<summary>vLLM Default · Deployment and worked example</summary>

![A single vLLM endpoint has four API processes. The receiving process scores all four GPUs using engine load and its own unfinished requests. GPU 2 wins the illustrative example.](figures/pd_setup/native_routing.png)

**How to read the example.** GPUs 2 and 3 each have two requests running and one waiting. GPU 3 has a full KV pool, so its queue carries a larger penalty. API 1 sends the request to GPU 2.

We launched vLLM 0.30.0 with <code>--data-parallel-size 4</code>. Four API processes shared one endpoint. The benchmark supplied no GPU rank. The connector recorded the destination after selection.

The [vLLM routing code](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/engine/core_client.py#L1421-L1471) combines the latest engine counts with the receiving API process’s own unfinished requests on each GPU. With four API processes, the score is

`max(running + waiting, 4 × local unfinished) + 6 × waiting × max(0, KV fraction − 0.5)`

The lowest score wins. The API process updates its local counts after dispatch and rotates the starting GPU for the next scan to spread ties. The diagram uses illustrative counts. The replay recorded assignments, not the internal scores.

</details>

<details>
<summary>Dynamic Routing · How the client scores each GPU</summary>

A per-GPU index tracks consecutive matching 16-token blocks. For <em>n</em> input tokens and <em>h</em> estimated matches, the new prompt work is <code>(n − h) × (1 + (n + h) / 65,536)</code>. The client adds the estimated work of prompts still awaiting token 1 and a load penalty.

The load penalty adds 256 per active request, 1,024 per waiting request, 1,024 times the occupied KV fraction and 16,384 times the fraction above 80% occupancy. The client takes the larger of observed and locally tracked usage for both active requests and KV. The lowest [combined score](figures/pd_setup/uniform_scores.csv) wins. The scores rank GPUs in relative units. Eviction and host reuse can make actual cache hits differ from the estimate.

</details>

##### Uniform · Results for all three policies

![Uniform results at 512 and 2,048 tokens per step. Dynamic Routing has the shortest average engine queue time and TTFT at both budgets. vLLM Default has the shortest average total time at 2,048.](figures/pd_setup/uniform_routing_results.png)

**At 512 tokens per step**, mean TTFT fell from 917 ms with Session Pin Routing to 576 ms with vLLM Default and **486 ms with Dynamic Routing**. The last two delivered almost identical P99 TPOT after token 2, at 72.9 and 72.4 ms. The main difference users saw was how soon the reply started.

**At 2,048 tokens per step**, Dynamic Routing again returned token 1 sooner on average, but vLLM Default had the shortest mean time from send to last token, **18.81 s versus 18.94 s**. At either budget, the two delivered within two output tokens/s of each other.

<details>
<summary>What the Uniform comparison controls for</summary>

The [two vLLM Default runs](figures/pd_setup/native_uniform.csv) and [four client-routed Uniform runs](figures/pd_setup/replays.csv) used matching request IDs, input and output lengths, and scheduled arrivals. Each configuration ran once. The number of API endpoints and the actual KV pool sizes differed, so the comparison includes those deployment differences. The step budget was set explicitly in every run. “Default” refers only to routing.

In the two default runs, bundled arrivals hid 51 individual gaps at 512 and 54 at 2,048. Removing the same 92 affected request IDs across the comparison left P99 TPOT at 73.1 and 131.3 ms, respectively. The ordering was unchanged.

</details>

##### Disaggregate · How the three policies choose prefill and decode GPUs

A reply that continues past token 1 needs two placements. **1P3D** has one prefill GPU and three decode GPUs. **2P2D** has two of each. All three policies use asynchronous NVLink to deliver the complete prompt KV before decode starts. The key difference is **when the router commits to a decode GPU**.

![Session Pin chooses both GPUs at arrival. vLLM Default selects a decode GPU after token 1 and checks space there. Dynamic first checks which GPUs can fit the request. The lower panel shows three recorded turns per layout.](figures/pd_setup/routing.png)

**Session Pin Routing** maps the session ID separately into each pool at arrival. If the chosen decode GPU lacks room, the request waits there. Prefill may reuse prior turns. Decode uses a unique cache key per request, so pinning brings no cross-request KV reuse there.

**vLLM Default** runs one vLLM service per pool. Each service uses the built-in load balancer described above. After token 1, the client sends the request to the decode endpoint without specifying a GPU. The connector then checks space on the selected GPU. If the KV does not fit, it retries there. The pool routing is native to vLLM. Our connector handles the capacity check and transfer.

**Dynamic Routing** uses the Uniform scoring rule for prefill when there is a choice. After token 1, it checks capacity across the entire decode pool **before** choosing the least loaded GPU that fits. If none fits, a shared queue lets the request wait for any eligible GPU.

In the [1P3D example](figures/pd_setup/routing_example.csv), all three turns started on GPU 0. Session Pin kept decode on GPU 2. Default chose GPUs 1, 2 and 3. Dynamic chose GPUs 2, 2 and 1.

<details>
<summary>How Dynamic Routing checks decode capacity and ranks eligible GPUs</summary>

The router uses the larger of reported KV use and live reservations. It requires space for the input plus token 1 rounded to 16-token pages, with 8,192 spare slots per GPU plus 384 per live stream including the new one. It records each reservation immediately and refreshes engine counters every 0.5 seconds.

Among eligible GPUs, the score adds the active request count, 1.5 times the engine queue length, 0.5 per request still awaiting its first decode output and 8 times the occupied KV fraction. The lowest score wins. The shared queue admits the oldest request that fits. A smaller request can pass a larger one. The router never uses future output lengths.

</details>

##### Disaggregate · Results for all three policies

Compare policies **within each panel**. The [matched replays](figures/pd_setup/split_routing.csv) cover 30 minutes for 1P3D and five minutes for 2P2D. Section 2.4 compares the two layouts on the same 30-minute window.

![For 1P3D, Dynamic has the lowest P99 first gap and Default has the lowest P99 TPOT. In the five-minute 2P2D replay, all three policies have P99 first gaps above 70 seconds.](figures/pd_setup/split_routing_results.png)

**1P3D · The biggest difference was in the slowest handoffs.** Default and Dynamic had nearly identical median first gaps, 137 and 138 ms. At P99 the first gap was **91.79 s with Session Pin, 2.59 s with Default and 0.96 s with Dynamic**. After token 2, Default had the lowest P99 TPOT, 37.2 ms versus 46.4 ms for Dynamic. Default also finished replies slightly sooner on average, 19.33 versus 19.77 s. Output rates differed by less than 0.3% between these two runs.

**2P2D · All three policies had long waits.** We replayed minutes 62–67 with 472 requests after 189 warm-up requests. Dynamic had the lowest mean TTFT at 1.64 s. Default had the lowest mean first gap at 7.72 s and the lowest P99 TPOT at 42.5 ms. Only 471 replies continued past token 1, so a few long waits strongly influence P99.

<details>
<summary>1P3D · Where the handoff time went</summary>

![Mean queue lengths for each GPU and time from prompt readiness to decode reservation across all three policies. Default averaged 107.3 ms before reservation and Dynamic averaged 52.3 ms.](figures/pd_setup/routing_results.png)

Default waits inside the selected engine. Dynamic can wait outside the engines in a shared queue. To include both, we measured from **prompt KV ready to decode space reserved**. The mean was 4.60 s with Session Pin, 107.3 ms with Default and 52.3 ms with Dynamic. The subsequent NVLink copy averaged 3.61–3.65 ms.

All 29 of Default’s longest first gaps involved a local capacity wait. They averaged 6.32 s, with 6.17 s before reservation. The logs do not establish whether another GPU could have accepted each request immediately.

</details>

<details>
<summary>Deployment differences and the 30-minute 2P2D control</summary>

The two Default deployments used native vLLM placement within each pool. All 2,848 measured 1P3D transfers and 471 measured 2P2D transfers completed with zero prompt recomputation, preemptions or request errors. Default and Dynamic used the same reserve margins, enforced at different stages. Session Pin reserved the declared output cap, which revealed the final length in this replay. API topology and host cache lease settings also differed across deployments. Each configuration ran once per window.

The [30-minute client-routed runs](figures/pd_setup/replays.csv) cover Session Pin and Dynamic on both layouts. In 2P2D, mean TTFT fell from 117.80 to 92.79 s while median TTFT rose from 37.8 to 44.1 s. We have no 30-minute Default result for 2P2D.

</details>

**Our choice for the main comparison is Dynamic Routing.** We prioritize a fast start on Uniform 512 and avoiding long stalls between tokens 1 and 2 on Disaggregate 1P3D. Against Default, Dynamic reduced mean TTFT by **16%** on Uniform 512 and the P99 first gap by **63%** on 1P3D. If pauses after token 2 matter most, Default performed better on 1P3D.

<a id="14-allocate-four-gpus"></a>

### 2.4 Allocate four GPUs

**Why did a second prefill GPU make the first token slower?** On four GPUs, moving from 1P3D to 2P2D took one GPU away from decode. The two remaining decode GPUs could not accept completed prompts fast enough. Prefill had to hold those prompts’ KV, leaving little room to start new requests. Median TTFT rose from **249 ms to 44.14 s**.

![Per-GPU busy time, active KV memory and waiting requests for the two splits](figures/pd_setup/balance.png)

The two prefill GPUs in 2P2D were busy only 16–18% of the time, yet each held about 17.7 GiB of active KV in a pool of roughly 19.4 GiB. A GPU can have idle compute and still lack enough free cache pages for the next prompt.

#### The same workload, side by side

Read across each row. The top bars show scheduled requests per second. Dark blue counts requests where prefill reused at least 256 previously seen prefix tokens. Total demand is identical, while actual reuse differs. The bottom rows show median TTFT, median first gap and Avg TPOT.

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
| P90 TPOT | 29.82 ms | 42.93 ms |
| P99 TPOT | 46.38 ms | 52.19 ms |
| Avg TPOT per reply | 24.75 ms | 282.92 ms |
| Output tokens delivered per second | 1,274 | 1,075 |
| Time to finish outstanding work after minute 30 | 183 s | 624 s |

**We selected 1P3D for this trace.** Two decode GPUs could not keep up with the offered load. The low busy time on prefill suggests a question for later work. Could we use some of that compute for generation while keeping enough space for prompt caches?

<details>
<summary>How to read the workload and GPU timelines</summary>

Each column uses the same 20-second bins and axis ranges. Following [D14](../pd_jit/results/fig_d14_jit_limit.png), the dark segment requires both a prefix seen earlier in replay order, including warm-up, and at least 256 cached input tokens reported by prefill. We counted 1,338 such arrivals for 1P3D and 1,381 for 2P2D. The other arrivals appear in light blue.

The three latency rows use logarithmic scales. We group by scheduled arrival and include late completions. TTFT starts at actual send. The first gap and Avg TPOT require at least two tokens. Each bin averages the replies’ Avg TPOT values, weighting short and long replies equally. A long first gap can raise this average even when later tokens arrive regularly.

In the [replay data](figures/pd_setup/replays.csv), P90 and P99 TPOT use `later_p90_ms` and `later_p99_ms`. Each gap after token 2 counts once. The `tpot_*` columns summarize the distribution of per-reply averages.

GPU busy time measures the fraction of time with a kernel active. Active KV is the vLLM cache pool size multiplied by reported occupancy. The allocated pool can stay large even when few pages are active. The [device table](figures/pd_setup/devices.csv) also records total GPU memory. We sampled the shared queue and retained prompts at one-second midpoints from logged events. A request can appear in both counts. The prefill queue sums the prefill engines. [Timeline data](figures/pd_setup/timeline.csv)

</details>

<a id="15-configurations-for-the-main-comparison"></a>

### 2.5 Configurations for the main comparison

| Setting carried forward | Uniform 512 | Disaggregate 1P3D |
|---|---|---|
| GPU roles | Four mixed replicas | One prefill, three decode |
| Scheduling budget | 512 tokens per step | 2,048 tokens per step |
| Request placement | Dynamic Routing | Dynamic Routing |
| Prompt cache | Stays on the selected GPU | Full asynchronous NVLink transfer |
| Work on the first decode step | Continue locally | Process token 1, recompute zero prompt tokens |

## Part 3. Full workload replay and measurement

**What did a dedicated prefill GPU buy us on Bailian Coder?** The longest streaming pauses became shorter. P99 TPOT fell by **36%** at nearly the same output rate. Users saw the first token sooner, but waited longer for the second token and for the reply to finish.

We replayed minutes 52–82 once per layout after ten minutes of warm-up. Both runs used Dynamic Routing and the same 2,866 scheduled arrivals. The [two setups](#25-configurations-for-the-main-comparison) differ in both GPU assignment and step budget.

![A single row of nine paired bars compares Uniform 512 and Disaggregate 1P3D. Lower is better for all eight time metrics. Higher is better for output rate. Median TTFT falls from 321.6 to 248.6 ms and P99 TPOT from 72.4 to 46.4 ms.](figures/pd_replay/overview.png)

[Enlarge the nine metrics](figures/pd_replay/overview.png)

### 3.1 The same 30 minutes, side by side

Start with **Median first gap** and **P99 TPOT** near the bottom. In every one of the 90 windows, 1P3D had a longer first gap and a shorter P99 pause later in the stream. These windows describe the same two runs.

![The scheduled workload, per-GPU active KV and busy time, prefill queues, client latency and output for Uniform 512 and Disaggregate 1P3D.](figures/pd_replay/main.png)

[Enlarge Uniform 512](figures/pd_replay/uniform.png) · [Enlarge Disaggregate 1P3D](figures/pd_replay/disaggregate.png) · [20-second measurements](figures/pd_replay/replay.csv)

**Where the work went.** All four Uniform GPUs reported 99% busy time. In 1P3D, GPU 0 handled prefill and averaged 40% busy with 0.94 GiB of active KV. GPUs 1–3 stayed at 99% busy and averaged 9.1–10.4 GiB of active KV each. As those GPUs filled up, the fixed split left spare compute on GPU 0 that ongoing replies could not use.

<details>
<summary>How to read the clocks, memory and throughput</summary>

- The top bars count scheduled arrivals. Dark blue marks reuse of at least 256 previously seen prefix tokens. The workloads match, but the caches evolve independently.
- Active KV measures the occupied portion of each GPU’s cache pool. Total GPU memory stayed near 37.5–37.7 GiB. The CSV includes total memory, running requests and queues for each GPU. Busy time measures time with an active kernel. It does not measure the fraction of compute capacity used.
- TTFT starts at actual send. Requests can send late while waiting for a parent. We group TTFT, first gap and Avg TPOT by scheduled arrival and include late completions. We measure time to token 2 directly for each continuing reply before taking the median.
- P90 and P99 use gaps after token 2. The timeline bins gaps by when they end. The overview chart includes all gaps from measured replies through completion. Output rate counts tokens delivered during the 30 minutes, including warm-up requests still running. It measures delivered throughput at this load.
- Both runs finished without errors or preemptions. All 2,848 handoffs in 1P3D transferred the complete prompt KV. The other 18 requests ended at token 1.

</details>

### 3.2 Why do P90 and P99 point in different directions?

![Grouped bars show Uniform has shorter gaps through P90, while 1P3D has shorter gaps at P95 and above.](figures/pd_replay/tails.png)

**Uniform usually advanced faster.** Half its gaps were at most 20.4 ms, compared with 22.8 ms on 1P3D. But between P90 and P99, Uniform rose from 27.3 to 72.4 ms. The [same percentiles](figures/pd_replay/quantiles.csv) on 1P3D rose from 29.8 to 46.4 ms. That pattern fits the [interruption experiment](#one-new-prompt-can-interrupt-eight-replies) where a large new prompt delayed other replies on the same GPU.

**Why Avg TPOT rose by 2.34 ms.** The first gap contributes its duration divided by the number of gaps in that reply. Across replies this contribution rose from 0.14 to 1.48 ms per token. That accounts for about **1.34 ms** of the difference. The remaining **1.00 ms** came from the later gaps.

<a id="33-when-does-the-handoff-become-expensive"></a>

### 3.3 Why can token 2 take seconds on Disaggregate 1P3D?

**Uniform 512** generates both tokens on the same GPU. **Disaggregate 1P3D** returns token 1 from the prefill GPU. Before it can generate token 2, one of the three decode GPUs must have room for the prompt’s KV cache. If none can reserve enough space, the request waits **before the copy starts**.

![The same request on both layouts. Uniform 512 returned token 2 after 605.7 ms. Disaggregate 1P3D returned it after 1,584.3 ms, including a 1,099.5 ms wait for decode memory.](figures/pd_replay/paired_handoff.png)

For [request 27438](figures/pd_replay/paired_handoff.csv), 1P3D delivered token 1 about **297 ms earlier** but token 2 about **979 ms later**. Waiting for space took **1,100 ms**. The NVLink copy took **7.5 ms**.

**How often did this happen?** Of the 2,848 replies that needed a second token on 1P3D, 2,803 found space immediately. Their median first gap was **137 ms**. The other 45 had a median first gap of **1.29 s**. The example above is the middle request in that smaller group.

<details>
<summary>Disaggregate 1P3D only · Where the 45 waits occurred during the replay</summary>

![In Disaggregate 1P3D, 40 of the 45 requests that waited for decode memory were scheduled in the final four minutes. Their first gaps and memory waits rose together.](figures/pd_replay/handoffs.png)

Both colors represent **Disaggregate 1P3D**. Green requests found space immediately. Orange requests waited. Read down the shaded final four minutes. The first gap and the wait for space rise together into seconds, while [every NVLink copy](figures/pd_replay/handoff_times.csv) stays below 13 ms.

</details>

<a id="part-4-when-does-each-layout-work-best"></a>

## Part 4. Explore workload shape for Uniform/Disaggregate

We kept both setups fixed. First we controlled prompt length, reply length and arrival timing with synthetic inputs. Then we changed the replay window and arrival rate on the public trace.

**First to last token time** measures how long a reply takes once it starts. We subtract the arrival time of token 1 from the arrival time of the last token for each reply, then take the median. This includes the first gap and excludes TTFT. A one-token reply takes zero seconds by this measure.

### 4.1 Synthetic workloads

Compare the bottom two rows. Each block in the [first 20 seconds](figures/pd_replay/synthetic_arrivals.csv) represents one scheduled request. Blue means 8,192 input tokens and orange means 512. The two runs have identical prompts, outputs and order. Only the timing changes.

![Mini timelines show 15 requests spread over ten seconds or packed into the first second. 1P3D leads on all four measures with even mixed arrivals. In bursts, Uniform delivers tokens 1 and 2 sooner, while 1P3D has lower P99 TPOT and a shorter first to last token time.](figures/pd_replay/synthetic.png)

**Even arrivals favored 1P3D on all four measures.** Median TTFT fell from 484 to 351 ms and median first to last token time fell from 9.52 to 9.22 s.

**Bursts favored Uniform for startup.** The single prefill GPU had up to 12 requests waiting, compared with at most three per Uniform GPU. Median TTFT reached 2.33 s on 1P3D versus 0.82 s on Uniform. Once replies started, 1P3D took **9.19 s** from first to last token versus **9.81 s** on Uniform. That saving did not offset the initial wait. Measured from send, median time to the last token was 11.58 s on 1P3D and 10.62 s on Uniform.

With long prompts and short replies, 1P3D delivered the first two tokens sooner and reduced P99 TPOT. Uniform took about 57 ms less from first to last token. With short prompts and long replies, the two layouts were within 0.25 s over roughly 14 s. Those two cases change both input and output length, so they cannot isolate either effect alone.

### 4.2 Public trace windows and arrival rates

We replayed two five-minute windows with similar average input demand, around 8,000 tokens/s. Then we scheduled the same 472 requests over 600, 300 and 200 seconds. The [blue timelines](figures/pd_replay/public_arrivals.csv) count scheduled arrivals every 10 seconds on the same axes. The rightmost column shows which layout was faster for each measure.

![Each row shows the scheduled workload, four latency measures and which layout was faster. In both outlined 1.5× runs, Uniform delivered tokens 1 and 2 sooner and had a shorter first to last token time. 1P3D kept P99 TPOT lower.](figures/pd_replay/public.png)

**The two natural windows gave similar results.** 1P3D lowered P99 TPOT by about 30 ms in both, while Uniform delivered token 2 sooner. These two windows provide little evidence that natural variation in burstiness changed the size of that benefit.

**At 1.5× the first-token advantage also disappeared.** Median TTFT was 535 ms on 1P3D and 394 ms on Uniform. We repeated this pair in reverse launch order and saw the same direction. The two outlined rows also showed long waits between tokens 1 and 2. Section 4.3 examines those waits separately because P99 TPOT only covers gaps after token 2.

### 4.3 Why the first gap jumps at 1.5×

**Disaggregate 1P3D can return token 1 before a decode GPU has room for the reply.** Prefill then holds the prompt KV until one of the three decode GPUs can accept it. Existing replies keep streaming while the new user waits for token 2.

![In the first 1.5× replay, available KV space falls. At 146 seconds the first handoff has to wait. The queue grows to 19 requests and some first gaps reach tens of seconds. Both circles mark request 22178.](figures/pd_replay/capacity_timeline.png)

**Follow the dashed line at 146 seconds.** The [first 1.5× replay](figures/pd_replay/capacity_timeline.csv) recorded its first wait for decode space here. In total, **98 of 471** handoffs waited. The median first gap was **158 ms**, but P99 reached **26.2 s**. At 1×, every handoff found room immediately and P99 was **171 ms**.

**The two circles mark the same slow reply.** [Request 22178](figures/pd_replay/capacity_example.csv) spent **26.014 s** waiting for a GPU to accept its KV and **8.51 ms** copying it over NVLink.

![For request 22178 the first gap grew from 165.54 ms at 1× to 26,218.35 ms at 1.5×. Waiting for decode space accounted for 99.2% of the longer gap.](figures/pd_replay/capacity_example.png)

Uniform 512 kept the request on one GPU, so it needed no handoff after token 1. At 1.5× its P99 first gap was **61 ms**. Once token 2 arrived, **1P3D still had the shorter P99 TPOT** at 45.8 ms versus 83.9 ms on Uniform.

<details>
<summary>Technical details · Why none of the three decode GPUs could initially accept request 22178</summary>

The request needed **13,888 KV slots on one GPU**. The [two routing decisions](figures/pd_replay/capacity_decisions.csv) show how much each GPU could allocate while preserving room for ongoing replies to grow.

![GPU 3 initially had 640 slots available after reservations. After 26.014 seconds it had 21,860, enough for the 13,888 slots needed by request 22178.](figures/pd_replay/capacity_decisions.png)

The router subtracts the larger of observed KV use and booked allocations from each GPU's pool. It then reserves 8,192 slots plus 384 per live request, including the incoming one. **Zero available slots** means the routing policy cannot admit the request. Physical memory may still be free. We did not test a smaller reserve.

The queue counts measured requests from their first failed check until GPU assignment. The gap breakdown uses each request's own timestamps. Other work is the first gap minus router time and NVLink copy time.

</details>

[Compare all arrival rates and output throughput](figures/pd_replay/capacity.png). At 0.5× every handoff found room immediately. In the 1.5× repeat, **91 of 471** handoffs waited and the P99 first gap reached **23.9 s**. In both 1.5× runs, both layouts delivered fewer than the requested 1,909 output tokens/s during the 200-second window.

<details>
<summary>Workload controls and measurement limits</summary>

Each synthetic run used 60 warm-up requests in 40 seconds and 270 measured arrivals in 180 seconds. Sessions were independent with no repeated initial blocks. Even arrivals were two-thirds of a second apart. One Uniform launch stopped during warm-up and restarted before measurement.

Public runs retained one in four root sessions and respected parent dependencies. The two natural windows used two minutes of warm-up. The rate sweep scaled both warm-up and measurement time. Except for the 1.5× repeat, each pair ran once. The 1× pair reused the original five-minute replay.

The first 1.5× 1P3D run had bundled token events in two replies, leaving 16 individual gaps unobserved. We did not interpolate. Excluding those two requests from both runs gave P99 TPOT of 84.1 ms for Uniform and 45.9 ms for 1P3D. The repeat had no bundled events.

</details>

### What we would choose on these four GPUs

- **Disaggregate 1P3D** when long prompts arrive steadily and avoiding large pauses during generation matters most. Check that the decode pool can admit incoming requests.
- **Uniform 512** when prompt bursts, long generations or high arrival rates make early token delivery and completion time more important. It lets every GPU help with either stage.

The open question is whether idle prefill capacity can help decode during overload while preserving the reduction in long pauses. These experiments show where that might help. They do not test a dynamic GPU split.

---

[Results from all 22 runs in Parts 3–4](figures/pd_replay/runs.csv) · [Main replay data](figures/pd_replay/replay.csv) · [Workload extraction](figures/pd_replay/extract.py)

To redraw the figures on CPU, run the [Parts 1–2 plotting script](figures/pd_setup/render.py) and the [Parts 3–4 plotting script](figures/pd_replay/plots.py) with Python, NumPy and Matplotlib. Both use the included CSVs. Rebuilding the CSVs also requires the original experiment logs.
