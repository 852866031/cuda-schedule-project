# Just-enough decode GPU memory with just-in-time KV loading: validation plan

Written on Dec 6 2026, before anything was installed, run or measured on the target machine.
Every value marked "to set" is decided on that machine from its own measurements.

Machine: 4 × A100 40 GB with NVLink, 334 GB host RAM.

## Question (Jiaxuan, Dec 6 2026)

With one prefill engine and three decode engines: when the prefill engine receives a request, the decode
engine starts loading that session's KV cache, so that decode holds only the GPU memory it needs
("just enough"), loaded when it is needed ("just in time"). Does this perform as well as letting vLLM
manage its own GPU memory with most of the card?

**Prediction (Jiaxuan, Dec 6 2026):** the two perform about the same.

Added by Jiaxuan on Dec 6 2026 (evening, before any comparison run): by the behaviour asked for, when the
just-in-time arm starts to queue, the baseline should start to queue as well, so in theory the two perform
the same. What to check: the arrival rate at which decode starts to queue is the same in A and in C.

Added by Jiaxuan on Dec 6 2026 (night, after D8): the state in which the prefill engine is blocked (decode
queues, prefill's blocks are not pulled, prefill stops) is not considered. No arm is run or compared in it.

Scope:
- "The session's KV cache" means the KV of the session's **earlier turns**, which sits in host RAM between turns.
- The KV of the new turn is computed by the prefill engine and has to reach decode in every arm, the baseline
  included. It is not what is compared here.
- Start with one prefill engine and one decode engine (1P1D).

## Arms

| arm | decode's GPU memory | when the earlier turns' KV starts loading |
|---|---|---|
| A, baseline | most of the card, managed by vLLM | vLLM's default |
| B | just enough | when the request reaches the decode engine |
| C | just enough | when the request reaches the prefill engine |

- A and C are the comparison Jiaxuan asked for.
- B was proposed by Claude and confirmed by Jiaxuan on Dec 6 2026. It differs from C in one thing only (when
  the load starts), so it says whether the early load is what makes C work.

### The baseline (agreed Dec 6 2026): no early load, but optimised

Arm A is "B with more GPU memory": the same loading path and the same moment of loading, only the memory
differs. So A → B changes the memory only, and B → C changes the moment of loading only.

1. Default mode (CUDA graphs); most of the card as a fixed KV pool.
2. Prefix cache on: the earlier turns of recently used sessions stay in GPU memory, and a hit needs no load.
3. Host-RAM tier on: earlier turns that were pushed out of GPU memory are loaded from host RAM, not
   recomputed. The load starts when the request reaches the decode engine.
4. The new turn's KV comes from the prefill engine by the fastest path available.
5. Known slow spots are fixed first if the installed version still has them. One seen in an earlier study on
   another machine and an older vLLM: the save of KV to host RAM was synchronous in front of the first token.

A runs under kvcached with a fixed high limit, so that A and B differ in the memory only. For each load, one
more run with stock vLLM (no kvcached) checks that kvcached itself costs nothing on this machine and model.

kvcached keeps the KV of finished requests in GPU memory as a prefix cache, up to
`KVCACHED_MAX_CACHED_TOKENS` tokens (default 16,000; `0` frees it when the request ends; `-1` no cap, the
cache fills whatever the limit allows). A needs `-1`, otherwise its prefix cache is capped at 16,000 tokens and
it is not "most of the card". What B and C should use is to set.

To be settled by step 0, because it decides what the optimised baseline is: without an early load, which
source of the earlier turns is faster — decode's own host RAM, or the prefill engine sending them over NVLink
together with the new turn. The baseline uses the faster one.

### Model

Qwen3-14B (Jiaxuan, Dec 6 2026). Estimate in bf16, **not measured on the A100**: weights about 27.5 GiB
(14.8 billion parameters × 2 bytes), runtime about 2 GiB, so about 10 GiB of a 40 GB card is left for KV. KV
per token is 0.156 MiB (2 × 40 layers × 8 KV heads × 128 × 2 bytes), so about 65 thousand tokens. The model's
context is 40,960 tokens (`max_position_embeddings`), which is 6.25 GiB of KV for one request.

What this means for the constructed load: the baseline's advantage is the prefix cache in GPU memory. With
about 10 GiB, the length of the earlier turns and the number of sessions must be chosen so that a part of the
baseline's requests does hit that cache; otherwise A and B behave the same and the comparison shows nothing.
Report the baseline's hit rate.

## What is measured

- TTFT: request sent to first output token.
- TPOT with the queue wait in it: request sent to last token, divided by output tokens.
- The gap from the end of prefill to decode's first token.
- GPU memory held by decode over time: the KV limit and the KV in use.
- Failures and preemptions.

## Step 0: measure, no comparison yet

1. What the installed vLLM offers for moving KV from the prefill engine to the decode engine, and for loading a
   prefix before its request arrives. Read the documentation of the installed version.
2. Whether kvcached works together with that transfer path. Known from another machine and to be checked
   here: kvcached's pages cannot be exported to another process, which broke LMCache's multiprocess mode;
   the mode in which the engine moves the KV itself worked on kvcached main of 2026-11-04.
3. Three times, to see whether prefill gives enough lead:
   - how long prefill of a new turn takes;
   - how long from raising decode's KV limit until the memory can be used;
   - how long loading one GiB of KV from host RAM takes.
4. What "just enough" is on this machine: KV per request, decode's memory without KV, and the arrival rate at
   which decode starts to queue.
5. Size of the host-RAM KV tiers, from the 334 GB.

How the early load is triggered is to set after items 1 and 2. One way that needs no engine change: when the
router forwards a request to prefill, it also sends decode a request holding only the earlier turns with
`max_tokens=1`.

## Order

1. 1P1D, constructed load only: arms A, B, C. This is the validation (Jiaxuan, Dec 6 2026, evening: 1P1D is
   for validation only; no public trace on 1P1D).
2. 1P3D. Exploration: how to use three decode engines best. Options to compare, none chosen:
   each engine with its own host-RAM tier and sessions routed to a fixed engine; or one host-RAM store
   shared by the three. The public trace (AgentX at first; the Qwen-Bailian coder trace since Dec 8, see
   Loads) is run here and only here.

## Loads

- **Constructed**, first. Requirements: sessions of several turns (earlier turns + a new turn), arrival rate
  changing in phases from well below to at the rate where decode starts to queue, fixed seed. Values to set
  from step 0.
  **Set (Jiaxuan, Dec 6 2026, night, from the figure `results/fig_trace.png`), for 1P1D with the Qwen3-8B:**
  a session is 6 turns; the prompts are 4,096, 4,864, 5,632, 6,400, 7,168 and 7,936 tokens (each is
  everything before plus 512 new tokens; the first is 4,096 new tokens); 256 output tokens per turn; 5 s
  think between turns. New sessions arrive by a Poisson process at 0.17, 0.33, 0.43 and 0.50 per second for
  120 s each (8 minutes of arrivals; 1.0, 2.0, 2.6 and 3.0 requests/s once sessions overlap fully), seed 0,
  the same in every arm:
  `loadgen.py --phases "0.17:120,0.33:120,0.43:120,0.50:120" --turns 6 --first 4096 --new 512 --out 256
  --think 5 --seed 0`. The top step is at the rate where decode started to queue in D8 (3.2 requests/s sent).
- **Length** (Jiaxuan, Dec 6 2026): keep a trace short, start with 8 minutes. The aim is to finish the
  validation, not to run long traces.
- **Public production trace: the Qwen-Bailian coder trace** (Jiaxuan, Dec 8 2026; this replaces AgentX,
  whose entry below is kept for the record), on 1P3D only.
  - What it is, checked on the data (`alibaba-edu/qwen-bailian-usagetraces-anon`, Apache-2.0, downloaded
    Dec 8 2026 to `third_party/qwen_bailian_traces/`, not in git): requests as a serving cluster received
    them over 120 minutes, with a common clock. Per request: chat id and parent chat id (so sessions and
    turns), arrival time, input and output length in tokens, and the ids of the prompt's 16-token blocks (so
    which prefix was seen before). No request end times. The coder file has 43,011 requests (5.97 per
    second), 26,406 sessions, 54 % of the requests in sessions of more than one request; input tokens p50
    4,540, p90 12,776, max 25,777; output tokens p50 469, p90 1,789; 66.5 % of the input tokens are a prefix
    seen before; time between a session's turns p50 118 s, p90 942 s.
  - Why this one: it is recorded on the server side and has sessions; every prompt fits the 40,960-token
    context unscaled. AgentX is recorded on the client side (one file per session, no common clock) and
    only 13.9 % of its requests fit (input p50 142,016 tokens).
  - Scaling (Jiaxuan, Dec 8): the rate, not the sizes. Keep the sessions whose root chat id is 0 modulo 4,
    all their requests unchanged. 30 minutes: trace minutes 52-82, chosen by `scripts/bailian_window.py`
    as the 30-minute window closest to the trace's own averages after minute 30 (the first 30 minutes
    under-count later turns). File `traces/bailian_coder_q4_30min.jsonl`; first use in D14.
  - BurstGPT v2.0, checked on the data the same day: only the third file has a session id, on 4.7 % of its
    rows, and there are no prefix ids. Not used. (The Dec 6 note below, "no session identifier", was from
    documentation and is not exact.)
- **Replaced on Dec 8 2026 by the entry above. Public production trace: AgentX, scaled down** (Jiaxuan,
  Dec 6 2026), on 1P3D only, after the constructed load is done.
  BurstGPT is not used (it was considered and dropped the same day; AIPerf's documentation describes it as
  one row per independent request with no session identifier).
  - What AgentX is, from a web search on Dec 6 2026, not checked against the data itself: a benchmark by
    SemiAnalysis (InferenceX), replayed with NVIDIA's AIPerf. Traces of Claude Code sessions with the text
    removed: per request the token counts, which KV blocks are reused, timestamps, subagents. So it has real
    sessions and real reuse of earlier turns, which is what this validation needs.
  - Why it has to be scaled: reported median 142 thousand input tokens and 444 output tokens per request,
    against a 40,960-token context and about 65 thousand tokens of KV room here.
  - How: lower the prompt sizes and the sizes of the reused (cached) parts in proportion, so that the share of
    a request that is earlier turns stays what it is in the trace. To set on the machine: the factor (from the
    largest request that must fit), whether output lengths and the times between requests are scaled too, and
    whether AIPerf can replay a scaled trace or the trace has to be rewritten first. The report says what was
    scaled and by how much.
  - Sources: https://inferencex.semianalysis.com/agentx ,
    https://docs.nvidia.com/aiperf/benchmark-modes/semi-analysis-agent-x-how-the-benchmark-works-faq ,
    https://vllm.ai/blog/2026-09-08-vllm-agentx (vLLM's own tuning for this benchmark; relevant to what an
    optimised baseline is).

## Decision log

(entries are added as steps are run: prediction first, outcome under it)

### D0. Environment (Dec 6 2026, no GPU used)

- `pd_jit/.venv` (Python 3.12), built by `scripts/setup_env.sh`: vLLM 0.30.0, torch 2.13.0, kvcached built
  from upstream main `f47abcc` (2026-12-05), NIXL 1.4.1.
- Why vLLM 0.30.0 and not the newest release 0.34.0 (2026-11-16): kvcached main patches vLLM only below 0.31
  (`kvcached/integration/vllm/patches.py`, `VLLM_ALL_RANGE = ">=0.17.0,<0.31.0.dev0"`; its page pinning for
  the host-RAM tier, `offload_pins.py`, covers `>=0.29.0,<0.31.0`). All three arms run under kvcached, so the
  engine version is the newest one kvcached supports.
- NIXL 1.4.1 is the version vLLM 0.30.0 pins in `requirements/kv_connectors.txt`.
- Qwen3-14B downloaded: 8 safetensors files, 27.5 GiB; config has 40 layers, 8 KV heads, head size 128,
  bf16, `max_position_embeddings` 40,960 — the values the estimate in "Model" assumed.
- Machine as found: 4 × A100-SXM4-40GB (40,960 MiB each), all idle; NVLink NV12 between every pair; driver
  620.70.06; host RAM 334 GiB total, 327 GiB available, no swap; `/dev/shm` capped at 168 GiB; `ulimit -l`
  8 MiB.

### D1. Stock vLLM, one engine: memory without KV and KV per token

Run: stock vLLM 0.30.0 (no kvcached, no connector), Qwen3-14B bf16 on GPU 1, default
`--gpu-memory-utilization` (0.92 in this version), `--max-model-len 40960`.

**Prediction (Claude, Dec 6 2026, before the run):** KV per token is exactly 163,840 bytes (0.156 MiB).
Memory without KV (weights + runtime + CUDA graphs) is 29–30 GiB. At 0.92 of the card (36.8 GiB) that leaves
about 7 GiB of KV, about 46 thousand tokens — less than the plan's "about 10 GiB", which needs about 0.98
of the card.

**D1 outcome (Dec 6 2026, 20:55–21:05, log `logs/s1_stock.log`, `results/d1_stock_prefill.json`):** prediction held.
- KV per token: 6.57 GiB for 43,072 tokens = 163.8 KB per token, i.e. the 163,840 bytes of the estimate
  (blocks of 16 tokens, 2.5 MiB each).
- The engine's own figures: weights 27.52 GiB, CUDA graphs 0.44 GiB, KV pool 6.57 GiB at the default 0.92.
- GPU memory used on the card (NVML): 35.87 GiB idle, 36.24 GiB at the peak of a probe with uncached prompts
  up to 32,768 tokens. So memory without KV is 29.30 GiB idle and 29.67 GiB at that peak, of a 40.00 GiB
  card. What is left for KV if the whole card were used is 10.3 GiB (about 67 thousand tokens); how much of
  that kvcached will actually map is measured in D3.
- Prefill time of an uncached prompt, one request at a time, `max_tokens=1`, median of 5 (stock engine,
  CUDA graphs, FlashAttention 2, Model Runner V2):

  | prompt tokens | median | tokens/s |
  |---|---|---|
  | 256 | 48 ms | 5,400 |
  | 1,024 | 130 ms | 7,900 |
  | 4,096 | 501 ms | 8,200 |
  | 16,384 | 2.44 s | 6,700 |
  | 32,768 | 6.08 s | 5,400 |

  Min and max of the 5 repetitions are within 3 % of the median at 1,024 tokens and above.

### D2. What vLLM 0.30.0 and kvcached main offer (step 0 items 1 and 2, from reading; nothing run)

Sources: the installed packages and vLLM's v0.30.0 docs (`docs/features/nixl_connector_usage.md`,
`kv_offloading_usage.md`, `docs/design/nixl_kv_push_connector.md`), kvcached `f47abcc`.

Moving the new turn's KV from prefill to decode — three paths:
1. **NIXL pull** (`NixlConnector`): decode reads prefill's GPU blocks, GPU to GPU. The decode request needs the
   block ids from the prefill response, so decode sees the request only after prefill has finished.
2. **NIXL push** (`NixlPushConnector`): the router sends the request to prefill and decode at the same time;
   decode allocates its blocks and registers them, prefill writes into them when it finishes.
3. **Host-RAM tier with a peer tier** (`OffloadingConnector`, `TieringOffloadingSpec`, secondary tier `p2p`):
   prefill's host-RAM tier to decode's host-RAM tier over NIXL, then host RAM to GPU as an ordinary tier hit.
   Lookup is per chunk and tries decode's own host-RAM tier first.

Earlier turns:
- With NIXL, decode asks prefill only for the tokens its own GPU prefix cache does not hold.
- A host-RAM tier (`OffloadingConnector`; `--kv-offloading-size`) cannot be combined with NIXL for one request:
  `MultiConnector` lets exactly one connector load a request (the first that reports a hit), and
  `--kv-offloading-size` overwrites a NIXL connector. So "earlier turns from decode's host RAM + new turn
  from prefill" exists only on path 3.
- NIXL pull has a mode (`bidirectional_kv_xfer`) in which decode keeps a finished turn's blocks for 480 s and
  the next turn's prefill pulls them back, so prefill computes only the new turn.
- The host-RAM tier is a file in `/dev/shm`, populated and page-locked (`cudaHostRegister`) in full at start-up.
  Stores are asynchronous; by default only prompt tokens are stored, not generated ones
  (`offload_prompt_only`).

Loading a prefix before its request arrives: no API for it. A request with `max_tokens=1` loads the prefix;
its blocks then stay in the GPU prefix cache until memory pressure evicts them (they are not held).

kvcached on vLLM 0.30.0:
- Model Runner V2 only. The limit can be lowered and raised live but never above the KV capacity fixed at
  start-up. A raise is bookkeeping; pages are mapped when blocks are allocated.
- `OffloadingConnector` as the only connector is supported, with page pinning for stores and loads.
  `MultiConnector` is refused at start-up.
- NIXL is "under validation" in kvcached's docs, needs `KVCACHED_CONTIGUOUS_LAYOUT=false`, and no test in the
  repository runs NIXL on vLLM 0.30.
- Idle prefix cache is capped by `KVCACHED_MAX_CACHED_TOKENS` (default 16,000; changeable live).

### D3. Stock prefill engine + stock decode engine on each of the three paths

Run: GPU 0 prefill, GPU 1 decode, no kvcached, default settings, one request at a time, prompts of
1,024 / 4,096 / 16,384 / 32,768 uncached tokens (0.16 / 0.63 / 2.5 / 5.0 GiB of KV), decode generates 16 tokens.

**Prediction (Claude, Dec 6 2026, before the run):**
- All three paths work between two stock engines on this machine.
- NIXL pull and push move GPU memory directly between the two processes (UCX `cuda_ipc`), faster than
  0.2 s per GiB. Push does not move the data sooner than pull; it only lets decode know the request earlier.
- Path 3 is slower per GiB (GPU to host RAM on prefill, host to host, host RAM to GPU on decode): 0.3–0.6 s
  per GiB, and loading from decode's own host-RAM tier alone is about 0.1 s per GiB.
- In every path the gap from the end of prefill to decode's first token is below 10 % of the prefill time at
  4,096 tokens and above.

**D3 outcome (Dec 6 2026, 21:03–21:20; `results/d3_*_stock*.json`, logs `logs/p0.log`, `logs/d0.log`):**
all three paths work between two stock engines. Median of 3, one request at a time. "Gap" = from prefill's
response to decode's first token.

| prompt tokens (KV) | prefill | gap, NIXL pull | gap, NIXL push | gap, host-RAM tier + peer tier |
|---|---|---|---|---|
| 1,024 (0.16 GiB) | 0.13 s | 39 ms | 37 ms | 107 ms |
| 4,096 (0.62 GiB) | 0.50 s | 48 ms | 40 ms | 276 ms |
| 16,384 (2.5 GiB) | 2.4 s | 138 ms | 51 ms | 935 ms |
| 32,768 (5.0 GiB) | 6.0 s | 251 ms | 99–376 ms (3 runs) | 1,819 ms |

- NIXL moves GPU memory to GPU memory: its own log reports 14–91 GB/s per transfer; 5 GiB takes 0.19–0.33 s,
  most of it submitting 41–82 thousand descriptors. About 0.05 s per GiB. Prediction (< 0.2 s per GiB) held.
- Host-RAM tier + peer tier: about 0.36 s per GiB plus about 50 ms. Prediction (0.3–0.6 s per GiB) held.
- Decode reloading a prompt from its own host-RAM tier (`scripts/t_hosttier.py`: the prompt is served once,
  two 32,768-token fillers push it out of GPU memory, then it is sent to decode alone): 16,384 tokens
  (2.5 GiB) give a first token after 0.29 s, against 0.07 s when the prompt is still in GPU memory. So about
  0.09 s per GiB. Prediction (about 0.1 s per GiB) held. This also shows that what decode fetched from prefill
  stays in decode's host-RAM tier.
- Prediction "gap below 10 % of prefill at 4,096 tokens and above": held for NIXL (4–10 %), **wrong for the
  host-RAM path** (30–55 %).
- **Slow spot found in NIXL push (vLLM 0.30.0):** after a successful push the prefill engine does not free the
  request's blocks; it holds them until the 30 s lease runs out (log: "Releasing expired KV blocks ...
  retrieved by 0 remote worker(s)"). With a 6.57 GiB pool the next large prefills waited for memory: 23 s for
  one 16,384-token prompt, 9.6 / 34 / 34 s for the 32,768-token ones (uncached prefill: 6.0 s). Cause, from
  the code: `nixl/push_worker.py:810-814` reports a push as done only if the request is in
  `_recving_metadata`, which is filled only on the receiving side (`:187`), so on the prefill engine no push
  is ever reported done. Pull is not affected.
- Seen in passing, not explained: with `OffloadingConnector` the engine sized its KV pool at 7.8 GiB (51,088
  tokens), against 6.57 GiB (43,072 tokens) for the stock engine at the same 0.92.

### D4. The same three paths with the decode engine under kvcached (step 0 item 2)

Run: prefill stock, decode under kvcached (main `f47abcc`), otherwise as D3. `KVCACHED_CONTIGUOUS_LAYOUT=false`
for the two NIXL paths, as kvcached requires.

**Prediction (Claude, Dec 6 2026, before the run):**
- Host-RAM path: works; same times as D3 within 20 % (kvcached supports `OffloadingConnector` and pins the
  pages of its copies).
- NIXL pull: decode reads prefill's memory into its own. kvcached's pages cannot be exported, but in pull
  only prefill's memory has to be. Uncertain; more likely than not (60 %) it fails when decode registers its
  KV memory with NIXL, or the two engines refuse each other over the KV layout.
- NIXL push: prefill writes into decode's memory, which needs decode's pages to be reachable from another
  process. Fails.


**D4 soak, prediction (Claude, Dec 6 2026, before the run):** host-RAM path, decode under kvcached, 6 sessions
at a time for 5 minutes (first prompt 6,000 tokens, +512 per turn, 128 output tokens, 8 turns, 2 s between
turns; sessions together need more KV than decode's 7.35 GiB, so prefixes are evicted and reloaded from host
RAM). No request fails, the engine stays up, no Xid in the kernel log.

**D4 soak, outcome (21:21–21:33; `results/d4_soak_p2p_kvcached.jsonl`, control `results/d4_soak_p2p_stock.jsonl`):**
253 requests, none failed, engine up, no Xid — prediction held on those points. Not predicted: 5 of the 253
requests waited 30 s between prefill's response and the first token (decode log: "P2PSession ... timed out,
sending abort"; 30 s is the peer tier's load timeout). The control with a stock decode engine, same load and
seed, shows the same thing (7 of 262), so it comes from the peer tier of vLLM 0.30.0, not from kvcached. All
slow requests are turn 3 or later, where prefill has most of the prompt in its own GPU cache.

**D4 soak with larger tiers, prediction (Claude, before the run):** the timeouts happen when prefill's 16 GiB
host-RAM tier has already evicted chunks that decode asks it for (the soak writes about 50 GiB of prompt KV
in total). With 64 GiB tiers on both engines (stock decode, same load and seed) nothing is evicted and no
request waits 30 s; p99 of the gap is below 2 s.

**Outcome (21:35–21:43, `results/d4_soak_p2p_stock_tier64.jsonl`): prediction wrong.** With 64 GiB tiers the
result is the same to the request: 7 slow requests, 33 timeout lines, p99 of the gap 33 s. Tier eviction is
not the cause.

**Cause, from the code (`vllm/v1/kv_offload/tiering/p2p/session/server.py`):** on this path prefill serves
decode only the chunks it stored during that same request; a chunk decode asks for that prefill did not
newly store is parked until the 30 s load timeout. Decode asks for such a chunk in this case: the tokens it
generated in turn k are never written to its own host-RAM tier (`offload_prompt_only` defaults to true), they
sit only in its GPU cache. Once that session has been evicted from decode's GPU memory, a later turn finds
the earlier prompt chunks in decode's host RAM but not the generated ones, asks prefill for them, and prefill
— which computed and stored them one turn earlier — does not supply them again.

**Prediction for the fix (Claude, before the run):** `"offload_prompt_only": false` on the decode engine
(so decode stores the tokens it generates too), everything else as the last run (stock decode, 64 GiB tiers,
same load and seed): no request waits 30 s; p99 of the gap below 2 s.

**Outcome (21:45–21:53, `results/d4_soak_p2p_stock_tier64_storegen.jsonl`): prediction held.** 292 requests,
none failed, no timeout line; gap p50 0.29 s, p99 1.52 s, max 2.58 s (before the fix: p99 33 s). TPOT with
queue wait p50 31 ms, p99 46 ms (before: p99 289 ms). From here on the decode engine runs with
`"offload_prompt_only": false`.

**Same soak with decode under kvcached, prediction (Claude, before the run):** kvcached with
`KVCACHED_MAX_CACHED_TOKENS=-1`, everything else unchanged. No failure, no timeout, no Xid; gap and TPOT
percentiles within 15 % of the stock run above.

**Outcome (21:55–22:03, `results/d4_soak_p2p_kvcached_tier64_storegen.jsonl`): prediction held.** 288
requests, none failed, no timeout, no Xid. Against the stock run: gap p50 275 vs 294 ms, p99 0.99 vs 1.52 s;
TPOT with queue wait p50 32.0 vs 31.4 ms, p99 48.8 vs 45.6 ms (+7 %).

**D4 outcome for the two NIXL paths (21:59–22:14; `results/d4_pull_kvcached.json`, `results/d4_push_kvcached.json`):**
- First attempt failed at the first request: prefill (stock NIXL) uses layout LBHNC, decode under kvcached
  can only use LBNHC, and the handshake refuses the pair. With `VLLM_KV_CACHE_LAYOUT=LBNHC` on the prefill
  engine both use LBNHC and it works.
- **NIXL pull with decode under kvcached works** — the prediction (60 % that it fails) was wrong. Gap 48 /
  86 / 292 / 348 ms at 0.16 / 0.62 / 2.5 / 5.0 GiB (stock decode in D3: 39 / 48 / 138 / 251 ms); NIXL reports
  14–27 GB/s. No Xid. Not soaked.
- **NIXL push with decode under kvcached runs but is unusable:** prefill writes into decode's memory at
  about 0.3 GB/s (stock: 14–91 GB/s); gap 0.75 / 2.1 / 8.6 s at 0.16 / 0.62 / 2.5 GiB. The prediction said
  "fails"; it does not fail, it falls back to a slow copy, as expected from kvcached's pages not being
  reachable from another process.
- Side effect seen: after the failed first attempt, 8 GiB stayed allocated on GPU 0 with no process on it
  until the decode engine was stopped too (decode had prefill's KV memory open). Restart both engines
  together.

**Step 0 item 2, summary.** With decode under kvcached:

| path | works | gap at 2.5 GiB | host-RAM tier on decode |
|---|---|---|---|
| host-RAM tier + peer tier | yes, soaked 5 min | 0.94 s | yes |
| NIXL pull | yes (same layout on both engines), not soaked | 0.29 s | no — cannot be combined |
| NIXL push | too slow (0.3 GB/s) | 8.6 s | no |

The question of this plan needs the earlier turns in host RAM on the decode side, so the arms run on the
host-RAM tier + peer tier path, with `"offload_prompt_only": false` on decode. The price: the new turn's KV
goes through host RAM on both engines (0.36 s per GiB) and not GPU to GPU (0.05–0.12 s per GiB); for a new
turn of 512 tokens (0.08 GiB) that is about 80 ms against about 40 ms. It is the same in all three arms.

### D5. The three times (step 0 item 3) and what "just enough" costs

Setup: host-RAM path; prefill stock; decode under kvcached with `--kv-cache-memory-bytes 8G` (kvcached's own
choice varied between 7.35 and 8.57 GiB from one start to the next) and `KVCACHED_MAX_CACHED_TOKENS=-1`;
32 GiB tiers. One request at a time, 5 repetitions.

**Predictions (Claude, Dec 6 2026, before the runs):**
- (a) Prefill of a new turn on top of earlier turns that prefill has in GPU memory: 512 new tokens take about
  90 ms on 8,192 earlier tokens and about 150 ms on 32,768; 4,096 new tokens on 32,768 take about 1.1 s.
- (c) Loading earlier turns from decode's host RAM, pages already mapped: about 0.06 s + 0.09 s per GiB to the
  first token (1 GiB 0.15 s, 6 GiB 0.6 s).
- (b) kvcached notices a raised limit within 0.2 s. The larger cost is mapping pages when blocks are
  allocated: about 0.2 s per GiB, paid by every request in a just-enough arm and not by the baseline, whose
  pages stay mapped.
- Lead: for a session with long earlier turns and a short new turn, prefill is shorter than load + mapping
  (512 new tokens on 16,384 earlier: prefill about 0.1 s, load + mapping about 0.8 s), so starting the load
  when the request reaches prefill does not hide all of it; it hides it only when the new turn is long
  relative to the earlier turns.

**D5 outcome (22:17–22:30; `results/d5_times_a_c.json`, `results/d5_times_m_r.json`).** Decode's KV pool was
52,416 tokens (8 GiB). Median of 5; min and max within 2 % of the median unless noted.

(a) Prefill of a new turn on top of earlier turns held in prefill's GPU memory:

| new tokens | on 8,192 earlier | on 32,768 earlier |
|---|---|---|
| 256 | 73 ms | 147 ms |
| 512 | 116 ms | 217 ms |
| 1,024 | 185 ms | 337 ms |
| 2,048 | 335 ms | 598 ms |
| 4,096 | 667 ms | 1,150 ms |

Predicted 90 ms / 150 ms for 512 new tokens and 1.1 s for 4,096 on 32,768: the first two are 30–45 % too low,
the last is right.

(c) Decode loads earlier turns from its own host RAM (send to first token, 1 output token, pages mapped):
1.0 GiB 137 ms, 2.0 GiB 239 ms, 4.0 GiB 444 ms, 6.0 GiB 648 ms — a fixed 34 ms plus 0.102 s per GiB. The copy
itself, by the engine's counter, is 0.087 s per GiB (11.5 GiB/s). Prediction (0.06 s + 0.09 s per GiB) held.

(b) Raising the limit and using the memory:
- Same reloads with kvcached's idle prefix cache set to 0, so the pages are unmapped between requests and
  mapped again by the next one (idle engine: 0.86 GiB of spare pages mapped, GPU 1 at 29.88 GiB in use):
  140 / 245 / 455 / 663 ms. Mapping therefore costs 3–15 ms, about 2.5 ms per GiB. **Prediction (0.2 s per
  GiB) wrong by about 80 times.**
- Limit lowered to 1 GiB, then raised to 8 GiB with the engine idle and a 2 GiB request sent 10 ms later:
  252 ms to the first token (max of 5: 324 ms), against 245 ms with no limit change. The call that raises the
  limit takes 0.3 ms.
- A 2 GiB request sent under a 1 GiB limit waits (5 of 5 had not finished after 2 s); after the raise the
  first token comes 254 ms later (max 289 ms). So a waiting request starts about 10 ms after the raise.
  Prediction (within 0.2 s) held.

**Does prefill give enough lead?** Loading the earlier turns takes 0.034 s + 0.102 s per GiB; the memory is
usable about 10 ms after the limit is raised.

| earlier turns | load from host RAM | prefill of 512 new tokens | prefill of 4,096 new tokens |
|---|---|---|---|
| 8,192 tokens (1.25 GiB) | 0.16 s | 0.12 s | 0.67 s |
| 32,768 tokens (5.0 GiB) | 0.54 s | 0.22 s | 1.15 s |

A long new turn hides the whole load. A 512-token new turn hides about 70 % of it on 8,192 earlier tokens and
about 40 % on 32,768. After prefill ends the new turn's own KV still has to reach decode (about 50 ms +
0.36 s per GiB on this path, D3), and the load can go on during that time too. The prediction about the lead
was right in direction; its numbers were too pessimistic (it assumed 0.8 s of load + mapping for 16,384
earlier tokens; measured about 0.29 s).

Decode's memory without KV under kvcached: GPU 1 shows 29.88 GiB in use with no KV held, of which 0.86 GiB
are kvcached's spare pages, so 29.0 GiB (stock engine in D1: 29.3 GiB idle, 29.7 GiB at the peak of a long
prefill).

### D6. Arrival rate at which decode starts to queue (step 0 item 4)

Request shape used here (provisional, proposed for the constructed load, to be confirmed by Jiaxuan):
a session has 6 turns; first prompt 4,096 tokens, each later new turn 512 tokens, 256 output tokens per turn,
5 s between a turn's end and the next turn. Prompts grow from 4,096 to 7,936 tokens (0.63 to 1.2 GiB of KV).
Setup as D5 (decode under kvcached, 8 GiB pool, idle prefix cache unlimited — the baseline's settings).
Sessions arrive by a Poisson process at 0.10, 0.15, 0.20, 0.25 per second, 120 s each (0.6 to 1.5
requests/s), seed 0.

**Prediction (Claude, Dec 6 2026, before the run):** decode starts to queue at about 1 request/s (between
0.8 and 1.2). What fills first is KV memory, not compute: requests wait once the KV of the requests being
decoded reaches the 8 GiB pool, about 8 requests at a time. TPOT without queue wait stays below 45 ms up to
that point.

**D6 outcome (22:31–22:42; `results/d6_queue.jsonl`, `results/d6_queue_sampler.csv`, table by
`scripts/windows.py`): prediction held.** 442 requests, 1 failed (connection closed by the server at
t = 471 s, during the overload). Requests sent per second varied inside each phase (Poisson arrivals and the
session structure), so the reading is by 30 s window:

| requests/s in the window | running on decode | waiting (mean) | TTFT p50 | TPOT with queue wait p50 | decode time per token |
|---|---|---|---|---|---|
| 0.4–0.8 (11 windows) | 3.0–5.4 | 0.1–0.3 | 0.4–0.7 s | 28–32 ms | 26–30 ms |
| 0.9 | 6.4 | 0.7 | 1.0 s | 35 ms | 32 ms |
| 1.0, first 30 s | 7.5 | 1.2 | 1.7 s | 39 ms | 32 ms |
| 1.0, next 30 s | 8.0 | 4.6 | 4.1 s | 49 ms | 33 ms |
| 1.0–1.3, following 2 minutes | 8 | 8–19 | 9–18 s | 69–108 ms | 32–33 ms |

- Decode starts to queue at about 0.9 requests/s and the queue grows without bound from 1.0 requests/s.
- What is full is KV memory: at most 8 requests run at a time (8 GiB pool, about 1 GiB per request), and the
  decode time per token is still 32–33 ms there (24 ms with one request). 14 preemptions were counted, all
  in the overloaded part.
- In this run 21.8 % of decode's prompt tokens were found in its GPU cache and 78.2 % were loaded (from its
  own host RAM or from prefill). kvcached held 7.97 GiB from t = 90 s to the end. Peak GPU memory on the
  decode card: 37.56 GiB.
- Seen in the overloaded part only: when a request waits on decode for more than 60 s, prefill drops the KV
  it was holding for it (`unbound_store_timeout_s`, default 60; 6 times), and decode then waits out its 30 s
  load timeout (4 times). The comparison runs should stay below that or raise the setting.

What this means for the comparison (and for Jiaxuan's added expectation): on this model and card the queue
is set by the KV of the requests being decoded reaching the pool, not by the prefix cache. An arm with
"just enough" memory whose limit may rise to the same 8 GiB reaches that point at the same arrival rate; at
that point "just enough" is the whole pool and the two arms hold the same memory. Below it they differ: the
baseline keeps the pool full of cached prefixes, the just-enough arm holds only what is being decoded
(about 1 GiB per running request with this shape).

### D7. What "just enough" is, and the size of the host-RAM tiers (step 0 items 4 and 5)

"Just enough" on this machine, from D1, D5 and D6:
- KV per token 163,840 bytes; a request holds (prompt + output so far) × that: 0.63–1.25 GiB with the D6
  shape, 6.25 GiB at the model's 40,960-token limit.
- Decode's memory without KV: 29.0 GiB under kvcached (plus up to 0.86 GiB of spare pages kvcached keeps
  mapped). The card has 40.0 GiB; kvcached stops mapping at 95 % of the card (38 GiB), so 8 GiB is the
  largest fixed pool that fits with margin, and it is what D5 and D6 used (peak 37.56 GiB).
- The memory is usable about 10 ms after the limit is raised, and mapping costs about 2.5 ms per GiB, so the
  limit can follow the requests one by one.

Host-RAM tiers, from what was measured here:
- A tier is a file in `/dev/shm`, filled and page-locked in full when the engine starts; it counts against
  host RAM at its full size from then on. Measured: two 64 GiB tiers took host RAM available from 327 to
  189 GiB; two 32 GiB tiers to 255 GiB. An engine adds about 7 GiB of its own. The 8 MiB `ulimit -l` did not
  get in the way.
- `/dev/shm` is capped at 168 GiB (half of host RAM) and there is no swap, so all tiers together must stay
  below that. Proposed ceiling: 160 GiB for all tiers together.
- A stopped engine leaves its tier file behind at full size; `scripts/stop.sh` removes the files of our
  engine ids.
- What a tier has to hold: every session that is alive, on prefill and on decode. On this path a chunk of a
  live session that decode's tier has evicted costs a 30 s wait if prefill still has it and does not store
  it again. The D6 shape needs 1.25 GiB per session at its last turn; at the queueing rate (1 request/s,
  about 0.17 sessions/s, sessions living about 80 s) that is about 14 sessions, 18 GiB.
- Proposed: 1P1D — 32 GiB on each of the two engines (64 GiB together; 1.8 times the need above). 1P3D with
  one tier per engine — 32 GiB on each of the four (128 GiB together, below the 160 GiB ceiling). A store
  shared by the three decode engines was not looked at in step 0.

### D8. Qwen3-8B, and NIXL pull as the transfer path

Jiaxuan, Dec 6 2026 (after reading D0–D7):
- "8 requests at a time in an 8 GiB pool is small; try Qwen3-8B."
- "NIXL pull and push should be the best path a production system has."

On the second point, what D3–D5 measured agrees: NIXL pull moves KV GPU to GPU at about 0.07 s per GiB with
decode under kvcached, faster than decode loading from its own host RAM (0.10 s per GiB), and the prefill
engine has the earlier turns in its GPU memory anyway while it computes the new turn. NIXL push cannot be
used with kvcached (0.3 GB/s). With NIXL pull the earlier turns sit on the prefill side between turns (its
GPU cache, and its host-RAM tier if a stock prefill engine can run `MultiConnector` with both — not yet
tried), and decode holds only what it is decoding plus what its prefix cache keeps. This changes the scope
sentence at the top ("the earlier turns sit in host RAM" on the decode side); to be confirmed by Jiaxuan.

Qwen3-8B, from its config: 36 layers, 8 KV heads, head size 128, bf16, 40,960-token context; weights 15.3 GiB
on disk; KV per token 147,456 bytes (14B: 163,840).

**Predictions (Claude, Dec 6 2026, before any 8B run):**
- Stock engine at the default 0.92: memory without KV 16.5–17.5 GiB, KV pool 19–20 GiB (130–140 thousand
  tokens), against 6.57 GiB for the 14B.
- Uncached prefill: 4,096 tokens about 0.30 s, 32,768 tokens about 3.5 s (14B: 0.50 s and 6.1 s).
- NIXL pull with decode under kvcached: about 0.07 s per GiB, as with the 14B.
- A stock prefill engine with `MultiConnector` [host-RAM tier, NIXL producer] starts and serves (60 %); if it
  does, prefill reloads evicted earlier turns from its host RAM instead of computing them again.
- 5-minute soak on NIXL pull, decode under kvcached: no failure, no Xid.
- With the D6 request shape, decode starts to queue at about 3 requests/s (2.5–4), with about 23 requests
  running; KV memory is still what fills first.

**D8 outcome, part 1 (Dec 6 2026, 22:50–23:10; logs `logs/s1_stock_8b.log`, `logs/p0.log`, `logs/d0.log`;
`results/d8_*`):**

Stock Qwen3-8B engine, default 0.92 — predictions held:
- weights 15.27 GiB; KV pool 19.19 GiB = 139,712 tokens (14B: 6.57 GiB, 43,072 tokens); GPU memory in use
  36.17 GiB idle and 36.42 GiB at the peak of the prefill probe, so 17.0–17.2 GiB without KV.
- Uncached prefill, median of 5: 256 tokens 29 ms, 1,024 75 ms, 4,096 0.29 s, 16,384 1.48 s, 32,768 3.82 s
  (predicted 0.30 s and 3.5 s for the last two sizes with a value).
- Decode's pool under kvcached is set to 20 GiB (145,632 tokens): 17.2 + 20 = 37.2 GiB, below the 38 GiB
  where kvcached stops mapping.

NIXL pull, prefill stock with `MultiConnector` [host-RAM tier 64 GiB, NIXL producer], decode under kvcached
(20 GiB pool), both engines on layout LBNHC:
- The prefill engine starts and serves with the two connectors together — prediction (60 %) held.
- Gap from prefill's response to the first token, uncached prompts, median of 3: 43 ms at 1,024 tokens
  (0.14 GiB), 79 ms at 4,096 (0.56 GiB), 211 ms at 16,384 (2.25 GiB), 388 ms at 32,768 (4.5 GiB). About
  0.08 s per GiB plus 35 ms; predicted 0.07 s per GiB. (`probe_pd.py` prints GiB with the 14B's bytes per
  token; the GiB here are recomputed for the 8B.)
- Earlier turns pushed out of both GPU caches, then the session continues (`scripts/t_ptier.py`, 16,384
  earlier tokens + 512 new, 3 repetitions): prefill reloads the 16,384 tokens from its host RAM and computes
  only the 512 new ones, 0.32–0.35 s (computing all of it again: 1.48 s); decode then pulls all 16,896
  tokens from prefill in 0.09–0.24 s. First token 0.43–0.56 s after the request was sent.
- 5-minute soak, 16 sessions at a time (same session shape as the D4 soak): 887 requests, none failed, no
  Xid, no failed or expired NIXL transfer, no preemption. TTFT p50 0.29 s, p99 2.3 s; gap p50 140 ms, p99
  558 ms; TPOT with queue wait p50 25.6 ms, p99 41.4 ms. Of decode's prompt tokens 57 % were in its GPU cache
  and 43 % were pulled from prefill; prefill found 51 % in its GPU cache, reloaded 26 % from its host RAM
  and computed 23 %. Prediction (no failure, no Xid) held.

**D8 outcome, part 2 — the queue point (Dec 6 2026, 23:06–23:17; `results/d8_queue_8b.jsonl`, sampler CSVs
`d8_queue_8b_sampler.csv` for decode and `..._p.csv` for prefill; table: `scripts/windows.py <jsonl> <csv> 30
<p csv>`):** same session shape as D6 (6 turns, first 4,096 tokens, +512 per turn, 256 output, 5 s think),
sessions started at 0.25, 0.42, 0.58 and 0.75 per second for 120 s each; 1,360 requests answered, 2 failed.

Prediction (queue starts at about 3 requests/s, about 23 running, KV memory fills first) — held:
- Up to 2.7 requests/s sent, decode does not queue (waiting 0.1–0.5 on average).
- At 3.2 requests/s sent (the 30 s from 330 s) decode starts to wait: 2.4 waiting on average, TTFT p90 2.9 s.
- At 3.3–3.5 requests/s sent (360–480 s) decode finishes 2.7–3.0 requests/s with 23.6–24.8 running, 15–24
  waiting, KV in use 96–97 % of the 20 GiB pool, 15 preemptions, 32–33 ms per output token. With the 14B
  (D6): queue from 0.9–1.0 requests/s, 8 running, the same 32–33 ms per token.
- By load, median over the requests sent in the period:

  | requests/s sent | decode running | TTFT p50 / p90 | prefill p50 | gap p50 | decode per token |
  |---|---|---|---|---|---|
  | 1.1 (0–150 s) | 2.5–6.3 | 0.21 / 0.44 s | 0.10 s | 0.11 s | 17 ms |
  | 2.4 (180–330 s) | 14–18 | 0.41 / 0.65 s | 0.19 s | 0.20 s | 27 ms |
  | 3.4 (360–480 s) | 24 | 13.9 / 23.0 s | 5.7 s | 5.9 s | 33 ms |

Not predicted, 1 — above about 2.1 requests/s neither GPU cache keeps the earlier turns. Up to 1.4
requests/s decode finds 53–87 % of its prompt tokens in its own GPU cache and prefill 52–83 % in its own.
From 210 s (2.3 requests/s) both find 0 %: prefill reloads 71–80 % of its prompt tokens from its host RAM and
computes the rest, decode pulls every prompt whole from prefill, and the gap doubles from 0.11 to 0.20 s. My
reading, not tested on its own: a freed block keeps its content only until the pool hands it out again; at
2.3 requests/s of about 6,000 tokens the prefill pool (139,712 tokens) is handed out once in about 10 s, and
a session's next turn comes about 12 s later. On decode 15–18 running requests hold 62–76 % of the pool and
the rest turns over in about 4 s.

Not predicted, 2 — once decode queues, prefill stops too, and it does not recover while the load lasts.
- Prefill keeps a request's blocks until decode has pulled them, and decode pulls only when it starts the
  request. With 15–24 requests waiting on decode, prefill's pool went from 12 % in use (330–360 s) to
  97–99.9 % (390–420 s). Prefill's log then shows 0 running and 5 → 27 waiting (23:12:44 to 23:13:24).
- From 23:13:34 prefill's pool empties again (to 6–10 % in use), but it now has 49–63 requests waiting, gets
  0 % from its host RAM and computes every prompt in full: 13,000–14,000 prompt tokens/s, which is what one
  A100 does on uncached prompts (D8 part 1: 16,384 tokens in 1.48 s). That is 1.8–2.2 requests/s, below
  decode's 2.7–3.0, so decode runs only 12–17 with nothing waiting, and requests wait 28–29 s for prefill
  (TTFT p50 29.2 s for requests sent at 480–570 s). It ended when arrivals stopped.
- Why the host RAM gives nothing once in that state — measured: prefill writes 2.0 GB/s into its 64 GiB
  host tier (log, 19.9–20.2 GB per 10 s), so the tier is rewritten every 34 s; a session's next prefill comes
  about 40 s after the last one (5 s think + 6 s decode + 28–29 s wait). Why the hits fell from 70 % to 0 %
  within about 30 s at the start, when the tier was taking under 1 GB/s, I have not established.
- While prefill is stopped the wait on decode stays under 9.4 s (gap p90 8.4 s): prefill's pool caps how
  many requests can stand in decode's queue.

The 2 failures are the client's, not the engines': "Server disconnected" within 1.5 ms of sending, nothing
in either engine's log (one KV lease on prefill expired 30 s after the second, as it would for a request
decode never saw). The server closes a connection idle for 5 s and the think time is 5 s. `pdlib.complete`
now sends such a request once more and marks it `retried`. The single "Server disconnected" in D6 fits this.

**What follows for the arms (to confirm with Jiaxuan):**
- The 8B gives 3 times the requests at a time (24 against 8) and queues at 3 times the rate, so the limit and
  the queue have room to differ between arms. Compare the arms from about 1 to 3.3 requests/s on 1P1D.
- Past the queue point the measured numbers are prefill's stall. Jiaxuan, Dec 6 2026 (night): that state is
  not considered. So the loads stop at the rate where decode starts to queue (the top phase stays at or
  below about 3.3 requests/s on 1P1D with the 8B), each run reports prefill's waiting count, and a period in
  which prefill waits is left out of the comparison and said so. The cause of the fall in host-RAM hits is
  not looked into further.
- Above 2.1 requests/s arm A's larger pool keeps no earlier turn either, so the three arms should differ
  mostly below that rate — to be measured, not assumed.
- 1P3D: three decoders finish up to about 8.7 requests/s together; one prefill engine computes 13,000–14,000
  tokens/s, and a request needs about 1,300 new tokens on average when the host RAM serves the earlier turns
  (about 10 requests/s) and about 6,000 when it does not (2.2 requests/s). Prefill may be the first limit on
  1P3D; measure it before the AgentX runs.

### D9. The arms on the Qwen3-8B with NIXL pull, and how the early load is triggered

Step 0 left "how the early load is triggered" to set. Proposed arm definitions (Claude, Dec 6 2026, night; to
confirm with Jiaxuan), all three on the same pair (`scripts/serve_8b_pull.sh`), the same 20 GiB KV pool on
decode, changed at run time only:

| arm | decode's idle prefix cache (kvcached retention) | early load |
|---|---|---|
| A | no cap: finished requests' KV stays until the 20 GiB pool needs the room | no |
| B | 16,000 tokens (kvcached's default, 2.2 GiB): the rest is unmapped when a request ends | no |
| C | 16,000 tokens | yes |

- A → B changes the memory decode holds only; B → C changes the moment of loading only.
- B and C hold the KV of the requests being decoded plus at most 2.2 GiB. The pool's ceiling is the same
  20 GiB in every arm, so the number of requests that can run at once is the same and decode should start
  to queue at the same rate (Jiaxuan's added expectation).
- Retention 0 would be the strictest "just enough", but then the early load is dropped the moment the early
  request ends, before the turn arrives. 16,000 tokens keeps it; B gets the same so that B and C differ in
  one thing.
- The early load without an engine change: when the router sends a turn to prefill, it also sends a second
  request holding only the earlier turns, with `max_tokens=1`, through prefill and decode. Prefill has the
  earlier turns (GPU cache or its host RAM), decode pulls them and keeps them in its idle prefix cache, and
  the turn itself then needs only the new part pulled.

Test before any arm is run (`scripts/t_early.py`, one request at a time, idle engines, retention 16,000,
median of 5): earlier tokens 4,096 / 7,168 (turns 2 and 6 of the load) / 14,336, new tokens 768 (the load's
512 new + 256 last answer) / 4,096; served cold (B), with the early request and the turn sent to decode as
soon as prefill answers (early1), with the turn held until the early pull is done (early2, C), and with the
earlier turns already in decode's GPU cache (hit; A when its cache hits).

**Predictions (Claude, Dec 6 2026, about 23:35, before the run):**
- cold: gap = 35 ms + 0.08 s per GiB pulled (D8): about 90 / 120 / 200 ms for 768 new tokens on the three
  sizes; prefill of 768 new tokens on cached earlier turns about 0.1 s.
- hit: gap 40–50 ms at every size (only the new part is pulled).
- early1 is no faster than cold (70 %): the early request needs prefill's answer (30–40 ms) and then the
  same pull, 120–240 ms in all, while prefill of 768 new tokens answers after about 0.1 s; the turn reaches
  decode while the early pull is still running, finds nothing cached and pulls everything itself.
- early2 with 768 new tokens: TTFT within 30 ms of cold. The lead that prefill gives (0.1 s) is no longer
  than the pull it is meant to hide.
- early2 with 4,096 new tokens (prefill about 0.3 s): the early pull is done before prefill answers; TTFT
  0.10–0.15 s below cold at 14,336 earlier tokens, 0.03–0.06 s below at 4,096.
- With retention 16,000, decode's KV in use when idle is at most 2.4 GiB (19.97 GiB with no cap in D8).

**D9 outcome, first run (Dec 6 2026, run ended 23:42; `results/d9_early.json`, sampler `d9_early_sampler.csv`),
TTFT in ms, median of 5, from sending the turn to prefill:**

| earlier + new tokens | cold (B) | early1 | early2 | hit | prefill | cold gap | hit gap |
|---|---|---|---|---|---|---|---|
| 4,096 + 768 | 158 | 175 | 210 | 118 | 78 | 81 | 40 |
| 7,168 + 768 | 248 | 266 | 285 | 140 | 91 | 156 | 48 |
| 14,336 + 768 | 296 | 668 | 604 | 185 | 123 | 173 | 60 |
| 4,096 + 4,096 | 451 | 581 | 563 | 452 | 351 | 101 | 100 |
| 7,168 + 4,096 | 636 | 754 | 709 | 470 | 399 | 236 | 70 |
| 14,336 + 4,096 | 723 | 1,117 | 937 | 592 | 508 | 213 | 86 |

- early1 no faster than cold — held, and worse than predicted: 17 to 394 ms slower. Decode's counters show
  the turn found nothing cached and pulled the whole prompt while the early pull was running (for
  14,336 + 768: 29,440 tokens pulled for the two requests, 0 from cache).
- early2 within 30 ms of cold for 768 new tokens — wrong: 37 to 308 ms slower. early2 faster than cold for
  4,096 new tokens — wrong: 73 to 214 ms slower. The turn does find the earlier tokens cached (3,952 of
  4,096; 14,192 of 14,336), but the early request finishes late: 168 / 238 / 543 ms after the start with
  768 new tokens and 471 / 606 / 830 ms with 4,096. It grows with the new turn's prefill time, so the early
  request does not get its answer from prefill before the turn's own prefill is done (both are in the same
  batch on prefill). The legs of the early request were not recorded; the next run records them.
- hit gap 40–50 ms — close: 40 / 48 / 60 ms with 768 new tokens (70–100 ms with 4,096). A hit saves 40, 108
  and 111 ms of TTFT against cold with 768 new tokens.
- cold gap: 81 / 156 / 173 ms against the predicted 90 / 120 / 200. Two of the six cold cells have single
  runs in two groups (7,168 + 768: 157, 157, 156, 108, 94; 7,168 + 4,096: 130, 211, 236, 238, 237).
- Retention 16,000: decode's KV in use was 2.25 GiB at the median over the run and 6.75 GiB at the highest
  (a request in flight); GPU 1 held 17.4–24.1 GiB, against 37.6 GiB with no cap in D8 — held.

Second run, one more way (early3): the early request goes to prefill alone first; once prefill has answered
it, the turn goes to prefill and the early request goes on to decode at the same moment; decode gets the turn
when both are done. Time is counted from sending the early request. cold and early2 are run again with the
early request's two legs recorded.

**Predictions for the second run (Claude, Dec 6 2026, about 23:43):**
- early2's prefill leg of the early request takes as long as the turn's prefill (within 20 ms).
- early3's prefill leg takes 30–40 ms. TTFT = that + the longer of (prefill, early pull) + the hit gap.
  768 new tokens: within 40 ms of cold at all three sizes. 4,096 new tokens: about 35 ms slower than cold
  on 4,096 earlier tokens, 90–130 ms faster on 7,168 and 14,336.
- Not sure of: the early pull reads prefill's GPU while it computes the turn; if that slows either, early3
  loses what it gains.

(The three clock times above were first written from memory and were wrong by 10–15 minutes; they are
corrected from the file times. Nothing else in the predictions was changed.)

**D9 outcome, second run (Dec 6 2026, ended 23:46; `results/d9_early_run2.json`), ms, median of 5:**

| earlier + new tokens | cold TTFT (first run) | early3 TTFT | early3: prefill leg / decode leg of the early request | early2: prefill leg of the early request / the turn's prefill |
|---|---|---|---|---|
| 4,096 + 768 | 178 (158) | 178 | 33 / 101 | 100 / 80 |
| 7,168 + 768 | 188 (248) | 250 | 38 / 164 | 114 / 95 |
| 14,336 + 768 | 300 (296) | 508 | 51 / 389 | 150 / 132 |
| 4,096 + 4,096 | 516 (451) | 449 | 33 / 70 | 373 / 356 |
| 7,168 + 4,096 | 638 (636) | 509 | 39 / 128 | 420 / 403 |
| 14,336 + 4,096 | 736 (723) | 673 | 52 / 406 | 529 / 513 |

- early2's prefill leg takes as long as the turn's prefill — held (15–20 ms longer in all six cells). An
  early request sent together with the turn gets no lead at all.
- early3's prefill leg 30–40 ms — held for 4,096 and 7,168 earlier tokens (33–39 ms), 51–52 ms for 14,336.
- early3 with 768 new tokens within 40 ms of cold — held at 4,096 earlier tokens (0 to +20 ms), not at 7,168
  (+2 or +62 ms, depending on which of the two cold medians), wrong at 14,336 (+208 ms). No cell is faster
  than cold.
- early3 with 4,096 new tokens: 4,096 earlier — predicted 35 ms slower, measured 2 ms faster to 67 ms faster
  (cold was 451 and 516 in the two runs); 7,168 — predicted 90–130 ms faster, measured 129 ms faster;
  14,336 — measured 50–63 ms faster.
- Why it does not pay with 768 new tokens: the turn's prefill takes 78–123 ms, the early pull 101–389 ms
  after a 33–51 ms prefill leg, so the turn waits for the early pull. What a finished early load can save is
  the cold gap minus the hit gap: 40–110 ms.
- Not explained: the early pull of 14,336 tokens takes 389–406 ms in every run (369 ms in early2, where
  prefill is idle during it), while a cold pull of 15,104 tokens takes 173–177 ms. Not explained either:
  cold medians differ between the two runs in two cells (248 / 188 and 451 / 516 ms), with tight single
  runs inside each run.
- No error, failed or expired transfer in either engine's log over both runs.

**What D9 says about the arms (Claude; for Jiaxuan to decide):**
- On NIXL pull with this load (768 new tokens on 4,096–7,168 earlier), a router-only early load is not
  faster than B in any cell measured, and it costs one more request on prefill and on decode per turn. It is
  faster only when the new turn is long (4,096 new tokens: 0–130 ms of 450–740 ms).
- The most any early load could give at this load is A's hit against B's cold pull: 40–110 ms of TTFT per
  request, on a first-token time of 160–300 ms and a decode of 4–8 s.
- So on this path the comparison that carries information is A against B on the agreed rate steps. C can be
  run as early3 to have the number, expected equal to B or slightly slower.

### D10. The three arms on 1P1D, Qwen3-8B, NIXL pull, on the agreed rate steps

Decided by Jiaxuan on Dec 7 2026: run A, B and C as defined in D9 (C, the just-in-time arm, with the early
load done as early3: the earlier turns go to prefill first, then the turn goes to prefill and the early pull
to decode at the same moment, and decode gets the turn when both are done). Two figures from the runs:
performance over the run's timeline, and free GPU memory over time.

How (the same for every arm, `scripts/run_arm.sh <tag> <retention> <early>`):
- The pair is stopped and started again before each arm (`scripts/serve_8b_pull.sh`), so every arm starts
  with empty caches on both engines and an empty host-RAM tier on prefill. The load has the same seed in
  every arm, so without this a later arm would find the earlier arm's sessions in prefill's caches.
- Then: decode's idle prefix cache set with `kvcached.control` (A: -1, no cap; B and C: 16,000 tokens),
  3 warm-up requests of 2,048 tokens that the load never uses, samplers on both engines, the load from the
  Loads section (6 turns, 0.17 / 0.33 / 0.43 / 0.50 sessions/s for 120 s each, seed 0), 20 s idle at the end.
- Order A, B, C. One thing differs between A and B (the retention) and one between B and C (`--early`).
- TTFT is counted from the moment the router sends its first request for the turn (in C that is the early
  request). Free GPU memory is the card's 40,960 MiB minus what NVML reports in use on decode's GPU (GPU 1).

**Predictions (Claude, Dec 7 2026, 00:56 UTC, before any of the three runs).** "Phase" 1–4 are the four rate
steps (steady 1.0 / 2.0 / 2.6 / 3.0 requests/s); numbers for a phase are over its second minute, when the
request rate has settled.
1. Requests running on decode: about 4, 12, 19 and 24 in phases 1–4, the same in the three arms (from D8:
   17 ms/token at 1.1 requests/s, 27 ms at 2.4). 24 is what the 20 GiB pool holds, so phase 4 sits at the
   edge: some waiting on decode (mean 0–5) in every arm, none in phases 1–3. No waiting on prefill in A and B.
2. Decode time per token (first to last token): about 17, 24, 28 and 31 ms in phases 1–4, within 2 ms
   between arms in each phase.
3. A against B, TTFT p50: in phase 1 A is 40–110 ms lower than B (A finds the earlier turns in decode's GPU
   cache, B pulls them: D9's hit against cold), with A near 0.21 s (D8 at 1.1 requests/s). In phases 3 and 4
   the two are within 50 ms of each other, because above about 2.1 requests/s A's cache keeps no earlier
   turn either (D8). Phase 2 in between.
4. C against B, TTFT p50: C is 0–80 ms higher than B in phases 1 and 2 (D9: 0 to +62 ms for these sizes) and
   lower than B in no phase. In phase 4 C is worse than B by more than that, and has more requests waiting
   on decode: every turn after the first is two requests on prefill and two on decode, and the early
   request needs room in a pool that is already full. If so, decode starts to queue at a lower rate in C
   than in A, which is not what Jiaxuan expects (the same rate).
5. Decode's GPU cache: in A more than half of the earlier-turn tokens come from it in phase 1 and under 10 %
   in phases 3–4; in B under 15 % in every phase; in C at least 70 % of a turn's earlier tokens are found
   there (the early load is still in the 16,000-token cache when the turn arrives).
6. Free GPU memory on decode's GPU: A falls to about 2.4 GiB within the first 3 minutes (the pool fills
   with finished requests' KV: 37.6 GiB in use) and stays there, also in the 20 s after the load. B and C
   follow the load: about 16.7, 10.3, 4.3 and 2.4–2.6 GiB free in phases 1–4 (non-KV 17.4 GiB + 0.85 GiB per
   running request + up to 2.2 GiB idle cache), and about 20 GiB free again in the 20 s after the load.
   Mean over the 8 minutes of arrivals: A 2.4–4 GiB free, B and C 8–11 GiB.
7. No failed request in any arm.

**Rerun of A and B (Claude, Dec 7 2026, 01:38 UTC; started before this was written, no result seen yet).**
Two things in the first runs were not predicted and rest on one run of A: B's decode time per token is
4–6 ms above A's in phases 2 and 3, and B's TTFT p50 in phase 4 is 2.6 s against A's 1.4 s. A and B are run
once more each (`d10_A2`, `d10_B2`), same procedure. Expected: in phases 1–3 each arm repeats its first run
within 2 ms/token and within 40 ms of TTFT p50, so the A-to-B difference in phases 2 and 3 stays. In phase
4 (decode at the pool's limit) a run may differ from its first run by a second or more of TTFT p50; whether
B is again above A there is what the rerun is for.

**D10 outcome, first runs (A 01:01–01:10, B 01:13–01:23, C 01:25–01:35 UTC; `results/d10_{A,B,C}.jsonl`,
`_sampler.csv`, `_sampler_p.csv`, `_metrics.json`; figures `results/fig_d10_perf.png` and
`results/fig_d10_gpumem.png`, drawn by `scripts/fig_arms.py`).** 924 requests in each arm, none failed, none
resent, no error line in either engine's log. Second minute of each phase, measured on this pair:

| phase (sent, requests/s) | arm | TTFT p50 / p90 (s) | decode ms/token | running on decode | waiting on decode | GPU memory in use on decode's GPU (GiB) |
|---|---|---|---|---|---|---|
| 1 (0.93–0.97) | A | 0.19 / 0.40 | 16.2 | 4.0 | 0.06 | 32.4 (still filling) |
| | B | 0.24 / 0.42 | 17.4 | 4.3 | 0.07 | 23.6 |
| | C | 0.31 / 0.44 | 17.2 | 4.4 | 0.13 | 23.2 |
| 2 (1.7–1.8) | A | 0.21 / 0.44 | 19.7 | 8.7 | 0.06 | 37.0 |
| | B | 0.34 / 0.56 | 23.9 | 9.8 | 0.14 | 28.0 |
| | C | 0.43 / 0.60 | 23.5 | 9.7 | 0.23 | 27.8 |
| 3 (2.0–2.1) | A | 0.34 / 0.47 | 23.6 | 12.6 | 0.16 | 37.0 |
| | B | 0.40 / 0.55 | 29.9 | 16.4 | 0.23 | 34.2 |
| | C | 0.52 / 0.73 | 28.5 | 16.0 | 0.27 | 34.2 |
| 4 (2.8–2.9) | A | 1.42 / 2.56 | 31.9 | 22.4 | 3.1 | 37.0 |
| | B | 2.59 / 3.40 | 31.4 | 22.5 | 5.4 | 36.8 |
| | C | 3.67 / 4.77 | 32.7 | 22.4 | 6.7 | 36.8 |

The seed's arrival draw gives fewer requests than the phase's long-run rate in phases 2 and 3 (1.7–2.1
requests/s sent against 2.0 and 2.6).

Against the predictions:
1. Running on decode 4 / 12 / 19 / 24: measured 4 / 9–10 / 13–16 / 22 (phases 2 and 3 got less load than
   assumed). Waiting on decode in phase 4, mean 0–5 in every arm: A 3.1, B 5.4, C 6.7 — B and C are above
   the range. No waiting in phases 1–3: held (at most 0.27). Prefill: at most 0.34 waiting, the same in the
   three arms (0.32 / 0.34 / 0.33 in phase 4), so no period is in the prefill-blocked state.
2. Decode time per token within 2 ms between arms: held in phases 1 and 4, **wrong in phases 2 and 3** (B and
   C are 4–6 ms above A: 23.9 and 23.5 against 19.7; 29.9 and 28.5 against 23.6).
3. A against B, TTFT p50: phase 1 A lower by 48 ms (predicted 40–110) — held. Phase 3 within 50 ms — 64 ms.
   Phase 4 within 50 ms — **wrong** (1.42 s against 2.59 s).
4. C against B, TTFT p50: +67 ms in phase 1 (predicted 0–80), +85 ms in phase 2, +120 ms in phase 3; lower in
   no phase — held; phase 4 worse by more, with more waiting — held (3.67 s against 2.59 s; 6.7 against 5.4).
   "Decode starts to queue at a lower rate in C" — **wrong**: decode has at least one request waiting for 5 s
   for the first time at 435 s in A, 434 s in B, 432 s in C, with 2.77 / 2.77 / 2.70 requests/s sent in the
   30 s before. The three arms start to queue at the same moment, as Jiaxuan expected. What differs is how
   long the queue lasts: 101 / 134 / 174 s with at least one request waiting, at most 10 / 13 / 17 waiting.
5. Decode's GPU cache, share of decode's prompt tokens: A 80 / 79 / 39 / 19 % in phases 1–4 (predicted more
   than half in phase 1 — held; under 10 % in phases 3–4 — wrong); B 7 / 3 / 2 / 1 % (under 15 % — held);
   C, see below (at least 70 % of the earlier tokens still there when the turn arrives — held only in
   phases 1 and 2).
6. GPU memory on decode's GPU (written as free memory in the prediction; 40.0 GiB minus the numbers here):
   A is full at 37.0 GiB in use (3.0 GiB free; predicted 2.4) from 125 s on and stays there after the load
   (37.1 GiB); B and C follow the load, 23.6 / 28.0 / 34.2 / 36.8 GiB in use in phases 1–4 (predicted free
   16.7 / 10.3 / 4.3 / 2.4–2.6, measured free 16.4 / 12.0 / 5.8 / 3.2) and 20.0–20.2 GiB after the load. Mean
   over the 480 s of arrivals: A 34.5, B 28.9, C 28.7 GiB in use (free: A 5.5, predicted 2.4–4; B 11.1 and
   C 11.3, predicted 8–11).
7. No failed request: held.

Taken apart, A against B: at the same number of running requests B's decode is slower per token (30 s
windows: A 21 ms at 11 running, 22 at 13, 24 at 14; B 25 at 11, 27 at 14, 29 at 15), and both are at 31–32 ms
at 22–23 running. In phases 1–3 A takes 20–60 % of its prompt tokens from prefill and B 93–98 %; in phase 4
A takes 81 %. So the extra time per token goes with the amount of KV pulled into decode's GPU while it
decodes, not with mapping pages (B maps and unmaps in phase 4 too, where the two are equal). Not separated
further.

**Why C is slower than B (asked by Jiaxuan, Dec 7 2026; from the same logs, no new run).** Later turns
(turns 2–6), second minute of each phase, medians in ms:

| phase | A: prefill + decode side | B: prefill + decode side | C: early request on prefill, then [turn's prefill ‖ early pull on decode], then the turn on decode |
|---|---|---|---|
| 1 | 95 + 98 = 192 | 94 + 144 = 238 | 47, then [72 ‖ 156], then 95 = 293 |
| 2 | 88 + 112 = 203 | 88 + 234 = 323 | 46, then [67 ‖ 225], then 141 = 413 |
| 3 | 152 + 174 = 319 | 174 + 218 = 394 | 133, then [68 ‖ 221], then 177 = 528 |
| 4 | 180 + 1,204 = 1,480 | 191 + 2,494 = 2,709 | 144, then [67 ‖ 1,614], then 1,272 = 3,878 |

First turns have no early load in any arm and agree (prefill 291–319 ms in every arm and phase).

1. **The early load goes through prefill.** On NIXL pull the earlier turns exist only on the prefill side, and
   decode can pull only with the block ids prefill returns for a request. So C sends prefill a second
   request per turn: 1,694 requests on prefill against 924, the same tokens computed (1.22 million in every
   arm). The turn's prefill answer comes 114–215 ms after the send against 88–191 ms in B: 24–28 ms later
   in every phase. This is not the just-in-time load Jiaxuan asked for, which touches decode only.
2. **The early pull takes longer than the lead it has.** It runs while prefill computes the turn (67–72 ms)
   and takes 156–225 ms in phases 1–3, so every turn waits for it (100 % of them, by 80–155 ms).
3. **A finished early load saves less than that wait.** With the earlier turns already on decode the turn
   still needs 95–177 ms there (A, which finds them in its cache, needs 98–174 ms), against 144–234 ms in B.
   The saving is 49 / 93 / 41 ms in phases 1–3; the wait is 80 / 155 / 153 ms and prefill adds 24–28 ms.
   Net +55 / +90 / +134 ms against B.
4. **Part of the early load is gone when the turn arrives.** It is kept only by the 16,000-token idle cache,
   which every finishing request also goes into. Tokens decode pulled, as a multiple of the turns' prompt
   tokens: B 0.93–0.98 in every phase; C 0.98 / 1.16 / 1.33 / 1.49 in phases 1–4. So about 6 / 26 / 43 / 67 %
   of the earlier tokens were pulled a second time by the turn.
5. **At the pool's limit the turn queues twice** (phase 4): the early request waits for room (1.6 s), then
   the turn waits again (1.3 s).

Points 2–5 are properties of doing the early load as a separate request on NIXL pull; point 1 is why
prefill is touched at all. D5 measured the load Jiaxuan has in mind on the other path: decode loads the
earlier turns from its own host RAM in 0.034 s + 0.102 s per GiB with no request to prefill (0.12 s for the
0.85 GiB of a mean prompt here; the turn's prefill takes 0.09–0.19 s in B). vLLM 0.30.0 offers "earlier
turns from decode's host RAM + new turn from prefill" only on the host-RAM tier + peer tier path (D2), which
D8 left for NIXL pull; the scope change that went with it ("earlier turns sit on the prefill side") was
marked "to be confirmed by Jiaxuan" and C was built on it without that confirmation.

In the table of later turns above, the number after "=" is the measured TTFT median, not the sum of the
medians before it.

**Rerun outcome (A 01:40–01:49, B 01:52–02:01 UTC; `results/d10_A2.*`, `results/d10_B2.*`).** Each arm repeats
its first run, in every phase:

| phase | A: TTFT p50 (s), first / rerun | A: ms/token | B: TTFT p50 (s), first / rerun | B: ms/token |
|---|---|---|---|---|
| 1 | 0.194 / 0.199 | 16.2 / 16.2 | 0.242 / 0.250 | 17.4 / 17.3 |
| 2 | 0.210 / 0.210 | 19.7 / 19.6 | 0.341 / 0.331 | 23.9 / 23.5 |
| 3 | 0.340 / 0.354 | 23.6 / 23.7 | 0.404 / 0.415 | 29.9 / 30.0 |
| 4 | 1.42 / 1.37 | 31.9 / 31.8 | 2.59 / 2.43 | 31.4 / 31.1 |

- Phases 1–3 within 2 ms/token and 40 ms of TTFT p50: held (at most 0.4 ms and 14 ms).
- Phase 4 "may differ by a second or more": wrong, it repeats within 0.16 s. B's TTFT p50 is 1.1–1.2 s above
  A's in both pairs of runs. Decode starts to queue at 434 s in both reruns (435 and 434 s in the first
  runs) and has a request waiting for 105 s in A and 120 s in B (101 and 134 s). So the queue starts at the
  same moment and lasts longer in B, which enters phase 4 with 16 requests running against A's 13 because
  it is slower per token in phase 3.
- Decode's GPU cache gives A 80 / 79 / 38 / 18 % of its prompt tokens and B 6 / 3 / 3 / 1 %, as in the first runs.
- One request of 924 failed in B's rerun: the prefill leg got "connection reset by peer" at once, with
  nothing in either engine's log — the idle kept-alive connection closed by the server as it was reused,
  which `pdlib.complete` resent only when aiohttp reported it as `ServerDisconnectedError`. It now resends
  on errno 104 too (not yet exercised).

**What D10 says (Claude; for Jiaxuan to decide).**
- The queue starts at the same moment in A, B and C (432–435 s, 2.7–2.8 requests/s sent).
- B holds 5.6 GiB less GPU memory on decode's GPU than A on average over the arrivals (28.9 against
  34.5 GiB) and 17 GiB less once the load stops (20.0 against 37.1 GiB). It pays for it in every phase on
  this path: TTFT p50 +50 ms / +120–130 ms / +60 ms in phases 1–3, 4–6 ms more per output token in phases 2
  and 3, and a queue that lasts longer in phase 4 (TTFT p50 2.4–2.6 s against 1.4 s). The cause is that A
  finds 80 % of its prompt tokens in decode's GPU cache at low load and B pulls 93–98 % from prefill.
- C as run here is slower than B and is not the just-in-time load Jiaxuan described, because it sends
  prefill a second request per turn. A load that touches decode only needs the earlier turns somewhere
  decode can read without prefill, which on vLLM 0.30.0 means decode's own host-RAM tier and the host-RAM
  tier + peer tier path of D4–D5.

### D11. Would a newer vLLM allow a just-in-time load that touches decode only? (Dec 7 2026, reading only, nothing run)

Asked by Jiaxuan after D10. Read: the source and docs of vLLM 0.34.0 (tag `v0.34.0`, released Nov 16 2026, the
newest on PyPI; 0.31.0–0.33.0 lie between and were not read separately), compared with the installed 0.30.0,
and kvcached's upstream main of Dec 7 2026 (`87d8361`).

- `MultiConnector` is unchanged: one connector loads a request (the first that reports a hit). So "earlier
  turns from decode's host RAM + new turn GPU to GPU over NIXL" for one request is still not possible.
- There is no call that loads a prefix's KV ahead of its request. `vllm preload` is about model weights;
  the new "lookahead" settings are about block hashes for speculative decoding. A request with
  `max_tokens=1` is still the only way.
- The host-RAM tier + peer tier path is the same (two notes on failure handling added). It already has, in
  0.30.0 too, a request key not used here so far: `remote_kv_source`, with which a request pulls whatever
  blocks the peer's host-RAM tier holds, without a request on the peer's engine.
- New since 0.30.0: vLLM's own "extensible KV cache" (`--enable-extensible-kv-cache`, on by default on CUDA).
  It reserves the KV address range and commits the pages once after warm-up, so that the cache takes all
  the memory that is free at start. It does not give memory back at run time, and with NIXL inside one host
  it needs an IMEX channel or is switched off.
- kvcached supports vLLM below 0.31 only (`VLLM_ALL_RANGE = ">=0.17.0,<0.31.0.dev0"`, also on upstream main).
  B and C get "just enough" from kvcached (idle cache cap, pages unmapped when a request ends), so a newer
  vLLM would remove the mechanism the arms are about.

So a newer vLLM does not add what C needs and takes kvcached away. Not checked: whether NIXL push still
has the 0.30.0 bug, and anything that only shows when 0.34.0 is run.

**D11, added after Jiaxuan's remark that 0.34 has another way to change GPU memory (Dec 7 2026, reading only).**
The first pass above read only the KV-transfer code and the cache settings and missed sleep mode. vLLM has two
ways to change the KV cache's GPU memory that 0.30.0 does not have:

1. **Release only the KV cache** (in the docs from 0.31.0 on; `docs/features/sleep_mode.md`,
   `vllm/v1/engine/core.py`). Three calls on a server started with `--enable-sleep-mode` and
   `VLLM_SERVER_DEV_MODE=1`: `POST /sleep?level=0&mode=keep` (pause the scheduler),
   `POST /release_kv_cache_memory` (give back the KV cache's physical memory, weights stay on the GPU),
   `POST /wake_up?tags=kv_cache` (map it again and resume).
   - It is the whole KV cache or nothing. The call is refused unless the pause has completed, no request is
     in the scheduler and no batch is in flight.
   - The KV contents are lost; requests kept across the pause are computed again after wake-up. With
     `reset_connector=false` the connector's copies (for example the host-RAM tier) are kept, so later
     requests load from there.
   - No size argument: wake-up brings back the size fixed at start.
2. **Extensible KV cache** (in the docs from 0.34.0 on; `vllm/v1/worker/extensible_kv_cache.py`): the KV
   address range is reserved and the pages are committed once, after warm-up, from the memory then free.
   The only caller of `extend_kv_cache` is engine start-up; there is no call that changes the size while
   serving. Release and wake-up above use it to drop and re-commit the pages.

Neither changes the KV memory of an engine that is serving requests, which is what B and C need (memory
that follows the requests being decoded). They fit an engine that is idle as a whole: pause, release all KV
memory, wake up when work arrives. Not measured here: how long release and wake-up take, and whether they
work together with NIXL or the peer tier on this machine. kvcached, which does follow the requests, still
stops at vLLM 0.30.

### D12. Early load that touches decode only: host-RAM tier + peer tier path, Qwen3-8B, one request at a time

Jiaxuan, Dec 7 2026: stay on vLLM 0.30.0; the just-in-time load is for decode's GPU only and prefill must
behave as before. He also asked whether decode's pull takes prefill's time and why it is not asynchronous.
From D9's data: it does not and it already is — the turn's prefill takes the same time with an early pull
running beside it (77 / 91 / 123 ms) as without (78 / 92 / 124 ms). What costs prefill time on NIXL pull is
the extra request that decode needs for the block ids (33–52 ms idle, 46–144 ms under load); the pull is
longer than the prefill of a 768-token turn, so it cannot finish inside it; and a turn that does not wait
pulls the earlier turns a second time (D9 early1: 8,960 tokens pulled for a 4,864-token prompt).

So the earlier turns are put where decode reads them without prefill: decode's own host-RAM tier (path 3 of
D2, as in D4–D5, now with the 8B). Pair: `scripts/serve_8b_p2p.sh` — prefill stock on GPU 0, decode under
kvcached on GPU 1 with the same 20 GiB KV pool, a 32 GiB host-RAM tier on each engine (D7's size; host RAM
available 326 GiB before the start), `"offload_prompt_only": false` on decode.

Test (`scripts/t_early_host.py`, idle engines, retention 16,000 tokens, median of 5): earlier tokens 4,096 /
7,168 / 14,336, new tokens 768 / 4,096. Before each turn the earlier tokens are served once (so they are in
decode's host RAM) and two 8,192-token fillers push them out of decode's GPU cache.
- cold (B): the turn goes to prefill, then to decode; decode loads the earlier turns from its own host RAM.
- wait (C): when the turn goes to prefill, a request with only the earlier turns (`max_tokens=1`) goes to
  decode alone; decode gets the turn when prefill has answered and that load is done.
- nowait: the same, decode gets the turn as soon as prefill has answered.
- hit (A on a hit): the earlier turns are still in decode's GPU cache.

**Predictions (Claude, Dec 7 2026, 02:28 UTC, before the pair is started on this path with the 8B):**
1. Prefill's time for the turn is the same in cold, wait, nowait and hit, within 5 ms in every cell (one
   request on prefill in all four; this is what Jiaxuan asks for). About 78 / 92 / 124 ms for 768 new tokens
   and 352 / 399 / 508 ms for 4,096 (D9's values on NIXL pull).
2. The early load (decode alone, from its host RAM, to its one token): about 90 / 135 / 235 ms for 4,096 /
   7,168 / 14,336 earlier tokens (D5's 34 ms + 0.102 s per GiB, measured on the 14B).
3. cold, prefill's answer to first token: about 100 / 140 / 240 ms with 768 new tokens, 260–300 ms with 4,096
   (the new turn's KV comes through host RAM on both engines, D3: 50 ms + 0.36 s per GiB).
4. hit: about 90 ms with 768 new tokens, about 250 ms with 4,096.
5. wait against cold, TTFT: with 768 new tokens within 30 ms of cold at 4,096 and 7,168 earlier tokens (the
   load is as long as the prefill or longer, so the lead hides most of it but the turn still needs its own
   90 ms on decode), 30–60 ms faster at 14,336. With 4,096 new tokens the load ends before prefill does and
   wait is 10–50 ms faster than cold. In no cell more than 20 ms slower than cold.
6. nowait is slower than wait where the early load is longer than prefill (768 new tokens), because the
   turn starts its own load of the same earlier turns, and equal to wait with 4,096 new tokens.
7. cold and both early modes take no earlier token from decode's GPU cache... cold: none from the GPU cache;
   wait: all earlier tokens from the GPU cache when the turn arrives.
8. No request waits for the peer tier's 30 s timeout.

### D13. Raw copy speeds on this machine: host RAM <-> GPU memory, GPU -> GPU, idle and beside a decoding engine

Jiaxuan, Dec 8 2026: D5's 0.087 s per GiB (11.5 GiB/s) for the copy from decode's host RAM to its GPU looks
slow. Measure the plain GPU <-> host RAM speed first, then host -> GPU and GPU -> GPU while decode is in use,
and say why; is the host RAM of a GCP VM remote memory?

What the guest shows (Dec 8, no GPU used): 4x A100-SXM4-40GB, PCIe link gen 4 width 16 on every GPU, NVLink
12 links per GPU and NV12 between every pair; one NUMA node, 48 vCPUs (Xeon 2.20 GHz, KVM); host RAM 334 GiB,
330 GiB free; no huge pages reserved, transparent huge pages off for shmem. vLLM's host-RAM tier is a file
in `/dev/shm` mapped and registered with `cudaHostRegister`; a load is one `cuMemcpyBatchAsync` call with one
64 KiB piece per 16-token block per layer (Qwen3-8B), on the tier's own CUDA stream.

Test (`scripts/bench_xfer.py`, 2 GiB per copy, GiB/s, median of 5; host RAM pinned by the test: 4 GiB):
- part 1, all GPUs idle, no engine: one-thread host memcpy; host -> GPU 1 as one copy from pageable, pinned
  (`cudaHostAlloc`) and registered `/dev/shm` host RAM; host -> GPU 1 in 1 MiB and 64 KiB pieces through
  vLLM's own batched call; GPU 1 -> host the same ways; GPU 0 -> GPU 1 as one copy.
- part 2, the same process keeps GPU 1 busy (8192x8192 half-precision matrix products on another stream):
  15 s each of host -> GPU in 64 KiB pieces, GPU 0 -> GPU 1, GPU -> host in 64 KiB pieces, host -> GPU as
  one copy; the matrix-product rate with and without copies.
- part 3, a stock Qwen3-8B engine on GPU 1 decoding 16 streams (`scripts/decode_load.py`, 1,024-token
  prompts, 4,500 output tokens each); the same four 15 s phases from the test process (a second process on
  GPU 1, as an LMCache server would be); decode's tokens/s and the gaps between tokens in each phase.
One variable between part 1 and parts 2 / 3: what else GPU 1 is doing.

**Predictions (Claude, Dec 8 2026, 04:00 UTC, before anything is run):**
1. Host memcpy, one thread: 5–8 GiB/s. If host RAM were remote or otherwise slow this would be far lower;
   I expect it is ordinary local memory.
2. Host -> GPU, one copy from pinned or registered host RAM: 15–24 GiB/s (a gen 4 x16 link carries about
   25 GiB/s at best). Pinned and registered `/dev/shm` within 10 % of each other. Pageable: 3–6 GiB/s.
3. Host -> GPU in 64 KiB pieces: 10–13 GiB/s, i.e. D5's 11.5 GiB/s is reproduced without an engine, and it
   is lower than the one-copy speed because of the number of pieces, not because of the link. 1 MiB pieces
   lie within 10 % of one copy.
4. GPU -> host: within 20 % of host -> GPU for the same way of copying.
5. GPU 0 -> GPU 1, one copy: 50 GiB/s or more (NVLink).
6. Part 2: the copies lose less than 15 % against part 1; the matrix-product rate falls by less than 10 %
   during copies.
7. Part 3: copies from the second process are 20–60 % slower than in part 1 and vary more (two processes
   take turns on one GPU); decode's tokens/s falls by 5–20 % during copy phases and returns between them.

Two additions, written Dec 8 2026 04:15 UTC after parts 1–3 had run and before either addition is run:
- control for part 3: the same decode load on the same engine with no copies, cut at the same offsets from
  the first request. Part 3's three no-copy windows already show decode slowing as the outputs grow (16.9 →
  19.2 → 20.6 ms per token), so the copy windows cannot be compared with one fixed baseline.
  **Prediction 8:** the control gives about 18.3 / 19.9 / 21.3 / 22.2 ms per token in the four copy windows
  (read off part 3's own no-copy windows), so the copies cost decode about +15 % (host -> GPU, both ways of
  copying), +28 % (GPU -> GPU) and under +5 % (GPU -> host).
- host -> GPU to several GPUs at once, all GPUs idle, no engine (`scripts/bench_xfer_multi.py`, 2 GiB pinned
  per GPU, 10 s each): GPU 1 alone, GPUs 0+1, GPUs 0+2, all four.
  **Prediction 9:** two GPUs together carry 20 GiB/s or more in total and four carry 30 GiB/s or more, i.e.
  11.5 GiB/s is a limit of each GPU's own link, not of the host RAM or of something the GPUs share.

**Outcome (Dec 8 2026, 04:03–04:20 UTC; `results/d13/`).** All on this VM (`a2-highgpu-4g`; GCP reports the
CPU platform as Intel Cascade Lake), 2 GiB per copy. GPUs back at 0 MiB and `/dev/shm` empty afterwards.

Part 1, idle GPUs, no engine (`idle.json`, median of 5, GiB/s):

| copy | GiB/s |
|---|---|
| host memcpy, one thread, ordinary -> ordinary / `/dev/shm` -> ordinary | 4.81 / 4.87 |
| host -> GPU 1, one copy, pageable | 4.41 |
| host -> GPU 1, one copy, pinned / registered `/dev/shm` | 11.50 / 11.50 |
| host -> GPU 1, 1 MiB pieces / 64 KiB pieces, registered `/dev/shm` | 11.42 / 11.01 |
| host -> GPU 1, 64 KiB pieces, pinned | 10.71 |
| GPU 1 -> host, one copy, pinned / registered `/dev/shm` | 12.29 / 12.28 |
| GPU 1 -> host, 64 KiB pieces, registered `/dev/shm` | 11.34 |
| GPU 0 -> GPU 1, one copy (15 s, 1,868 copies: median 249, p5–p95 248–250) | 258 |
| GPU 0 -> GPU 1, 64 KiB pieces, same batched call | 63.8 |

The first GPU 0 -> GPU 1 copy of a process took 0.3–0.4 s for the 2 GiB (4.8–6.5 GiB/s, once per run).

Part 2, GPU 1 computing in the same process (`busy_same.json`): host -> GPU 64 KiB pieces 10.89, one copy
11.50; GPU -> host 11.67; GPU -> GPU 258.8 GiB/s — the same as idle. Matrix products per second: 229 / 227
with no copy, 227 during host -> GPU (64 KiB), 225 (one copy), 225 during GPU -> host, 217 during GPU -> GPU.

Part 3, stock Qwen3-8B engine on GPU 1 (vLLM 0.30.0, bfloat16, 16 GiB KV pool, no kvcached, no connector)
decoding 16 streams, 1,024-token prompts, 5,500 output tokens each (not the 4,500 planned: at 17–23 ms per
token 4,500 would have ended before the last phase); copies from a second process, no MPS, back to back for
the whole phase (`beside_decode.json`, `decode_tokens.jsonl`; control `decode_tokens_control.jsonl`). Decode
is compared with the control at the same output positions of the same streams:

| phase (15 s; last 10 s) | copy GiB/s, median (p5–p95) | decode ms/token | control, same positions | difference |
|---|---|---|---|---|
| no copy | – | 16.93 | 16.92 | 0.0 % |
| host -> GPU 1, 64 KiB pieces | 10.86 (10.2–11.3) | 21.09 | 18.28 | +15.4 % |
| no copy | – | 19.15 | 19.12 | +0.2 % |
| GPU 0 -> GPU 1, one copy | 259.0 (258.1–259.7) | 25.39 | 19.84 | +28.0 % |
| no copy | – | 20.61 | 20.58 | +0.1 % |
| GPU 1 -> host, 64 KiB pieces | 11.64 (10.9–12.1) | 21.76 | 21.35 | +1.9 % |
| host -> GPU 1, one copy | 11.49 (11.49–11.49) | 25.37 | 22.28 | +13.9 % |

Largest gap between two tokens of a stream in any phase: 27.2 ms (GPU -> GPU phase); no stall.

Addition, several GPUs at once (`multi.json`, host -> GPU from pinned host RAM, total GiB/s): GPU 1 alone
11.50; GPUs 0+1 11.52; GPUs 2+3 11.53; GPUs 0+2 23.0; GPUs 0+3 23.0; all four 23.04.

Against the predictions:
1. Host memcpy 4.8 GiB/s: just under the 5–8 predicted; ordinary for one core of this CPU. Host RAM is not
   slow, and reading `/dev/shm` is as fast as reading ordinary memory.
2. **Wrong.** One copy from pinned or registered host RAM is 11.5 GiB/s, not 15–24. Pinned and registered
   are equal (right); pageable 4.41 (right, and it equals the host memcpy speed).
3. The number is right (11.0 GiB/s, D5's 11.5 is reproduced without an engine) but **the reason I gave is
   wrong**: 64 KiB pieces cost 4–7 % against one copy. The limit is the same for every way of copying.
4. Right: GPU -> host 11.3–12.3 GiB/s.
5. Right: 258 GiB/s, 22 times the host -> GPU speed. In 64 KiB pieces 64 GiB/s; here the pieces do matter.
6. Right: copies unchanged; matrix products −1 % (host <-> GPU) and −4 to −5 % (GPU -> GPU).
7. **Wrong for the copies**: a second process beside a decoding engine copies at the idle speed, with the
   same spread. Decode: +14–15 % per token during host -> GPU (inside the 5–20 % predicted), +28 % during
   GPU -> GPU (above it), +2 % during GPU -> host (below it).
8. Right: control 18.28 / 19.84 / 21.35 / 22.28 ms per token against 18.3 / 19.9 / 21.3 / 22.2 predicted.
9. Half right: GPUs on different pairs add up (0+2 and 0+3: 23.0), but GPUs 0+1 and GPUs 2+3 share one
   11.5 GiB/s, and all four carry 23.0, not 30 or more.

What follows:
- 11.5 GiB/s is a limit of the path between host RAM and a pair of GPUs: the same number for every source
  of pinned memory, every piece size and both directions, exact to 0.01 across repetitions, shared by GPUs
  0 and 1 and by GPUs 2 and 3, and doubled across the two pairs. This is what a PCIe 3.0 x16 link carries
  (15.75 GB/s on paper), and Cascade Lake has PCIe 3.0 only. The "gen 4 width 16" the guest reports is the
  GPU's own link. [inference: the host's wiring is not visible from the guest; the measurements show two
  shared 11.5 GiB/s paths, the PCIe 3.0 reading is mine.] Not remote host RAM, not the way vLLM copies.
- D5's 0.087 s per GiB is therefore this machine's ceiling for a load from host RAM, not something to tune
  in vLLM. The 1P1D pair of D8–D12 has prefill on GPU 0 and decode on GPU 1, which share one path; with both
  engines on a host-RAM tier, decode belongs on GPU 2 or 3.
- GPU -> GPU over NVLink is not the limit of the NIXL path: D4's 14–27 GB/s is 10–20 times below one plain
  copy and 2–4 times below the batched call in 64 KiB pieces.
- Not explained: why continuous host -> GPU copies from a second process cost decode 14–15 % while GPU ->
  host copies at the same rate cost 2 %, and whether a copy issued inside the engine costs the same.
  GPU -> GPU writes 259 GiB/s into GPU 1's memory while decode reads the 15.3 GiB of weights every 17–23
  ms, so competition for GPU memory bandwidth would fit the 28 % [inference, not tested]; the matrix
  products of part 2, which read little memory, lose 4–5 %.
- The copy phases are the worst case (the link busy for 15 s). One load of 14,336 earlier tokens is 2 GiB:
  0.17 s from host RAM, 8 ms from another GPU in one copy.

Third addition, written Dec 8 2026 04:26 UTC before it is run. Jiaxuan: why does a GPU -> GPU copy slow
decode, and does it also when another process does the copy? Part 3 already had the copy in another process
(+28 %); part 2 had it in the same process, but against matrix products, which read little GPU memory.
Test, no engine, GPUs 0 and 1 idle (`bench_xfer.py --busy-kind`, `--busy-only`; `scripts/xfer_join.py`): work
on GPU 1 is either the matrix products of part 2 or a copy of 4 GiB from one place in GPU 1's memory to
another (nothing but reading and writing GPU memory); the copies of part 3 run either in the same process
or in a second process; one more phase copies GPU 1 -> GPU 0 (GPU 1 as the source). Work done per second in
each phase against the no-copy phases of the same run. Two variables, each changed alone: what the work is,
and which process copies.
**Prediction 10:** GPU 1 copies inside its own memory at 400–700 GiB/s.
**Prediction 11:** the memory-copy work loses 15–35 % while 259 GiB/s arrive from GPU 0 and 10–30 % while
GPU 1 is the source, in the same process as much as from a second process (within 5 points): the cost is
GPU memory traffic, not the second process. The matrix products lose under 10 % in both.
**Prediction 12:** host -> GPU costs both kinds of work 10–20 % when a second process copies and under 5 %
when the same process does; GPU -> host under 5 % in all four cases. That is, the 14–15 % that host -> GPU
cost decode in part 3 comes from two processes taking turns on the GPU. (I cannot say why GPU -> host
would differ; this prediction only carries part 3's numbers over.)

Fourth addition, written Dec 8 2026 04:35 UTC after the third had run (outcome below) and before this is
run. Neither kind of work lost more than 1 % to host -> GPU copies, from either process, so prediction 12
is wrong and decode's 14–15 % is still open. A guess that can be tested: a decode step issues many small
GPU operations, and the commands for them travel from the host to the GPU on the same link, in the same
direction, as a host -> GPU copy; the two kinds of work above issue one large operation every 4–6 ms.
Test: a third kind of work (`--busy-kind small`), 1,000 additions on a 1,024-element tensor per round, in the
same process as the copies.
**Prediction 13:** this work loses 10–20 % during host -> GPU copies (both ways of copying), under 5 %
during GPU -> host, and under 5 % during GPU -> GPU in either direction.

Fifth addition, written Dec 8 2026 04:37 UTC before it is run. Jiaxuan: and GPU 0 -> GPU 2? The memory-copy
work stays on GPU 1 (one process); a second process runs the same copy phases between GPU 0 and GPU 2 and
between host RAM and GPU 2, so no copy reads or writes GPU 1's memory.
**Prediction 14:** GPU 0 -> GPU 2 runs at 245–260 GiB/s like GPU 0 -> GPU 1 (the guest shows the same 12
links between every pair), and the work on GPU 1 loses under 2 % in every phase.

**Outcome of the third, fourth and fifth additions (Dec 8 2026, 04:27–04:41 UTC; `results/d13/why_*.json`).**
No engine. Work on GPU 1 per second in each copy phase against the no-copy phases of the same run (these
stay within 0.2 % of each other for the memory copy, 1.4 % for the matrix products and the small
operations). GPUs back at 0 MiB afterwards.

| work on GPU 1 (alone) | copies issued by | host -> GPU 1, 64 KiB | host -> GPU 1, one copy | GPU 1 -> host | GPU 0 -> GPU 1 | GPU 1 -> GPU 0 |
|---|---|---|---|---|---|---|
| 4 GiB copy inside GPU 1's memory (160.8 per s = 643 GiB/s) | same process | −1.1 % | −1.0 % | −1.2 % | −27.6 % | −6.4 % |
| the same | second process | −1.0 % | −1.0 % | −1.1 % | −28.1 % | −6.3 % |
| 8192x8192 matrix products (226 per s) | same process | −0.2 % | −0.8 % | −1.0 % | −4.4 % | −4.7 % |
| the same | second process | −0.1 % | −0.8 % | −1.1 % | −4.4 % | −4.8 % |
| 1,000 small additions per round (122 rounds per s) | same process | −3.4 % | −4.2 % | −2.1 % | −3.5 % | −2.6 % |

Copy speeds as in part 1, with one exception: GPU 1 -> GPU 0 falls from 246–249 GiB/s to 87 GiB/s while
GPU 1 is copying inside its own memory (both processes arrangements).

Fifth addition, the memory copy on GPU 1 while a second process copies between GPU 0, GPU 2 and host RAM:
GPU 0 -> GPU 2 249.5 GiB/s, GPU 2 -> GPU 0 249.9, host -> GPU 2 10.9 / 11.5, GPU 2 -> host 11.7 GiB/s; the
work on GPU 1 changes by 0.0 to −0.1 % in every phase.

Against the predictions:
10. Right: 643 GiB/s copied inside GPU 1, i.e. about 1,286 GiB/s read plus written (the A100's memory is
    specified at 1,555 GB/s = 1,448 GiB/s).
11. Right for copies into GPU 1: −28 % for the memory copy from either process (0.5 points apart), −4 % for
    the matrix products. **Wrong for GPU 1 as the source**: −6 %, not 10–30 %; there the copy gives way
    (87 instead of 246 GiB/s) rather than the work.
12. **Wrong.** Host -> GPU costs both kinds of work 0–1 % from a second process as from the same process.
13. **Wrong.** Many small operations lose 3–4 % to host -> GPU, 2 % to GPU -> host, 3 % to GPU -> GPU.
14. Right: 249.5 GiB/s between GPUs 0 and 2, and no effect on GPU 1.

What follows:
- A copy arriving from another GPU slows work on the receiving GPU in proportion to how much that work
  reads and writes GPU memory, and it makes no difference which process issues the copy. With the memory
  copy alone GPU 1 moves 1,286 GiB/s; during the incoming copy its own traffic is 929 GiB/s and 257 GiB/s
  arrive, 1,186 in total. Decode with 16 streams reads the 15.3 GiB of weights once per 17 ms step (about
  900 GiB/s) and lost the same 28 % in part 3. [inference: the copy and the work share the GPU memory's
  bandwidth; the totals fit, the inside of the GPU is not visible.]
- A copy that does not touch a GPU's memory does not slow that GPU (fifth addition).
- Decode's 14–15 % during host -> GPU copies (part 3) is **not reproduced** by any of the three kinds of
  work and is not explained. It was measured once, with the copy issued by a second process; whether a
  load issued by the engine itself costs the same is not measured.
- The cost is per byte moved, not per load: in part 3 a 2 GiB load from another GPU is 8 ms at +28 %, from
  host RAM 0.17 s at +15 %.

Sixth addition, written Dec 8 2026 05:10 UTC before it is run. Part 3's +14–15 % for decode during host ->
GPU copies was measured once and none of the synthetic kinds of work reproduced it. Jiaxuan's guess: the
path that GPUs 0 and 1 share. In part 3 only GPU 1 received host traffic, so the guess becomes: the
engine's own traffic with GPU 1 (inputs and operations going down, tokens coming up) waits behind the copy
on that path. The other candidate is something inside GPU 1 (for example its copy engine, which the
engine's own small copies also use).
Test: the engine and load of part 3 on GPU 1 (stock Qwen3-8B, 16 GiB KV pool, 16 streams, 1,024-token
prompts, 5,500 output tokens), the same seven phases as part 3 from a second process
(`bench_xfer.py --plan part3`), and one variable: the GPU the copies go to and come from.
- control: no copies (a new one, on this start of the engine).
- to GPU 1 (copies GPU 0 -> GPU 1 in the GPU -> GPU phase): a repeat of part 3.
- to GPU 0 (GPU 2 -> GPU 0): same path to the host as GPU 1, nothing touches GPU 1's memory.
- to GPU 2 (GPU 3 -> GPU 2): the other path, nothing touches GPU 1.
Decode's time per token in each phase against the control at the same output positions.
**Prediction 15:** the repeat gives part 3's numbers within 3 points: +14–15 % during host -> GPU 1 (both
ways of copying), +2 % during GPU 1 -> host, +28 % during GPU 0 -> GPU 1.
**Prediction 16:** copies to and from GPU 0 slow decode on GPU 1 by under 5 % in every phase, and copies
to and from GPU 2 by under 2 %. That is, I expect the cause to be inside GPU 1 and not the shared path:
two flows through one PCIe switch usually take turns, so the engine's small transfers should not wait long
behind a copy to the other GPU. Low confidence (about 60 %). If host -> GPU 0 costs decode 8 % or more and
host -> GPU 2 does not, the guess about the shared path is right and this prediction is wrong.

**Outcome of the sixth addition (Dec 8 2026, 05:11–05:17 UTC; `results/d13/path_*`, `scripts/run_d13_path.sh`).**
Engine on GPU 1 as in part 3, a new control on this start of the engine. Decode's time per token against
the control at the same output positions; the three no-copy phases of every run are within 0.1 % of the
control. Copy speeds are the idle ones in every run (host -> GPU 10.9 / 11.5, GPU -> host 11.7, GPU -> GPU
249–259 GiB/s). GPUs back at 0 MiB afterwards.

| copies go to / come from | host -> GPU, 64 KiB | host -> GPU, one copy | GPU -> host | GPU -> GPU into it |
|---|---|---|---|---|
| GPU 1 (decode's GPU), part 3 | +15.4 % | +13.9 % | +1.9 % | +28.0 % |
| GPU 1, repeat | +13.1 % | +12.2 % | +1.6 % | +27.8 % |
| GPU 0 (same path to the host) | +0.2 % | +0.2 % | +0.2 % | 0.0 % (GPU 2 -> GPU 0) |
| GPU 2 (other path) | 0.0 % | +0.1 % | +0.1 % | +0.1 % (GPU 3 -> GPU 2) |

- Prediction 15: right. The repeat is within 2.3 points of part 3 in every phase; the +12–15 % during host
  -> GPU is real and repeatable.
- Prediction 16: right. A copy at 11.5 GiB/s to GPU 0, which fills the path GPUs 0 and 1 share, costs decode
  on GPU 1 0.2 %. The shared path is not the cause; the cost appears only when the host -> GPU copy goes
  into decode's own GPU.

Seventh addition, written Dec 8 2026 05:18 UTC before it is run. What inside GPU 1? A decode step makes
small copies of its own between host RAM and the GPU (inputs down, sampled tokens up); the three synthetic
kinds of work made none. Guess: those small copies wait behind the large copy when both go into the same
GPU. Test, no engine (`--busy-kind roundtrip`, `scripts/xfer_join.py`): one process on GPU 1 repeats a
4 KiB host -> GPU copy and a 4 KiB GPU -> host copy and times each; a second process runs the part-3
phases first to GPU 1, then to GPU 0.
**Prediction 17:** while the large host -> GPU copy goes into GPU 1, the median time of the small host ->
GPU 1 copy rises from under 0.1 ms to 0.5 ms or more, and the small GPU 1 -> host copy changes by less
than 20 %; during the large GPU 1 -> host copy the small copies in both directions rise by less than
0.3 ms; with the large copies going to GPU 0 nothing changes by more than 20 %. Low confidence.

**Outcome of the seventh addition (Dec 8 2026, 05:19–05:23 UTC; `results/d13/small_*`).** No engine. One
process on GPU 1 times a 4 KiB copy in each direction (3,241 pairs per second with no large copy; median
0.021 ms each way); a second process runs the large copies. GPUs back at 0 MiB afterwards.

| large copy | small host -> GPU 1, median / p99 ms | small GPU 1 -> host, median / p99 ms | pairs per second |
|---|---|---|---|
| none | 0.021 / 0.028 | 0.021 / 0.027 | 3,241 |
| host -> GPU 1, 64 KiB pieces | 0.026 / 0.037 | 0.027 / 0.036 | −3.7 % |
| host -> GPU 1, one copy | 0.026 / 0.037 | 0.027 / 0.035 | −3.6 % |
| GPU 1 -> host, 64 KiB pieces | 0.056 / 0.067 | 0.745 / 0.797 | −67.1 % |
| GPU 0 -> GPU 1 | 0.022 / 0.027 | 0.022 / 0.034 | −0.6 % |
| host -> GPU 0 (64 KiB; one copy) | 0.025 / 0.036 | 0.025 / 0.038 | −2.7 %; −2.8 % |
| GPU 0 -> host | 0.029 / 0.039 | 0.029 / 0.039 | −6.3 % |
| GPU 2 -> GPU 0 | 0.021 / 0.027 | 0.021 / 0.026 | +0.2 % |

- Prediction 17: **wrong, and the other way round.** A large host -> GPU 1 copy adds 0.005 ms to a small
  copy in either direction. It is the large GPU 1 -> host copy that holds up the small GPU 1 -> host copy,
  by 0.72 ms (35 times longer).
- So small copies waiting behind the large one do not explain decode's +12–15 % during host -> GPU: at
  0.005 ms each a step would need about 500 of them to lose 2.4–2.8 ms.
- They may explain the small cost in the other direction: decode lost 0.35–0.40 ms per step during GPU ->
  host copies, which is what one small GPU -> host copy per step (the sampled tokens) would lose if it
  waited about half of the 0.72 ms on average [inference, not tested].
- Large copies to and from GPU 0 add 0.004–0.008 ms to a small copy on GPU 1: the shared path is visible,
  at a size that does not matter for decode (sixth addition: 0.2 %).

Where the +12–15 % stands after the sixth and seventh additions: measured twice; only when the host -> GPU
copy goes into decode's own GPU; not the path shared with GPU 0, not anything on the host side (the same
host traffic to GPU 0 costs nothing), not GPU memory traffic (11.5 GiB/s is under 1 % of it), not small
copies waiting, and not reproduced by work made of large kernels, of 1,000 small kernels issued one by one,
or of small copies. Not tried: work in which the GPU, not the CPU, is the limit while it runs thousands of
short kernels per step, as a decode step does; a copy issued by the engine itself; MPS.

### D14. Baseline on 1P3D with the Qwen-Bailian coder load, LMCache multiprocess connector (Dec 8 2026)

**Decisions (Jiaxuan, Dec 8 2026).** The public trace is the Qwen-Bailian coder trace, not AgentX (AgentX is
recorded on the client side and its prompts do not fit here; see Loads). The request rate is scaled by
keeping one session in four, request sizes unchanged; 30 minutes (trace minutes 52-82, cut by
`scripts/bailian_window.py` into `traces/bailian_coder_q4_30min.jsonl`: 2,866 requests, 1.59 per second,
1,936 sessions, 39 % later turns). Only the baseline is run on GPUs; "in use", "JIT simulated" at three link
speeds and the late turns are simulated from the run's request log, as for the 1P1D figure of D10
(`scripts/sim_jit.py`). The baseline uses the LMCache multiprocess connector and must offload KV to host
RAM; the host-RAM pool may be raised to 256 GiB and host RAM must not limit the result.

**Setup** (`scripts/serve_lmc.sh up 3`, `scripts/run_d14.sh`, `scripts/replay_bailian.py`).
- Qwen3-8B, stock vLLM 0.30.0, `--max-model-len 40960`. Prefill on GPU 0 (KV pool = vLLM's default, 0.9 of
  the GPU). Decode on GPUs 1, 2, 3, each `--kv-cache-memory-bytes 20G`. No kvcached.
- One LMCache server process (lmcache 0.5.5, `lmcache server`, ZMQ, 4 worker threads, chunk 256 tokens,
  LRU), shared by the four engines; every engine runs `LMCacheMPConnector` with `kv_role = kv_both`.
  Prefill stores a prompt's KV in the server's host-RAM pool; decode looks the prompt up there and loads
  what it finds into its own GPU, and computes the rest itself. Host-RAM pool 256 GiB, eviction starts at
  95 % and frees 5 % (defaults: 80 % and 20 %). The machine has 334 GiB of host RAM, 327 GiB free before
  the start.
- Replay: requests with trace time >= -600 s are sent at their trace time; the 600 s before 0 are warm-up
  and not measured. A later turn also waits for its parent request to finish. Prompts are built from the
  trace's block ids (16 fixed token ids per id), output length forced to the trace's. Each request goes to
  prefill with `max_tokens = 1`, then to the decode engine `session mod 3`.
- Known difference from the trace: the previous answer inside the next prompt is the trace's tokens, not the
  tokens generated here, so decode's KV of its own answer is never reused.

**Found while bringing it up (06:36-06:58 UTC, before the run).**
- lmcache 0.5.9 (latest release) does not work with vLLM 0.30.0's torch 2.13.0 here: its compiled
  extension `lmcache.cuda_ops` fails to load (undefined symbol; it is built for a newer torch), the server
  falls back to a torch-only copy path, and the server process dies with a segmentation fault in
  `torch_ops/mp_mem_kernels.py: _transfer_per_layer_fused` during the first retrieves. Seen four times
  (1 and 4 worker threads, lazy and eager pool allocation, `save_unfull_chunk` on and off).
- lmcache 0.5.5 (released Sep 12 2026, ten days before vLLM 0.30.0) loads its extension and works. Smoke
  test, 1 prefill + 1 decode, the first 60 warm-up requests of the load (3 requests/s, twice the run's
  rate): no error, server alive; decode reported 92.7 % of all prompt tokens as cached (LMCache stores
  whole 256-token chunks, and a prompt's last chunks are sometimes not stored yet when decode asks);
  prefill's answer to decode's first token p50 346 ms, p90 428 ms; send to prefill's answer p50 542 ms,
  p90 1,392 ms; decode 24.5 ms per output token (median) with up to about 20 requests decoding.
- Host-RAM pool. The 3,725 replayed requests have 553,781 distinct 16-token blocks = 1,217 GiB of KV, of
  which 192,589 blocks (423 GiB) are used again later. No pool on this machine holds everything, so
  something is always evicted. A least-recently-used pool replayed offline over the block ids (requests in
  trace order, no service times): 128 GiB loses 17.8 % of the reused blocks before their reuse, 192 GiB
  12.1 %, 256 GiB 8.3 % (202 of the 1,124 measured later turns lose some), 280 GiB 6.9 %. Keeping each
  reused block exactly from its first to its last use would need 119 GiB at most, but that needs
  knowledge of the future. So host RAM does limit reuse a little even at 256 GiB; the run reports how
  much, and a prefix that was evicted is computed again by prefill.

**Prediction (written 06:59 UTC Dec 8, before the run; not changed afterwards).**
1. The run finishes with no failed request and the LMCache server stays up.
2. Decode GPU memory in use by the requests being decoded, mean over the 30 measured minutes:
   decode 0 (sessions mod 3 = 0) about 9.6 GiB, decode 1 about 12.8 GiB, decode 2 about 6.9 GiB; sum
   29 GiB of the 60 GiB of KV pools (the offline estimate with 0.1 s + 20 ms per output token). I expect
   the measured sum between 22 and 36 GiB. Decode 1 reaches its 20 GiB pool and has requests waiting at
   some samples; decode 2 never does.
3. Decode finds at least 85 % of all prompt tokens in LMCache or in its own prefix cache.
4. "JIT simulated" is less than 1 GiB above "in use" per decode engine on average at each of the three
   link speeds, so just-in-time loading would hold about half of the 60 GiB the baseline holds.
5. Late turns (load of the earlier KV longer than the time prefill took), counted over turns whose earlier
   KV is at least one 256-token chunk: 40-65 % at PCIe 3.0 (11.5 GiB/s, measured on this machine),
   15-35 % at PCIe 4.0 (23 GiB/s, assumed), 5-20 % at PCIe 5.0 (46 GiB/s, assumed). More than in D10
   (46 % / 4 % / 0 %) at the faster links, because here the earlier KV is often 5-13 thousand tokens while
   the new part is a few hundred, so prefill is short.
6. Fewer than 10 % of the early loads wait for room in a 20 GiB pool.

**Outcome (run `base`, Dec 8 2026, started 07:02:44 UTC; measured 30 minutes 07:12:47-07:42:47; the last
answers finished 07:49:32).** One run, not repeated. Files: `results/d14/base.jsonl` (one line per request),
`base_<engine>.csv` (samplers, 0.5 s), `base_*_metrics_{before,after}.txt`, `base_summary.json`;
figure `results/fig_d14_1p3d.png` (`scripts/fig_d14.py`). The engines and the LMCache server were the ones
used two minutes earlier for a 120-request smoke test of the whole setup (the first 120 warm-up requests);
they were not restarted. Stopped after the run; GPUs back at 0 MiB.

What was run: 3,725 requests sent (859 warm-up, 2,866 measured), none failed, every answer has exactly
the trace's output length. The LMCache server stayed up. Host RAM available never under 51.0 GiB with the
256 GiB pool fully pinned. GPU memory in use on each decode GPU was 38.3-38.4 GiB from start to end: the
baseline holds its whole KV pool all the time.

Taken apart, measured 30 minutes:

| | decode 0 | decode 1 | decode 2 | sum |
|---|---|---|---|---|
| requests | 915 | 1,041 | 910 | 2,866 |
| KV pool held by the baseline, GiB | 20 | 20 | 20 | 60 |
| in use, mean, from the request log, GiB | 11.7 | 14.2 | 6.4 | 32.2 |
| in use, mean, vLLM's gauge x pool, GiB | 11.7 | 14.1 | 6.4 | 32.1 |
| in use, mean, first 900 s / last 900 s (gauge), GiB | 9.0 / 14.3 | 9.9 / 18.2 | 4.2 / 8.7 | 23.1 / 41.2 |
| share of the time at the 20 GiB pool | 12.0 % | 26.5 % | 0.4 % | |
| requests waiting in the engine, max | 17 | 66 | 7 | |
| prefill's answer -> first token, p50 / p90 / max, s | 0.32 / 17.5 / 40.6 | 0.46 / 98.2 / 211.8 | 0.26 / 0.41 / 8.1 | |
| requests with that time over 2 s | 152 | 478 | 15 | 645 |
| decode time per output token, median, ms | 24.6 | 31.9 | 19.9 | |
| JIT simulated, mean, PCIe 3.0, GiB | 11.8 | 14.3 | 6.5 | 32.6 |

- The two "in use" lines agree within 0.1 GiB per engine, so the line computed from the request log
  (prompt tokens growing to prompt + output tokens between the first and the last token) is what vLLM
  itself counts as used blocks.
- Decode 1 was at its pool from about 780 s and without interruption from about 1,110 s to the end, with
  a queue that kept growing (66 waiting at most). Decode 0 was at its pool from about 960 s to 1,470 s
  and recovered. Decode 2 touched 20 GiB once, around 1,520 s. 80 of the 2,866 requests were sent more
  than 1 s after their trace time because their parent request had not finished (p99 41 s late).
  Why decode 1 fell behind [inference from the numbers above, not tested]: its requests needed 908,112
  output tokens in 1,800 s = 504 tokens/s; at the pool limit it ran 14 requests on average at
  31.9 ms per token = about 440 tokens/s.
- Decode reported 95.1 % of all prompt tokens as cached (from LMCache or its own prefix cache).
- Simulated from this log (`sim_jit.lines`, each engine's 20 GiB pool as a hard limit): "JIT simulated"
  is 0.33 / 0.35 / 0.36 GiB above "in use" for the three engines together at PCIe 3.0 / 4.0 / 5.0,
  mean 32.6 GiB against the 60 GiB the baseline holds: 27.4 GiB (46 %) less on average; about 37 GiB less in
  the first 900 s and about 18 GiB less in the last 900 s. An engine at its pool limit saves nothing: of the
  1,349 early loads, 147 waited for room (median 24 s) and 158 were not done early at all because there
  was no room until their request started decoding.
- Late turns. A turn counts as having earlier KV if prefill reported at least one 256-token chunk of its
  seen prefix as cached (1,357 of the 2,866). The time prefill took for them: p10 76, p50 244,
  p90 1,019 ms; the earlier KV: p10 0.07, p50 0.74, p90 1.65 GiB.

  | link | load of the earlier KV, p50 / p90, ms | late turns | late by p50 / p90 / max, ms |
  |---|---|---|---|
  | PCIe 3.0, 11.5 GiB/s (measured on this machine) | 109 / 203 | 254 (18.7 %) | 89 / 137 / 154 |
  | PCIe 4.0, 23 GiB/s (assumed, 2x) | 77 / 131 | 168 (12.4 %) | 45 / 66 / 73 |
  | PCIe 5.0, 46 GiB/s (assumed, 4x) | 61 / 95 | 112 (8.3 %) | 20 / 33 / 35 |

  Only the 1,053 turns whose decode started within 2 s of prefill's answer (no queue on decode):
  214 (20.3 %), 144 (13.7 %), 95 (9.0 %). First 900 s only (677 turns): 17.9 %, 11.5 %, 7.7 %.
  The fixed part of a load (34 ms) and the 15 ms per GiB that do not depend on the link are from D10.
- Host RAM did limit reuse, at 256 GiB. Of the input tokens in the measured window, 61.0 % are a prefix
  that an earlier replayed request already had; prefill reported 85.2 % of those as cached and computed
  the other 14.8 % again (1.48 million tokens, 204 GiB of KV; 19 % of the 7.88 million tokens prefill
  computed). By how long the prefix had been idle (later turns whose parent was replayed, time since the
  parent finished):

  | idle | turns | seen-prefix tokens reused by prefill |
  |---|---|---|
  | under 60 s | 389 | 98.6 % |
  | 60-300 s | 355 | 87.3 % |
  | 300-480 s | 78 | 1.4 % |
  | 480-900 s | 86 | 1.7 % |
  | over 900 s | 46 | 3.8 % |
  | prefix from another session, or parent not replayed | 696 | 92.6 % |

  So the pool kept KV for about five minutes. LMCache's own counters: 42,882 chunks evicted (1,508 GiB
  at 256 tokens per chunk) from the server's start to the end of the run, pool 94.8 % full. That is more
  than the 1,217 GiB of distinct prompt KV counted before the run; the three decode engines also store
  (11,670 store calls, against 6,758 from prefill; what they store was not checked). The 352 turns with
  a seen prefix of at least 256 tokens of which under 90 % was reused are counted above as turns without
  earlier KV; prefill took p50 556 ms for them. With a store that keeps KV longer there would be more
  turns with earlier KV (at least the 210 idle for over 300 s) and less prefill work; whether those
  turns would be late was not measured.

Predictions against the outcome:
1. Right: no failed request, server up.
2. The sum is right (32.2 GiB, predicted 29, range 22-36); per engine 11.7 / 14.2 / 6.4 against 9.6 /
   12.8 / 6.9. Decode 1 reached its pool and queued: right, and far more than the offline estimate
   (26.5 % of the time against 12.1 %), because decode is slower under load than the 20 ms per token
   assumed. "Decode 2 never": wrong (0.4 % of the time). Not predicted: decode 0 at its pool for 12 % of
   the time.
3. Right: 95.1 %.
4. Right: 0.10-0.12 GiB per engine. "About half of 60 GiB": 32.6 GiB, 54 %.
5. Wrong at PCIe 3.0 (18.7 %, predicted 40-65 %) and at PCIe 4.0 (12.4 %, predicted 15-35 %); right at
   PCIe 5.0 (8.3 %, predicted 5-20 %). Prefill took longer for these turns than I assumed (p50 244 ms,
   I assumed 100-150 ms). By tokens prefill had to compute: 0-300 tokens p50 47 ms / p90 561 ms; 300-1,000
   137 / 649; 1,000-3,000 214 / 830; 3,000-8,000 478 / 865; over 8,000 976 / 1,511. The p90 values at
   small sizes are waiting behind other requests on the one prefill engine [inference; not separated
   from the time prefill spends storing KV in LMCache].
6. Wrong: 147 of 1,349 early loads waited for room (10.9 %), and 158 more (11.7 %) found no room at all;
   both come from the engines at their pool limit.

What this run supports, on this machine and this load:
- With sessions fixed to a decode engine and 20 GiB pools, the baseline holds 60 GiB of decode GPU
  memory for KV and uses 32.2 GiB of it on average; loading just in time would hold 32.6 GiB in
  simulation. The unused part is not where it is needed: in the last 900 s decode 1 was full with a
  growing queue while decode 2 used 8.7 of its 20 GiB.
- With just-in-time loading at the link speed measured here, 19 % of the turns with earlier KV would
  start decoding late, by 89 ms at the median and 154 ms at most; 12 % and 8 % at two and four times
  the link speed (assumed, not measured).
Not shown by this run: any measured just-in-time arm (all of it is simulation from the baseline's log,
open loop: a late turn delays nothing after it and a load slows nothing); a second run of the baseline;
a host-RAM store large enough to keep every reusable prefix; lmcache 0.5.9 or its `save_unfull_chunk`
option, which crashed here.

### D15. Does a decode engine with just enough GPU memory perform like the baseline? Static pools per segment, with and without an oracle early load (Dec 8 2026)

**Question and decisions (Jiaxuan, Dec 8 2026).** D14 says how much decode GPU memory just-in-time loading
would hold; it measured no just-in-time arm. D15 checks only the performance side: if decode is given just
the KV pool a stretch of load needs plus a margin, is a request as fast as with the baseline's 20 GiB pool?
The pool does not change during a run: a load is cut into segments, and each segment is rerun on its own
with a static pool, after a warm-up. Decided by Jiaxuan:
- Two loads. Experiment 1: the constructed load of D10, its first three rate steps (0.17, 0.33, 0.43 new
  sessions per second); the last step (0.50) is left out because the baseline queues there. Experiment 2: a
  few minutes of the Qwen-Bailian coder load as one decode engine of D14 saw it (the sessions with
  session mod 3 = 2, "decode 2", the engine that was on GPU 3), cut into segments, on that decode engine
  and prefill only.
- Pool of the "just enough" arms = the segment's peak KV in use + 15 %.
- With and without early load, and the early load is done by an oracle (it knows the load file, so the
  earlier KV is on decode's GPU when the turn arrives). No prediction policy is tested here.
- Same environment as D14: stock vLLM 0.30.0 with the LMCache multiprocess connector.
- The peak is measured again in a run without the limit (arm A of each segment), not taken from D10 / D14.

**Arms, per segment.**
- A: decode KV pool 20 GiB (the baseline), no early load.
- B: decode KV pool = peak KV in use in A's run of this segment * 1.15, rounded up to 0.1 GiB, at most
  20 GiB; no early load.
- C: the pool of B, plus the oracle early load.
Between A and B only the pool changes; between B and C only the early load.

What the pool changes in stock vLLM: blocks of a finished request stay in decode's prefix cache until the
pool needs them. With 20 GiB most sessions find their earlier turns still on decode's GPU at the next turn.
With a smaller pool more of them have been dropped, and decode loads them from the LMCache server's host
RAM when the turn arrives, after prefill has answered (that is a just-in-time load without early start).
In arm C the tool sends decode a one-token request holding only the turn's earlier KV, timed to finish at
the turn's send time, so the load happens before the turn.

**Setup** (`scripts/run_d15.sh`, `scripts/loadgen_lmc.py`, `scripts/replay_bailian.py`, `scripts/d15_check.py`).
- Qwen3-8B, 1 prefill (GPU 0, vLLM's default pool) + 1 decode (GPU 3, `--kv-cache-memory-bytes` = the arm's
  pool), one LMCache server (lmcache 0.5.5, host-RAM pool 256 GiB allocated as needed, chunk 256 tokens,
  4 worker threads), `LMCacheMPConnector`, `kv_role = kv_both`, as in D14. Everything is stopped and started
  again for every run, so every run starts with empty caches.
- Experiment 1: sessions as in D10 (6 turns, first prompt 4,096 tokens, 512 new tokens per later turn, 256
  output tokens, 5 s between a turn's end and the next turn, seed 0; the next prompt holds the tokens decode
  returned). One rate per run: 90 s warm-up at that rate, 120 s measured, 15 s more in which turns are still
  started; start times are the same in every arm. Each turn goes to prefill with `max_tokens = 1`, then to
  decode. (D10 used NIXL pull between the engines; here the KV goes through the LMCache server, so D10's
  times are not the reference: arm A is.)
- Experiment 2: trace time 1,080-1,440 s of the D14 load file, sessions mod 3 = 2, in three segments of
  120 s (46, 75, 74 requests). Per run: the requests of the 300 s before the warm-up go to prefill only, so
  that their KV is in host RAM as it would be in a longer run; then 180 s of warm-up, the 120 measured
  seconds and 15 s more are replayed at trace times through prefill and decode. With this, 23 / 40 / 39 of
  the measured requests have a seen prefix of at least one chunk (dry run).
- Oracle early load: Experiment 1, sent when the previous turn has finished and timed to end at finish +
  5 s; Experiment 2, timed to end at the turn's trace time, and skipped if the request that first held the
  prefix was answered by prefill less than 0.5 s earlier. Lead = 1.2 * (fixed + per-GiB time of a load,
  fitted in the smoke test below).
- A run counts only if: no failed request, no preemption on decode, vLLM's KV usage gauge stays under 98 %
  of the pool, no request is sent more than 1 s after its planned time, and the LMCache server evicts
  nothing (so host RAM does not limit the result). A run that fails this is reported and repeated with a
  larger margin, which is then recorded.
- Run-to-run spread: arm A of the busiest segment of each experiment is run twice.
- Planned pools from the old logs (to be replaced by the measured ones): Experiment 1: 8.1 / 14.4 / 20.0 GiB
  (peaks 7.0 / 12.5 / 17.3 in D10 arm A; the third is 19.9 before rounding, so at 0.43 /s arm B is the
  baseline unless the peak measured here is lower); Experiment 2: 13.0 / 15.4 / 19.2 GiB (peaks 11.3 /
  13.4 / 16.6 in the D14 run). `results/fig_d15_plan.png`.

Reference from the old logs (not the comparison): prefill's answer to decode's first token in the D14 run,
decode 2, the three segments: median 250 / 281 / 272 ms, p90 394 / 415 / 409 ms, max 500 / 483 / 496 ms;
decode 19.4 / 23.0 / 23.8 ms per output token (median).

**Prediction (written 20:24 UTC Dec 8, before any D15 engine was started; not changed afterwards).**
1. All runs are valid by the rule above, except possibly arm B or C of the busiest segment of an
   experiment, where the pool is within 1 GiB of 20.
2. Decode ms per output token (median over the measured requests): B and C within 3 % of A in every
   segment, which I expect to be about the size of the difference between the two A runs.
3. Prefill's answer to decode's first token, all measured requests: median of B within 30 ms of A in every
   segment. p90 of B higher than A by 30-200 ms in the two busier segments of each experiment, because
   there more turns find their earlier KV dropped from decode's GPU and load 0.5-2 GiB from host RAM; in
   the least busy segment of each experiment the pool of B still holds almost every idle session and B
   equals A (within 30 ms at p90).
4. Tokens decode takes from its own GPU cache (vLLM counter): B lower than A in the busier segments, with
   the difference showing up as tokens loaded from LMCache; decode's cached share of prompt tokens the same
   in A and B (within 2 points), i.e. nothing is recomputed because of the smaller pool.
5. Arm C: turns with earlier KV start at least as fast as in A (p90 of prefill's answer to first token not
   above A's by more than 30 ms), and ms per output token within 3 % of A. At least 90 % of the early loads
   are sent, and at least 95 % of those finish before decode receives the turn.
6. Send to last token (what a client sees), median: B and C within 3 % of A in every segment.

**Found in the smoke test (20:28-20:33 UTC Dec 8, 1 prefill + 1 decode with a 20 GiB pool, before the runs;
`scripts/d15_probe.py`, `results/d15/probe.json`, `results/d15/smoke_syn*`).**
- Load of a prompt's KV from the LMCache server into decode, one request at a time, three prompts per size
  from 1,024 to 32,768 tokens (0.14-4.5 GiB): 44 / 60 / 90 / 148 / 263 / 496 ms; a straight line through
  the 18 points is 31 ms + 103 ms per GiB (worst point 2 % above it). The same prompt again, now served
  from decode's own GPU cache: 34 / 36 / 41 / 52 / 68 / 102 ms. So with nothing else running, a turn whose
  earlier KV was dropped from decode's GPU costs about 0.1 s per GiB more than one whose KV is still there.
- The KV of the tokens decode generated is not in the LMCache server afterwards (3 of 3: prefill, asked
  for a 4,096-token prompt + the 256 generated tokens, reported 4,096 cached). So in Experiment 1 the
  oracle pre-loads the previous turn's prompt only; the previous answer's 256 tokens are computed by
  prefill with the new turn and reach decode after prefill in every arm, unless decode still holds them.
- A pre-load works as intended: after a one-token request holding the earlier 4,096 / 8,192 / 16,384
  tokens, the turn took those tokens from decode's own GPU cache and only the 512 new ones from LMCache;
  first token 51 / 57 / 73 ms after decode received the turn, against 99 / 156 / 272 ms without the
  pre-load.
- Under load a pre-load takes longer than the idle line: in a 45-second test of the constructed load at
  0.4 sessions/s with the oracle (48 turns, no error), the 30 pre-loads took 176 ms at the median and
  321 ms at most although decode still held their KV, and 2 of 30 ended after the turn was sent. The
  oracle's lead is therefore set to 1.5 * (200 ms + 105 ms per GiB) for all runs.

**Changed during the runs (Jiaxuan, about 21:30 UTC Dec 8, after the nine runs of Experiment 1 and before any
run of Experiment 2).**
- The number to report is the time per output token (TPOT). Time to first token is not the question: the
  prefill GPU is not touched by any arm.
- The first token is to come from prefill directly, not from decode after it has loaded the KV. In
  Experiment 2 the tool now does this (`replay_bailian.py --first-from-prefill`): the token prefill returns
  with `max_tokens = 1` is the request's first token, and decode gets prompt + that token and generates the
  other output_length - 1 tokens. Whatever decode does before its first token (loading KV from host RAM)
  then lies between the request's first and second token, inside TPOT.
  TPOT = (last token - prefill's answer) / (output tokens - 1), per request.
- Experiment 1 is not rerun (Jiaxuan). Its runs used the old flow (decode generated all 256 tokens). TPOT is
  computed from their logs with the same formula, (last token - prefill's answer) / 255; this counts one
  decode step more than the new flow would (decode produced 256 tokens after prefill's answer, not 255),
  the same in every arm.
- Prediction for this TPOT in Experiment 2, written 21:32 UTC before its first run: B and C within 3 % of A
  in every segment at the median over requests and in the token-weighted mean (sum of the times / sum of the
  tokens). The extra load in B is at most a few hundred ms per request, spread over the request's output
  tokens (median 618 / 548 / 397 tokens in the three segments). A tenth of the requests have fewer than
  33-59 output tokens; for them one load is several ms per token, so the p90 over requests can differ
  between arms by more than 3 % and I make no prediction for it.

**Arm D added (Jiaxuan, about 23:14 UTC Dec 8, after arms A-C of all segments).** One more arm with a
just-in-time load that needs no knowledge of the future: the pool of B, and the turn's earlier KV is loaded
into decode starting at the moment the turn is sent to prefill (`--jit` in both tools: the same one-token
request to decode as the oracle's, sent together with the prefill request). Decode is given the turn only
when both prefill has answered and this load has finished, so a load that takes longer than prefill delays
the turn by the difference; with the first token coming from prefill that delay is inside TPOT. The load goes
from host RAM to the GPU over this machine's link, which carries 11.5 GiB/s, the speed of PCIe 3.0 x16 (D13;
through LMCache one load measured 31 ms + 103 ms per GiB with nothing else running). Figures say so.
Experiment 1 keeps its flow (decode generates all 256 tokens), as for its arms A-C.

Prediction for arm D, written 23:15 UTC before its first run:
1. TPOT (token-weighted, and the median over requests): within 1 % of arm A in the four segments whose pool
   is clearly smaller (0.17 /s, 0.33 /s, 1,080-1,200 s, and 1,200-1,320 s without the 15 s after it), and
   within 3 % in the others.
2. Many loads end after prefill's answer, because prefill only has the new part to compute: more than half
   of them in Experiment 1 (prefill takes 106-180 ms at the median there, a load of 0.6-1.1 GiB took
   160-320 ms in arm C), and 20-50 % in Experiment 2 (D14's simulation gave 18.7 % at this link speed, with
   load times of an idle engine). Late by less than 150 ms at the median.
3. Prefill's answer to decode's first token, turns with earlier KV, median: between arm C's and arm B's in
   every segment, or within 20 ms of that range.

**Arm D stopped; where a request's time on decode goes (Jiaxuan, Dec 9 2026).** Arm D was run for the two
lower rates of Experiment 1 only (TPOT 0.9 % and 1.4 % above arm A: the load, sent as a one-token request,
took 158 / 204 ms at the median on the loaded decode engine while prefill answered in about 105 ms, so
72 of 75 and 153 of 164 turns waited for it). Jiaxuan asked whether the MP connector cannot write into
decode's GPU directly, and stopped the runs until this is solved.
- Read in lmcache 0.5.5 and vLLM 0.30.0: the LMCache server copies into decode's KV blocks itself (CUDA
  IPC), but only into blocks the decode engine's scheduler has allocated for a request and passed in a
  retrieve call, and a later request can use them only because the engine registers them in its prefix
  cache. The connector has no call that loads tokens without a request, and vLLM rejects max_tokens = 0.
- From the saved engine metrics of run s017_A (decode, 164 requests, means): 114 ms in the waiting queue,
  57 ms from first scheduling to first token (decode computes 338 prompt tokens per request itself: the
  part prefill has not stored yet), 16.0 ms between tokens. The LMCache server spent 2.3 s on the 164
  copies into the GPU, 14 ms each. So most of the wait is not the copy.
- Two things are measured next (`scripts/timed_lmc_connector.py`: the same connector with a time stamp
  at each stage; `lmcache.mp.eager_prefetch`: the connector's own option that submits the lookup when the
  request enters the waiting queue instead of at its first scheduling attempt). Constructed load at
  0.33 /s, pool 20 GiB, no early load (the setting of run s033_A): run e033_off with the time stamps only,
  run e033_on with eager_prefetch on as the only difference.

Prediction (written 00:02 UTC Dec 9, before these two runs):
1. e033_off reproduces s033_A: decode's mean queue time within 10 % of 150.8 ms and TPOT within 1 % of
   21.86 ms, i.e. the time stamps change nothing.
2. The queue time is scheduler steps, not work: a request waits for the lookup result for 1-2 steps
   (20-40 ms), then for the load to be submitted and reported done for 2-3 steps (40-60 ms), then 1-2
   steps until its first forward pass; one step is about 20 ms at this rate.
3. With eager_prefetch the queue time falls by about one step, to 125-135 ms, and TPOT changes by less
   than 0.5 %.

Outcome (runs e033_off and e033_on, 00:03-00:13 UTC Dec 9; both valid, 202 measured requests each, 0 preemptions;
stage times from `scripts/d15_steps.py`, requests arriving in the 120 s measured window):
1. Partly right. e033_off against s033_A: decode's mean queue time 149.3 ms against 150.8 ms (-1 %); TPOT
   21.61 ms against 21.86 ms (-1.1 %, just outside the 1 % I wrote).
2. Right in kind, each stage a little longer than written. One scheduler step is 19.1 ms on average. Per
   request, means over 203 requests: arrival -> lookup result 43 ms (always exactly 2 attempts without a
   result), lookup result -> blocks allocated -> load submitted 4 ms, load submitted -> load reported done
   64 ms (about 3 steps; the copy itself is about 14 ms by the LMCache server's timers), load reported done ->
   first scheduling with tokens 42 ms (2 steps). Total 153 ms, 8 steps, for 948 tokens (0.13 GiB) loaded on
   average. The running requests are not held up during any of it.
3. Wrong. With eager_prefetch on (checked on the engine's command line) the queue time is 148.0 ms against
   149.3 ms and TPOT 21.62 ms against 21.61 ms: no change. The scheduler already tries a new request 0.8 ms
   (median) after it arrives, so sending the lookup at arrival gains nothing; the two attempts without a
   result remain (first the LOOKUP acknowledgement, then the status reply, each polled once per step).
- Read in the code afterwards: the engine keeps two steps in flight (step N+1 is scheduled while step N
  runs), so a load reported at the end of step N can only be scheduled in step N+2; that is the 2 steps of
  the last stage.
- Also seen in the time stamps: decode computing prompt tokens itself is not spread over all requests. Of
  320 requests, 269 had every prompt token either on decode's GPU or offered by LMCache; 49 (first turns,
  4,096 tokens) were offered only the first 2,048 and decode computed the other 2,048. Prefill computes
  such a prompt in two steps of 2,048 and submits each step's store without waiting for it
  (`wait_for_save` only submits), so its answer can reach the client before the second half is in host RAM.
  Not yet confirmed with a changed run.

**Removing the waiting around the load on decode (Jiaxuan: "ok, try it", Dec 9 2026).** The copy stays
asynchronous (Jiaxuan: a synchronous load would hold up the requests being decoded, which is not wanted).
Three switches in `scripts/timed_lmc_connector.py`, applied to the decode engine only, added one at a time
on the same load as e033_off (constructed load, 0.33 /s, pool 20 GiB, no early load):
- f033_lookup: `JIT_LOOKUP_WAIT_MS=5`. The scheduler's call waits up to 5 ms for the lookup answer instead of
  asking again one step later. This run also writes, without acting on it, the first scheduling pass in
  which the copy is finished on the GPU (`copy_seen`).
- f033_promote: the above and `JIT_FAST_PROMOTE=1`. The scheduler schedules a request in the first pass in
  which its copy is finished, instead of waiting for the worker's report (a patch on one method of vLLM's
  scheduler, applied at import; a failed load still goes through the worker's report).
- f033_store: the above and `JIT_STORE_WAIT_MS=200`. If the lookup finds fewer full chunks than the prompt
  has, decode asks again at the next step, for at most 200 ms, instead of computing the missing part itself.
  Prefill's answer to the client is not delayed (Jiaxuan: answering the user and telling decode that the new
  KV is ready are separate things).

Prediction (written 00:32 UTC Dec 9, before these runs; compared with e033_off: arrival -> first scheduling 153 ms
mean, of which lookup 43 ms, load submitted -> reported 64 ms, reported -> scheduled 42 ms; TPOT 21.61 ms):
1. f033_lookup: arrival -> lookup result falls from 43 ms to under 5 ms (time inside the call 1-2 ms at the
   median); the other stages do not change; arrival -> first scheduling about 115 ms. Mean scheduler step
   within 2 % of 19.1 ms, TPOT within 1 %. The copy is seen finished 20-40 ms (median) after it is submitted,
   i.e. one to two steps before the worker's report.
2. f033_promote: load submitted -> first scheduling falls from 106 ms to 25-45 ms; arrival -> first
   scheduling 30-50 ms; decode's mean queue time (engine metric) 35-55 ms against 149 ms. TPOT within 1 %,
   no failed request, no request left waiting.
3. f033_store: the requests that compute about 2,048 prompt tokens in their first forward step (49 of 320
   in e033_off, whole run) fall to 0-2; they wait 1-3 steps for the store instead. The longest scheduler step
   falls from about 165 ms to under 60 ms. TPOT falls by 2-5 %. Prefill answer -> decode's first token for
   turns without earlier KV falls from 367 ms (median) to under 150 ms.

Outcome (runs f033_lookup, f033_promote, f033_store, 00:27-00:49 UTC Dec 9; all valid, 0 preemptions, no
failed request, no engine error; decode, requests arriving in the 120 s measured window; e033_off first):

| | e033_off | f033_lookup | f033_promote | f033_store |
|---|---|---|---|---|
| arrival -> first scheduling, mean / p50 (ms) | 153 / 147 | 113 / 107 | 78 / 67 | 74 / 63 |
| arrival -> lookup result, mean (ms) | 43.4 | 3.8 | 4.7 | 7.1 |
| decode queue time, engine metric, mean (ms) | 149.3 | 108.9 | 75.6 | 71.8 |
| prefill answer -> decode's first token, turns with earlier KV, p50 (ms) | 204 | 165 | 126 | 121 |
| same, first turns, p50 (ms) | 367 | 331 | 293 | 179 |
| requests computing >= 1,024 prompt tokens themselves (whole run, of 338) | 50 | 50 | 53 | 0 |
| scheduler steps longer than 60 ms (whole run) / longest (ms) | 52 / 165 | 50 / 163 | 53 / 186 | 0 / 31 |
| TPOT (ms) | 21.61 | 21.52 | 21.37 | 20.19 |

1. f033_lookup: right on the lookup (43 -> 3.8 ms, no attempt without a result), on the unchanged other
   stages (64 and 41 ms), on arrival -> first scheduling (113 ms), step length (19.1 ms) and TPOT (-0.4 %).
   The time inside the call is 3.4 ms at the median, not 1-2 ms. Wrong on the copy: the scheduler first sees
   it finished 58 ms (mean) after it was submitted, only 2.8 ms before the worker's report. So the copy as
   the engine sees it takes about three steps for 0.13 GiB, not the 14 ms of the LMCache server's own timers.
   Where the other 40 ms go is not known yet.
2. f033_promote: wrong in size. Arrival -> first scheduling is 78 ms (p50 67), not 30-50; the queue time is
   75.6 ms, not 35-55. It removes the two steps after the copy (189 of 204 requests were scheduled in the
   pass that found the copy finished, 15 by the worker's report), but the copy itself is the 55 ms above.
   TPOT -1.1 % against e033_off; no failed request, none left waiting.
3. f033_store: right on the recomputation (0 requests compute a large part of their prompt, against 53; 58
   requests waited for prefill's store, 1.1 extra attempts each, i.e. about one step) and on the longest step
   (31 ms against 186). TPOT falls by 5.5 % against f033_promote (6.6 % against e033_off), a little more
   than the 2-5 % written. First turns: 179 ms, not under 150.
- The decode-only steps are not longer while a copy is in flight: 18.18 against 17.69 ms (1-8 requests) and
  21.80 against 21.36 ms (9-16 requests) in e033_off, 17.47 against 17.74 and 21.39 against 21.38 ms in
  f033_lookup; copies of about 920 tokens (0.13 GiB). Not measured for copies of several GiB.

**Arm D again with the three switches (Jiaxuan: "test what we have first").** Same pools as before (8.2 GiB
at 0.17 /s, 17.6 GiB at 0.33 /s, from s017_A and s033_A), all three switches on in every arm:
g033_B, g033_D (arm A at 0.33 /s is f033_store), then g017_A, g017_B, g017_D.

Prediction (written 00:50 UTC Dec 9, before these runs):
1. 0.33 /s: g033_B is valid and its TPOT is within 0.5 % of f033_store (20.19 ms). In g033_D the load sent
   as a one-token request takes 70-100 ms at the median (204 ms before), fewer than 40 % of them finish
   after prefill's answer (153 of 164 before), TPOT is within 0.5 % of g033_B (+1.0 % before), and prefill
   answer -> decode's first token (turns with earlier KV, p50) is at most 10 ms above g033_B (+100 ms before).
2. 0.17 /s: g017_A's TPOT is 2-4 % below s017_A (16.43 ms); g017_B within 0.5 % of g017_A. In g017_D the
   load takes 60-90 ms at the median (158 ms before), fewer than 30 % finish after prefill's answer (72 of
   75 before), TPOT within 0.5 % of g017_B (+0.9 % before).

Outcome (runs g033_B, g033_D, g017_A, g017_B, g017_D, 00:52-01:18 UTC Dec 9; all valid, 0 preemptions, no
failed request; arm A at 0.33 /s is f033_store):

| | 0.33 /s before | 0.33 /s with the switches | 0.17 /s before | 0.17 /s with the switches |
|---|---|---|---|---|
| pool of B and D, GiB | 17.6 | 17.6 | 8.2 | 8.2 |
| TPOT A / B / D, ms | 21.86 / 21.96 / 22.17 | 20.19 / 20.35 / 20.48 | 16.43 / 16.44 / 16.58 | 15.80 / 15.85 / 15.88 |
| D against B | +1.0 % | +0.6 % | +0.9 % | +0.2 % |
| load sent as a one-token request, p50 / p90, ms | 204 / 309 | 124 / 182 | 158 / 207 | 99 / 107 |
| prefill's time for the same turns, p50, ms | | 99 | | 106 |
| loads finishing after prefill's answer | 153 of 164 | 134 of 164 | 72 of 75 | 23 of 72 |
| late by p50 / max, ms | 107 / 377 | 28 / 143 | 56 / 223 | 7 / 70 |
| prefill answer -> decode's first token, turns with earlier KV, p50, B / D, ms | 215 / 315 | 123 / 143 | 159 / 209 | 99 / 97 |
| peak KV in use, arm A, GiB | 15.25 | 12.51 | 7.06 | 7.04 |

1. 0.33 /s: mostly wrong. g033_B is valid but 0.8 % above f033_store, not within 0.5 %. In g033_D the load
   takes 124 ms at the median, not 70-100; 82 % still finish after prefill's answer, not under 40 %; TPOT is
   0.6 % above g033_B and the first token 20 ms later, not 10. All of these are better than before the
   switches, but the load is still slower than prefill (99 ms).
2. 0.17 /s: g017_A is 3.8 % below s017_A (right), g017_B 0.3 % above g017_A (right), D 0.2 % above B
   (right). The load takes 99 ms, not 60-90, and 32 % finish after prefill's answer, not under 30 %; they
   are late by 7 ms at the median and decode's first token is not later than in B (97 against 99 ms).
- Where the one-token request's time goes on decode (g033_D, 275 of them; g017_D in brackets): lookup 3 ms,
  lookup result -> first scheduling 57 ms (44), first scheduling -> finished 38 ms (31), i.e. two steps for
  the one token; the rest of the 124 ms (99) is between the client and the engine.
- 233 of the 275 (104 of 135) loaded 15 tokens or fewer: the earlier KV was still on decode's GPU, and the
  connector still sent the last block through the whole asynchronous copy (the engine counts a full local
  hit as one block short, LMCache offers the full prompt). Skipping a load smaller than one block would
  save those requests about 55 ms; not done yet.
- With the switches the peak KV in use at 0.33 /s is 12.5 GiB instead of 15.25 GiB (requests are admitted
  and finished sooner, none recomputes a prompt), so "peak + 15 %" would be 14.4 GiB, not the 17.6 GiB
  these runs used.
- Figure `results/fig_d15_arms.png` (`scripts/fig_d15_arms.py`): arms A-D at 0.17 and 0.33 /s as mean, median
  and 90th percentile of TPOT and of prefill's answer -> decode's first token. First drawn with a row for the
  runs before the changes; since arm C was run with the changes (below) it shows only the runs with them.
- Figure `results/fig_d15_arms_timeline.png` (`scripts/fig_d15_arms_timeline.py`): the same runs over time, one
  row per arm with the arm's run at 0.17 /s followed by its run at 0.33 /s and a vertical line where the new
  run starts; TPOT per request, and the GPU memory limit of each run (its KV pool) written in red.

**Arm C with the three switches (Jiaxuan, Dec 9 2026, 01:40 UTC).** The figures keep only the runs with the
switches, so arm C is run with them: `scripts/d15_armC2.sh`, runs g033_C and g017_C. One thing differs from
g033_B / g017_B: the oracle early load (same lead as s033_C / s017_C: 1.5 x (200 ms + 105 ms per GiB) before
the turn is sent). Pools 17.6 and 8.2 GiB as in B and D.

Prediction (written before the runs):
1. Both runs valid, 0 preemptions, no failed request; every early load finishes before prefill's answer.
2. TPOT mean within 0.5 % of arm B at each rate (g033_B 20.35 ms, g017_B 15.85 ms).
3. Prefill's answer -> decode's first token, turns with earlier KV: at 0.33 /s the median is 115-125 ms (A:
   121, B: 123) and the 90th percentile is at most 160 ms, i.e. near A's 142 and well below B's 202, because
   the turns whose KV B has to load from host RAM find it already on the GPU. At 0.17 /s the median is
   95-100 ms (A: 97, B: 99) and the 90th percentile at most 115 ms (A: 109, B: 110).

Outcome (runs g033_C, g017_C, 01:38-01:50 UTC Dec 9; both valid, 0 preemptions, no failed request or early
load). All four arms with the switches, measured requests (200-201 at 0.33 /s, 85-86 at 0.17 /s):

| | A | B | C | D |
|---|---|---|---|---|
| 0.33 /s: pool, GiB | 20 | 17.6 | 17.6 | 17.6 |
| 0.33 /s: TPOT mean / median / 90th pct, ms | 20.19 / 20.31 / 22.35 | 20.35 / 20.34 / 22.66 | 20.38 / 20.43 / 22.61 | 20.48 / 20.33 / 22.75 |
| 0.33 /s: prefill's answer -> decode's first token, turns with earlier KV, mean / median / 90th pct, ms | 124 / 121 / 142 | 136 / 123 / 202 | 126 / 124 / 149 | 153 / 143 / 217 |
| 0.17 /s: pool, GiB | 20 | 8.2 | 8.2 | 8.2 |
| 0.17 /s: TPOT mean / median / 90th pct, ms | 15.80 / 15.82 / 16.80 | 15.85 / 15.84 / 16.88 | 15.88 / 15.88 / 16.89 | 15.88 / 15.87 / 16.92 |
| 0.17 /s: prefill's answer -> decode's first token, mean / median / 90th pct, ms | 96 / 97 / 109 | 100 / 99 / 110 | 96 / 97 / 105 | 100 / 97 / 114 |

1. Right: all 164 (0.33 /s) and 73 (0.17 /s) early loads finished before prefill's answer, 0.39 s and 0.43 s
   before it at the median.
2. Right: TPOT mean is 0.15 % (0.33 /s) and 0.2 % (0.17 /s) above arm B.
3. Right: at 0.33 /s the first-token time is 124 ms at the median and 149 ms at the 90th percentile (A: 142,
   B: 202); at 0.17 /s 97 and 105 ms.
- With the KV loaded ahead of time, the first token after prefill's answer comes as fast as with the 20 GiB
  pool; the 60 ms that B adds at the 90th percentile at 0.33 /s is the load from host RAM, and D removes
  none of it yet because its load starts too late (above).
- TPOT does not follow: C's mean is not below B's at either rate, and A, B, C, D are within 1.4 % of each
  other at 0.33 /s and 0.5 % at 0.17 /s. The run-to-run spread of these runs with the switches has not been
  measured (no arm was run twice), so differences of this size are not attributed to the arms.
- Figures `results/fig_d15_arms.png` and `results/fig_d15_arms_timeline.png` now show only the runs with the
  switches, arms A-D.

**D14's simulation again with other load times (Jiaxuan, Dec 9 2026; offline from `results/d14/base.jsonl`,
no GPU run).** `scripts/fig_d14.py` now takes `--fixed-ms` and `--other-s-per-gib` (defaults = D14 as drawn:
34 ms + GiB x (1/link + 0.015 s), D5's fit on an idle engine; of the 34 ms a part is the one output token of
D5's test request). The 1,357 turns with earlier KV of the measured 30 minutes; a turn is late when the load
of its earlier KV is longer than the time prefill took for it:

| load time of the earlier KV | link | load p50 / p90, ms | late turns | late by p50 / p90 / max, ms |
|---|---|---|---|---|
| ideal: the copy only, GiB / link speed (`results/fig_d14_ideal.png`) | 11.5 GiB/s (measured) | 64 / 144 | 170 (12.5 %) | 55 / 79 / 92 |
| | 23 GiB/s (assumed) | 32 / 72 | 41 (3.0 %) | 7 / 11 / 13 |
| | 46 GiB/s (assumed) | 16 / 36 | 0 | |
| the copy + one scheduler step (19 ms) | 11.5 | 83 / 163 | 197 (14.5 %) | 67 / 97 / 111 |
| | 23 | 51 / 91 | 98 (7.2 %) | 17 / 29 / 32 |
| | 46 | 35 / 55 | 0 | |
| D14 as drawn: 34 ms + 15 ms per GiB besides the copy | 11.5 | 109 / 202 | 254 (18.7 %) | 89 / 137 / 154 |
| | 23 | 77 / 131 | 168 (12.4 %) | 45 / 66 / 73 |
| | 46 | 61 / 95 | 112 (8.3 %) | 20 / 33 / 35 |
| fixed part about 90 ms (my estimate for the one-token request with the three switches) | 11.5 | 165 / 258 | 476 (35.1 %) | 62 / 186 / 210 |
| fixed part about 170 ms (the one-token request under load, before the switches) | 11.5 | 245 / 338 | 731 (53.9 %) | 104 / 256 / 290 |

- The GPU memory lines do not depend on the load time: "JIT simulated" is 32.6 GiB on average over the
  three engines in every row (in use 32.2 GiB; the baseline holds 60 GiB).
- With an ideal load the late turns at this machine's link are the ones whose earlier KV is large against
  the time prefill needs: the link is then the limit (12.5 % late; 3.0 % at twice the speed, none at four
  times). With the fixed part of today's load path the fixed part is the limit and a faster link helps
  little (35 % -> 22 % from 11.5 to 46 GiB/s at 90 ms).
- The 34 ms of D14 came from an idle engine, where a scheduler step takes 1-2 ms; under load the same
  number of steps takes about 150 ms (the stage times above). D14's 18.7 % was therefore too low for the
  load path as it was, and too high for an ideal one.

**The simulation also sets decode's memory limit (Jiaxuan, Dec 9 2026; offline, same log).** Just-in-time
loading has two halves: loading the KV in time, and adjusting how much GPU memory decode may use for KV. The
second half was not in the simulation. Rule given by Jiaxuan: raise the limit at once when the predicted need
does not fit, lower it only after 3 s, always keep a 15 % margin. As simulated (`sim_jit.limit_line`,
`fig_d14.py --limit --limit-margin 0.15 --limit-hold-s 3`):
- predicted need of a decode engine = the KV of the requests it is decoding + the whole prompt KV of every
  request from the moment the request is sent to prefill until decode starts on it (the prompt length is
  known on arrival; output tokens are counted as they are generated);
- limit = 1.15 x the largest predicted need of the last 3 s, never above the engine's 20 GiB pool.
Figure `results/fig_d14_jit_limit.png` (ideal load time, as above; drawn with `--no-link-lines`: the memory
panels have no line per link speed, because the three lie on each other and on "in use" - the KV that is loaded
and waits is 0.34-0.36 GiB of 32 GiB - so the link speed appears only in the last panel), numbers
`results/d14/jit_limit_summary.json`:

| | decode 0 | decode 1 | decode 2 | sum |
|---|---|---|---|---|
| held by the baseline, GiB | 20 | 20 | 20 | 60 |
| in use, mean, GiB | 11.7 | 14.2 | 6.4 | 32.2 |
| predicted need, mean, GiB | 12.0 | 14.6 | 6.7 | 33.3 |
| limit, mean, GiB | 13.8 | 15.9 | 8.6 | 38.4 |
| limit at the 20 GiB pool, share of the time | 26 % | 50 % | 3 % | |
| limit raised, GiB per minute (lowered: about the same) | 9.5 | 7.6 | 13.9 | 31.1 |

- 21.6 of the 60 GiB (36 %) are not held on average; the limit is 6.1 GiB (19 %) above what is in use, of
  which 15 % is the margin and the rest the 3 s before it is lowered and the prompts counted ahead.
- The limit cannot follow the need above the pool: decode 1 is at 20 GiB half of the time (it was full with
  a growing queue in the logged run), and there the 15 % margin does not exist.
- Not in the simulation: the time it takes to raise the limit (D5: usable about 10 ms
  after the limit is raised, mapping about 2.5 ms per GiB), what the other workload does when memory is taken
  back, and requests whose output grows faster than the margin covers between two adjustments.

**Figures for the stages that had tables only (Jiaxuan, Dec 9 2026; no new run, all drawn from the result
files by `scripts/fig_summary.py`).**
- `results/fig_step0.png`: D1 / D8 prefill time by prompt length (14B and 8B); D3 / D4 prefill's answer to
  decode's first token for the three transfer paths, stock decode and decode under kvcached; D5 load from
  decode's host RAM (line through the mapped points: 35 ms + 102 ms per GiB) and prefill time of a new turn
  against that load.
- `results/fig_queue_point.png`: D6 and D8 queue runs over time in 30 s windows (`scripts/windows.py`). The
  marked start of the queue is the first window from which the mean number waiting on decode stays at 0.5
  or more for three windows: 0.9 requests/s with 6 running (14B, 8 GiB pool), 3.2 requests/s with 23 running
  (8B, 20 GiB pool).
- `results/fig_d9_early.png`: D9, time to first token of the five ways to serve a turn on NIXL pull.
- `results/fig_d13_copy.png`: D13 copy speeds (`results/d13/idle.json`), host RAM to several GPUs at once
  (`multi.json`), and the decode slowdown during copies. The slowdown bars are the values recorded in D13
  above, not recomputed by the script.
- `results/fig_d15_stages.png`: D15, runs e033_off, f033_lookup, f033_promote, f033_store: arrival to first
  scheduling, lookup time, requests that compute 1,024 or more prompt tokens on decode, longest scheduler
  step, TPOT.
- D12 has predictions only; it was not run (D13 followed), so it has no figure.

**The public-trace segments with the three switches (Jiaxuan: "run it", Dec 9 2026).** So far the trace segments
of Experiment 2 have arms A, B, C only, all run before the switches; arm D was stopped after the two
constructed-load rates and never reached them. Now arms A, B, C, D with the three switches on decode
(`scripts/d15_trace2.sh`, tags g1080_* and g1200n_*), on the two segments whose pool is clearly below
20 GiB: trace time 1,080-1,200 s (with the 15 s after it; 46 measured requests, 16 with earlier KV) and
1,200-1,320 s (without; 75 measured, 38 with earlier KV). Same pools as before (10.9 and 15.5 GiB, from
t1080_A and t1200n_A), same replay options and oracle lead; between an old run and its new run only the
switches change, between the new arms only the pool and the early load. 1 prefill on GPU 0, 1 decode on
GPU 3, LMCache host-RAM pool 256 GiB (310 GiB of host RAM free before the start), 8 runs of about 8.5 minutes.

Prediction (written 02:34 UTC Dec 9, before the first of these runs; not changed afterwards). "Gap" is prefill's
answer to decode's first token over the measured turns with earlier KV; it is inside TPOT here because the
first token comes from prefill.
1. All eight runs are valid (no failed request, no preemption, KV gauge under 98 % of the pool, nothing
   evicted from LMCache).
2. Arm A with the switches against arm A before: gap median lower by 50-110 ms in both segments (before:
   295 and 328 ms); TPOT median over requests lower by 1-6 % (before: 19.81 and 22.93 ms). I make no
   prediction for the TPOT mean of the first segment, which a few short answers dominate (p99 117 ms).
3. TPOT, new arms against new arm A: B, C and D within 2 % of A at the median and in the token-weighted mean,
   in both segments.
4. Gap, new arms: C's median not above A's by more than 20 ms. B's median within 30 ms of A's and B's p90
   above A's by 0-80 ms. D's median between C's and B's + 30 ms.
5. Arm C: at least 95 % of the pre-loads finish before decode receives the turn; pre-load duration median
   120-190 ms (before: 229 and 264 ms).
6. Arm D: 30-70 % of the pre-loads finish after prefill's answer (prefill took 233 ms at the median over all
   measured requests before, less for turns whose earlier KV prefill finds in LMCache), late by less than
   100 ms at the median.
7. The store wait (up to 200 ms for chunks prefill has not stored yet) runs to its full 200 ms for fewer
   than 10 % of the requests decode receives. Trace prompts are not multiples of the 256-token chunk as the
   constructed ones are; the switch counts whole chunks only, so the last partial chunk should not trigger it.

Outcome (runs g1080_A-D and g1200n_A-D, 02:34-03:44 UTC Dec 9; `results/d15/all_trace2.log`; all eight valid:
no failed request, 0 preemptions, KV gauge at most 86 % of the pool, nothing evicted from LMCache, no request
sent more than 0.06 s late). TPOT and gap in ms over the measured requests; gap = prefill's answer to decode's
first token, turns with earlier KV (16 of 46 and 38 of 75 requests). "before" = the runs without the switches.

| | A before | A | B | C | D |
|---|---|---|---|---|---|
| 1,080-1,200 s: pool, GiB | 20 | 20 | 10.9 | 10.9 | 10.9 |
| TPOT mean / median / p90 | 23.82 / 19.81 / 25.30 | 22.11 / 19.61 / 24.39 | 22.19 / 19.67 / 24.45 | 22.13 / 19.54 / 23.77 | 21.95 / 19.54 / 23.73 |
| TPOT, token-weighted mean | 19.06 | 18.98 | 19.04 | 19.03 | 19.05 |
| gap mean / median / p90 | 287 / 295 / 343 | 214 / 226 / 277 | 221 / 216 / 296 | 168 / 155 / 218 | 203 / 187 / 275 |
| 1,200-1,320 s: pool, GiB | 20 | 20 | 15.5 | 15.5 | 15.5 |
| TPOT mean / median / p90 | 23.69 / 22.93 / 27.74 | 23.02 / 22.62 / 26.34 | 23.09 / 22.72 / 26.63 | 22.84 / 22.68 / 25.36 | 22.89 / 22.67 / 25.97 |
| TPOT, token-weighted mean | 21.35 | 21.20 | 21.26 | 21.23 | 21.25 |
| gap mean / median / p90 | 319 / 328 / 406 | 235 / 244 / 318 | 243 / 258 / 328 | 184 / 163 / 285 | 205 / 192 / 292 |

1. Right. All eight runs are valid.
2. Right. Arm A with the switches against arm A before: gap median 295 -> 226 ms (-69) and 328 -> 244 ms (-84);
   TPOT median -1.0 % and -1.4 % (the first is at the edge of the 1-6 % I wrote).
3. Right. B, C, D against A: TPOT median within -0.4 % .. +0.4 %, token-weighted mean within +0.4 %, in both
   segments. Run-to-run spread with the switches is not measured on these segments (before the switches the
   two A runs of the third segment differed by 0.2 % at the median), so the arms are not told apart by TPOT.
4. Right, and C is further below A than I expected: gap median C 155 / 163 ms against A 226 / 244 ms. B's
   median is 10 ms below and 14 ms above A's, its p90 19 and 10 ms above. D's median (187 / 192 ms) lies
   between C's and B's.
5. Partly right. No pre-load of arm C finishes after decode has received the turn (0 of 16, 0 of 38). Their
   duration is 157 ms at the median in the first segment and 196 ms in the second (I wrote 120-190 ms;
   before: 229 and 264 ms).
6. Right. Arm D: 7 of 16 and 17 of 38 pre-loads (44 % and 45 %) finish after prefill's answer, late by 58 and
   32 ms at the median (p90 174 and 120 ms). Pre-load duration 168 and 194 ms at the median.
7. Wrong in the first segment. The store wait runs to its full 200 ms for 20 of 142 requests on decode in
   g1080_A (14 %; 20 / 26 / 23 in B / C / D) and for 14 of 147 in g1200n_A (9.5 %; 14 / 21 / 17).
- Taken apart (time stamps of g1080_A and g1200n_A): in all 34 full waits exactly one chunk is missing, the
  prompt's last full 256-token chunk, and it is still missing after 200 ms; decode then computes it (229-368
  tokens in its first step). Each of these prompts has (prompt length mod 256) smaller than the number of
  tokens prefill found in its own GPU cache (112 in most cases, the prefix that sessions share; 16 and 208 in
  the others), and no request without a full wait is short of a chunk. So when prefill starts computing in
  the middle of a chunk, its store ends one chunk early. Inferred from these runs; not read in the LMCache
  connector's code and not tested with a changed run. For these requests the store-wait switch costs
  200 ms and gains nothing; they have fewer than 256 earlier tokens, so they are not in the "gap" rows above.
- Why C is below A here and was not on the constructed load: with a 20 GiB pool decode still takes most
  prompt tokens from LMCache (g1200n_A: 178,240 tokens from its own GPU cache, 698,944 from LMCache, of
  897,067), because much of what a turn reuses was last seen by prefill only (the 300 s of requests sent
  to prefill before the warm-up, and the previous answer, which is the trace's text and not what decode
  generated). The oracle's pre-load brings that into decode before the turn; arm A does not have it.
  So on this replay arm A is not "everything already on decode's GPU", and the comparison that isolates
  the smaller pool is B against A.
- Figure `results/fig_d15_arms_trace.png` (`scripts/fig_d15_arms_trace.py`): the four arms on the two
  segments, TPOT as mean, median and 90th percentile.
- Checked for the C-below-A reading: of the earlier tokens of the measured turns with earlier KV, decode has
  37 % (g1200n_A; 38 % in g1080_A) in its own GPU cache when the turn arrives, with all of them there for 10
  of 38 turns (4 of 16); in g1200n_C it is 95 %, all of them for 38 of 39. That the rest was last seen by
  prefill only is my reading of the replay, not checked per request.
- Not looked into: in g1200n_C, 61 of the 194 requests on decode without a full store wait are recorded with
  fewer tokens (own GPU cache + to load) than the prompt's full chunks; in the two A runs it is 0 of 122 and
  0 of 133. It may be how the time stamps count a turn after its pre-load.
