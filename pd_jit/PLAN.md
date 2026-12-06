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

1. 1P1D, constructed load: arms A, B, C.
2. 1P1D, public trace.
3. 1P3D. Exploration: how to use three decode engines best. Options to compare, none chosen:
   each engine with its own host-RAM tier and sessions routed to a fixed engine; or one host-RAM store
   shared by the three.

## Loads

- **Constructed**, first. Requirements: sessions of several turns (earlier turns + a new turn), arrival rate
  changing in phases from well below to at the rate where decode starts to queue, fixed seed. Values to set
  from step 0.
- **Length** (Jiaxuan, Dec 6 2026): keep a trace short, start with 8 minutes. The aim is to finish the
  validation, not to run long traces.
- **Public production trace: AgentX, scaled down** (Jiaxuan, Dec 6 2026), after the constructed load is done.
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
