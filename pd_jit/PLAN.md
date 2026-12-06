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

One setting follows from the arm, not from the machine. kvcached keeps the KV of finished requests in GPU
memory as a prefix cache, up to `KVCACHED_MAX_CACHED_TOKENS` tokens (default 16,000; `0` frees it when the
request ends; `-1` no cap, the cache fills whatever the limit allows). A baseline that runs under kvcached
needs `-1`, otherwise its prefix cache is capped at 16,000 tokens and it is not "most of the card". What B and
C should use is to set.

To set: whether the baseline is stock vLLM or vLLM under kvcached with a fixed high limit; the model.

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
- **Public production trace**, after the constructed load is done. Candidates named by Jiaxuan: BurstGPT (a
  part of it) and "agentx" (full name or link to come from Jiaxuan). To check before use: whether the trace
  has session identifiers and token counts per turn. If it has none, sessions have to be constructed and the
  report says so.

## Decision log

(entries are added as steps are run: prediction first, outcome under it)
