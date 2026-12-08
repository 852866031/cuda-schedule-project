# 0. vLLM check: how a prefill/decode pair keeps and moves KV

Dec 8 2026. Written after the discussion with Jiaxuan on Dec 7–8; it records what we agreed, not a plan.
The plan and every measurement cited here are in `pd_jit/PLAN.md` (sections D0–D12).

Scope: vLLM 0.30.0 with one prefill engine and one decode engine on one machine (4×A100 40 GB), decode
running under kvcached (checkout `f47abcc`). Nothing was run on a GPU for this report.

Where each statement comes from is marked:

- **[doc]** vLLM 0.30.0 documentation (`docs/features/disagg_prefill.md`, `nixl_connector_usage.md`,
  `kv_offloading_usage.md`, `docs/design/nixl_kv_cache_lease.md`).
- **[code]** the vLLM 0.30.0 and kvcached code installed in `pd_jit/`.
- **[D*n*]** measured on this machine, section D*n* of `pd_jit/PLAN.md`.
- **[Nov 5]** measured on another machine (RTX 5090, Llama-3-8B, kvcached 0.1.6, LMCache 0.5.6),
  `kvcached_validation/DECISIONS.md`.
- **[inference]** my reading of the above, not tested on its own.

## 1. The goal

Jiaxuan's statement of it (Dec 8):

- Give the decode GPU exactly the GPU memory it needs at each moment instead of all of it, with no loss of
  performance against a decode engine that has the whole GPU.
- Under prefill/decode separation every request reaches prefill first, so decode has time to get ready
  before the request reaches it.
- The worst case is to hand the whole GPU back to decode, so in principle the result need not be worse than
  the baseline. Whatever else used the freed GPU memory can be pushed out at once; we do not model it.

Two rules for host RAM that follow from it (Jiaxuan, Dec 8):

- Host RAM should hold a copy of as much of every session's KV as it can.
- KV that is in GPU memory and not yet in host RAM is copied to host RAM at the first opportunity.

## 2. Conclusions

1. **Changing the size of decode's KV memory costs almost nothing.** Raising kvcached's limit takes 0.3 ms
   and the memory is usable about 10 ms later; mapping pages costs about 2.5 ms per GiB [D5]. Prefill of a
   768-token turn takes 78–124 ms [D9], ten times more than needed. Decode starts to queue at the same
   moment with all of the GPU and with just enough (435 s and 434 s into the same load) [D10]. This half of
   the goal is verified.
2. **What "just enough" loses is the content of the memory, not its size.** With the whole GPU, decode found
   80 / 79 / 39 / 19 % of its prompt tokens in its own GPU memory over the four load steps; with just enough
   it found 7 / 3 / 2 / 1 % and read the rest from prefill on every turn. First token came 50–130 ms later
   and each output token took 4–6 ms longer in the two middle load steps [D10]. That the difference is due
   to the lost content is [inference] from these hit rates and from the small cost of mapping.
3. **So the load that has to be on time is the session's earlier turns**, not the turn prefill is computing.
   The new turn's KV does not exist until prefill finishes; the earlier turns' KV exists somewhere and can
   be put into decode's GPU memory while prefill works.
4. **In vLLM 0.30.0 decode can load KV only as part of admitting a request** [code]. There is no call that
   says "load these blocks now". An early load therefore has to be a request sent to decode.
5. **The earlier turns must be kept where decode can fetch them without the prefill engine.** With NIXL pull
   they are on the prefill side, and decode can read them only after prefill has handled a request for them.
   That is why arm C in D10 was slower than arm B: it sent prefill an extra request [D10].
6. **Host RAM is the place that holds every session's KV**, per the two rules in section 1. vLLM's host-RAM
   tier already copies each full block in the step that computes it [code]; three gaps are listed in
   section 8.
7. **vLLM 0.30.0 has no way to keep one host-RAM copy that both engines load from directly.** Every route
   passes through each engine's own host-RAM tier, and the routes that fetch from the other engine are two
   to three times slower than decode reading its own tier (section 7). So each engine keeps its own copy.
8. **The configuration that follows:** both engines use the host-RAM tier; decode also stores generated
   tokens; when a request reaches prefill, the router at the same time sends decode a request for the
   earlier turns, which decode loads from its own host RAM; after prefill finishes only the new turn's KV
   goes from prefill to decode. kvcached supports this configuration [D4, D5]. Whether the load is fully
   hidden by prefill is not yet measured (section 9).

## 3. How vLLM handles a session's KV

- **vLLM has no notion of a session** [code]. KV is kept in blocks of 16 tokens, keyed by a hash chained
  over the prefix. A later turn reuses earlier KV only because its prompt starts with the same tokens.
- **Each engine has its own tables** [code]. There is no table across engines that says where a block is.
  vLLM can publish events (`BlockStored`, `BlockRemoved`) that a router could index; vLLM itself does not.
- **The two engines are separate `vllm serve` processes.** Something outside vLLM, the router, sends each
  request to prefill first (`max_tokens=1`) and then to decode with what prefill returned [doc]. In our
  runs the load generator does this (`pd_jit/scripts/pd_client.py`).
- **A connector inside each engine moves KV.** It has a scheduler part, which says how many tokens of a new
  request can be loaded from outside and whether a finished request's blocks must be kept for a while, and
  a worker part, which copies [doc, code].
- **Admission of a request** [code, `scheduler.py`]: look up the prompt in the engine's own GPU memory; ask
  the connector how many more tokens it can load; allocate blocks for all of them; if the load is
  asynchronous the request waits (`WAITING_FOR_REMOTE_KVS`) until the worker reports it done.

## 4. The methods vLLM 0.30.0 offers

| Method | What it does | Status here |
|---|---|---|
| `NixlConnector`, pull | decode reads from prefill's GPU memory into its own | used in D8–D10; works with kvcached [D4] |
| `NixlPushConnector` | prefill writes into decode's GPU memory | 0.3 GB/s with kvcached, not usable [D4] |
| NIXL pull, bidirectional | decode keeps a finished turn's blocks (480 s by default); the next turn's prefill reads them back | not tried; it holds blocks in decode's GPU memory, the opposite of just enough |
| `OffloadingConnector` | a host-RAM tier inside the engine, one per engine | used on prefill in D8–D10, on both engines in D3–D5 |
| its secondary tiers `fs`, `obj`, `p2p` | files, object store, another engine's host-RAM tier | `p2p` used in D3–D5; `fs` not tried |
| `MultiConnector` | several connectors: store to all, load a request from the first that reports a hit | used on prefill (stock vLLM); kvcached rejects it (section 8) |
| LMCache multi-process connector | one cache in a separate server process that all engines use | fails with kvcached [Nov 5] |
| Mooncake store connector | a shared store with its own metadata server | not installed, not tried |

## 5. What is kept where: the pair run in D8–D10

Prefill: stock vLLM, `MultiConnector` [host-RAM tier of 64 GiB, NIXL]. Decode: vLLM under kvcached, NIXL,
KV limit 20 GiB. Figure: `figures/1a_storage_nixl_pull.drawio`.

| Place | What is there | What decides it |
|---|---|---|
| Prefill GPU memory (139,712 tokens) | (a) requests being prefilled; (b) finished prefills waiting for decode to read them, pinned; (c) freed blocks that still hold content | (b) a 30 s lease, extended while the request waits in decode's queue [doc]; (c) kept until the pool hands the block to another request, with no size limit [code] |
| Prefill host RAM (64 GiB) | the prompt part of every full block prefill computed | copied in the step that computes it, not when GPU memory evicts it; LRU when full [code] |
| Decode GPU memory (limit 20 GiB) | (a) running requests: the whole prompt and the generated tokens; (b) freed blocks that still hold content | (b) kvcached keeps up to a limit: none in arm A, 16,000 tokens (2.2 GiB) in arms B and C; the rest goes back to the GPU |
| Decode host RAM | no KV | decode has no host-RAM tier in this pair (section 8) |

Nothing is placed by session. Each store follows its own rule.

**Duplicates exist by construction:**

- Prefill's GPU memory and prefill's host RAM hold the same blocks until one of them evicts.
- During a request the whole prompt is in both GPUs.
- The tokens decode generates are only on decode. Prefill computes them again as part of the next turn's
  prompt (256 + 512 = 768 new tokens per turn in our load).

**When GPU memory cannot hold all sessions** [D8, D10]: above about 2.1 requests/s both engines found 0 % of
prompt tokens in their own GPU memory, and prefill reloaded 71–80 % from its host RAM. The copy of a session
that survives between turns is then the one in prefill's host RAM, and each turn moves the earlier turns
twice: prefill host RAM → prefill GPU memory → decode GPU memory.

**The host-RAM tier must be large enough to hold all live sessions.** In D8, once prefill fell behind it
wrote 2.0 GB/s into its 64 GiB tier, the tier was rewritten every 34 s, the next turn of a session came
about 40 s later, found nothing and was computed in full, which wrote still more. My estimate for the top
load step of our load is 30–40 GiB per copy; this machine had 326 GiB of host RAM available on Dec 7.

Figure for the pair with a host-RAM tier on both engines (D3–D5): `figures/1b_storage_host_ram_tiers.drawio`.

## 6. When KV goes from prefill to decode, and how long it takes

Order of events with NIXL pull [doc, code]; figure `figures/3_new_turn_two_engines.drawio`:

1. The router sends the request to prefill. Prefill looks the prompt up in its GPU memory, reloads what it
   finds in its host RAM, computes the rest, pins the request's blocks and returns their ids.
2. The router sends the request to decode with those ids.
3. **Decode starts the read when it admits the request**, not when prefill finishes. It reads only the
   blocks its own GPU memory lacks. The read is posted from decode's engine loop and checked at every step;
   other requests keep decoding.
4. When the read is done decode tells prefill, and prefill unpins.

Two consequences:

- While decode queues, the read waits and prefill's blocks stay pinned. In D8 prefill's pool went from 12 %
  to 97–99.9 % in use and prefill stopped as well.
- That posting the read in decode's engine loop is what costs arm B its 4–6 ms per output token is
  [inference].

Times, one request at a time:

| What | Time | Measured on |
|---|---|---|
| NIXL's own figure for a read | 14–27 GB/s | decode under kvcached [D4] |
| prefill answered → first token from decode | 48 / 86 / 292 / 348 ms for 0.16 / 0.62 / 2.5 / 5.0 GiB, about 0.07 s per GiB | Qwen3-14B [D4] |
| the read alone, estimated as cold minus cached | about 45 / 50–110 / 115 ms for 4,096 / 7,168 / 14,336 earlier tokens | Qwen3-8B [D9], an estimate |
| decode reloading from its own host RAM | 34 ms + 0.10 s per GiB | Qwen3-14B [D5] |
| host-RAM tier to the other engine's host-RAM tier, then to GPU | about 50 ms + 0.36 s per GiB | Qwen3-14B [D3] |
| prefill of 768 new tokens on 4,096 / 7,168 / 14,336 earlier tokens | 78 / 92 / 124 ms | Qwen3-8B [D9] |

Under load (0.95 requests/s, Qwen3-8B) [D10]: prefill answered → first token 144 ms in arm B against 98 ms
in arm A.

The read does not take prefill's time: prefill of the same turn took 77 / 91 / 123 ms with a read running
beside it and 78 / 92 / 124 ms without [D9].

### The same events seen from a session

Figure `figures/2_session_view.drawio`.

1. The turn is at prefill. The prompt is all earlier turns plus the new message. Earlier turns still in
   prefill's GPU memory are used as they are; otherwise they are reloaded from prefill's host RAM;
   otherwise computed again. Each full block computed is copied to prefill's host RAM.
2. The turn is at decode. Prefill pins the prompt; decode reads what it lacks and generates the answer. The
   answer's KV is only on decode.
3. Waiting for the next turn, light load: prefill's GPU memory, prefill's host RAM and decode's GPU memory
   (arm A) each hold a copy that no request holds.
4. Waiting for the next turn, heavy load: both GPU copies have been overwritten; only the copy in prefill's
   host RAM is left, until LRU removes it.

## 7. Can both engines load from one host-RAM copy?

Not in vLLM 0.30.0 as it is. The tiered host-RAM design has a fixed rule: **only an engine's own host-RAM
tier reads and writes that engine's GPU memory; everything else goes through it** [code,
`kv_offload/tiering/manager.py`].

- **`fs` tier on a shared directory.** A block stored in an engine's host-RAM tier is also written to a
  file; the other engine reads file → its own host-RAM tier → GPU memory [doc, code]. With the directory in
  `/dev/shm` the file is host RAM too, so the same KV is in host RAM three times. Not run.
- **`remote_kv_source`.** Decode asks prefill by block hash; prefill's tier answers from its engine loop
  without a request on the prefill engine, and sends host RAM → decode's host-RAM tier → GPU memory [code].
  A copy stays in decode's tier. Not run with this key; the same data path measured 0.36 s per GiB [D3].
- **LMCache multi-process connector.** This one is a single copy, and it gets there by not having a
  host-RAM tier inside the engines at all: the cache is in a separate server process, in chunks of 256
  tokens, generated tokens included [code]; figure `figures/1c_storage_lmcache_mp.drawio`. At start-up each
  engine hands the server a handle to its GPU KV memory; for a store or a load the engine sends only the
  keys and the block numbers, and the server itself copies between that engine's GPU memory and its own
  host RAM, across the process boundary [code]. So the server's host RAM is the only host-RAM copy and it
  can fill either engine's GPU memory directly. That is also why it fails with kvcached [Nov 5]: kvcached
  allocates the KV memory in a way that cannot be handed to another process, and the engine fails at start.
  LMCache has a second mode in which the engine copies by itself and sends the data to the server over a
  socket; there reads ran at 5.4 thousand tokens/s (about 1.5 s per GiB) and the engine crashed under
  kvcached once stores were 2–3 thousand tokens. Making either mode work means changing kvcached.

Loading the earlier turns, estimated from the D3 and D5 formulas for Qwen3-8B (147,456 bytes per token):

| Earlier turns | from decode's own host RAM | through prefill's host RAM | prefill of 768 new tokens [D9] |
|---|---|---|---|
| 4,096 tokens (0.56 GiB) | about 90 ms | about 250 ms | 78 ms |
| 14,336 tokens (1.97 GiB) | about 235 ms | about 760 ms | 124 ms |

## 8. What kvcached allows, and the gaps against the two host-RAM rules

kvcached (checkout `f47abcc`) on vLLM 0.30.0:

- `OffloadingConnector` as the only connector is supported, with the pages of a copy held until the copy is
  done [code]; with the `p2p` secondary tier it ran in D4 and D5.
- `NixlConnector` pull works with `KVCACHED_CONTIGUOUS_LAYOUT=false` [D4].
- `MultiConnector` containing `OffloadingConnector` is rejected by a check at start-up; kvcached's own unit
  test expects `MultiConnector[NixlConnector, OffloadingConnector]` on 0.30.0 to be rejected [code]. I did
  not start an engine to see it. Earlier work in this repository used `MultiConnector` only on a stock
  prefill engine (`branches/vram-limit`); I found no record of it together with kvcached.
- Apart from that check, `MultiConnector` loads a request from one connector only, so "earlier turns from
  host RAM, new turn over NIXL" is not possible for one request [code].

Gaps between "copy to host RAM at the first opportunity" and what the host-RAM tier does:

| Gap | Now | Closed by |
|---|---|---|
| tokens decode generates | not stored by default | `offload_prompt_only: false` (used in D4) |
| KV that reaches decode's GPU memory over NIXL | not stored: decode has no host-RAM tier in the NIXL pair | using the host-RAM tier on both engines |
| the last block of a prompt if not full | not stored, at most 15 tokens | nothing; small |

## 9. Not verified

- Whether decode's load of the earlier turns from its own host RAM is hidden by prefill plus the transfer of
  the new turn. For long sessions the estimate (235 ms) is above prefill (124 ms). This is the single-request
  test written up as D12 in `pd_jit/PLAN.md`; its predictions are there and it has not been run.
- `remote_kv_source` and a shared `fs` tier: read only.
- With the LMCache connector, whether decode can miss chunks that prefill is still storing when the router
  sends the request on.
- The two statements marked [inference] in sections 2 and 6.
- The cost of changing the engine so that a load can start without a request; not assessed.
- The five figures were drawn with the draw.io tool and saved as `.drawio`; I could not render them on this
  machine to check the layout.

## Figures

- `figures/1a_storage_nixl_pull.drawio` — where KV is kept, NIXL pull pair (D8–D10).
- `figures/1b_storage_host_ram_tiers.drawio` — where KV is kept, host-RAM tier on both engines (D3–D5).
- `figures/1c_storage_lmcache_mp.drawio` — where KV would be kept with the LMCache multi-process connector.
- `figures/2_session_view.drawio` — one session's KV over one turn.
- `figures/3_new_turn_two_engines.drawio` — a session's next turn seen from the two engines.
