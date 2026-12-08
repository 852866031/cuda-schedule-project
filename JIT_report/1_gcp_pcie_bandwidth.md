# 1. Host RAM ↔ GPU copy speed on the GCP A100 VM, and what it means for the just-in-time load

Dec 8 2026. Written after the measurements of Dec 8 (section D13 of `pd_jit/PLAN.md`, which has the test
design, every prediction written before its run, and the raw outcome; data in `pd_jit/results/d13/`).

Machine: GCP `a2-highgpu-4g`, 4× A100-SXM4-40GB, 48 vCPUs, 334 GiB host RAM, one NUMA node, KVM guest.
Every copy below moves 2 GiB. Speeds are in GiB/s.

Where each statement comes from is marked:

- **[D13]** measured on this machine on Dec 8, section D13 of `pd_jit/PLAN.md`.
- **[D*n*]** measured on this machine earlier, section D*n* of `pd_jit/PLAN.md`.
- **[spec]** a published specification or what I recall of other machines; not measured here.
- **[lit]** a published paper or public report, read on Dec 8 2026 and listed under References; several were
  read only in part (section 8).
- **[inference]** my reading of the measurements, not tested on its own.

## 1. The question

D5 measured 0.087 s per GiB (11.5 GiB/s) for the copy that loads KV from decode's host RAM into its GPU
memory. Jiaxuan asked (Dec 8): this looks slow — measure the plain host RAM ↔ GPU speed, then host → GPU and
GPU → GPU while decode is in use; why is it what it is; is the host RAM of a GCP VM remote memory?

## 2. Conclusions

1. **Host RAM → GPU is capped at 11.5 GiB/s on this machine, whatever is done in software.** One copy from
   pinned host RAM, one copy from vLLM's registered `/dev/shm` file, 1 MiB pieces and vLLM's own 64 KiB
   pieces give 11.5 / 11.5 / 11.4 / 11.0 GiB/s; GPU → host gives 11.3–12.3. [D13]
2. **The cap belongs to a pair of GPUs, not to one GPU.** GPUs 0 and 1 together carry 11.5 GiB/s, GPUs 2 and
   3 together 11.5, GPUs 0 and 2 together 23.0, all four 23.0. [D13]
3. **It is the link between host and GPUs, at PCIe 3.0 speed; it is not remote or slow host RAM, and not the
   way vLLM copies.** The host CPU is Cascade Lake, which has PCIe 3.0 only; the "gen 4" that `nvidia-smi`
   shows is the GPU's own link. [D13 for the numbers and the CPU platform; inference for the wiring]
4. **GPU → GPU over NVLink is 250–258 GiB/s, 22 times faster,** between any pair tried (0→1, 1→0, 0→2,
   2→0). NIXL's 14–27 GB/s in D4 is 10–20 times below this, so NIXL's speed is not a limit of the link. [D13, D4]
5. **A decoding engine on the GPU does not slow the copies.** All four copies ran at their idle speed beside
   a Qwen3-8B engine decoding 16 streams, and beside synthetic work, from the same process or a second one. [D13]
6. **The copies slow decode, per byte moved:** +28 % per token while 259 GiB/s arrive from another GPU,
   +12–15 % during host → GPU at 11 GiB/s, +2 % during GPU → host. The first is explained (the copy and
   decode both use the path to the GPU's memory) and published measurements on H100 and Blackwell machines
   show the same, about 20 %; the second is repeatable (+12–15 % in two runs) and appears only when the
   copy goes into decode's own GPU — a copy to the other GPU on the same path costs decode 0.2 % — but it
   is not explained and nothing published measures it. [D13, lit]
7. **For the just-in-time load:** the per-GiB part of a load from host RAM is this machine's link and would
   be 2 to 4 times shorter on a PCIe 4.0 or 5.0 host; the fixed parts, NIXL's speed and the limits in vLLM
   and kvcached would stay (section 7). On this machine prefill on GPU 0 and decode on GPU 1 share one
   11.5 GiB/s path; decode belongs on GPU 2 or 3. (This is about the speed of their loads; a copy to the
   other GPU of a pair does not slow decode, conclusion 6.)

## 3. What was measured

All GPUs idle, no engine, median of 5 copies of 2 GiB (`results/d13/idle.json`) [D13]:

| copy | GiB/s |
|---|---|
| host RAM → host RAM, one thread | 4.8 |
| `/dev/shm` → host RAM, one thread | 4.9 |
| host → GPU 1, one copy, ordinary (pageable) host RAM | 4.4 |
| host → GPU 1, one copy, pinned host RAM | 11.5 |
| host → GPU 1, one copy, `/dev/shm` file registered with `cudaHostRegister` (as vLLM's host-RAM tier) | 11.5 |
| host → GPU 1, 1 MiB pieces, vLLM's batched call | 11.4 |
| host → GPU 1, 64 KiB pieces, vLLM's batched call (one piece per 16-token block per layer, Qwen3-8B) | 11.0 |
| GPU 1 → host, one copy | 12.3 |
| GPU 1 → host, 64 KiB pieces | 11.3 |
| GPU 0 → GPU 1, one copy | 258 |
| GPU 0 → GPU 1, 64 KiB pieces, the same batched call | 64 |

The first GPU → GPU copy of a process took 0.3–0.4 s for the 2 GiB; every later one about 8 ms.

Several GPUs at once, host → GPU from pinned host RAM (`results/d13/multi.json`) [D13]:

| GPUs copied to at the same time | total GiB/s | per GPU |
|---|---|---|
| 1 | 11.5 | 11.5 |
| 0 and 1 | 11.5 | 5.8 |
| 2 and 3 | 11.5 | 5.8 |
| 0 and 2 | 23.0 | 11.5 |
| 0 and 3 | 23.0 | 11.5 |
| 0, 1, 2 and 3 | 23.0 | 5.8 |

## 4. Why 11.5 GiB/s

What the measurements show [D13]:

- The same ceiling for every kind of pinned host RAM, every piece size and both directions. Repeated
  one-copy readings are 11.50 five times out of five. Splitting the 2 GiB into 32,768 pieces of 64 KiB
  costs 4–7 %. So the copy call is not the limit; my guess before the test, that the many small pieces
  were, is wrong.
- The ceiling is shared by GPUs 0 and 1, and by GPUs 2 and 3, and the two pairs add up. A limit of the host
  RAM, or of the CPU, would not double when the second GPU is on the other pair.
- Host RAM itself is ordinary: one thread copies 4.8 GiB/s, the same from `/dev/shm`. Pageable memory goes
  to the GPU at that same speed (4.4 GiB/s) because it is copied once in host RAM first. Remote memory would
  show up here; it does not.

What I conclude [inference]: each pair of GPUs sits behind one link to the CPU that runs at PCIe 3.0 x16
speed. PCIe 3.0 x16 carries 15.75 GB/s (14.7 GiB/s) before overhead [spec], and 11–12.5 GiB/s is the usual
result for pinned copies on it. GCP reports this VM's CPU platform as Intel Cascade Lake [D13], a
generation with PCIe 3.0 only [spec]. The guest shows each GPU with "PCIe gen 4, width 16"; that is the
A100's own link, to whatever sits between it and the CPU. The host's wiring cannot be seen from inside the
VM, so the picture in `figures/4_host_gpu_paths.drawio` is drawn from the speeds, not from an inventory.
The same layout is reported for another cloud's GPU servers: Torpor describes Alibaba Cloud worker nodes
"where each pair of GPUs shares a PCIe switch" [lit].

Not separated: whether the virtual machine takes anything off the top of the PCIe 3.0 link. The measured
speed is where a bare-metal PCIe 3.0 host would be, so any such loss is small.

## 5. Other machines

Not measured here. The speed of host RAM ↔ GPU follows the host CPU's PCIe generation, not the GPU's:

| host link | x16 on paper [spec] | pinned-copy speed, host → GPU | 1 GiB of KV from host RAM |
|---|---|---|---|
| PCIe 3.0 (this VM) | 15.75 GB/s | 11.5 GiB/s, measured here [D13] | 0.087 s, measured here |
| PCIe 4.0 | 31.5 GB/s | about 20–24 GiB/s [spec, my recollection] | about 0.045 s |
| PCIe 5.0 | 63 GB/s | 25.8 GiB/s on a DGX H100 (GPUWeaver); about 49 GiB/s (53 GB/s) on 8× H20 with EPYC 9654 (MMA) [lit] | 0.02–0.04 s |

The two published PCIe 5.0 numbers are 2.2 and 4.3 times this VM's speed. An earlier version of this report
gave "about 40–50 GiB/s" for PCIe 5.0 from memory; the DGX H100 measurement shows that is the upper end.

- A100 (a PCIe 4.0 device): 3.0 on hosts with Cascade Lake CPUs (GCP a2, AWS p4d), 4.0 on hosts with AMD
  EPYC or Intel Ice Lake CPUs (NVIDIA DGX A100, Azure's A100 machines).
- H100 / H200 (PCIe 5.0 devices): hosts are mostly Sapphire Rapids or AMD Genoa, so 5.0 (GCP a3 included).
  vLLM's copy code carries the comment "tuned on H100 PCIe Gen5".

This VM is at the slow end: the two PCIe 5.0 hosts above move host RAM to GPU 2 to 4 times faster.

## 6. Copies and the work on the GPU

### 6.1 Beside a decoding engine

Stock vLLM 0.30.0 engine on GPU 1 (Qwen3-8B, bfloat16, 16 GiB KV pool, no kvcached, no connector) decoding
16 streams, each a 1,024-token prompt and 5,500 output tokens. A second process (no MPS) copies back to back
for a whole phase. Decode is compared with a run without copies at the same output positions of the same
streams, because decode slows on its own as the outputs grow (17 → 23 ms per token over the run). [D13]

| phase | copy GiB/s (idle: section 3) | decode ms per token | without copies, same positions | difference |
|---|---|---|---|---|
| no copy (three phases) | – | 16.93 / 19.15 / 20.61 | 16.92 / 19.12 / 20.58 | 0.0–0.2 % |
| host → GPU 1, 64 KiB pieces | 10.9 | 21.09 | 18.28 | +15.4 % |
| host → GPU 1, one copy | 11.5 | 25.37 | 22.28 | +13.9 % |
| GPU 1 → host, 64 KiB pieces | 11.6 | 21.76 | 21.35 | +1.9 % |
| GPU 0 → GPU 1, one copy | 259 | 25.39 | 19.84 | +28.0 % |

The copies keep their idle speed. Decode does not stall: the longest gap between two tokens of a stream in
any phase is 27 ms.

**Repeat, and copies aimed at other GPUs.** Jiaxuan's guess for the +14–15 % was the path GPUs 0 and 1
share. Same engine and load on GPU 1 after a new start, a new control, and one variable: the GPU the
copies go to and come from. Decode's time per token against the control. [D13]

| copies go to / come from | host → GPU, 64 KiB | host → GPU, one copy | GPU → host | GPU → GPU into it |
|---|---|---|---|---|
| GPU 1, the table above | +15.4 % | +13.9 % | +1.9 % | +28.0 % |
| GPU 1, repeat | +13.1 % | +12.2 % | +1.6 % | +27.8 % |
| GPU 0 (same path to the host as GPU 1) | +0.2 % | +0.2 % | +0.2 % | 0.0 % |
| GPU 2 (the other path) | 0.0 % | +0.1 % | +0.1 % | +0.1 % |

The numbers repeat within 2.3 points. A copy that fills the shared path at 11.5 GiB/s but lands in GPU 0
costs decode on GPU 1 0.2 %: the shared path is not the cause, and neither is anything on the host side,
since the host does the same work for a copy to GPU 0. The cost appears only when the host → GPU copy goes
into decode's own GPU.

### 6.2 Why a copy from another GPU slows decode, and whether the process matters

Jiaxuan asked both. Test without an engine: three kinds of work on GPU 1, the copies issued by the same
process or by a second one. Work done per second against the no-copy phases of the same run. [D13]

| work on GPU 1 | copies issued by | host → GPU 1 | GPU 1 → host | GPU 0 → GPU 1 | GPU 1 → GPU 0 |
|---|---|---|---|---|---|
| a 4 GiB copy from one place in GPU 1's memory to another | same process | −1 % | −1 % | −28 % | −6 % |
| the same | second process | −1 % | −1 % | −28 % | −6 % |
| 8192×8192 matrix products | same process | −0.2 to −0.8 % | −1 % | −4 % | −5 % |
| the same | second process | −0.1 to −0.8 % | −1 % | −4 % | −5 % |
| 1,000 small operations per round | same process | −3 to −4 % | −2 % | −4 % | −3 % |
| the 4 GiB copy on GPU 1, while the copies run between GPU 0, GPU 2 and host RAM | second process | 0 % | 0 % | 0 % (0 → 2) | 0 % (2 → 0) |

- **Which process issues the copy makes no difference** (0.5 points at most).
- **What matters is how much the work reads and writes GPU memory.** The 4 GiB copy does nothing else: alone
  it moves 643 GiB/s, which is 1,286 GiB/s read plus written, close to what the A100's memory is specified
  for (1,555 GB/s = 1,448 GiB/s [spec]). While 257 GiB/s arrive from GPU 0 it moves 929 GiB/s of its own;
  929 + 257 = 1,186. The matrix products spend their time computing and lose 4 %.
- **Decode is on the memory side.** With 16 streams one step reads the 15.3 GiB of weights once, in 17 ms:
  about 900 GiB/s. It lost 28 %, the same as the 4 GiB copy. [inference: the incoming copy and the work
  share the path to the GPU's memory. The totals fit; the inside of the GPU is not visible. Section 6.4
  has the published explanation, which names the L2 cache's interconnect and the memory controller's
  queues as the shared parts, not only the memory's bandwidth.]
- **A copy that does not touch a GPU's memory does not slow that GPU** (last row).
- When GPU 1 is the source and is busy with the 4 GiB copy, the outgoing copy gives way instead (87 GiB/s
  instead of 246) and the work loses 6 %.

Not explained: decode's +12–15 % during host → GPU copies into its own GPU. None of the three kinds of
work above loses more than 4 % there, and GPU → host at the same speed costs decode 2 %. One more guess was
tested: a decode step makes small copies of its own (inputs down, sampled tokens up), and these might wait
behind the large copy. One process timed a 4 KiB copy in each direction on GPU 1 (0.021 ms each with no
large copy) while a second process ran the large copies [D13]:

| large copy | small host → GPU 1 | small GPU 1 → host |
|---|---|---|
| host → GPU 1 | 0.026 ms | 0.027 ms |
| GPU 1 → host | 0.056 ms | 0.745 ms |
| GPU 0 → GPU 1 | 0.022 ms | 0.022 ms |
| host → GPU 0, GPU 0 → host | 0.025, 0.029 ms | 0.025, 0.029 ms |

The guess is wrong for host → GPU: 0.005 ms more per small copy cannot make a step 2.4–2.8 ms longer. The
waiting is in the other direction, where a small GPU → host copy takes 0.72 ms longer behind a large one;
that fits the 0.35–0.40 ms per step decode loses during GPU → host copies, if a step makes one such copy
[inference].

What is established about the +12–15 %: two runs; only for a host → GPU copy into decode's own GPU; not
the shared path, not the host side, not GPU memory traffic (11.5 GiB/s is under 1 % of it), not small
copies waiting. Not tried: synthetic work in which the GPU is the limit while it runs thousands of short
kernels per step, as decode does; a load issued by the engine itself, as vLLM's host-RAM tier does; MPS.

### 6.3 Size of the effect for one load

The phases above keep the link busy for 15 s; a load lasts as long as its bytes take. 14,336 earlier tokens
of the Qwen3-8B are 1.97 GiB:

| source | copy time | decode slower by | decode time lost per stream |
|---|---|---|---|
| host RAM | 0.17 s | 12–15 % | about 20–25 ms, once |
| another GPU, one plain copy | 8 ms | 28 % | about 2 ms, once |

### 6.4 What others have measured

Searched on Dec 8 2026 [lit]. In short: the NVLink half of section 6 has published counterparts with
similar numbers and the same explanation; the host → GPU half has none.

**Copies over NVLink slowing work on the GPU.**

| source | machine | measured | explanation given |
|---|---|---|---|
| GPUWeaver (APSys '26) | DGX H100 | a kernel that only reads and writes GPU memory loses about 20 % of its throughput while a `cudaMemcpyPeerAsync` transfer overlaps it for its whole run, 3–10 % when the overlap is short; the transfer itself loses 5–7 % | requests from the SMs and the copy engines' transfers compete in the L2 cache's interconnect and in the memory controller's queues |
| DWDP (arXiv 2604.01621) | Blackwell NVL72 | the memory-bound part of a step is about 17.6 % slower while weights are fetched from other GPUs with the copy engine | copy engines and SMs compete for the GPU memory and the shared L2 cache; it attributes the slowdown of attention mainly to frequency throttling under a power cap |
| EnergonAI (arXiv 2209.02341) | – | ResNet50 inference loses under 5 % during full-speed copies between GPUs | – |
| this report (section 6) | A100 | memory copy −28 %, decode with 16 streams +28 % per token, matrix products −4 % | inference: shared path to the GPU's memory |

- The direction and the size agree: work that mostly reads and writes GPU memory loses 20–30 %, work that
  mostly computes loses a few percent.
- "The copy engine does not use the SMs, so a copy does not compete with compute" does not follow.
  Multipath Memory Access argues this for the GPUs it uses as relays and does not measure the work on
  them; GPUWeaver's measurement and ours show a cost for memory-heavy work.
- That decode is limited by memory traffic is the common statement (for example arXiv 2601.19910).
  BestServe disagrees and calls decode limited by the time to issue operations from the CPU, from a
  profile of one request on an Ascend NPU.

**Copies from host RAM slowing decode.** A second, wider search (Dec 8) shows that "transfers over PCIe
make decode slower" is measured often, but in two other senses than ours:

- *Decode waits for data it needs itself.* Systems that keep part of a running request's KV in host RAM
  and fetch it during decode. OasisKV (arXiv 2608.08097), Qwen3-8B, batch 128: fetching 5 / 10 / 20 % of
  the working set per step makes a decode step 1.05 / 1.29 / 2.63 times longer; its explanation is that
  the step stalls once the transfers of a step take longer than the step, and it sizes the traffic "so that
  the total PCIe transfer time ... fits within one model-forward pass". HiSparse: a dozen requests can
  fill a PCIe 5.0 x16 link with their misses alone. FlashOffloading (arXiv 2611.07542, Ascend NPUs): +15.2
  ms (+23.7 %) per step at equal batch size. InfiniGen and arXiv 2601.19910 make the same point.
- *Transfers slowed by other transfers on a shared PCIe path.* Torpor (arXiv 2306.03622): a model that runs
  while its own weights arrive is 48–61 % slower when another model is loaded over PCIe at the same time;
  it states that "model execution latency is often stable" and that the cost is in the swapping.
  GPUWeaver's PCIe measurements above are of this kind, and PBKV loads early only in pure-decode steps
  because the load "competes with prefill requests" for PCIe.

What we measured is a third thing: a copy that decode does not wait for and that shares no path with
another copy, slowing the compute of decode on the GPU it lands in. No source isolates that for a host →
GPU copy. OasisKV's 1.05 times at the smallest volume may contain it, but the paper does not separate it
from stalling. The nearest reports otherwise:

- TensorRT-LLM issue #20363 (a user report with no maintainer reply): after KV pages start moving between
  GPU memory and host RAM, decode is 1.22 ms per step slower (+7 %) when the copy is done by a kernel on the
  SMs and unchanged (−0.04 ms) when it is done by the copy engine. The time between kernels inside a step
  grows from 406 to 1,335 µs. The author found no mechanism. Our copies use the copy engine, so this is not
  the same case.
- GPUWeaver, on PCIe: traffic classes on one PCIe segment do not share it evenly, and the outcome depends on
  the direction. Host → GPU falls from 25.82 to 5.23 GiB/s under RDMA writes into the same GPU, GPU → host
  from 25.12 to 11.57 GiB/s under RDMA reads; in the other direction background host → GPU hardly affects
  RDMA writes while background GPU → host cuts RDMA reads by about 41.5 %. It measures traffic against
  traffic, not against compute.
- An NVIDIA forum report on 4× V100 (unanswered): background GPU → host traffic lowers all-pairs GPU → GPU
  copies from 181 to 128 GB/s; background host → GPU traffic does not.
- ShadowServe (arXiv 2509.16857), L40S: fetching compressed KV slows decode by 30 % or more, attributed to
  decompression on the GPU and to more frequent kernel launches, not to the copy.

So the +12–15 % of section 6.1 stands alone: two runs here, no published counterpart, no explanation. What
the sources do establish is that traffic between host and GPU is treated differently by direction, which
our +12–15 % for host → GPU against +2 % for GPU → host also shows. The TensorRT-LLM report's growing time
between kernels is the only published hint at a mechanism.

**What others do about it:** limit the rate of copies or cut them into slices served in turn (GPUWeaver;
DWDP); load early only in steps that are pure decode and within a budget of PCIe speed × step time (PBKV,
arXiv 2605.06472); copy with the copy engine and not with a kernel (TensorRT-LLM); fetch and decompress on
a SmartNIC that writes into GPU memory itself (ShadowServe).

## 7. Which of the costs estimated so far are the PCIe link

Arithmetic on earlier measurements, assuming that only the copy's share scales with the link. [inference]

**Depends on the link.** A load of earlier turns from decode's own host RAM took 34 ms + 0.102 s per GiB
[D5, Qwen3-14B], of which 0.087 s per GiB is the copy. Applied to the Qwen3-8B, against the time prefill
takes for a 768-token turn on the same earlier tokens [D9]:

| earlier tokens (GiB) | this VM | link 2× faster | link 4× faster | prefill, 768 new tokens [D9] |
|---|---|---|---|---|
| 4,096 (0.56) | 91 ms | 67 ms | 55 ms | 78 ms |
| 7,168 (0.98) | 134 ms | 92 ms | 70 ms | 92 ms |
| 14,336 (1.97) | 235 ms | 149 ms | 106 ms | 124 ms |

On this VM the load is longer than the prefill it should hide behind at every size; with a link 4 times
faster it is shorter at every size. The two published PCIe 5.0 hosts of section 5 are 2.2 and 4.3 times
faster than this VM, so they span the two right-hand columns. The same holds for the per-GiB part of the route through both engines'
host RAM (0.36 s per GiB in D3, two crossings of one shared path), for prefill reloading 71–80 % of its
prompts from host RAM above 2.1 requests/s (D8), and for prefill and decode sharing one path on GPUs 0 and 1.

**Does not depend on the link:**

- The gap between "just enough" and the whole GPU measured in D10 (+50–130 ms to first token, +4–6 ms per
  token). Those arms loaded the earlier turns from prefill's GPU through NIXL, over NVLink, not from host
  RAM. What cost time there was NIXL's speed (0.07 s per GiB in D4, against 0.004 s per GiB for a plain
  copy here), the extra request decode needs for the block ids (33–52 ms idle, 46–144 ms under load, D9),
  and loading the same earlier turns twice when the turn does not wait.
- The fixed part of every load: 34 ms from host RAM (D5), 35–50 ms through NIXL (D4, D8). For a short
  session this is most of the load at any link speed.
- What vLLM and kvcached allow (report 0): a load happens only when a request is admitted; each engine
  keeps its own host-RAM copy; kvcached accepts the host-RAM tier only as the sole connector.
- Queueing once decode is saturated (D6, D10): the same in all three arms.
- The slowdown of decode while KV arrives (section 6): it is per byte and belongs to the GPU's memory.

**So:** a faster link would remove the case where a long session's load from host RAM cannot be hidden
behind prefill. It would not remove the need to start the load before the turn reaches decode; it makes
the time available (prefill plus the transfer of the new KV) enough for it. And on a machine like this one
the fast source is another GPU's memory (8 ms for 1.97 GiB), not host RAM (171 ms), if the transfer is a
plain copy and not NIXL as measured in D4.

## 8. Not verified

- The host's wiring. Two shared 11.5 GiB/s paths are measured; "PCIe 3.0 x16 per pair of GPUs" is inferred.
- The cause of decode's +12–15 % during host → GPU copies into its own GPU (section 6.2 lists what is
  ruled out and what was not tried), and whether a load issued by the engine itself costs the same.
- The speeds in section 5 for PCIe 4.0 and 5.0 hosts: the 4.0 number is my recollection, the 5.0 numbers
  are two published measurements on other machines.
- That only the copy's share of a load scales with the link (section 7's table).
- Why NIXL moves 14–27 GB/s where a plain copy moves 258 GiB/s and the batched call 64 GiB/s.
- A load from host RAM over both paths at once (to decode's GPU directly, and to a GPU of the other pair
  and on over NVLink), which the numbers suggest could reach 23 GiB/s. Not tried here. Multipath Memory
  Access [lit] publishes this method: 53 → 245 GB/s on eight PCIe 5.0 GPUs, first token after a KV load
  1.14–2.38 times sooner.
- The sources of section 6.4: GPUWeaver was read in full; DWDP's passages on contention, ShadowServe,
  BestServe and Multipath Memory Access were read in part, the rest through summaries; the GitHub issue and
  the forum thread are user reports without a reply from the vendor. OasisKV, HiSparse, FlashOffloading,
  Torpor and PBKV were searched by keyword in their extracted text and the matching passages read, not
  the whole papers. "Understanding GPU Resource Interference One Level Deeper" (SoCC '25), which GPUWeaver
  cites for the memory contention, covers L2 and memory-bandwidth interference between kernels; a keyword
  search found nothing in it about copies or PCIe.

## Figures

- `figures/4_host_gpu_paths.drawio` — the paths between host RAM and the four GPUs with the measured speeds.

## References

- GPUWeaver: Chen et al., "Unlocking Software-defined GPU Fabric Scheduling in the LLM Era", APSys '26.
  https://peichun.xyz/assets/docs/APSys26.pdf
- DWDP: "Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72", arXiv 2604.01621.
- EnergonAI: "An Inference System for 10–100 Billion Parameter Transformer Models", arXiv 2209.02341.
- Multipath Memory Access (MMA): "Breaking Host–GPU Bandwidth Bottlenecks in LLM Serving", arXiv 2512.16056.
- TensorRT-LLM issue #20363, "KVCacheManagerV2 host-tier copies on NVLink-C2C use SM kernels and leave
  decode persistently slower". https://github.com/NVIDIA/TensorRT-LLM/issues/20363
- NVIDIA developer forum, "D2H background traffic interferes with 4-GPU allpairs cudaMemcpyPeerAsync
  bandwidth". https://forums.developer.nvidia.com/t/d2h-background-traffic-interferes-with-4-gpu-allpairs-cudamemcpypeerasync-bandwidth/372474
- ShadowServe: "Interference-Free KV Cache Fetching for Distributed Prefix Caching", arXiv 2509.16857.
- PBKV: "Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management",
  arXiv 2605.06472.
- OasisKV: "Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching", arXiv 2608.08097.
- HiSparse: "Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management".
  https://mast.stanford.edu/pubs/hisparse_scaling_sparse_attention_decoding_with_hierarchical_kv_cache_management/paper.pdf
- FlashOffloading: "Low-Latency KV Cache Offloading for Long-Context LLM Serving", arXiv 2611.07542.
- Torpor: "GPU-Enabled Serverless Computing for Low-Latency, Resource-Efficient Inference", arXiv 2306.03622.
- "Understanding GPU Resource Interference One Level Deeper", SoCC '25, arXiv 2501.16909.
- "Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading", arXiv 2601.19910.
- BestServe: "Serving Strategies with Optimal Goodput in Collocation and Disaggregation Architectures",
  arXiv 2506.05871.
