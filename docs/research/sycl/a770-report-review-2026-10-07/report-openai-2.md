# Intel Arc A770 for `llama.cpp` in late 2026: where the performance is still hiding

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

## Bottom line

Your A770 is **not obviously one ordinary environment variable away from another 30-50% across-the-board speedup**. You have already found most of the high-value DG2/SYCL knobs: single CCS, Level Zero, graph replay, the correct flash-attention route by head dimension, 256-GRF FA where it helps, sane CPU threading, and avoiding oneDNN on workloads where it demonstrably regresses.

The remaining large gains are much more likely to come from **changing which kernel path the workload hits** than from tuning another scheduler variable. There are four particularly promising directions:

| Priority | Test | Plausible upside | Confidence | Why |
|---|---|---:|---|---|
| HOT **A** | **Q4 KV cache on Ornith + re-fit the model** | Potentially large if it moves more weights/experts into VRAM | High that it is worth testing; uncertain magnitude | At 131k context, KV is competing directly with your partially offloaded model for 16 GB |
| HOT **A** | **Current Vulkan vs SYCL, especially IQ3/Qwen GDN models** | 8-50% in specific paths | High | There are now merged, direct A770 Vulkan optimizations with measured gains |
| HOT **A** | **`gpt-oss-20b` + current MXFP4 optimization branch** | Potentially very large | Medium-low on A770; very high experimental value | Current SYCL work almost doubles decode on B70 without relying on gather-XMX |
| HOT **A** | **IQ3_S + multi-token/speculative workloads** | Up to ~47% short-context TG in a directly measured A770 case | High for the matching path | A newly merged SYCL kernel has direct A770 data |
| **B** | `batch x ubatch` sweep | Mostly PP; possibly fit/stability benefits | High | Your production configuration does not show an explicit batch/ubatch choice |
| **B** | `WG16/32 x large-GRF off/on` interaction | Probably 0-10%, but could expose a bad interaction | Medium-high | You are combining two occupancy-affecting mechanisms independently |
| **B** | Level-Zero free-memory accounting verification | Not inherently faster; potentially fixes bad placement | High | Upstream explicitly found the old query wrong on A770 |
| **B** | Controlled xe <-> old-i915 replay | Your own numbers suggest ~25-30% | Medium | Worth determining whether the gap really is KMD/runtime rather than historical confounding |
| **C** | Blitter/copy-engine tuning under `--load-mode none` | Probably negligible TG | High | Your fork's own controlled measurements already make this look exhausted |
| **D** | Force XMX gather / more CCS / global oneDNN | Negative or crash-prone | Very high | Your measurements plus architecture gating argue strongly against these |

My strongest recommendation for **your production Ornith configuration** is surprisingly mundane: **stop optimizing the compute kernel for one round and optimize the 16 GB residency boundary instead**. The fact that the 35B-A3B model spills into host memory changes the optimization problem. A 5% faster GPU kernel is less valuable than freeing enough VRAM to alter placement of a meaningful chunk of the MoE.

For **new experimentation**, `gpt-oss-20b` MXFP4 and IQ3_S are currently the most interesting SYCL kernel targets, while Vulkan has become too competitive on A770 to leave untested.

## What is actually proven to work well on A770

### The boring parts of your configuration are already right

Your own measurements are stronger evidence for your machine than generalized Arc advice:

- `ccs_mode=1` decisively beats 2 and 4.
- `-t 12` is close to optimal; SMT saturation at `-t 24` hurts.
- pinning to the V-cache CCD produces only a small gain, which is exactly the sort of residual CPU tuning I would expect after the main bottleneck moved GPU-side.
- oneDNN being 45-65% slower at PP512 is enough evidence to leave `GGML_SYCL_DNN=OFF` for this workload.
- your head-dimension split for MKL FA is large enough that **a universal FA implementation choice is the wrong abstraction**: d=128 wants MKL in your data, d=256 emphatically does not.
- `MAX_WG_PER_CU=32` producing progressively larger gains at 16k -> 32k -> 64k on Ornith, while doing nothing on the 8B, strongly suggests you have found a genuine long-context occupancy/scheduling effect rather than benchmark noise.

I would retain all of those as your baseline.

Your fork's gather-XMX policy is also directionally correct. PR #76 changed `AUTO` so ACM/DG2 is not compiled into the XMX-gather allow-list, while newer targets are; it also requires a compatible kernel image and matrix shape before the XMX path can be selected. In other words, **forcing gather-XMX back on is not an undiscovered A770 fast path**.

### Graph replay is sensible, but it is not where the next huge gain lies

Keeping:

```bash
GGML_SYCL_ENABLE_GRAPH=1
```

makes sense on DG2 because command/dispatch overhead matters disproportionately on fast, small token-generation operations. But with graph replay already enabled, another generic launch-overhead toggle is unlikely to transform the Ornith result. The remaining opportunities are increasingly operation-specific.

The same reasoning applies to large GRF. Your fork's PR #89 was motivated by actual A770 IGC output showing substantial register spilling in FA tile kernels. Its reported gains were workload-dependent--roughly a few percent on the d=256 Ornith-like case and larger at d=128--while decode remained mostly flat. That is exactly consistent with your experience that it helps a specific prefill kernel rather than changing the whole model.

### One subtle configuration item is worth verifying immediately

Upstream merged a specific fix for **incorrect A770 free-memory detection**. The old SYCL memory query could report essentially all VRAM as free on A770; the PR's A770 example changed the reported state from an implausible `15473 MiB total = 15473 MiB free` to `16288 MiB total, 10282 MiB free` after accounting for allocations. It added `GGML_SYCL_GET_MEM_API`, with `0` selecting the Level Zero query, and made that the default when Level Zero support is built.

That matters disproportionately because you use `--fit`.

Your startup log should therefore contain the equivalent of:

```text
GGML_SYCL_GET_MEM_API: 0 (Level Zero)
GGML_SYCL_USE_LEVEL_ZERO_API: 1
```

The first setting is now the default in the merged implementation; explicitly setting it should not make a correctly updated build faster. The important question is whether **your fork actually contains that upstream memory-query change and whether the logged free-memory figure is believable**. The upstream documentation added by that change specifically states that the legacy SYCL query cannot obtain free memory correctly on Arc A770, whereas the Level Zero route is intended to handle it.

This is one of the few places where I see a credible connection to your:

```text
ggml_sycl_pool_vmm::alloc:
Failed to allocate physical memory
```

at `--fit-target 1024`.

I would not claim it caused that abort. But I would absolutely verify the memory accounting before doing more fit tuning. With a leaked second server, desktop VRAM consumers, a 1 GiB fit target, and incorrect/stale free-memory data, allocator failure is entirely plausible.

## The experiments I would run next

### Attack Ornith's VRAM boundary before its arithmetic

Your production configuration currently uses:

```bash
-ctk q8_0 -ctv q8_0
--ctx-size 131072
--fit on
--fit-target 1024
```

That is the first thing I would challenge.

Run the following four KV configurations while letting `--fit` recalculate placement from scratch:

```text
K=q8_0  V=q8_0      baseline
K=q4_0  V=q8_0
K=q8_0  V=q4_0
K=q4_0  V=q4_0
```

Do **not** primarily ask whether q4 KV has a faster FA kernel. On A770 it probably does not. Current upstream's major quantized-KV FA TILE acceleration is explicitly architecture-gated to newer BMG devices and preserves the old VEC implementation on untested architectures rather than enabling it on DG2.

The experiment is instead:

> Does reducing KV memory leave enough extra VRAM for `--fit` to move a meaningful amount of Ornith from host to GPU?

That can swamp a modestly slower KV kernel.

For each case record:

```text
GPU model MiB
GPU context MiB
GPU compute MiB
host model MiB
actual Level Zero free MiB after load

pp512
tg128 @ d0
tg128 @ d8192
tg128 @ d32768
tg128 @ d65536

real-text tokens/s on your production prompt corpus
```

Also run a fixed-output correctness/perplexity check because KV quantization is not free in accuracy terms.

The decision rule should be simple:

- If q4 KV **does not change model residency**, keep q8 unless q4 itself benchmarks faster.
- If q4 KV shifts substantial model/expert data GPU-side, judge the **whole-model real-text result**, not the isolated FA throughput.
- If K-only q4 gets most of the memory benefit with less quality/performance impact than quantizing V, that is likely the best compromise.

This is my highest-priority Ornith test.

### Sweep `--fit-target` as a performance parameter, not merely an OOM guard

Your existing observation is unusually informative:

```text
1024 MiB  -> allocation failure under batched verification
2048-3072 -> works
```

I would benchmark:

```text
1280
1536
1792
2048
2560
3072 MiB
```

but only after confirming the Level Zero free-memory query.

At every point record **actual placement**, not just t/s. You are looking for discontinuities. The optimum may not be the smallest stable reserve: leaving another 500-1000 MiB free can sometimes improve execution by avoiding allocator pressure or transient workspace failures, while costing very little if the displaced CPU-side tensors are not hot.

Conversely, if moving from 2048 to 1536 places another frequently selected expert set on GPU, the throughput jump may be disproportionate.

This is a better experiment than trying `fit-target=896`, `768`, etc. You already have evidence that 1024 is beyond the reliable edge under at least one workload.

### Test the interaction you have accidentally created

You independently found:

```bash
GGML_SYCL_MAX_WG_PER_CU=32
GGML_SYCL_FA_LARGE_GRF=1
```

but these are not conceptually independent knobs.

The large-GRF change exists precisely because the tile kernel was spilling registers; more registers per thread also changes the occupancy constraints. Your `MAX_WG_PER_CU=32` override is then manipulating the scheduler/workgroup side of the same resource equation. PR #89 itself found that extending the 256-GRF treatment too broadly could hurt decode, which is a warning that "more occupancy knob + more register knob" does not necessarily compose monotonically.

Run the full 2x2:

| Large GRF | MAX_WG/CU |
|---|---:|
| off | 16 |
| off | 32 |
| on | 16 |
| on | 32 |

Do it separately for:

```text
Llama-3.1-8B d=128
Ornith d=256

pp512
pp2048
tg128 @ d0
tg128 @ d16k
tg128 @ d64k
```

I would not be shocked if your current `on/32` remains best for deep Ornith. But this matrix will tell you whether the +18% you assign to WG32 partly depends on the 256-GRF kernel configuration.

### Batch and ubatch deserve a proper sweep

Your production invocation does not explicitly pin batch and ubatch, while your allocator failure appears during **batched verification**. That is enough reason to make these controlled variables.

For prompt processing:

```text
-b 512   -ub 512
-b 1024  -ub 512
-b 1024  -ub 1024
-b 2048  -ub 512
-b 2048  -ub 1024
-b 2048  -ub 2048
```

Then repeat the useful cells under MTP/spec verification.

I would especially watch:

```text
peak VMM allocation
fit placement
PP512 / PP2048
spec verification latency
accepted-token throughput
```

There is independent A770 evidence that these batch dimensions expose meaningful GPU-kernel differences: the newly merged Vulkan GDN work benchmarked A770 at ubatches 512, 1024 and 2048 and measured prompt-processing gains growing from **26.1% to 37.7%** after fixing the Intel kernel.  That does not mean larger ubatch automatically helps SYCL, but it demonstrates that this is a first-class workload dimension on A770, not benchmark bookkeeping.

## Vulkan is now a serious control experiment

This is probably the largest hole in the campaign you described.

I would build a **current upstream Vulkan control binary**, preserving your current SYCL binary untouched, and compare on exactly the same GGUFs.

There are now multiple **merged, A770-specific** Vulkan changes with unusually strong direct evidence.

The strongest general example is the merged GDN kernel tuning PR. On an A770, Qwen 3.6 35B Q2_K improved:

- PP512: `686.6 -> 865.6 t/s`, +26.1%
- PP1024: `791.7 -> 1050.3 t/s`, +32.7%
- PP2048: `852.7 -> 1174.4 t/s`, +37.7%
- TG: `49.97 -> 54.18 t/s`, +8.4%

The change explicitly special-cases Intel Xe subgroup behavior rather than depending on generic cooperative-matrix assumptions. It is merged upstream.

There is also a merged A770-specific IQ3_S Vulkan MMQ implementation. Its author tested Linux 7.2.3, the xe driver, Mesa 26.0.8 and an A770 16 GB with working ReBAR. On a Qwen3.6-35B-A3B IQ3-heavy model:

| Test | Before | After |
|---|---:|---:|
| pp64 | 157.9 | 239.2 |
| pp128 | 245.2 | 361.7 |
| pp512 | 481.4 | 654.9 |
| pp2048 | 632.7 | 797.8 |
| tg64 | 34.2 | 34.1 |

The same author reported that **forcing the cooperative-matrix route made the workload about six times slower on that A770**. All relevant backend tests passed and perplexity remained effectively unchanged.

That is important for two reasons.

First, it tells us current Vulkan development is doing the same sort of thing your SYCL fork is doing: **accepting that DG2 sometimes needs a purpose-built non-matrix route rather than assuming every advertised matrix facility is faster**.

Second, Vulkan may outperform SYCL on one operation while SYCL wins on another. You therefore want backend results split by:

```text
dense d=128
dense d=256
GDN/recurrent
MoE
IQ3
Q4_K
long-context FA
multi-token verification
```

rather than one "Vulkan versus SYCL" headline.

I would start with the models already on disk:

```text
Qwen3.5-9B
gpt-oss-20b
Gemma4
Phi-4
Ornith
```

using the same fixed prompt corpus and a second set of isolated operation tests.

For Ornith specifically, Vulkan need not win for the experiment to be valuable. If SYCL is 37 t/s real-text and Vulkan is, say, 31, but Vulkan does not reproduce one of the long-context cliffs, that immediately narrows your next kernel investigation.

## The genuinely promising new SYCL paths

### IQ3_S is currently the most convincing new A770-specific path

A very recent upstream SYCL PR, now **merged**, added multi-column MMVQ for IQ3_S and contains direct A770 measurements.

On a `17408 x 5120` multiplication with four activation columns:

```text
978 us -> 361 us
39 GB/s -> 106 GB/s
2.71x
```

Single-column execution stayed essentially identical:

```text
250 us -> 249 us
```

On Qwen3.8-27B IQ3_S on the same A770, the author measured:

```text
short-prompt TG: 15 -> 22 tok/s
22k-context TG: 9.4 -> 10.1 tok/s
```

The PR is merged upstream.

This result is exceptionally relevant to your work because the optimization activates for **multiple input columns**, exactly the regime introduced by speculative verification / multi-token processing. It is not another single-token GEMV tweak.

So I would explicitly test:

```text
IQ3_S model
N = 1, 2, 4, 6, 8 verification columns
depth = 0, 8k, 32k
```

with MTP or another real multi-token verification route.

That merged result also explains a broader pattern worth exploiting on DG2:

> The best A770 performance is increasingly quant-format x column-count x architecture specific.

"Q4 versus IQ3" is no longer merely a quality/size decision.

### `gpt-oss-20b` is the highest-upside thing already sitting on your disk

Current open SYCL work on MXFP4 MoE is extremely interesting.

PR #29809 replaces table-based MXFP4 decoding with arithmetic decoding and adds per-expert weight reordering. On an Arc Pro B70:

```text
gpt-oss-20b:
55.84 -> 106.64 tok/s
1.91x decode
```

and gpt-oss-120b on two cards went:

```text
33.27 -> 67.14 tok/s
2.02x
```

Prompt processing was essentially flat, and the reported perplexity difference was negligible. Critically, the author says **Linux and other GPUs were not tested**; this is therefore not an A770 result. The PR is still open as of the data retrieved.

Nevertheless, this is the experiment I would run before spending days on another generic A770 scheduler tweak.

Why? Because the mechanism is interesting for DG2 too:

```text
arithmetic MXFP4 decoding
+ aligned vector loads
+ per-expert weight reorder
```

rather than "use a Xe2-only XMX facility."

That does **not** guarantee the B70 result translates to ACM-G10. It does mean it is architecturally much more plausible than trying to enable a path explicitly gated away from DG2.

I would benchmark four states:

```text
current fork / current MXFP4
upstream master / current MXFP4
PR #29809
PR #29809 + your graph/xe runtime configuration
```

with:

```text
pp512
tg128
tg128 @ 8k
real-text generation
MUL_MAT_ID microbench
GPU power / utilization
```

If the A770 gets even half the relative B70 improvement, this becomes one of the most useful workloads for the card.

There is one configuration precondition worth checking: the current optimization machinery is guarded by the general SYCL optimization facility. Do not accidentally benchmark with the optimized path disabled.

### Q4 MMVQ still has unfinished A770-specific headroom--but I would treat it as research code

There were experimental A770 PRs reporting unusually large improvements from reorganizing MMVQ.

One changed Q4_0/Q4_K vector-dot granularity and reported, on A770 + Qwen3.5-9B:

```text
Q4_0      31.4 -> 37.1 t/s   +18%
Q4_K_M    25.3 -> 30.0 t/s   +19%
```

but the PR was **closed without merge** because a set of PRs had been opened against the wrong repository / contribution process, so these numbers should not be treated as accepted upstream results.

A companion multi-subgroup kernel reported:

```text
Qwen3.5-9B Q4_0:
39.5 -> 59.2 t/s
+50%
```

on A770, with Q4_0 using 32 subgroups/row and Q4_K/Q6_K using eight; it also explicitly reported that Q8_0 at 32 subgroups caused `UR_RESULT_ERROR_DEVICE_LOST`. This PR too was closed without merge.

I would **not** drop these into production.

I *would* use them as microbenchmark hypotheses:

```text
test-backend-ops
Q4_0
Q4_K
N=1
representative Ornith/Qwen matrix dimensions
subgroups/row sweep
```

Your current fork already has substantial quant reorder work, so first establish whether the same bottleneck survives in your code. The attractive result here is not the headline "+50%"; it is the evidence that DG2's quantized single-token matvec can be severely occupancy-starved for certain layouts.

Likewise, an experimental batched MoE MMVQ implementation was measured directly on an A770 with Qwen3.5-35B-A3B IQ4_XS and improved TG from roughly `21.6 -> 22.8 t/s`, only +5.5%, with the author attributing the modest whole-model gain to partial CPU offload.

That result is almost a perfect analogue of your Ornith situation: **once the model crosses the VRAM boundary, a much better GPU MoE kernel may have surprisingly little whole-model effect**.

That is another reason I rank residency experiments ahead of another MMVQ patch for Ornith.

## What I would stop spending time on

### Forcing gather-XMX on ACM-G10

No. Your compiler crash history, PR #76's architecture policy, and your successful `AUTO` behavior tell a coherent story. Gather-XMX is not merely "disabled because nobody benchmarked it"; your fork deliberately excludes `acm-*` while enabling appropriate newer targets.

The interesting XMX work happening now is increasingly architecture-gated. A newer multi-column XMX direction is aimed at newer Xe generations, not a hidden DG2 switch. Porting such a kernel to DG2 would be kernel-development work, not changing `AUTO` to `ON`.

### More CCS

Your own result is decisive:

```text
mode 1: baseline
mode 2: ~-13%
mode 4: ~-35%
```

There is nothing to rescue here unless the kernel/runtime architecture changes enough to alter the scheduling behavior. Keep one CCS.

### Global oneDNN enablement

A 45-65% PP512 regression is far beyond the range where I would keep retesting it after every minor release.

The useful distinction is between:

```text
oneDNN globally
oneMKL for selected GEMM/FA paths
native SYCL FA
```

Your d=128 versus d=256 measurements show that **per-shape routing** is the winning design, not "Intel library on/off."

### Blitter as a token-generation optimization

Your fork's copy-engine work was needed for a real xe/NEO failure mode, but the controlled `--load-mode none` tests did not show a decode win from enabling the copy path; some measurements slightly favored compute-copy instead. PR #88 therefore makes the blitter worth retaining as an occasional regression test after compute-runtime updates, not an optimization campaign.

I would test it again only when either:

1. the read-only-userptr/runtime fix changes, or
2. you return to mmap-heavy loading.

### N-gram speculation for general chat

Your own prompt-mix data is stronger than any generic speculation benchmark:

```text
varied workload: neutral/negative
ngram-mod: ~-6%
copy/edit: up to +43%
```

That means it is a **workload router**, not a universal acceleration.

Keep it for endpoints whose prompts are observably repetitive. For general production traffic, Qwen4Exp MTP is already much more convincing: your `13.3 -> 16.8-17.6 t/s` is a real 26-32% gain on the hardware and workload that matter.

## A compact campaign that would tell you the most

I would freeze your current known-good build as **S0** and run the following in this order.

### Production Ornith matrix

Keep model, seed/token stream, prompt corpus and sampling fixed.

| Cell | Change from S0 | What it answers |
|---|---|---|
| O1 | `fit-target=2048` | Stable baseline |
| O2 | q4 K, q8 V | Can KV savings alter residency cheaply? |
| O3 | q8 K, q4 V | Which KV component buys useful VRAM? |
| O4 | q4 K + q4 V | Maximum residency experiment |
| O5 | best KV + fit 1536 | Can you safely reclaim more model VRAM? |
| O6 | best KV + fit 2560 | Is allocator headroom itself beneficial? |
| O7 | GRF0/WG16 | Occupancy baseline |
| O8 | GRF0/WG32 | Is WG32 independent? |
| O9 | GRF1/WG16 | Pure large-GRF effect |
| O10 | GRF1/WG32 | Current production state |

At every cell record **memory placement**. Without that, the KV experiment is uninterpretable.

Your principal score should be something like:

```text
median real-text accepted tokens/s at 32k-64k history
```

not `llama-bench tg` alone, because you have already proved random tokens materially alter Ornith's MoE behavior.

### Backend/model matrix

Then spend the same benchmark budget on these:

| Experiment | Why I rank it highly |
|---|---|
| **gpt-oss-20b SYCL baseline vs MXFP4 PR #29809** | Highest-upside untested SYCL work already applicable to a model you own |
| **Qwen3.5-9B SYCL vs current Vulkan** | Fits comfortably enough to isolate backend kernel quality |
| **An IQ3_S model: SYCL vs Vulkan** | Both backends recently gained A770-specific IQ3 work |
| **Qwen/other GDN model on current Vulkan** | Merged direct A770 +8.4% TG / +26-38% PP evidence  |
| **IQ3_S multi-token verification on current SYCL** | Merged direct A770 2.71x N=4 kernel and 15->22 t/s model result  |
| **Qwen4Exp MTP with N/max-draft sweep** | Already your strongest demonstrated speculation win |

For Qwen4Exp specifically, your fork's PR #90 reported roughly 50% acceptance in one chained-MTP test and implemented on-device speculative checkpoints.  Since you already see a 26-32% end-to-end improvement, I would optimize **acceptance x verification cost**, not chase N-gram drafting further.

Try draft caps around:

```text
2
4
6
8
```

and record:

```text
drafted tokens/request
accepted tokens/request
verification us/token
total output tokens/s
p50 and p95 latency
```

A larger draft block that looks wonderful in `accepted / request` can still lose if DG2's multi-column verification kernel crosses an unfavorable shape.

### One controlled xe-versus-i915 replay is still worth doing

Your statement that xe plain decode is **25-30% below historical i915 results** is large enough that I would not just accept it as a driver tax.

But the comparison needs to eliminate history:

```text
same llama.cpp commit
same GGUF
same oneAPI/NEO version where possible
same graph configuration
same ReBAR
same power state
same quant
same model placement
same depth
same benchmark prompts
```

Then change only the KMD/kernel environment.

If the 25-30% survives, that gives you a much higher-value target than another llama.cpp micro-optimization: you have established a genuine xe/DG2 regression.

If it collapses to 5%, the old number was mostly code/runtime/placement drift.

I would do this once, rigorously, rather than periodically comparing current xe against remembered i915 results.

## Overall assessment

The A770 is in a slightly odd but increasingly interesting position in late 2026.

It is **not** behaving like a card whose tensor hardware is simply waiting to be switched on. Several of the biggest current optimizations explicitly avoid or specialize around paths that are attractive on newer Xe generations but poor on DG2. The merged Vulkan IQ3_S work is a striking example: on the author's A770, enabling the nominally more sophisticated cooperative-matrix route was about six times slower, while a purpose-built integer MMQ implementation improved PP by 26-51%.

Likewise, the newly merged SYCL IQ3_S work gets its 2.71x N=4 kernel speedup by fixing a multi-column MMVQ path, while N=1 is unchanged.  That is the pattern I would expect to dominate future DG2 gains: **specific pathological kernels getting fixed**, not one global XMX switch.

For your particular card, I would rank the opportunities this way:

**Most likely to improve Ornith production throughput:** reduce KV footprint enough to change `--fit` residency, validate free-memory accounting, then optimize the new placement.

**Most likely to produce an immediate interesting benchmark result:** current Vulkan on the newer A770-specific kernels.

**Highest-upside experimental SYCL target:** `gpt-oss-20b` with the new MXFP4 arithmetic-decoding/reorder work; the existing 1.91x figure is B70-only, so A770 is precisely the missing experiment.

**Best proven recent SYCL optimization specifically on A770:** merged IQ3_S multi-column MMVQ, with `15 -> 22 tok/s` short-prompt Qwen3.8-27B and a 2.71x N=4 microkernel gain.

**Most promising inference strategy already proven on your own hardware:** MTP, not N-gram speculation.

**Most likely false trails:** forced gather-XMX, additional CCS, global oneDNN, blitter tuning for steady-state decode, and generic CPU-thread experimentation.

So my answer to **"am I one configuration change away from a surge?"** is:

**Probably not--unless either ReBAR/memory accounting is wrong or q8 KV is accidentally forcing a materially worse `--fit` placement.** Those are the two configuration-level discontinuities I would eliminate first. After that, the A770's remaining large gains are now clearly **kernel-path, quant-format, backend and residency problems**.

And that is actually encouraging: current upstream work is still finding 20-50% A770-specific wins, and occasionally much larger microkernel wins. They are simply no longer hiding behind a universal environment variable.
