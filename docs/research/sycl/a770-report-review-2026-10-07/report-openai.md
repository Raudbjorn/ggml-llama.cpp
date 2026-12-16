# Intel Arc A770 for `llama.cpp` in late 2026: what is actually worth testing next

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

## Bottom line

Your A770 is **already well past the point where a generic one-line SYCL tweak is likely to produce a universal 2x gain**. You have independently found most of the mature configuration-level wins: Alchemist AOT, FP16 SYCL paths, quant reorder paths, command graphs, large-GRF attention where appropriate, oneDNN avoidance on this generation, the Xe copy-engine path, sane CPU thread counts, and a higher work-group residency limit.

The remaining upside is much more workload-specific:

| Opportunity | Expected upside on your setup | Confidence | Why it matters |
|---|---:|---|---|
| **Drop `ngram-mod`, then re-fit/retest MoE placement** | potentially large indirectly | **Very high** | Upstream has reproduced >2 GiB extra SYCL scratch on an A770 from `ngram-mod`; you already measure it slower on mixed workloads.  |
| **Modern A770 MMVQ/reorder kernels, especially quant-specific tuning** | ~10-50% decode in favorable cases | **High** | A770-specific upstream work has repeatedly found large decode gains from changing the quantized GEMV kernel rather than general runtime knobs. |
| **IQ3_S / IQ4-class quantization for MoE** | potentially large, especially by avoiding host spill | **Medium-high** | Very recent A770 work shows surprisingly large IQ3_S decode gains; smaller weights can also change the residency problem entirely. |
| **Vulkan as a per-model alternative for MoE decode** | anywhere from worse to dramatically better | **High that it is worth testing; low that it always wins** | Current A770 reports show SYCL and Vulkan have very different strengths. Alchemist Vulkan does not get the Xe2 cooperative-matrix fast path, yet it can still win on small/bandwidth-bound MoE work.  |
| **Grouped MoE XMX kernels** | ~30% class PP; small TG today | **Promising/experimental** | This is where current upstream development is heading: aggregate tiny expert operations into shapes that can actually feed XMX. |
| **Graph replay effectiveness rather than merely graph=ON** | low-single-digit to material decode | **High** | Current upstream work specifically finds A770 more sensitive to dispatch overhead than newer Intel GPUs. |
| **KV quantization as a placement optimization** | potentially large at 64-131k | **Medium-high** | At your context sizes, shaving KV memory can move enough weights/experts from RAM into VRAM to dwarf the direct attention-kernel difference. |
| More CPU threads / `ccs_mode` / oneDNN / prefetch slots | unlikely | **High** | Your measurements already closed those doors. |

My strongest view is this:

> **For Ornith, stop optimizing the attention kernel first. Optimize residency, expert dispatch, and quantized GEMV.**
> Your 16 GB A770 is fast enough that a 35B-A3B MoE split between VRAM and DDR5 is fundamentally a data-placement problem during decode.

The encouraging part is that the newest upstream Intel work is converging on exactly those bottlenecks.

## The closest thing to a configuration-level breakthrough

### Remove `ngram-mod` from the production baseline

This is the first thing I would do.

Your own evidence is already unfavorable: `ngram-mod` is about **-6% over a varied prompt mix**, becoming attractive only for repetitive copy/edit workloads. Independent upstream A770 testing has now found a second problem: `--spec-type ngram-mod` can inflate the SYCL VMM pool by roughly **2.2 GiB** on an Arc A770. In the reported case, GPU allocation rose from roughly 14.8 GiB to 17.0 GiB, with the extra allocation attributed to speculative scratch.

On a model that is already dancing on the 16 GB boundary, this is much worse than merely losing 6%.

It means this:

```text
ngram-mod
    down
~2 GiB class speculative working set
    down
less room for model tensors / MoE state
    down
more aggressive fit/offload decisions
    down
more PCIe + DDR5 traffic
    down
slower ordinary decode
```

So I would make the new baseline effectively:

```text
speculation: off
fit target: 2048-3072 MiB
MoE cache: re-evaluate from scratch
```

Your `--fit-target 1024` abort is another reason not to optimize around an almost-full card. Current upstream has also been changing how SYCL obtains free-memory information on A770; one upstream change explicitly noted that the old SYCL free-memory query was unreliable or unsupported on A770 and added a Level Zero alternative. That work was verified on A770. The current documentation likewise exposes a substantial set of SYCL runtime controls because memory behavior varies by device/runtime.

**I would rather leave 2-3 GiB apparently unused and get deterministic allocations than run 1 GiB from the cliff.** Your own 1024-vs-2048/3072 result supports that.

### Then retest `--moe-cache`

This is the experiment I think has the highest chance of revealing a *second-order* surprise.

Do not compare:

```text
ngram-mod + moe-cache
vs
ngram-mod + no moe-cache
```

Compare:

```text
no speculation + no MoE cache
no speculation + MoE cache
```

at at least:

```text
--fit-target 2048
--fit-target 2560
--fit-target 3072
```

and record the actual memory breakdown.

Why? Because reclaiming ~2 GiB from a speculative mechanism that is already a net loser may allow your MoE caching/residency machinery to cross a threshold where **one or more frequently used expert tensors stop travelling across PCIe**. That kind of threshold effect can easily matter more than a 5-10% kernel optimization.

This is an inference from your measurements plus the upstream A770 scratch-allocation report, not something upstream has specifically demonstrated on Ornith.

### Keep speculation as a routed feature

Your data strongly suggests that speculative decoding should be workload-selected:

```text
general chat / reasoning / coding     -> none
copying / patching / repetitive edit -> ngram-mod
Qwen4Exp / native MTP                -> MTP
```

Native MTP is qualitatively different from n-gram prediction. Your **13.3 -> 16.8-17.6 t/s** result is a genuine 26-32% gain, whereas n-gram speculation tries to infer future text without a learned draft head. I would preserve the former and stop treating the latter as a global production optimization.

## Where the biggest A770 kernel gains are appearing

### Quantized decode kernels are the main unfinished business

A striking pattern in the A770's `llama.cpp` history is that prompt processing and decode respond to completely different optimizations.

Older but still useful A770 measurements illustrate this clearly. When reordered Q4_0 MMVQ support was introduced, Llama 7B A770 prompt processing stayed essentially flat while TG rose from about **26.5 to 34.4 t/s**. Q4_K reorder work similarly gave A770 Llama-family decode gains with little PP movement. Current SYCL documentation continues to expose the reorder optimization machinery rather than treating it as obsolete.

That agrees almost perfectly with what your Ornith experiments are telling you: **your next major decode improvement will probably not come from GEMM or attention.**

Recent upstream A770-focused development has gone much further. Among the work present in the upstream project as of 2026-10-07:

- **PR #21992** increased the vector-dot work performed by Q4_0/Q4_K kernels and reported A770 Q4_K_M TG around **25.3 -> 30.0 t/s**, approximately +19%.
- **PR #21995** introduced a multi-subgroup reordered MMVQ path and reported **39.5 -> 59.2 t/s** on Qwen3.5-9B Q4_0 on an A770, about +50%.
- **PR #21996** batched the active experts of `mul_mat_id` for batch-one MoE generation; its A770 Qwen3.5-35B-A3B IQ4_XS test reported approximately **21.6 -> 22.8 t/s**, +5.5%, despite partial CPU offload.
- **PR #29500**, currently one of the most interesting A770 changes, adds IQ3_S multi-column MMVQ. Its author reports an A770 kernel improvement from roughly **978 us to 361 us** for an N=4 case and Qwen3.8-27B short-context generation around **15 -> 22 t/s**. At 22k context the gain was much smaller, **9.4 -> 10.1 t/s**, which is exactly what we would expect once another bottleneck dominates.

Those results should **not be multiplied together**. Much of the work overlaps, and some may already be present in the base from which your fork was built. But they establish something important: there really are 20-50% class A770 wins left, and they are coming from **shape- and quant-specific decode kernels**, not magic Level Zero environment variables.

The first source audit I would therefore perform on your fork is not another benchmark. It is:

```text
Does my current tree actually contain the modern:
  - Q4_K vdr/MMVQ tuning?
  - multi-subgroup MMVQ path?
  - batched MoE mul_mat_id path?
  - current fusion/reorder logic?
```

Your Llama-3.1-8B result of ~62 t/s already looks healthy enough that you may have much of this. **Do not assume Ornith's 37 t/s proves otherwise**: once weights spill into RAM, a faster GPU GEMV kernel can simply spend more time waiting for host-resident weights.

### Grouped MoE XMX is the most promising architectural direction

Current upstream PR **#29245**, `sycl: add grouped MoE XMX GEMM`, is the development I would watch most closely for your card.

The problem it attacks is fundamental. A MoE layer may activate only a handful of experts per token. Running each expert as its own narrow matrix operation produces terrible shapes for a wide GPU and often cannot keep either the ordinary vector ALUs or XMX units busy.

The proposed path instead:

1. builds a schedule of active expert tiles;
2. groups them into a single kernel;
3. dequantizes IQ4_NL/IQ3_S data into FP16 tiles locally;
4. packs activations into the format expected by XMX `joint_matrix`;
5. executes many otherwise-small expert operations together.

The reported model-level gain on a Qwen3.8-Flash-Next IQ4_XS workload was about **274 -> 368 prompt t/s**, roughly +34%, while decode moved by only about 1%.

That last number is important. It tells us the current implementation is **not yet the missing 2x Ornith decode switch**. But conceptually this is the right direction: make MoE operations sufficiently large and grouped that Alchemist's 512 XMX engines can finally contribute.

Intel's A770 is a 32-Xe-core, XMX-equipped discrete GPU with 16 GB variants and very high local-memory bandwidth; the hardware is not fundamentally short of arithmetic throughput.  What it lacks in these workloads is a consistent way to present small quantized decode operations in a form that uses that arithmetic throughput.

### IQ formats are becoming unusually interesting on Alchemist

I would no longer regard `Q4_K_M` as the automatic performance choice for an A770.

Do a format sweep.

For a model you actually care about, compare where available:

```text
Q4_0
Q4_K_M
IQ4_XS
IQ4_NL
IQ3_S / a good IQ3-based quant
Q6_K or Q8_0 as a control
```

There are two independent reasons.

First, the kernels differ substantially. Upstream A770 work repeatedly finds that quant formats with superficially similar bit rates can have radically different MMVQ efficiency.

Second, **smaller quantization can create a nonlinear win on your 16 GB card**. Saving 1.5 GiB is not merely a 1.5 GiB saving if it changes this:

```text
expert weights in system RAM
```

to this:

```text
expert weights in GDDR6
```

For Ornith specifically, this may dominate every other optimization in the report.

Your existing Q8 Ornith result is useful as a control but not as an expected optimum. Upstream A770 reports also show highly non-monotonic behavior between Q4, Q8 and other formats, meaning "fewer bits = faster" and "more bits = faster kernels" are both unsafe generalizations.

## The backend question: SYCL should not automatically win every model

### Dense models still favor the case for SYCL

For dense models that fit cleanly in VRAM, your Llama 8B result is compelling: around **1600 pp512 and 62 tg64 t/s** is already quite respectable for an A770.

SYCL's advantage on Alchemist is that it has direct access to Intel-specific execution features and XMX-oriented library/kernel paths. By contrast, upstream Vulkan deliberately restricted the main cooperative-matrix optimization to **Xe2 and newer** after Alchemist showed no corresponding benefit. A770 therefore does not simply acquire the modern Vulkan/XMX path by setting a flag.

So I would **not** replace SYCL globally with Vulkan.

### But I would absolutely benchmark Vulkan on every MoE model

For MoE decode, the calculation changes.

A one-token expert operation is often:

- narrow;
- memory-bandwidth-sensitive;
- dispatch-sensitive;
- quantized;
- sparse in expert usage.

That is almost the worst possible workload for judging a backend by theoretical matrix-core capability.

A770 users in upstream discussions and issues have reported cases where Vulkan is substantially faster than SYCL for MoE-like models, including Gemma/Qwen workloads, even while SYCL remains attractive for prompt processing or conventional dense models.

This is why I would treat the backend itself as a **model profile**, just like MKL FA is already a head-dimension profile for you.

Something like this is likely to be closer to the final optimum:

| Workload | Likely starting backend |
|---|---|
| Llama / dense Q4, large prompt | SYCL |
| d=128 model where your MKL FA route wins | SYCL + MKL FA |
| d=256 model | SYCL + native/tiled FA |
| fully resident small MoE | benchmark SYCL **and** Vulkan |
| partially resident large MoE | benchmark both; placement dominates |
| native-MTP model | your SYCL fork, given your measured MTP gain |

Do not infer production readiness from a 30-second `llama-bench`, though. A current upstream A770 SYCL report describes a Level Zero synchronization/fence failure only after roughly **18 hours** of continuous decode.  The details are not identical to your Xe-driver configuration, so it does not prove your setup has that failure; it does mean **long-duration soak testing belongs in your benchmark suite**.

### Your Xe-vs-i915 result deserves one controlled re-test

You measured Xe decode around 25-30% behind old i915 numbers under auto placement. I would not dismiss that result.

But I also would not yet generalize it as "Xe is slower on A770." Recent upstream A770 reports show very different results depending on backend, placement, runtime, and whether command graphs are involved; command-graph work specifically found much larger dispatch costs on i915, with Xe substantially changing the comparison.

Given that Xe is also where current kernel/runtime development is headed, I would make this a one-time controlled comparison:

```text
same llama.cpp commit
same IGC
same compute-runtime generation
same model file
same ngl / fit result
same clocks
same context depth
same CPU affinity
same command-graph setting
```

Then inspect **actual tensor placement**, not merely t/s.

Your existing "old i915 numbers vs new Xe auto placement" comparison may be measuring two placement policies in addition to two kernel drivers.

I would not move production back to i915 merely to recover an old benchmark unless the like-for-like result survives that test.

## The experiment matrix I would run next

Rather than collecting more isolated knobs, I would turn the machine into a bottleneck classifier. Four models are enough to separate the major regimes.

### Use four representative models

I would choose:

| Model | Purpose |
|---|---|
| **Llama-3.1-8B Q4_K_M** | known-good, fully resident dense control |
| **Qwen2.5-14B** or Phi-4 | large fully resident / nearly resident dense control |
| **gpt-oss-20b** or Gemma4 | MoE control that can be much closer to fully GPU resident |
| **Ornith-1.5-35B-A3B** | production MoE + host-spill stress case |

`gpt-oss-20b` is particularly useful because historical A770 SYCL reports had poor placement/operator behavior for it, so a modern run tells you immediately how much of the newer backend work your tree actually contains.  Treat those older results only as a historical baseline, not a prediction of current performance.

The point is not to find the "fastest model." It is to answer:

```text
dense vs MoE?
resident vs spilled?
prefill vs decode?
attention-bound vs weight-bandwidth-bound?
```

### Run this first-pass matrix

For each model:

| Test | Values |
|---|---|
| Backend | SYCL, Vulkan |
| Decode depth | 0, 8k, 32k, 64k; 128k for capable models |
| Quant | current + one alternative relevant to model |
| FA | on/off; MKL route separately where available |
| KV | q8_0; q4_0 as long-context experiment; f16 control if it fits |
| Speculation | off |
| Graph | off/on |
| `MAX_WG_PER_CU` | 16, 24, 32 |
| CPU | your `-t12`; CCD0 `-t6` control |
| Run | PP and real-text TG, not only random-token TG |

Do **not** make this a giant Cartesian product. Use staged elimination:

```text
backend
  down
quant
  down
KV / placement
  down
graph
  down
WG count
  down
minor CPU tuning
```

That minimizes benchmark noise while exposing interactions.

### For Ornith, run the following sequence specifically

This is the set I would prioritize above everything else:

```text
A. Current config
B. A, but speculation off
C. B + --fit-target 3072
D. B + --fit-target 2560
E. B + --fit-target 2048
F. best of C-E + moe-cache on
G. best of C-F + q4_0 KV
H. best of above + alternate weight quant
I. best SYCL result vs equivalent Vulkan placement
```

At every step record:

```text
real text t/s
llama-bench random TG t/s
prompt t/s
VRAM model allocation
VRAM KV allocation
VRAM compute/scratch allocation
host model allocation
actual GPU layer/tensor placement
GPU utilization
PCIe traffic if available
CPU package utilization
wall power / GPU clocks
```

The **random-vs-real gap** you already found, ~45-49 vs ~37 t/s, is itself valuable. On an MoE it can signal a real change in expert routing and memory behavior; a synthetic random token stream is not guaranteed to exercise experts with the same frequency distribution as natural text.

Use the natural-text number as the production objective.

### Sweep work-group residency more finely

Your `MAX_WG_PER_CU=32` result is too clean to ignore:

```text
16k : +5%
32k : +10%
64k : +18%
```

while depth zero stays flat.

That screams **latency hiding in the long-context decode path** rather than a globally faster compute kernel.

I would measure:

```text
16
20
24
28
32
```

rather than just 16 vs 32.

The outcome I am looking for is the shape of the curve:

```text
16 -- 20 -- 24 -- 28 -- 32
             up saturation?
```

If 24 or 28 achieves almost all the gain, use it; additional residency can increase register/local-memory pressure elsewhere. If 32 continues winning cleanly across Ornith Q4 and Q8 and 128k, then your `32` result is not a fluke--it deserves to become the Alchemist default candidate in the fork.

The fact that it does nothing to the 8B is actually reassuring. It suggests a targeted scheduling benefit, not benchmark noise or an accidental global clock difference.

### Prove that command graphs are actually replaying

You have:

```bash
GGML_SYCL_ENABLE_GRAPH=1
```

but that is not equivalent to:

```text
the expensive production decode graph is repeatedly replayed
```

Current upstream command-graph development specifically reports that **A770 benefits materially from reducing SYCL dispatch overhead**, much more so than newer Intel parts, and that Xe reduces but does not eliminate that opportunity.

Therefore instrument, if your fork exposes enough diagnostics:

```text
graphs recorded
graphs replayed
graph invalidations
nodes or operations forcing fallback
```

Then compare:

```text
ordinary decode, no speculation
ordinary decode + ngram
MTP decode
```

My suspicion is that dynamic speculative paths are partly undoing the value of your graph setup. That is an inference, but it is cheap to test.

The upstream SYCL documentation describes graph/fusion and related runtime optimization controls as architecture-dependent mechanisms rather than guaranteed global wins.

### Test KV quantization for residency, not just FA speed

At 131,072 context, I would compare:

```text
K q8_0 / V q8_0    <- current
K q4_0 / V q4_0
K q8_0 / V q4_0    if current backend accepts it cleanly
K q4_0 / V q8_0
f16/f16             <- short-context performance control
```

Measure not just TG but **how the fit algorithm reallocates model tensors** after each change.

The direct q4-vs-q8 attention difference might be negative. Yet q4 KV could still win the whole request if it frees enough VRAM to keep more MoE weights local.

This is the same reason that a mathematically "slower" weight quant can produce a faster whole model on a 16 GB card.

I would repeat at:

```text
8k
32k
64k
128k
```

because a crossover is far more informative than one number.

Your d=128/d=256 MKL FA result is already proof that **attention routing needs to be selected from tensor geometry**, not enabled globally. Upstream A770 oneDNN SDPA work reinforces the caution: later fused oneDNN attention showed excellent speed in some tests but had correctness failures on Arc/Xe-HPG shapes, leading to an architecture gate favoring Battlemage while the underlying issue remained unresolved.

So for your A770 today, **keeping `GGML_SYCL_DNN=OFF` is the conservative production choice**. Your own 45-65% PP regression makes that choice even easier.

## What I would not spend much time on

### I would stop revisiting `ccs_mode`

Your measurements are decisive:

```text
mode 1: baseline
mode 2: ~-13%
mode 4: ~-35%
```

There is no plausible reason to keep retesting this until either Xe scheduling changes materially or a kernel explicitly targets several compute queues.

The Xe driver is still an actively developed kernel interface, so this may eventually change, but current Linux documentation confirms that Xe has its own execution and memory-management model rather than simply being an i915 compatibility switch.

### I would leave oneDNN off on A770

For your workload:

```text
oneDNN: -45% to -65% pp512
```

is enough.

More importantly, recent upstream attempts to use fused oneDNN SDPA encountered an Arc-generation correctness limitation and were gated accordingly.

oneDNN may become interesting again after the Arc-specific implementation matures, but today it is not the hidden switch you missed.

### I would not chase XMX gather

You have an architecture-specific IGC failure, and your AUTO change correctly excludes the broken kernels for `acm-*`.

That is preferable to keeping dead code around in the hope that "XMX = faster."

There are two different questions:

```text
Can A770 use XMX?
YES.

Can every proposed XMX kernel/path compile, run correctly, and beat a
well-tuned DP4A/vector kernel on A770?
NO.
```

Your d=256 FA result is another example of the same distinction.

### Prefetch slots look dead for this machine

You found approximately **850 MiB** of additional allocation and no corresponding throughput improvement.

On a 16 GB MoE setup, 850 MiB has substantial opportunity cost. Unless implementation changes substantially, I would remove this from the normal experiment set.

### Do not expect `-t 24` to come back

Your 7900X3D result is exactly what I would expect from a GPU-dominated application with some host work: SMT does not magically double useful CPU capacity, while additional scheduling/cache contention can hurt.

Your observed:

```text
-t 12   ~ optimum
-t 24   ~ -10%
CCD0 t6 ~ +2.4%
```

is enough to settle the basic thread-count question.

The only CPU experiment still worth doing is **affinity topology**, and I would rank it low. The likely ceiling is another few percent, not a breakthrough.

### Do one PCIe sanity check, then move on

Because Ornith spills to host memory, verify once that the A770 is actually operating at the expected PCIe link width/speed under load and that Resizable BAR is active.

This is the rare platform mistake that *could* masquerade as a massive software problem. The A770 is a PCIe discrete device with very high local GDDR6 bandwidth, so any repeated movement of expert weights through system memory is inherently operating across a dramatically narrower link.

Given your dense-model numbers, I think a gross PCIe configuration error is unlikely. Do the check once rather than spending a week tuning IOMMU parameters.

## What looks most promising for the A770 now

The most important development trend is that the software is moving away from treating Intel GPUs as a generic SYCL target.

The successful A770 work increasingly looks like:

```text
architecture-aware
+
quant-aware
+
shape-aware
+
phase-aware
```

rather than:

```text
call one generic GEMM library everywhere
```

That is very good news for Alchemist.

### For dense inference

The mature stack is already quite good:

```text
AOT acm-g10
FP16 internal paths
reordered quantized MMVQ
native/tiled FA selected by geometry
graphs for decode
Level Zero
carefully bounded VRAM allocation
```

Your ~62 t/s Llama 8B result suggests you are close to the practical software ceiling for that class unless a new MMVQ kernel lands.

### For MoE inference

This is where most of the remaining performance is.

I would rank the technical directions:

**First: fit more of the model in VRAM.**

A smaller and newly optimized IQ quant could be worth far more than its nominal compute difference.

**Second: batch/group active-expert operations.**

Current batched `mul_mat_id` work already shows an A770 gain. Grouped XMX expert GEMM is the logical next step.

**Third: reduce dispatch overhead.**

Graphs and kernel fusion disproportionately help Alchemist. Current upstream discussion explicitly identifies kernel dispatch overhead as an important part of the A770 SYCL/Vulkan difference.

**Fourth: exploit learned speculation.**

Your MTP result is already excellent. Native draft heads are a better match for this hardware than allocating gigabytes to a generic n-gram scheme.

**Fifth: choose backend by model.**

SYCL and Vulkan have sufficiently different kernel portfolios that "one backend for the server" leaves performance on the table.

### The single model I would test next is `gpt-oss-20b`

Not because I expect it to be your best model, but because it is an excellent diagnostic.

Run it in the same quant you have on disk, ideally including its native MXFP4 form if supported by that GGUF.

It answers:

- Does your modern SYCL tree keep the MoE computation on GPU?
- Is modern MXFP4 fast on your A770?
- Does Vulkan beat SYCL when the MoE mostly fits?
- Does your Ornith problem come primarily from **MoE kernels**, or from **host spill**?

Historical upstream A770 SYCL reports for gpt-oss showed poor offload behavior, while subsequent Intel/SYCL development has added many missing model operations and specialized paths.  A clean current result is therefore unusually informative.

Then test **Gemma4**. That gives you a second modern MoE architecture and a good backend comparison.

Then **Qwen2.5-14B** as your large dense control.

Mistral-7B and another 7-9B dense model are lower-value because your Llama/Qwen dense results already establish that regime.

## Recommended production baseline and research queue

For production Ornith, based on what is known now, I would start from approximately:

```text
xe + current patched Intel compute runtime
Level Zero
ccs_mode=1

AOT acm-g10
GGML_SYCL_F16=ON
GGML_SYCL_XMX_GATHER=AUTO
GGML_SYCL_DNN=OFF
GGML_SYCL_GRAPH=ON
GGML_SYCL_FA_LARGE_GRF=ON

GGML_SYCL_MAX_WG_PER_CU=32
copy-engine path enabled

--flash-attn on
-ctk q8_0
-ctv q8_0

--spec-type none
--moe-cache off          # baseline; then deliberately A/B
--fit on
--fit-target 2048-3072   # determine best point experimentally
--threads 12
```

I would **remove `ngram-mod` from that baseline**. That is the configuration change for which the external A770 evidence and your own benchmarks align most strongly.

Then attack the queue in this order:

| Priority | Experiment | What would make it a success |
|---|---|---|
| HOT **A** | No ngram -> re-fit -> MoE-cache sweep | More GPU-resident model data and >5% real-text TG |
| HOT **A** | Audit current MMVQ/reorder patches in your fork | Discovering a missing Q4_K or MoE decode fast path |
| HOT **A** | Ornith alternate weight quant, especially IQ4/IQ3 | Less host spill and materially higher real TG |
| HOT **A** | SYCL vs Vulkan on gpt-oss/Gemma4/Ornith | Find a backend-specific MoE win |
| **B** | KV q8 <-> q4 sweep at 32/64/128k | VRAM saved converts into more resident weights |
| **B** | `MAX_WG_PER_CU` 16/20/24/28/32 | Confirm whether 32 is true optimum |
| **B** | Verify graph replay rate | Discover that nominally enabled graphs are not replaying |
| **B** | Current grouped-MoE XMX branch | ~30% PP gain or evidence decode kernels are next bottleneck |
| **C** | Xe vs i915 strictly like-for-like | Resolve your 25-30% historical discrepancy |
| **C** | CCD affinity refinements | Another 1-3% |
| **C** | Copy-engine A/B | Useful only if PCIe overlap is visible |
| **D** | oneDNN / XMX gather / prefetch slots | Revisit only after upstream changes |

And I would add a **12-24 hour deterministic soak test** to anything that graduates into production. Recent A770 reports show that a configuration can benchmark perfectly and still encounter a Level Zero synchronization failure only after prolonged decoding.

## Assessment

You are **not** missing an obvious `export MAGIC=1` that turns the A770 into a different class of GPU.

But I do think there is another meaningful performance tier available.

For dense models, it is probably **10-25%**, accumulated from the newest quant-specific kernels and dispatch reductions rather than one knob.

For a fully resident MoE, **20-50% in some phases is credible** as grouped expert kernels and newer quantized MMVQ paths mature. Current upstream work is already demonstrating gains in that range on A770-specific cases.

For **Ornith specifically**, the largest plausible leap is not higher XMX utilization in attention. It is reaching a different residency regime:

```text
        current
35B Q4 + 131k KV + speculation
           |
           v
   16 GiB boundary crossed
           |
           v
 host-resident expert traffic
           |
           v
       ~37 real t/s
```

versus:

```text
  remove unproductive scratch
            +
    smaller/better quant
            +
 more efficient KV footprint
            +
  better expert batching/cache
            |
            v
 materially more expert state
       stays in GDDR6
            |
            v
   GPU kernels matter again
```

That is where I would put the research effort. Your **WG32 scaling with context**, **MTP +26-32%**, **MKL's head-dimension sign flip**, **oneDNN regression**, and **random-token versus real-text MoE gap** all point in the same direction: the A770 is no longer being held back by one generic lack of compute. It is being held back by **which kernel gets selected for each shape and where each byte lives**.

That is also exactly where current `llama.cpp` Intel work is moving.

### Open questions and limitations

A few things remain unproven from the material I could verify.

Your fork's exact ancestry relative to the recent upstream A770 MMVQ series is unclear. Some of the 10-50% gains above may already be incorporated and therefore already reflected in your numbers. I would treat the PR figures as **audit targets, not additive expected gains**.

The very recent grouped-MoE XMX and IQ3_S results are promising development results, not yet the same class of evidence as your long-running production configuration. They deserve A/B testing and correctness checks before adoption.

I also did not find evidence strong enough to recommend changing IOMMU configuration, forcing exotic Level Zero allocator variables, overclocking, or raising host-pinned-memory limits as production optimizations. Those are plausible profiling targets, but the evidence for them on a single A770 is much weaker than the residency/MMVQ/backend avenues above.

Finally, current upstream Intel GPU support remains unusually fast-moving. Even recent A770 memory-query, synchronization and attention-path work has had generation-specific edge cases. Pin the **kernel + IGC + compute-runtime + llama.cpp commit as one tested unit**, rather than assuming that updating any one of them independently is automatically an improvement. The Xe driver and Intel compute runtime remain active parts of that stack.
