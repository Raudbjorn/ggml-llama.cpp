# Intel Arc A770 SYCL/llama.cpp Tuning: What to Test Next

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

## Executive summary

Your A770 is **not obviously one environment variable away from a universal 30-50% uplift**. You have already eliminated most of the usual low-hanging fruit: AOT for `acm-g10`, F16 paths, quant reorder/MMVQ-era optimizations, command graphs, 256-GRF flash-attention, Level Zero, a single CCS, sensible CPU thread counts, and oneDNN. Your Llama-3.1-8B result of roughly **1,600 pp512 / 62 tg64 t/s** is already in the territory of a well-tuned Alchemist SYCL stack rather than a badly configured one. Published A770 tuning results likewise show that the remaining gains tend to come from highly shape-specific kernels rather than global switches.

The largest opportunities I found are therefore **code-path changes rather than generic runtime tuning**:

1. **Grouped MoE XMX kernels are the most compelling immediate target for Ornith.** Current upstream work replaces many narrow per-expert GEMMs with one grouped XMX kernel. It has demonstrated roughly **+15% prompt processing on an A770** for a comparable 35B-A3B MoE configuration, and newer Q4-family results on other Intel discrete GPUs reach materially higher gains. Decode generally moves little, but this is the strongest directly relevant A770 evidence for your production model class.

2. **The next-generation multi-column XMX path is the most promising experiment for Qwen4Exp/MTP and batched speculative verification.** Upstream PR #29864 is aimed almost exactly at the pathological case you measured: 2-8-column quantized matmuls where verification of a handful of speculative tokens costs nearly as much as repeated single-token decode. On newer Intel GPUs it dramatically accelerates those widths and improves end-to-end MTP. But **A-series is explicitly untested**, so on DG2 I regard it as high-upside experimental work, not production-ready tuning.

3. **Your `--fit-target 1024` failure looks much more like an allocator/high-water/residency problem than a mysterious 1 GiB threshold.** The SYCL VMM pool grows physical backing as needed, while speculative checkpoints, graph capture, kernel-private surfaces and other temporary allocations can exist outside the simplistic model-fit calculation. Your observation that ~850 MiB of prefetch allocation occurs outside the fit budget, that 2,048-3,072 MiB works, and that a leaked competing server reproduced the failure is unusually strong evidence for this interpretation. Current compute-runtime bugs involving eviction/residency under `xe` further reinforce it.

4. **I would stop treating MKL flash attention as a global on/off optimization.** The current route transforms attention into dequant/conversion, batched oneMKL GEMMs, an online-softmax kernel, another GEMM and scatter/accumulation. That decomposition has very different efficiency at `d_head=128` and `256`; upstream has independently reported severe `d_head=256` regressions. Your +30-63% at `d=128` and -10-53% at `d=256` therefore looks like a missing dispatch heuristic, not benchmark noise.

5. **The 25-30% xe-versus-i915 decode deficit deserves a controlled investigation before further kernel tuning.** Your old and new figures are not yet a controlled same-binary/same-runtime comparison. This matters because Linux's own `xe` documentation still characterizes support for already-shipping platforms including DG2 as useful for prototyping the new driver, whereas newer platforms are its primary support target.  A trace can separate three very different problems: longer GPU kernels, larger gaps between identical kernels, or memory/residency stalls. Only the first points primarily at ggml kernels.

6. **`GGML_SYCL_MAX_WG_PER_CU=32` looks real, and I would keep it.** The scaling you measured--essentially nothing on the 8B/depth-zero case, rising to +18-20% on Ornith around 64k--is exactly what I would expect from improved latency hiding/concurrency in a long-context, partially host-resident workload rather than from an arithmetic optimization. The next experiment is not reverting it; it is testing **WG limit x 256-GRF interaction** around the 32 optimum.

7. **Your XMX-gather workaround should stay exactly as it is.** Fork PR #76 makes `AUTO` omit the problematic gather kernels for `acm-*`; the failure is tied to a matrix/subgroup capability mismatch on this target, not simply "XMX does not work on A770." Other XMX strategies can and demonstrably do work on DG2--the grouped-MoE work is the important counterexample. Forcing `GGML_SYCL_XMX_GATHER=ON` is consequently a poor experiment.

My priority order would be:

**allocator/free-memory correctness -> controlled xe/i915 diagnosis -> grouped-MoE XMX -> WG/GRF fine-tuning -> model-specific MKL-FA routing -> copy-engine A/B -> multi-column XMX/MTP.**

That ordering maximizes expected information and production benefit while avoiding another large combinatorial tuning campaign.

## What your results already establish

A useful distinction here is between things that are **proved on your machine**, things that are supported by independent A770 evidence, and things merely plausible from newer Intel GPUs.

| Area | Your evidence | External evidence | Verdict |
|---|---|---|---|
| `ccs_mode=1` | Mode 2 ~ -13%, mode 4 ~ -35% on Ornith | Level Zero queues must actually expose/use additional engines for partitioning to help; merely creating more engine capacity does not parallelize one in-order dependency chain. Linux `xe` supports engine-group concepts, but applications must exploit them.  | **Settled. Keep 1.** |
| AOT `acm-g10` | Working and stable | Your fork's gather AUTO logic explicitly distinguishes unsupported Alchemist gather kernels.  | **Keep AOT.** |
| XMX gather AUTO | Fixes IGC/FPE build/crash | PR #76 says A770 deliberately takes fallback path.  | **Do not force XMX gather.** |
| 256-GRF FA | Positive pp, decode unchanged | Your fork found 8-15 KiB/thread spilling in some FA kernels at 128 GRF and measured A770 pp gains after adding 256-GRF variants; increased GRF capacity trades against occupancy.  | **Keep, but tune jointly with WG32.** |
| `MAX_WG_PER_CU=32` | Up to +18-20% long-context Ornith | Effect is workload-sensitive; your dense 8B null result is an excellent control. | **One of your strongest local optimizations.** |
| oneDNN | 45-65% slower pp512 | SYCL's oneDNN integration historically traded library/graph compatibility against workload-dependent overhead; upstream retains alternate paths for precisely this reason. | **Leave off for DG2 unless an A770-specific oneDNN change lands.** |
| MKL FA | Huge d128 win, huge d256 loss | Upstream independently reports head-dimension/context sensitivity; route consists of conversion + two library GEMMs + softmax/scatter rather than a single monolithic tiled kernel.  | **Dispatch by shape/model, not globally.** |
| xe blitter + RO userptr retry | Stable after runtime patch | Your fork's copy-engine work identified read-only `mmap` userptr bind failures on `xe`; the retry patch avoids that pathological failure route.  | **Patch is justified. Copy engine itself still merits A/B.** |
| `--load-mode none` | Better behavior | Fork #88 likewise found `none` helpful around `xe`/userptr behavior.  | **Keep for production until allocator stack changes.** |
| n-gram speculation | Neutral/-6% mixed workload, large copy/edit wins | Consistent with the economics: speculative decoding only wins when acceptance amortizes verification. | **Use workload-aware, not default.** |
| Qwen4Exp MTP | ~13.3 -> 16.8-17.6 t/s | Fork #90 makes checkpoints device-local where memory margin permits; published local tests showed a smaller but positive device-checkpoint gain.  | **MTP is the right speculation path to invest in.** |
| prefetch slots | +850 MiB, no speedup | Adds exactly the kind of unbudgeted pressure that worsens VMM/residency behavior. | **Leave off.** |
| ReBAR | Not specified | Intel recommends Resizable BAR for optimal Arc A-series performance.  | **Verify once; do not assume.** |

The important pattern is that **your A770 responds extremely strongly to reducing orchestration/occupancy/memory pathologies, but much less predictably to nominal "tensor-core" or library acceleration**. That is typical of a workload in which single-token generation is dominated by small quantized matrix-vector work, memory traffic, launch overhead and--on your 35B MoE--host/device placement, rather than peak FP16/XMX throughput.

There is also a useful negative result in your data: increasing CCS count loses badly. Level Zero and `xe` can expose multiple compute/copy engine groups, but a single dependency-heavy llama.cpp graph does not magically become independent work.  Your empirical result is therefore much stronger evidence than the architectural availability of several engines. I would not spend more time on `ccs_mode`.

Your use of `!buildflags` is also sensible given that you actually observed incorrect output when host packaging flags contaminated the SYCL device pipeline. Keep the compiler/device flags explicit and reproducible; performance experiments are meaningless if device binaries differ accidentally.

## Root-cause analysis

**MKL flash attention and head dimension.** The oneMKL route is not simply "the normal FA kernel executed on XMX." Upstream's implementation converts/dequantizes K/V to FP16 as needed, packs GQA query heads, chunks the KV sequence, executes a `Q x KT` library GEMM, runs softmax/reduction, executes the `S x V` GEMM, accumulates and scatters output. Its activation thresholds were explicitly chosen to amortize library-launch and transformation overhead during multi-token prompt processing.

That creates several crossover variables: `d_head`, GQA ratio, number of query rows, KV depth, datatype conversion and chunk boundary. At `d_head=128`, your Llama GQA shapes evidently present enough GEMM work to exploit XMX while amortizing the auxiliary kernels. At `d_head=256`, the K/V working set, inner dimension and intermediate movement double, while the route still pays packing, softmax and library orchestration. The hand-tiled FA implementation can retain data in registers/local memory and avoid some round trips, so the crossover can reverse dramatically. Upstream has separately reported `d_head=256` cases where MKL FA is around twice as slow as the alternative path, making your Ornith/Qwen3.5 result highly credible.

This argues for an **A770 routing table**, not another global benchmark. For production I would treat:

```text
acm-g10 + d_head=128  -> benchmark MKL, usually promising
acm-g10 + d_head=256  -> default TILE/LARGE_GRF unless measurement proves otherwise
```

as your working policy.

**XMX gather.** The important distinction is between an XMX capability and the exact subgroup/matrix primitive assumed by a kernel. Fork #76's `AUTO` mode deliberately does not instantiate its XMX-gather kernels for `acm-*`, because the required subgroup/matrix configuration does not match what that path can safely compile/run on A770.  This explains why "A770 has XMX" and "XMX gather crashes IGC" are not contradictory. It also explains why waiting for a magical IGC update is probably the wrong strategy: **other XMX formulations are the path forward**.

The most important proof is current grouped-MoE work: it uses XMX `joint_matrix` after reorganizing routed expert work into shapes worth feeding to the matrix hardware, and A770 measurements show a real prompt-processing gain.   In other words, *XMX itself is promising on A770; your old gather kernel is not*.

**The VMM pool abort.** I would assign this roughly:

- **high confidence:** insufficient transient headroom / allocator high-water behavior;
- **medium confidence:** `xe`/NEO residency or eviction makes the threshold sharper;
- **low confidence:** a fundamental inability to allocate a particular 1,024 MiB object.

The current SYCL VMM allocator reserves virtual address space and commits physical backing as its logical requirement grows. Its bookkeeping is designed as a reusable pool rather than a perfect real-time reflection of every physical allocation.  The wider runtime also owns command buffers, private kernel allocations and Level Zero/USM objects. Current compute-runtime history includes `xe` bugs where eviction/reuse of allocations left kernel-private surfaces in invalid residency states; a related problem was confirmed fixed in the 26.35 runtime family.

Your evidence fits this beautifully:

```text
fit margin                       1024 MiB
prefetch outside fit accounting ~ 850 MiB
remaining simplistic slack      ~ 174 MiB
+ graph/checkpoint/pool/runtime transients
= OOR becomes entirely plausible
```

That arithmetic is illustrative rather than proof--the allocations need not overlap perfectly--but it explains why 2-3 GiB is robust while 1 GiB is brittle.

There is another issue worth auditing: current upstream SYCL work specifically added a Level Zero route for obtaining free GPU memory because the generic SYCL query did not reliably report free memory on an A770 in all configurations. A wrong "free" figure is lethal to a fitting algorithm even when the actual allocator is healthy. This should be treated as a correctness prerequisite for aggressive `--fit-target`, not as a performance tweak.

**xe decode regression.** This remains the least proven conclusion in your campaign because the old i915 figures were not generated as a same-binary userspace/KMD experiment. The suspicion is nevertheless reasonable. Linux's documentation still presents DG2 support under `xe` with more caveat than its future/new-platform support.  The Level Zero backend also exposes several submission decisions--immediate versus regular command lists, compute/copy queues, USM allocator behavior--that can amplify a KMD difference. Intel's current Unified Runtime documentation exposes these controls explicitly, including `UR_L0_USE_IMMEDIATE_COMMANDLISTS`, `UR_L0_USE_COPY_ENGINE`, `UR_L0_DISABLE_USM_ALLOCATOR` and debug/trace controls.

The diagnosis should be based on trace morphology:

```text
Same kernel GPU durations, bigger inter-kernel gaps on xe
    -> UR / Level Zero / KMD dispatch or synchronization

Longer kernels on xe, gaps similar
    -> clocks, memory residency, code-generation/runtime state

Bursts of copy/page/residency activity around slow tokens
    -> host-VRAM / userptr / eviction path

Only SYCL regresses while Vulkan-on-xe does not
    -> Level Zero / UR path becomes the prime suspect
```

That is substantially more informative than trying ten additional ggml environment variables.

**`MAX_WG_PER_CU=32`.** Your result says the knob is not speeding arithmetic kernels uniformly. If it were, the 8B and shallow cases should move too. Instead, the advantage grows with context and appears on Q4 and Q8 Ornith. That strongly suggests **more resident/in-flight work is hiding latency** associated with long-context attention, expert routing, quantized weights or host/device traffic.

The interaction I would explicitly test is 256-GRF FA. Fork #89 exists because some A770 attention tiles spilled heavily at 128 GRFs, but 256-GRF mode reduces the number of simultaneously resident threads/workgroups.  Thus `WG32` and `LARGE_GRF=1` pull in opposite occupancy directions. There may be another few percent available from the combination even though each knob independently looks settled.

**Speculative checkpoints.** Fork #90 only keeps checkpoints on-device when the remaining device-memory margin permits it; otherwise it deliberately falls back to host storage.  That is exactly the right policy for a 16 GB card running a >16 GB MoE. Your n-gram result is not surprising: verification of four tokens costing ~3.9 single-token steps leaves almost no room for mediocre acceptance to win. Copy/edit prompts hit the regime where acceptance is high enough to amortize the verification pass.

Qwen4Exp MTP is different because the predictor is model-native and acceptance is much better. More importantly, upstream's new multi-column kernels are aimed at making **the verification matrices themselves efficient at N=2-8**, rather than merely reducing checkpoint copies. Current Battlemage data show large acceleration in these widths and improved MTP throughput, although the implementation explicitly needs A-series validation.  This is the right high-risk experiment after your baseline is stable.

**MoE split across VRAM and RAM.** Ornith's active parameter count is small, but storage and movement are still governed by the full expert tensor set and routing pattern. When experts are host-resident, every token can induce a mixture of GPU work, CPU-side work and/or host-device data movement. This explains why your 7900X3D thread/CCD choice still matters despite using a discrete GPU, and why random-token `llama-bench` decode can materially differ from real text: expert-routing distributions differ.

This is also why the grouped-MoE direction is more compelling than generic GEMM tuning. Upstream describes the existing problem as many narrow expert GEMMs with poor utilization and repeated dequantization; grouping active expert tiles turns them into a larger matrix workload suited to XMX.  On A770, published testing on a 35B-A3B MoE showed a meaningful pp increase even though tg was nearly unchanged.  For production decode, the complementary target is a **batched `MUL_MAT_ID`/MMVQ path that handles all selected experts in one launch**; before developing anything new, audit whether your fork's upstream base already contains the recent A770 work in that area.

## Prioritized experiment matrix

"Expected uplift" below is deliberately conservative. Where there is direct published A770 evidence I say so; where there is only newer-GPU evidence, the range is an engineering estimate and is marked accordingly.

| Priority | Experiment | Current baseline | Change | Plausible impact | Main success criterion | Risk / effort |
|---|---|---|---|---:|---|---|
| RED **Immediate** | Verify fitting/free-memory path | `--fit-target 1024`, occasional OOR | Audit latest Level Zero free-memory query; trace VMM/USM; temporarily use 2048-3072 | **0% speed**, major stability | No OOR under repeatable batched verification; measured headroom explains allocation peak | Low-medium |
| RED **Immediate** | Controlled xe vs i915 | Historical apples/oranges comparison | Same llama commit, compiler, NEO, IGC, model, clocks; change KMD only | **Diagnostic: 0-30% recovery ceiling** | Locate >=80% of observed 25-30% delta in kernel time vs launch gaps vs memory events | Medium |
| RED **Immediate** | Grouped MoE XMX | Per-expert path | Test upstream #29245-equivalent branch | **pp ~+10-20% likely; published A770 ~+15%**; tg likely 0-5% | >=8% pp on Ornith with identical output and <=2% tg loss | Medium-high |
| RED **Immediate** | Audit recent A770 quant/MMVQ changes | Unknown fork-base coverage | Diff upstream `mmvq`, `MUL_MAT_ID`, quant traits and graph code | **Potentially material** if missing | Identify whether you are already carrying current A770 paths before further tuning | Low |
| ORANGE **High** | WG x GRF matrix | WG32, GRF256 enabled | WG 24/28/32/36/40 x GRF128/256 | **0-5% beyond current** | >=3% repeatable real-text tg at 32-64k without pp/correctness regression | Low |
| ORANGE **High** | MKL-FA shape gate | Runtime/model-dependent | Force off for d256; on/off sweep d128 by depth | **Avoids 10-53% regressions** on wrong route | Build a deterministic `(arch,d_head,GQA,q,kv)` dispatch rule | Low |
| ORANGE **High** | `xe` submission matrix | Graph on, current UR defaults | Graph x immediate-list x pinned NEO | **0-15% possible**, uncertain | Find configuration reducing inter-kernel bubbles without correctness loss | Medium |
| ORANGE **High** | Copy engine | Blitter currently on | `UR_L0_USE_COPY_ENGINE=0/1` | **-5 to +5% tg likely**; pp may move more | Choose using real Ornith workload, not only pp512 | Low |
| YELLOW **Experimental** | Multi-column XMX verification | Existing MTP verification | Test #29864-equivalent path | **Estimate +10-30% MTP if DG2 works** | >=10% Qwen4Exp end-to-end throughput; full backend-op correctness | High |
| YELLOW **Experimental** | Lower-bit Ornith placement | Q4_K_M split host/VRAM | IQ/Q3 candidate that materially raises expert residency | **Potential +5-25% real tg**, highly model-dependent | Faster *real text* at acceptable quality, lower host traffic | Medium; quality risk |
| YELLOW **Diagnostic** | Vulkan control | SYCL/L0 | Same model on Vulkan under `xe` | No target uplift | Determines whether large regression is KMD-wide or L0/SYCL-specific | Low |
| BLACK **Deprioritize** | XMX gather forced ON | AUTO | `GGML_SYCL_XMX_GATHER=ON` | Negative/crash risk | None compelling | High, little value |
| BLACK **Deprioritize** | More CCS | mode 1 | mode 2/4 | Already **-13/-35%** | Already answered | None |
| BLACK **Deprioritize** | oneDNN | OFF | ON | Already **-45-65% pp** | Revisit only after A770-specific upstream changes | Low |
| BLACK **Deprioritize** | prefetch slots | OFF | ON | Already no gain + ~850 MiB | Do not re-enable until memory issue is fixed | Low |
| BLACK **Deprioritize** | generic n-gram default | `ngram-mod` production | More n-gram tuning | Small/negative on mixed traffic | Restrict to identifiable copy/edit workload | Low |

The order I would actually execute is:

```mermaid
flowchart TD
    A[Freeze reproducible baseline<br/>versions, clocks, ReBAR, model hashes] --> B[Audit fork against current upstream<br/>memory query, MMVQ, MoE, graph]
    B --> C[Resolve fit-target / VMM headroom<br/>use 2048-3072 until explained]
    B --> D[Controlled xe vs i915 experiment]
    B --> E[Ornith grouped-MoE XMX branch]

    D --> F{Where is xe loss?}
    F -->|Inter-kernel gaps| G[Graph x immediate-list x NEO runtime]
    F -->|Kernel durations| H[GPU counters, clocks, spills, memory BW]
    F -->|Residency/copies| I[USM/VMM/copy-engine tracing]

    E --> J[WG x large-GRF fine grid]
    J --> K[MKL-FA per-shape routing]
    K --> L[Copy engine real-text A/B]

    C --> M[Stable Qwen4Exp MTP baseline]
    M --> N[Multi-column XMX verification]
    N --> O[Acceptance + verification cost + device checkpoint A/B]

    G --> P[Re-test production workload]
    H --> P
    I --> P
    L --> P
    O --> P
```

## Actionable test plan

Start by making the environment itself a benchmark artifact. The most consequential missing variables in your report are the exact NEO/Level Zero/IGC revisions. "oneAPI 2026.1" does not uniquely identify them, particularly because you are on `intel-compute-runtime-git` with an additional patch.

Capture this before every campaign:

```bash
mkdir -p results/env

{
    date --iso-8601=seconds
    uname -a

    echo '=== compiler ==='
    icpx --version

    echo '=== relevant Arch packages ==='
    pacman -Q | grep -Ei \
        'intel-(compute|graphics|deep|oneapi)|level-zero|igc|linux-firmware|^linux'

    echo '=== PCIe device / driver ==='
    lspci -nnk | grep -A4 -Ei 'VGA|Display'

    echo '=== PCIe capabilities ==='
    GPU_BDF='<your A770 BDF, e.g. 03:00.0>'
    lspci -vv -s "$GPU_BDF" |
        grep -E 'LnkCap:|LnkSta:|Resizable BAR|BAR [0-9]:' -A8

    echo '=== xe firmware ==='
    dmesg | grep -iE 'xe|guc|huc|firmware' | tail -200

    echo '=== llama fork ==='
    git -C /path/to/ggml-llama.cpp rev-parse HEAD
    git -C /path/to/ggml-llama.cpp status --short
} | tee results/env/baseline.txt
```

Resizable BAR is particularly worth verifying once because Intel recommends it for optimal Arc A-series operation.  Also confirm the PCIe link has not negotiated below the slot's expected generation/width.

**Establish a minimal deterministic benchmark suite.** Preserve your foreign-CPU-share gate and add enough repetition to separate 2-3% gains from noise. Seven runs is reasonable for your shared desktop.

```bash
MODEL8=/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
ORNITH=/models/Ornith-1.5-35B-A3B-Q4_K_M.gguf

export ONEAPI_DEVICE_SELECTOR=level_zero:0
export GGML_SYCL_ENABLE_GRAPH=1
export GGML_SYCL_GRAPH_EVICTION_TIMEOUT=300
export GGML_SYCL_FA_LARGE_GRF=1
export GGML_SYCL_MAX_WG_PER_CU=32

for d in 0 8192 16384 32768 65536; do
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 512 -n 128 -d "$d" \
        -r 7 -fa 1
done | tee results/ornith-depth.txt

./build/bin/llama-bench \
    -m "$MODEL8" \
    -p 512 -n 128 \
    -r 7 -fa 1 |
    tee results/llama8.txt
```

For all code changes, pair the throughput runs with backend correctness:

```bash
./build/bin/test-backend-ops test \
    -b SYCL0 \
    -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT
```

Also keep one fixed greedy prompt and record the generated token IDs, not just text. Performance wins that subtly alter speculative state or quant kernels are not wins until output integrity is accounted for.

**Diagnose `--fit-target 1024` before optimizing around it.** First reproduce with the least complicated configuration:

```bash
export GGML_SYCL_MEMTRACE=1
export GGML_SYCL_MEMTRACE_STEP=1
export UR_L0_USM_ALLOCATOR_TRACE=1

# Run your existing Ornith server invocation, first with:
#   --fit-target 3072
# then:
#   --fit-target 2048
# then:
#   --fit-target 1536
# then:
#   --fit-target 1024
```

The success metric is not throughput. It is the maximum physical/pool high-water mark immediately before failure.

Then isolate allocator layers:

```bash
# VMM pool A/B
GGML_SYCL_ENABLE_VMM=1 ./your-command ...
GGML_SYCL_ENABLE_VMM=0 ./your-command ...

# Unified Runtime's own USM allocator A/B
UR_L0_DISABLE_USM_ALLOCATOR=0 ./your-command ...
UR_L0_DISABLE_USM_ALLOCATOR=1 ./your-command ...

# Graph contribution
GGML_SYCL_ENABLE_GRAPH=1 ./your-command ...
GGML_SYCL_ENABLE_GRAPH=0 ./your-command ...
```

Intel documents the Level Zero allocator/debug controls in the Unified Runtime adapter configuration.  Do **one toggle at a time**. The success criterion is either:

> `--fit-target 1024` completes 20 consecutive worst-case verification cycles without an OOR,

or, almost as usefully:

> the trace proves peak transient memory requires >1,024 MiB of reserve.

Until one of those happens, I would set production to **2,048 MiB**, or 3,072 MiB if the throughput difference is negligible. Crashing to reclaim an extra gigabyte is a bad trade.

Also test with speculative checkpoints forced to the host versus device where your fork permits it. PR #90 explicitly bases checkpoint placement on remaining fit margin, so this can expose a circular interaction between aggressive fitting and speculative acceleration.

**Run the controlled xe/i915 campaign.** This is the experiment with the highest *diagnostic* expected value. Keep all userspace libraries and the llama binary byte-identical. Change only KMD first. Your exact force-probe arguments depend on the kernel configuration and DG2 PCI ID, so verify them against the installed kernel before rebooting rather than copying an ID from another A770.

Collect, for each KMD:

```bash
uname -a
sha256sum ./build/bin/llama-bench
icpx --version

# Same environment
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export GGML_SYCL_ENABLE_GRAPH=1
export GGML_SYCL_MAX_WG_PER_CU=32
export GGML_SYCL_FA_LARGE_GRF=1

./build/bin/llama-bench \
    -m "$MODEL8" \
    -p 0 -n 256 -r 9 -fa 1

./build/bin/llama-bench \
    -m "$ORNITH" \
    -p 0 -n 256 -d 32768 -r 9 -fa 1
```

Do not start with Ornith alone: the 8B fully VRAM-resident model is essential because it removes host expert streaming as a confounder.

Then, on `xe`, make the smallest useful Level Zero matrix:

```bash
for graph in 0 1; do
    for imm in 0 1; do
        echo "graph=$graph immediate=$imm"

        GGML_SYCL_ENABLE_GRAPH=$graph \
        UR_L0_USE_IMMEDIATE_COMMANDLISTS=$imm \
        ./build/bin/llama-bench \
            -m "$MODEL8" \
            -p 0 -n 256 -r 7 -fa 1
    done
done
```

`UR_L0_USE_IMMEDIATE_COMMANDLISTS` is an official Level Zero adapter control.  A previous compute-runtime A770/`xe` residency bug was particularly visible with immediate command lists, and a reporter confirmed a later 26.35 runtime fixed that class of failure.

I would compare two NEO baselines:

```text
A. A pinned known-stable 26.35-era compute-runtime/IGC pairing
B. Your current compute-runtime-git + RO-userptr retry patch
```

Do not simultaneously change NEO, IGC and kernel. Otherwise the result tells you nothing.

The success threshold here is **>=5% recovered decode throughput** or an unambiguous trace explanation. Even a zero-uplift result is valuable if it disproves your current "driver regression" attribution.

**Test grouped MoE XMX next.** Build upstream/fork baseline and the grouped-MoE branch from otherwise identical source state. Do not combine it initially with another scheduler patch.

The current grouped implementation attacks precisely the poor arithmetic intensity of independent narrow expert GEMMs by scheduling active expert tiles together and feeding XMX.  An A770 result on a comparable Qwen 35B-A3B MoE reported about a 15% prompt-processing improvement with essentially unchanged generation throughput.

Measure more than pp512:

```bash
for p in 512 2048 8192; do
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p "$p" -n 0 -r 7 -fa 1
done

for d in 8192 32768 65536; do
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d "$d" -r 7 -fa 1
done
```

**Success:** >=8% pp improvement on Ornith with no >2% real-text decode regression and clean `MUL_MAT_ID` correctness tests.

If its new precision selector is available in the exact revision you test, separately compare its F16/BF16 mode. Do not assume the fastest mode on Battlemage is automatically fastest on Alchemist.

**Fine-tune WG32 and GRF together.** Your next grid can be small:

```bash
for wg in 24 28 32 36 40; do
    for grf in 0 1; do
        printf 'WG=%s GRF=%s\n' "$wg" "$grf"

        GGML_SYCL_MAX_WG_PER_CU="$wg" \
        GGML_SYCL_FA_LARGE_GRF="$grf" \
        ./build/bin/llama-bench \
            -m "$ORNITH" \
            -p 0 -n 256 -d 65536 \
            -r 7 -fa 1
    done
done
```

Then repeat the top three at 16k and 32k. A candidate only wins if its median is >=3% above WG32/GRF1 at **two context depths**. This avoids over-fitting 64k noise.

Also record GPU occupancy/stall counters. A result where WG36 increases nominal concurrency but increases stalls is much more informative than the t/s alone.

**Turn MKL FA into a routing experiment.** On each model, run:

```bash
for mkl in 0 1; do
    for d in 1024 4096 16384 65536; do
        GGML_SYCL_ENABLE_MKL_FA="$mkl" \
        GGML_SYCL_MKL_FA_DEBUG=1 \
        ./build/bin/llama-bench \
            -m "$MODEL" \
            -p 512 -n 0 -d "$d" \
            -r 7 -fa 1
    done
done
```

Use Llama-3.1-8B (`d_head=128`), Qwen2.5-7B, Qwen3.5-9B and Ornith (`d_head=256`) as your matrix.

Your eventual patch should not be "MKL default off." It should be conceptually:

```cpp
if (device_is_acm_g10) {
    if (head_dim >= 256) {
        // Prefer tiled FA unless a known-good shape overrides this.
        return false;
    }

    // d=128: route based on query count / KV depth / GQA crossover.
}
```

Exact gating belongs in the MKL-support/selection routine rather than a model-name check. Upstream's own route already uses shape thresholds, so making those device/head-dimension-aware is architecturally consistent.

**Revisit the copy engine with real text.** Your fork's #88 investigation found a substantial prompt-processing benefit from the blitter once its read-only-userptr pathology was handled, while decode did not necessarily improve.  That is sufficient reason to A/B the now-safe path:

```bash
UR_L0_USE_COPY_ENGINE=1 ./production-replay ...
UR_L0_USE_COPY_ENGINE=0 ./production-replay ...
```

Intel documents `UR_L0_USE_COPY_ENGINE` as a Level Zero adapter control.

For a server, score **total request latency**, not just generation:

```text
TTFT
prompt t/s
steady-state decode t/s
p50 token latency
p95 token latency
host<->device bytes/token
copy-engine busy time
```

The optimal answer may genuinely differ between interactive chats and prompt-heavy ingestion.

**Finally test multi-column XMX with Qwen4Exp.** This should be in a disposable branch. PR #29864 targets low-column quantized multiplication, specifically the widths generated by speculative verification, and current newer-GPU results are strong; the author explicitly says A-series remains untested.

Your experiment should compare:

```text
no speculation
MTP current
MTP + multi-column
```

at fixed prompts, fixed generated lengths and fixed sampling.

Record:

```text
accepted draft tokens / proposed draft tokens
verification passes
mean verification width
verification GPU time
decode GPU time
checkpoint-copy bytes
end-to-end t/s
```

My success bar would be **>=10% end-to-end above your current 16.8-17.6 t/s MTP result**, not merely a faster microkernel. Anything smaller is probably not worth carrying another Alchemist-specialized patch.

## Profiling and trace capture

For the A770, **Intel PTI `unitrace` should be your primary tool** because it can correlate Level Zero API activity, GPU kernels, copy operations and hardware metric groups. Intel documents Level Zero tracing, hardware metrics and instruction-level GPU analysis there; on `xe`, metric access may require lowering the `observation_paranoid` control.

First enumerate what the driver exposes:

```bash
sudo sysctl -w dev.xe.observation_paranoid=0

unitrace --metric-list
```

If no metric groups appear, verify the Intel GPU metric libraries are installed; Intel notes that missing metric-discovery libraries can leave the profiler with no usable groups.

For a kernel-by-kernel counter trace:

```bash
unitrace \
    -q \
    -o perfquery.csv \
    -- \
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d 65536 \
        -r 1 -fa 1
```

For sampled hardware metrics:

```bash
unitrace \
    -k -i 20 \
    -o perfmetrics.csv \
    -- \
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d 65536 \
        -r 1 -fa 1
```

Intel documents both query-based and time-based metric collection modes.  The specific counters depend on the exposed DG2 metric set, but collect at minimum the available equivalents of:

| Signal | What it answers |
|---|---|
| GPU/kernel time | Did the kernel itself regress? |
| XVE active | Are SIMD/Xe vectors actually busy? |
| XVE stall | Are more WGs hiding stalls? |
| Memory read/write bytes | Is decode bandwidth-bound? |
| GPU frequency | Did xe/GRF/WG tuning alter sustained clocks? |
| Copy-engine activity | Is host-expert traffic overlapping compute? |
| L3/cache metrics | Does long context change locality? |

For the most important xe/i915 comparison, capture a Chrome timeline with API submission and device events:

```bash
unitrace \
    --chrome-kernel-logging \
    --chrome-device-logging \
    --chrome-call-logging \
    -h -d -s \
    -o ze-timeline.json \
    -- \
    ./build/bin/llama-bench \
        -m "$MODEL8" \
        -p 0 -n 128 \
        -r 1 -fa 1
```

Those timeline modes are provided by PTI specifically to correlate host calls, submissions and device work.

What I would calculate from that trace is:

```text
per-token wall time
  = sum kernel GPU times
  + sum memcpy times
  + sum gaps between GPU commands
```

That single decomposition can settle the xe question.

For **SYCL/Unified Runtime tracing**, record the adapter calls:

```bash
SYCL_UR_TRACE=2 \
./build/bin/llama-bench ... \
2> sycl-ur.log
```

For Level Zero adapter diagnostics:

```bash
UR_L0_DEBUG=1 \
./build/bin/llama-bench ... \
2> ur-l0-debug.log
```

These are preferable to assuming that `GGML_SYCL_ENABLE_GRAPH=1` means every important decode operation was captured. Intel exposes explicit graph/command-buffer controls and Level Zero adapter diagnostics because capture compatibility depends on the operations involved.

For **VTune**, use it after `unitrace` identifies the suspicious phase. Intel recommends the GPU Offload analysis to separate host and GPU behavior and optionally collect programming-API activity.

```bash
vtune \
    -collect gpu-offload \
    -knob collect-programming-api=true \
    -r vtune-offload \
    -- \
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d 32768 \
        -r 1 -fa 1
```

Then kernel-focused analysis:

```bash
vtune \
    -collect gpu-hotspots \
    -r vtune-gpu-hotspots \
    -- \
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d 32768 \
        -r 1 -fa 1
```

GPU Hotspots is the right follow-up for utilization, stalls and kernel-level bottlenecks.  For a profiling build, retain line information rather than benchmarking a completely unoptimized debug binary:

```bash
-fsycl -O3 -gline-tables-only -fdebug-info-for-profiling
```

Intel documents the profiling-oriented debug-info approach.

For **CPU-side host/MoE analysis**, use `perf` alongside your existing foreign-load gate:

```bash
perf stat \
    -e cycles,instructions,cache-misses,context-switches,cpu-migrations,page-faults \
    -- \
    ./build/bin/llama-bench \
        -m "$ORNITH" \
        -p 0 -n 256 -d 32768 \
        -r 1 -fa 1
```

For a running server:

```bash
PID="$(pidof llama-server)"

sudo perf record \
    -F 499 \
    -g \
    --call-graph dwarf \
    -p "$PID" \
    -- sleep 60

sudo perf report
```

Given your 7900X3D finding, record CPU placement in the trace rather than just `--threads`:

```bash
taskset -pc "$PID"
grep -E 'Cpus_allowed_list|Mems_allowed_list' "/proc/$PID/status"
```

Run the same replay pinned to CCD0, CCD1 and your current 12-thread spread once. You already found CCD0-only +2.4%; the interesting question now is whether the benefit increases specifically when more experts live in host RAM.

For **`xe` process-level accounting**, snapshot the DRM fdinfo during steady-state generation:

```bash
PID="$(pidof llama-server)"

while sleep 0.25; do
    date +%s.%N
    grep -H -E \
        'drm-(engine|cycles|total-cycles|memory)|drm-client-id' \
        /proc/"$PID"/fdinfo/* 2>/dev/null
done > xe-fdinfo.log
```

This is particularly useful when comparing `ccs_mode`, copy-engine state and real-text expert routing.

For **IGC**, do not introduce an unverified collection recipe into the production campaign. You already have a known-working IGC dump setup from the large-GRF work. Use that exact setup and save, for each winning/losing kernel:

```text
generated ISA
VISA where available
GRF count
spill bytes / spill instructions
scratch/private-memory requirement
SIMD width
work-group dimensions
```

The most useful comparisons are:

```text
MKL-off d128 vs d256 tiled FA
GRF128 vs GRF256 tiled FA
WG16-equivalent vs WG32 scheduling
xe fast vs xe slow runtime
```

Your fork's large-GRF investigation already proved that spill volume is a first-order signal on A770--8-15 KiB/thread spill cases were sufficient to motivate the 256-GRF path.

The trace bundle for every serious candidate should therefore look like:

```text
run.json / benchmark output
environment.txt
unitrace Chrome trace
unitrace metric CSV
UR trace
VMM/USM allocation trace, when relevant
perf stat
IGC dump for changed hot kernel, when relevant
greedy output/token hash
```

That gives you enough information to upstream a result rather than merely report "this environment variable is 7% faster."

## Open variables and decision criteria

Several variables are still unspecified, and some are capable of producing differences as large as the remaining optimization headroom.

| Open variable | Why it matters | Capture |
|---|---|---|
| Exact `intel-compute-runtime` commit/version | You run `-git` plus an extra retry patch; NEO behavior is therefore not described by "oneAPI 2026.1" | `pacman -Qi`, package build metadata, git commit |
| Exact IGC version | Register allocation/code generation directly affects FA/MMVQ | `pacman -Q` and package commit if `-git` |
| Unified Runtime / Level Zero loader versions | Submission and allocator behavior sits between SYCL and NEO | package inventory |
| Exact llama fork commit and upstream merge base | Determines whether newer MMVQ/MoE/graph fixes are already present | `git rev-parse HEAD`; `git merge-base` |
| Kernel commit, not only `7.3-rc` | `xe` is moving rapidly | `uname -a`, Arch package/git commit |
| GPU firmware / GuC/HuC versions | Submission behavior and fixes can change independently of userspace | boot log / `dmesg` |
| ReBAR | Intel explicitly recommends it for Arc A-series performance.  | `lspci -vv` |
| PCIe negotiated generation/width | Critical when MoE crosses host/device boundary | `LnkCap` / `LnkSta` |
| BIOS/AGESA and IOMMU mode | Can alter PCIe and mapped-host-memory behavior | firmware settings + kernel cmdline |
| GPU power limit | Affects sustained clocks | sysfs/hwmon + unitrace frequency |
| Actual clock/thermal state | Prevents attributing throttling to kernels | unitrace/system telemetry |
| Free-memory API used by `--fit` | Wrong free-memory reporting can make 1 GiB target unsafe | startup diagnostic + allocator trace |
| VMM/USM allocator mode | Changes physical allocation lifetime and fragmentation | relevant env vars |
| Exact expert placement by layer | Necessary to model Ornith host traffic | startup memory/placement dump |
| Prompt/expert routing distribution | Explains random-token vs real-text tg discrepancy | replay fixed real prompts |

The current evidence changes my view of where the next performance comes from:

**For Llama-3.1-8B:** you are probably close to the practical limit of the existing A770 SYCL kernels. Another universal configuration switch is unlikely. A controlled driver test and kernel-level MMVQ audit are more worthwhile than knob hunting.

**For Ornith-1.5-35B-A3B:** there is still meaningful headroom because the model exercises precisely the two weak spots being actively optimized upstream: **narrow MoE expert operations and partial host residency**. Grouped MoE XMX is the most evidence-backed next code experiment. Its published A770 result is already material.

**For Qwen4Exp:** MTP is much more promising than generic n-gram speculation. Your own +26-32% result proves that already. The next problem is no longer prediction quality alone; it is the cost of processing several accepted/proposed columns. The emerging multi-column XMX path directly attacks that cost, but its lack of A-series validation makes it a research branch rather than a production recommendation today.

**For the driver stack:** the 25-30% xe deficit is potentially the largest recoverable number in the whole report, but it is also currently the least controlled number. Do not optimize around it until same-userspace i915/xe traces show whether the missing time is inside kernels, between kernels, or in memory-management activity. Linux itself still gives reason to treat DG2-on-`xe` as a less mature pairing than newer Intel GPU generations.

**For memory fitting:** 1,024 MiB should currently be viewed as an aggressive experimental target, not the production optimum. Your own data say 2,048-3,072 MiB is stable, while allocator architecture and known `xe` residency bugs provide plausible mechanisms for transient headroom exceeding the fit calculation.   A stable extra gigabyte of margin is likely worth more than any theoretical gain from squeezing one more allocation into VRAM.

So the answer to **"am I one configuration change away from a surge?"** is mostly **no**--with one exception: if the controlled xe/i915/NEO matrix exposes a submission or residency regression, recovering it could indeed look like a large configuration/runtime win. Everywhere else, your next sizeable gains are likely to be **specialized kernels and better dispatch decisions**, not another magic environment variable. The A770 still has substantial useful XMX capability; the emerging evidence says the winning strategy is to reshape the workload so Alchemist can use it efficiently, rather than forcing newer-GPU kernel paths onto it.
