# Intel Arc A770 SYCL/Level Zero Inference: Findings and Prioritized Optimization Plan

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

## Executive summary

Your A770 is already unusually well tuned. The campaign is not showing a generally misconfigured Arc stack; it is showing a **mature configuration with a few highly shape-specific performance cliffs**. I would not spend more time randomly sweeping generic SYCL variables. The next gains are concentrated in attention routing, memory-residency policy, and a small number of dispatch/occupancy interactions. I treat your 2026-10-06/07 measurements and configuration notes as the primary experimental evidence here.

The most important conclusion is this:

> **You may indeed be one environment variable away from a very large prompt-processing improvement on Ornith:** explicitly set `GGML_SYCL_ENABLE_MKL_FA=0` for the d=256 models, *provided a diagnostic run first confirms the oneMKL route is currently active*.

Your production environment does not list an override for this variable. Current upstream initializes the oneMKL-FA route enabled, while your fork explicitly documents `GGML_SYCL_ENABLE_MKL_FA=0` as the way to force its fallback.   Your own A/B data says d=256 Ornith loses roughly 10% at 2k, 24% at 8k, 34% at 16k, 43% at 32k, and 53% at 64k when MKL FA is selected. If those percentages are relative to the good fallback, changing from the bad route back to the good route corresponds to approximately **+11%, +32%, +52%, +75%, and +113% pp throughput**, respectively. That is not a theoretical architectural guess; it follows directly from your measured ratios. The expected effect on single-token decode is approximately zero because this route is a prefill path.

For **generation throughput**, I do *not* see an undiscovered 2x environment-variable switch. You have already harvested most of the obvious ones. The immediate production improvement is simpler: **drop `ngram-mod` from general Ornith traffic**. At your actual sampling parameters it averaged -6.2% over the varied prompt set, so removing it is worth roughly **+6-7% throughput** on that workload. Keep it as a specialized route for copy/edit jobs, where you measured gains approaching 43%.

The **most promising not-yet-cleanly-tested capability is oneDNN/XMX SDPA**, not global oneDNN GEMM. This distinction matters. Your finding that `GGML_SYCL_DNN=ON` made pp512 45-65% slower does *not* prove the fused SDPA route is bad. The merged llama.cpp implementation uses oneDNN Graph SDPA to drive XMX attention; a later merged change specifically relaxed the Alchemist gate so that head dimensions other than the known-bad d=64 case can use that route.   A llama.cpp project benchmark on an actual A770 with f16 KV measured **+22.7% pp512 and +97.2% pp4096**, while generation moved only +1.4-1.5%. The project explicitly labels its community tables as reference data that it does not independently verify, so I would treat those numbers as a very strong lead rather than a guaranteed outcome.

There is one complication: the merged oneDNN SDPA implementation was initially an **f16-KV route**. A later attempt to extend it to Q4/Q5/Q8/F32 caches was closed without merging and included nontrivial dequantization, allocator, and synchronization fixes.  Since your production cache is q8_0, the right experiment is therefore **prove the route first with f16 KV at controlled context sizes**, then decide whether a q8-capable adaptation is worth carrying. Do not port the unmerged quant-KV route first.

Your other high-confidence results are consistent with the architecture rather than suspicious:

- `ccs_mode=1` is the right single-stream setting. Linux's xe driver explicitly maps all four available compute slices onto `ccs0` in one-engine mode, while mode 2 divides them across two engines and mode 4 assigns one slice to each engine. If your process is effectively feeding one compute engine, modes 2 and 4 narrow the slice pool visible to that stream. That matches both your -13%/-35% measurements and the approximately unchanged total busy-cycle evidence. This explanation is an inference from the kernel mapping plus your measurements, but it is a very strong one.
- `GGML_SYCL_MAX_WG_PER_CU=32` helping long-context Ornith while doing nothing for the 8B is credible: it looks like an attention-depth/occupancy effect rather than a generic shader-throughput boost.
- `GGML_SYCL_FA_LARGE_GRF=1` is well founded. Your fork found 8-15 KiB/thread spills in A770 FA tile shaders and added 256-GRF mode specifically for tile prefill. Intel's documentation confirms Xe-HPG has 128/256-GRF modes and warns that large-GRF mode cuts available hardware-thread occupancy by 50%, which explains why the benefit depends sharply on launch geometry.
- The important hidden interaction is that your fork **does not halve `max_wg_per_cu` for 256-GRF kernels when you explicitly set `GGML_SYCL_MAX_WG_PER_CU`**. Your current `GRF=1 + WG=32` therefore overrides the protective occupancy adjustment.   This deserves a factorial test.
- The pool-allocation failures at `--fit-target 1024` look much more like **insufficiently modeled peak workspace/residency** than a fundamental 16-GB limit. Upstream has an open 2026-08 SYCL issue describing `--fit` not fully accounting for runtime allocations and subsequently overflowing device memory.
- Intel's oneAPI 2026.1 compiler/runtime release added native SYCL Graph recording and several graph submission/finalization improvements. Since your graph already helps the fully resident 8B but not the host-split Ornith much, native recording is a reasonable secondary decode experiment, not a first-line one.
- Qwen4Exp MTP is already your clearest "surge" success: your 17.6 t/s at the best tested setting versus 13.3 without MTP is about a **32% increase**. PR #90's fixes around MTP contexts, fit handling, chained drafting, and device checkpoints are directly relevant to why this path is now stable enough to tune further.

My priority order is therefore:

| Priority | Experiment | Expected upside | Risk | Effort | Why it comes next |
|---|---|---:|---|---|---|
| **P0** | Disable MKL FA on Ornith/d=256 | **Very high pp**; potentially +32% to >+100% at deep context if currently selected | Very low | Minutes | Your own A/B shows the route is catastrophically wrong for this shape |
| **P0** | Remove `ngram-mod` from general Ornith production | **~+6-7% real-workload tg** | Very low | Minutes | It loses on your varied workload and wins only on specialized prompts |
| **P0** | Verify ReBAR and PCIe Gen4 x16 | High *conditional* upside | Very low | Minutes | Arc A-series officially requires ReBAR for optimal performance  |
| **P1** | Isolate oneDNN/XMX SDPA from generic oneDNN | **Potentially very high pp** | Medium | Hours | Actual A770 project data shows +23% pp512 / +97% pp4096 with f16 KV  |
| **P1** | GRF x `MAX_WG_PER_CU` factorial | Moderate pp/tg, possibly enough to keep both current gains | Low | Hours | Current explicit WG32 bypasses the fork's 256-GRF occupancy adjustment  |
| **P1** | VMM off + fit-target/headroom sweep | Potentially large stability/residency gain | Low | Hours | Directly targets your allocation aborts and upstream fit accounting issue  |
| **P1** | Test Gemma4 and confirm merged D=512/GQA8 dispatch fix | **Large for Gemma4** | Low | Hours | Merged fix produced 2.2-2.4x isolated FA and up to +49% end-to-end long-context decode on B70  |
| **P2** | Host-pinned allocation policy | Small-moderate on split MoE | Low | Hours | Your `PINNED0` result already says pinned memory matters |
| **P2** | Native SYCL Graph recording | Small-moderate decode | Medium | Hours | 2026.1 specifically added native recording; dense 8B already benefits from graph replay  |
| **P2** | CCD0 production pinning | ~2-3% tg from current evidence | Low | Minutes | Already positive in your campaign |
| **P3** | Per-op fusion/launcher work | ~1-10%, workload dependent | Medium/high | Days | Global fusion-off is bad; only targeted kernel surgery makes sense |
| **Defer** | More `ccs_mode` sweeps / force multiple CCS | Little expected for single-stream | Medium | Hours | Kernel mapping explains why mode 1 is winning  |

So, bluntly: **stop searching for a magic CCS, oneDNN-global, thread-count, frequency, or generic speculative toggle. The promising frontier is dispatch selection.** TARGET

## How your results compare with known A770, Xe and SYCL behavior

Your dense 8B result--about 1,600 pp512 and 62 tg64--is not evidence of a crippled A770. Published llama.cpp A770 results vary enough with code version, model, quantization, FA route, driver, and KV type that there is no defensible single "normal A770" number. For example, the project's 2026 performance discussion contains A770 Llama-2-7B Q4_0 results around 54 tg128 in one September configuration, while other entries are materially higher. The discussion itself explicitly warns that contributed numbers are reference-only and not independently checked.  Your numbers are therefore best compared **internally, same binary/same GGUF**, not against historical headline throughput.

The thing that *is* clearly supported externally is the extreme **route dependence of prompt processing**. The oneDNN Graph implementation was added precisely because generic SYCL FA could become progressively poor as prompt length increased, while the fused XMX SDPA route scaled much better. Its original B70 measurements rose from a 1.21x advantage at pp512 to 4.26x at pp80k.  That does not prove the same factors on Alchemist, but the later A770 community A/B--+22.7% at 512 and +97.2% at 4096--demonstrates that the basic phenomenon exists on the A770 too.

This also explains why "XMX gather is broken/useless" should **not** be mentally translated into "my XMX units are unavailable." Your gather problem is one specific kernel path. PR #76 deliberately compiles that gather path out on `acm-*`; leaving `GGML_SYCL_XMX_GATHER=AUTO` is therefore correct.  oneDNN SDPA and oneMKL GEMMs are separate mechanisms that can still exercise matrix hardware. The current fork's FA route even explicitly accepts d=64-512 grouped-query cases for its oneMKL implementation, with `GGML_SYCL_ENABLE_MKL_FA=0` as the fallback control.

The strong head-dimension effect in your MKL results is also believable. This is exactly the kind of optimization where dispatch geometry, matrix shape, GQA ratio, tile reuse, register pressure, and context length dominate the sign. The merged Gemma4 fix is an unusually clean example: a missing `% 8` dispatch case for D=512/GQA=8 halved KV-tile reuse, and adding one dispatch branch lifted that isolated attention operation from roughly 0.75 TFLOP/s to 1.7-1.8 TFLOP/s. End-to-end improvement grew with context depth, reaching +49% at 131k in that B70 campaign.  Your conclusion that "MKL default should depend on head dimension/shape" is therefore better supported than a global on/off policy.

The same reasoning applies to WG32. Long-context decode increasingly spends time in attention over the KV history, whereas depth-zero generation and small dense models have different bottlenecks. The fact that WG32 is flat at depth 0, increasingly positive from 16k through 64k, and neutral on the 8B is exactly the signature I would expect from **one particular deep-attention launch geometry**, rather than an overall GPU occupancy improvement. Intel documents both the sensitivity of occupancy to work-group mapping and the 50% occupancy cost of large-GRF mode.

Your `ccs_mode` results are stronger than the general advice usually given for Arc compute. The xe code spells out the topology:

```text
ccs_mode=1: slices 0,1,2,3 -> ccs0
ccs_mode=2: slices 0,2 -> ccs0; slices 1,3 -> ccs1
ccs_mode=4: each slice -> separate ccs
```

Changing the mode also requires there to be no DRM clients and triggers a GT reset.  For a single in-order inference stream that is not distributing work across independent compute engines, mode 1 gives that one engine all slices. Your -13% at mode 2 and -35% at mode 4 are consequently not mysterious. I would now regard `ccs_mode=1` as **settled for `--parallel 1`** rather than continuing to optimize it.

Your large-GRF patch is likewise on solid ground. Intel's architecture guide documents XMX support and 128/256-register modes on the relevant Xe families; its optimization guide says large GRF can reduce occupancy by half, while register spilling itself is potentially expensive.  PR #89's shader evidence of 8-15 KiB/thread scratch traffic on the A770 therefore identifies a real trade-off: reduce spills, but don't accidentally overfill the core with too many large-GRF work groups.

There is one subtlety here that is unusually relevant to your exact configuration. The fork's code says:

```text
if MAX_WG_PER_CU was explicitly set:
    use the explicit value
else:
    halve it for large-GRF FA
```

Thus your explicit `GGML_SYCL_MAX_WG_PER_CU=32` causes the 256-GRF tile path to run with 32 as its planning value instead of the automatically reduced value.  That does not mean 32 is wrong--you have measured it as excellent for long-context generation--but it means **the best decode setting and the best 256-GRF prefill setting may be different**. A phase-aware policy is a credible source of additional performance.

The allocation abort is also consistent with the broader SYCL backend rather than pointing uniquely at your xe patch. The open upstream fit bug reports that fit can leave insufficient room for allocations created during evaluation, even after the model itself fitted successfully.  Your finding that prefetch consumes roughly 850 MiB outside the useful model residency budget, and that `--fit-target 2048-3072` survives workloads that fail at 1024, strongly suggests that **the right production target is presently a safety reserve, not the smallest value that loads**.

Finally, your current oneAPI version is where I would want to be rather than an obvious downgrade/upgrade target. Intel released 2026.1 on 2026-07-07 and 2026.1.1 on 2026-07-29; 2026.1 contains substantial SYCL Graph work including native recording, handlerless submissions, graph-owned allocation support, and graph finalization improvements.  Upstream llama.cpp's current SYCL documentation also reports a very large prompt-processing improvement from the 2026.1 toolchain on a B570 compared with its previous 2025.3-based release build, although that does not establish the same factor on A770.  There is no compelling evidence that a compiler-version jump is the missing optimization in your setup.

## Prioritized configuration and code experiments

The following tests are ordered by **expected value**, not by novelty. The first four should be done before writing more kernels.

**P0 -- Make Ornith's MKL-FA policy explicit.**

**Exact change**

For an initial diagnostic request:

```bash
export GGML_SYCL_MKL_FA_DEBUG=1
# Leave GGML_SYCL_ENABLE_MKL_FA at its current/default state for this one run.
```

Confirm that d=256 Ornith actually reports the MKL route at `n_kv >= 1024`. Then benchmark:

```bash
export GGML_SYCL_ENABLE_MKL_FA=0
unset GGML_SYCL_MKL_FA_DEBUG
```

Everything else stays identical to production:

```text
--flash-attn on
-ctk q8_0
-ctv q8_0
--parallel 1
GGML_SYCL_FA_LARGE_GRF=1
GGML_SYCL_MAX_WG_PER_CU=32
GGML_SYCL_ENABLE_GRAPH=1
```

The fork's route explicitly supports quantized cache inputs by converting them for the MKL GEMMs, and its source names `GGML_SYCL_ENABLE_MKL_FA=0` as the A/B fallback control.

**Hypothesis.** Your production process is currently inheriting MKL-FA-on behavior. On Ornith d=256 this selects the route you already proved is slower. Disabling it should recover roughly 11% pp at 2k, 32% at 8k, 52% at 16k, 75% at 32k and 113% at 64k relative to an MKL-on baseline if the prior measured penalties reproduce. Generation should remain essentially unchanged.

**Measurements.** Record `pp512`, your depth-conditioned prompt-processing cells, TTFT for a 512-token and 4,096-token real prompt, tg64/tg128 at the same loaded depths, peak/free VRAM, and route-debug output on the unmeasured validation run. Re-run your existing PPL and greedy-output checks.

**Controls.** Same binary; same model mmap/load state; same KV cache type; same GRF/WG values; same prompt corpus; same `--fit-target`; no speculative decoding during the benchmark. The diagnostic variable should be disabled during timing because diagnostic logging itself can perturb timing.

**Failure modes.** No MKL route appears in the diagnostic--in that case this optimization is already effectively present and the production env is not the problem. Or disabling MKL causes an unexpected TILE/VEC route with worse short-prompt behavior; retain the route policy by model/shape rather than globally.

**Rollback.**

```bash
unset GGML_SYCL_ENABLE_MKL_FA
# or explicitly:
export GGML_SYCL_ENABLE_MKL_FA=1
```

**Acceptance criterion.** Promote `=0` to the Ornith service unit if the paired 95% CI excludes zero for pp and generation is not worse beyond your practical noise threshold.

This is my highest-confidence test.

**P0 -- Remove general-purpose n-gram speculation.**

**Exact change**

Remove:

```text
--spec-type ngram-mod
```

or use the fork's explicit no-spec mode if you prefer an explicit config:

```text
--spec-type none
```

Keep sampling exactly:

```text
--temp 0.6 --top-p 0.95
```

**Hypothesis.** General mixed traffic becomes ~6-7% faster because your ngram-mod arm averaged -6.2% at the production sampler. Copy/edit prompts become slower, because those are the one workload class on which n-gram drafting was strongly positive.

**Measurements.** End-to-end generated t/s, target decode t/s, p50/p95 inter-token latency, number of proposed/accepted speculative tokens if enabled in the candidate arm, and total response wall time. Run your original prompt corpus, not `llama-bench`, because this is workload-content sensitive.

**Controls.** Fixed prompt set, fixed sampling seed where supported, equal launch order, same warmed model and same initial context.

**Failure mode.** Your production traffic turns out to contain far more copy/edit behavior than the campaign mix. In that case the correct optimization is routing, not a universal setting.

**Rollback.** Restore `--spec-type ngram-mod`.

The longer-term design is a two-policy server: no speculation for normal chat/reasoning, n-gram speculation for identifiable copy/edit/continuation requests.

**P0 -- Verify ReBAR and PCIe topology once.**

Intel explicitly says Resizable BAR/Smart Access Memory must be enabled for optimal Arc A-series performance.  This matters disproportionately to your setup because Ornith crosses the PCIe/host-memory boundary.

**Exact check**

```bash
lspci -Dnn | grep -Ei 'VGA|Display' | grep -i Intel
sudo lspci -s <A770-BDF> -vv | \
    grep -E 'LnkCap:|LnkSta:|Resizable BAR|current size'
```

You want to establish, not assume:

```text
Resizable BAR: enabled / large BAR active
Link speed: PCIe 4.0-class / 16 GT/s
Link width: x16
```

Intel specifies the A770 as a PCIe 4.0-class card; ReBAR is an official optimal-performance requirement.

**Hypothesis.** Probably nothing is wrong. This is nevertheless worth five minutes because a reduced link width or disabled BAR could affect every split-residency test and would make software tuning misleading.

**Measurements.** Just store the full `lspci -vv` record with the campaign metadata. If a platform fix is required, rerun Ornith real-text tg plus pp512 before doing anything else.

**Failure modes.** A link can retrain downward while idle on some systems; distinguish link capability from current status rather than treating one power-saving state as evidence of a bad slot.

**Rollback.** No software state changes. BIOS changes should be reverted only if stability regresses.

**P1 -- Isolate oneDNN/XMX SDPA from the oneDNN GEMM penalty.**

This is the experiment with the largest *new* upside. The oneDNN Graph SDPA path was merged specifically to fuse the attention chain into an XMX-capable implementation, and the Alchemist gate was subsequently relaxed except for d=64, where wrong results had been observed.

Your current build has:

```text
-DGGML_SYCL_DNN=OFF
```

Create a second binary from the **identical source commit**:

```bash
cmake -S . -B build-a770-dnn -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DEVICE_ARCH=acm-g10 \
  -DGGML_SYCL_XMX_GATHER=AUTO \
  -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_FA_LARGE_GRF=ON \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_DEVICE_CODE_SPLIT=ON \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_SUBPROCESS=ON

cmake --build build-a770-dnn -j"$(nproc)"
```

Preserve `!buildflags`; do not reintroduce the makepkg CFLAGS contamination you already proved can corrupt device output.

First verify CMake really found oneDNN. Your fork documentation notes that recent Deep Learning Essentials layouts may not include the oneDNN development component in the same way older packages did, so a successful `DNN=ON` configuration must be verified from the CMake output rather than assumed.

Run a four-arm isolation:

| Arm | Binary | Generic DNN | oneDNN FA | MKL FA | KV |
|---|---|---:|---:|---:|---|
| A | current DNN-off | n/a | n/a | 0 | f16 |
| B | DNN-on | 0 | 0 | 0 | f16 |
| C | DNN-on | **0** | **1** | 0 | f16 |
| D | DNN-on | 0 | 0 | **1** | f16 |

Candidate environment:

```bash
# C: the interesting arm
export GGML_SYCL_ENABLE_DNN=0
export GGML_SYCL_FA_ONEDNN=1
export GGML_SYCL_ENABLE_MKL_FA=0
```

Current upstream treats the generic DNN enable, oneDNN-FA enable, and MKL-FA enable as separate runtime controls.  If your fork's runtime initialization prevents FA_ONEDNN from firing while `ENABLE_DNN=0`, confirm that from the route log rather than guessing. In that case rerun C with generic DNN enabled, then consider a tiny local code gate that disables ordinary oneDNN matmul while retaining the SDPA dispatcher.

Use **Llama-3.1-8B first**, because it is fully resident, d=128, and removes host-RAM traffic from the interpretation. Start with:

```text
-ctk f16 -ctv f16 --flash-attn on
```

Then Qwen2.5-14B/Mistral-7B. Do not start with q8 KV: the merged original SDPA route is f16-oriented, and the quant-cache extension was closed unmerged.

**Hypothesis.** Arm B reproduces some or all of your generic oneDNN regression, while C recovers a substantial prefill win because the fused SDPA path is independently good. The A770 project result suggests this is plausible: +22.7% at pp512 and +97.2% at pp4096 on a Llama-2-7B test, with ~+1.5% generation.

**Measurements.** `pp512`, pp2048/4096/8192, TG at depth 0/8k/16k, TTFT, device memory, route proof, and kernel correctness. Run:

```bash
./build-a770-dnn/bin/test-backend-ops test \
    -o FLASH_ATTN_EXT -b SYCL0
```

and your fixed-corpus PPL test before trusting the route.

**Expected failures.** d=64 shapes deserve special suspicion because that is the Alchemist correctness case that prompted upstream gating.  A route that is faster but produces one backend-op failure, PPL shift, or repeated-turn corruption is a failed experiment.

**Rollback.** Keep the DNN-off production binary untouched. This is why I recommend a separate build directory.

If this succeeds, **a selective oneDNN-SDPA / non-oneDNN-GEMM build is probably the most valuable code-level optimization left on this A770**.

**P1 -- Test the large-GRF x work-group interaction rather than either variable alone.**

Use Ornith and Llama-3.1-8B. Run these six arms:

```text
A  unset GGML_SYCL_MAX_WG_PER_CU ; GGML_SYCL_FA_LARGE_GRF=0
B  unset GGML_SYCL_MAX_WG_PER_CU ; GGML_SYCL_FA_LARGE_GRF=1
C  GGML_SYCL_MAX_WG_PER_CU=16    ; GGML_SYCL_FA_LARGE_GRF=1
D  GGML_SYCL_MAX_WG_PER_CU=24    ; GGML_SYCL_FA_LARGE_GRF=1
E  GGML_SYCL_MAX_WG_PER_CU=32    ; GGML_SYCL_FA_LARGE_GRF=1
F  GGML_SYCL_MAX_WG_PER_CU=32    ; GGML_SYCL_FA_LARGE_GRF=0
```

In shell form, for the important automatic arm:

```bash
unset GGML_SYCL_MAX_WG_PER_CU
export GGML_SYCL_FA_LARGE_GRF=1
```

PR #89 deliberately halves the effective work-group-per-CU planning for 256-GRF tile prefill **unless** the override was explicitly set.  The fork source carries that exact decision.

**Hypothesis.** Your current `32 + GRF1` is excellent for deep decode but may not be the best prefill combination. Arm B could outperform E in pp while E remains the best tg-at-depth configuration.

That outcome should lead to a code change, not a compromise environment setting:

```text
decode / 128-GRF VEC       -> effective WG target 32
256-GRF TILE prefill       -> lower/auto occupancy target
```

**Measurements.** pp512 and pp at loaded depths; tg64 at 0/8k/16k/32k/64k; isolated FA op timing where available; scratch/spill diagnostics if you retain the IGC dump tooling; route and GRF log; VRAM. Llama-8B verifies that any policy does not destroy the d=128 advantage.

**Correctness.** Same PPL and greedy fingerprint suite. Work-group changes should be mathematically neutral; an output change larger than normal floating-point reorder noise is a red flag.

**Failure modes.** `WG=32` may already dominate in all relevant cells. That is a useful negative result: keep the current override and stop revisiting occupancy.

**Rollback.**

```bash
export GGML_SYCL_MAX_WG_PER_CU=32
export GGML_SYCL_FA_LARGE_GRF=1
```

**P1 -- Separate `--fit` failure from VMM-pool behavior.**

Your first goal here is stability, not a benchmark win.

Run:

```text
GGML_SYCL_ENABLE_VMM = 1, 0
--fit-target          = 1024, 1536, 2048, 3072
```

with prefetch slots disabled and speculation disabled. If your tree supports its current memory trace:

```bash
export GGML_SYCL_MEMTRACE=1
export ZES_ENABLE_SYSMAN=1
```

Candidate:

```bash
export GGML_SYCL_ENABLE_VMM=0
```

Upstream recently investigated a related failure mode where the SYCL VMM pool retained committed physical pages and behaved poorly when the model exceeded physical VRAM; that specific PR was closed unmerged, so its performance claims should not be treated as established upstream behavior.  It is nevertheless directly relevant as a diagnostic because you are seeing failures in `ggml_sycl_pool_vmm::alloc`.

Separately, upstream's current open fit issue establishes that runtime allocation needs can exceed what `--fit` predicted.

**Hypothesis.**

There are three distinguishable possibilities:

```text
VMM=1 fails, VMM=0 works at same fit target
    -> pool/VMM policy is implicated

both fail at ~same actual free-memory threshold
    -> fit reserve is simply too small

1024 fails, 2048/3072 always works regardless of VMM
    -> production fix is reserve sizing; allocator is secondary
```

**Measurements.** Post-load VRAM free; minimum free memory observed during first request; peak host RSS; pool high-water mark; allocation size immediately preceding a failure; pp/tg after surviving initialization; time to first request.

**Control variables.** `--load-mode none`, same model, same batch/ubatch, no prefetch, no speculation, no competing llama process, same cache type.

**Failure modes.** A stale competing server is especially dangerous here because you already reproduced one allocation failure that way. Reject the entire cell if sole tenancy cannot be proven.

**Production decision.** I would currently prefer **2048 MiB or even 3072 MiB of proven safety margin over squeezing one more GiB into VRAM** if the smaller target can abort under a normal request. A theoretical residency gain is worthless when the first batched verification can kill the process.

**Code fix if confirmed.** Extend the fit estimator to reserve the maximum of:

```text
normal eval workspace
speculative verification workspace
spec checkpoint storage
prefetch-slot storage
temporary FA/KV conversion buffers
scheduler/planner peak
```

rather than budgeting only steady-state allocations.

**P2 -- Test pinned-host chunking on Ornith.**

Your `PINNED0` arm already lost around 8%, so do **not** disable pinned memory. Instead test the current chunk-size policy if present in your fork:

```bash
export GGML_SYCL_ENABLE_HOST_PINNED_MEM=1

# baseline
export GGML_SYCL_HOST_PINNED_MEM_2G=0

# candidate
export GGML_SYCL_HOST_PINNED_MEM_2G=1
```

**Hypothesis.** The host-split MoE may benefit if very large host allocations are currently taking a less overlap-friendly path, while dense in-VRAM models should be largely unaffected.

**Measurements.** Real-text Ornith tg rather than random-token tg; PCIe/device-copy busy time from your existing fdinfo instrumentation; GPU compute busy time; p50/p95 token latency; CPU memcpy time if observable; host pinned bytes; startup time.

**Controls.** Keep model placement identical--this experiment becomes uninterpretable if `--fit` chooses a different layer/expert split between arms.

**Failure modes.** Smaller pinned chunks can increase allocation/copy-management overhead enough to erase any overlap gain. This is therefore a "prove or delete" knob, not one I would add preemptively.

**P2 -- Try oneAPI 2026.1 native graph recording only after the preceding tests.**

Intel 2026.1 added native recording to the SYCL Graph implementation and improved graph finalization/submission.  Your upstream graph PR is especially relevant because its author reports the A770 as the architecture where reducing SYCL dispatch overhead mattered, while B70 saw little benefit; the same PR notes that external GEMM-library operations constrain graph capture, making decode the main target.

Run:

```bash
export GGML_SYCL_ENABLE_GRAPH=1

# control
unset SYCL_GRAPH_FORCE_NATIVE_RECORDING

# candidate
export SYCL_GRAPH_FORCE_NATIVE_RECORDING=1
```

Do this first on Llama-3.1-8B, where your current graph path already wins ~6.7%, and only then on Ornith.

**Hypothesis.** Fully resident dense decode gets a further small reduction in dispatch overhead. Ornith remains neutral if host transfers/CPU expert work dominate.

**Measurements.** First-token latency after graph creation, steady-state per-token latency, tg128, graph capture/replay count, CPU submission time, GPU idle gaps, and any graph eviction events.

**Failure modes.** Unsupported external/library operations can prevent full capture or fragment graphs. Treat startup/capture warnings as part of the result.

**Rollback.**

```bash
unset SYCL_GRAPH_FORCE_NATIVE_RECORDING
```

Do not trade a large MKL/oneDNN prefill gain for graph compatibility: the graph is primarily a decode optimization in this stack.

**P2 -- Make the CCD0 result operational.**

You already measured approximately +2.4% tg with the V-cache CCD and six threads. That is large enough to matter in a service that otherwise changes slowly.

Use the physical CPU set you identified in the campaign rather than assuming CPU IDs from the processor topology:

```bash
taskset -c <CCD0_PHYSICAL_CPUS> \
    llama-server ... --threads 6
```

Compare against:

```bash
llama-server ... --threads 12
```

The more interesting production layout is:

```text
llama-server      -> V-cache CCD0 physical cores
Plex/Postgres     -> preferentially CCD1
```

rather than merely reducing `--threads`.

**Hypothesis.** You retain the +2-3% decode gain and reduce benchmark/service jitter by preventing unrelated work from evicting the L3/V-cache working set.

**Measurements.** tg, pp, p50/p95 token latency, foreign CPU share, voluntary/involuntary context switches, CPU frequency and wall power if convenient.

**Failure mode.** Prompt processing or concurrent requests may need more than six cores even if single-token generation does not. Measure service latency, not only tg.

**P3 -- Leave the copy-engine setting alone unless testing correctness/stability.**

PR #88 exists for a real xe/Level-Zero failure mode around read-only mappings, eviction, and blitter submissions; your patched compute runtime changes the risk calculation.  Current:

```bash
export GGML_SYCL_XE_COPY_ENGINE_DEFAULT=0
```

is your deliberately chosen blitter-enabled behavior.

The only useful A/B now is:

```text
0 -> runtime/adapter default, blitter available
1 -> fork hook pushes copies away from that path
```

with:

```text
--load-mode none
```

and strict kernel-log gating.

**Hypothesis.** Little throughput change; the test is primarily whether the patched runtime has made the blitter path reliably safe on your workload.

**Measurements.** Startup/load time, first-request latency, dmesg lines containing `xe`, `BCS`, `fault`, `reset`, `timed out`, `bind`, or `EPERM`, plus correctness.

I would **not** spend a full performance campaign on this unless errors return.

## Comparison matrix: what each experiment is trying to explain

| Your observation | What known behavior suggests | Action |
|---|---|---|
| Ornith d=256 MKL FA -10% to -53% as depth grows | FA routes are extremely shape-dependent; fork MKL gate covers d=64-512 and has an explicit off switch.  | **Force `GGML_SYCL_ENABLE_MKL_FA=0` for Ornith** |
| Llama d=128 MKL FA +30-63% | Same route can be excellent on a different head/GQA geometry | **Keep MKL available for validated d=128 classes** |
| Qwen2.5-7B changes sign with depth | Head dimension alone is insufficient; GQA/context threshold matters | Build a `(D, GQA, n_kv)` route policy, not a `D`-only switch |
| Global oneDNN build -45-65% pp512 | Generic DNN GEMM and fused SDPA are distinct; A770 SDPA project A/B showed +22.7% pp512/+97.2% pp4096.  | **Compile DNN but isolate `FA_ONEDNN` from ordinary DNN GEMM** |
| ccs_mode 2 ~ -13%, mode 4 ~ -35% | xe mode 1 maps all slices to one CCS; modes 2/4 partition them.  | **Freeze `ccs_mode=1` for parallel=1** |
| WG32 grows from +5% to +18% with depth; 8B flat | Long-context attention launch geometry is the likely beneficiary | Keep WG32 decode, test per-phase WG policy |
| GRF256 helps pp but not decode | Fork applies 256 GRF only to tile prefill; Intel documents a 50% occupancy trade-off.   | **Factorial GRF x WG test** |
| Explicit WG32 + GRF256 | Explicit WG override bypasses automatic GRF occupancy halving.  | Very likely worth isolating |
| `GRAPH0` roughly neutral on Ornith but -6.7% on 8B | Graph replay attacks dispatch overhead, not host-RAM bandwidth/expert traffic; upstream graph work reports A770 as benefiting.  | Keep graph on; native recording is secondary |
| `PINNED0` ~-8% | Host transfer path already matters on split-residency MoE | Test chunking/overlap, not pinned-off |
| `--fit-target 1024` allocation abort | Current upstream has an open fit-underaccounting report on SYCL.  | **Prefer 2-3 GiB safety; test VMM=0** |
| Prefetch uses ~850 MiB, no speedup | Consumes precisely the scarce resource that controls your split placement | Keep off |
| ngram-mod -6.2% varied prompts, up to +43% copy/edit | Acceptance rate is content dependent; verification cost is high on MoE | No-spec default, specialized copy/edit route |
| MTP 13.3 -> 17.6 t/s | True learned draft head amortizes target work far better than content-blind n-grams | Continue tuning MTP, not generic n-gram |
| `-t24` -10%, CCD0/t6 +2.4% | Decode CPU work benefits more from latency/cache locality than maximum SMT occupancy | Pin production inference to V-cache CCD if service tests agree |
| Immediate command lists off ~ -23% tg | Level Zero submission mode can materially affect dispatch-heavy workloads; Intel has long exposed immediate-list controls.  | Keep current immediate-list behavior |
| XMX gather crashes/doesn't help A770 | Fork explicitly excludes `acm-*` from this gather path.  | **Keep `GGML_SYCL_XMX_GATHER=AUTO`; stop testing ON** |
| Gemma4 untested | Current upstream has a merged D=512/GQA8 FA dispatch fix with large long-context gains.  | **Highest-priority new model** |

The route-policy lesson is important enough to make explicit. I would ultimately replace the notion of a single "best FA backend" with something conceptually like:

```cpp
if (arch == acm_g10) {
    if (shape_is_known_good_onednn_sdpa(...)) {
        return ONEDNN;
    }

    if (D == 128 && gqa_and_depth_are_known_good_for_mkl(...)) {
        return MKL;
    }

    if (D == 256 && ornith_or_similar_shape(...)) {
        return TILE_OR_VEC;   // measured MKL loser
    }

    if (D == 512 && gqa_ratio == 8) {
        return FIXED_TILE_ROUTE;
    }
}
```

with environment variables retained as hard overrides. The exact conditions should come from the expanded model matrix below, not model names.

## Additional models that are actually worth benchmarking

Do **not** simply run every model on disk through `pp512,tg64` and call it coverage. Each model should answer a specific architectural question.

| Model | Why it is valuable | Highest-value experiments | Core measurements |
|---|---|---|---|
| **Gemma4** | Exercises the recently fixed D=512/GQA8 FA dispatch; this is the strongest known long-context kernel pathology relevant to your untested models.  | Verify fork contains the merged dispatch fix; FA route; GRF/WG; 16k->131k depth | Isolated FA GFLOP/s, pp512/4096, tg@16k/64k/131k, VRAM, PPL |
| **Qwen2.5-14B** | 14.7B dense, 48 layers, 40 Q heads / 8 KV heads; hidden 5120 implies d=128 and GQA=5.  | MKL vs oneDNN vs fallback; f16 vs q8 KV; graph; near-VRAM fit behavior | pp512/4k/16k, tg0/8k/32k/64k, TTFT, peak VRAM |
| **Mistral-7B v0.3** | Clean fully resident d=128/GQA4 control: 4096 hidden, 32 Q / 8 KV, 32 layers.  | Compare with Llama-8B; MKL FA; oneDNN SDPA; graph | pp512/4096, tg0/8k/32k, kernel-route proof |
| **gpt-oss-20b** | A particularly useful MoE control: 21B total, 3.6B active/token, 32 experts, 4 active, 128k context.  | Host/VRAM split, pinned memory, fit margin, real-vs-random routing cost | Real tg, random tg, pp, VRAM/RSS, transfer busy %, token latency |
| **Phi-4** | ~14B dense model class: useful to contrast a near-VRAM-bound dense model against Qwen2.5-14B and split MoE. Microsoft's Phi-4 reasoning card identifies the Phi-4 base as a 14B dense decoder-only model.  | Placement/fit, graph, q8 KV, CPU-thread sensitivity | pp, tg, TTFT, VRAM, host RSS, graph delta |

**Gemma4 should be first.** Before benchmarking it, check whether your fork's ancestry contains upstream merge commit `c350a40...` from PR #28450 or an equivalent `% 8` D=512 dispatch branch. That upstream change was only seven added lines and was merged on 2026-09-22.  A fork that diverged just before that change could look inexplicably bad on Gemma4 at long context.

The most useful Gemma4 isolated-op target is the real global-attention shape described by the merged PR:

```text
D_K = 512
D_V = 512
KV heads = 2
Q/KV ratio = 8
```

The upstream change improved the isolated operation by approximately 2.2-2.4x on its Arc Pro B70, then improved real Gemma4-26B-A4B decode from +9% at 16k to +49% at 131k.  Hardware is different, so do not import the percentages--use them to justify prioritizing the test.

**Qwen2.5-14B is probably the best model for building a general d=128 policy.** Its official configuration gives 40 Q heads and eight KV heads with hidden size 5120, which makes the head dimension 128 and GQA ratio 5.  You already have d=128/GQA4 Llama and an unusual d=128/GQA7 Qwen2.5-7B result; GQA5 gives you a third geometry. If MKL is good at GQA4, mixed at GQA7 and predictable at GQA5, you can stop keying the route on model identity.

**Mistral-7B is the clean control.** Its official config has hidden size 4096, 32 Q heads, eight KV heads and 32 layers, i.e. d=128/GQA4.  If Mistral and Llama agree while Qwen does not, GQA/model layout is implicated. If all three agree, d=128 itself is a good enough policy key.

**gpt-oss-20b is more important for memory-path work than dense-kernel tuning.** OpenAI specifies 21B total parameters, 3.6B active parameters per token, 32 experts with four active, and 128k context.  That makes it a useful comparison to Ornith: both are MoE, but with different total/active ratios and likely different residency pressure. Run the exact same real-text corpus on both. The difference between random-token and real-text tg is particularly interesting because expert routing is token dependent.

For every new GGUF, capture its actual metadata from the loader log before interpreting the result. Store at least:

```text
architecture
quant
model bytes
layers
embedding width
head count
KV-head count
head dimension
expert count
active experts
KV type
actual GPU-resident weight bytes
actual CPU-resident weight bytes
```

Do not assume a downloaded quantized derivative preserved every upstream architecture detail or context setting merely from its filename.

A useful compact benchmark matrix is:

| Test | Dense fits-VRAM | Dense near-limit | MoE split |
|---|---:|---:|---:|
| pp512 | PASS | PASS | PASS |
| pp4096 | PASS | PASS | PASS |
| tg128 @ depth 0 | PASS | PASS | PASS |
| tg128 @ 8k | PASS | PASS | PASS |
| tg128 @ 32k | PASS | PASS | PASS |
| tg64/128 @ 64k | where supported | where supported | PASS |
| 131k depth | architecture-specific | architecture-specific | **Ornith/Gemma/gpt-oss** |
| real prompt corpus | PASS | PASS | **mandatory** |
| PPL/correctness | PASS | PASS | PASS |
| peak VRAM | PASS | **mandatory** | **mandatory** |
| host RSS/pinned bytes | optional | PASS | **mandatory** |
| route diagnostics | PASS | PASS | PASS |

For Ornith and gpt-oss, I would treat **real-text throughput as the primary production metric** and `llama-bench` random-token tg as the kernel microbenchmark. Your approximately 45-49 t/s random-token result versus ~37 t/s on actual text is too large a difference to collapse into one "A770 tg" number.

## Measurement, correctness and statistical protocol

Your existing foreign-CPU gate is a good start, but `<=18%` is too loose for the remaining optimization regime. A 10-50% route failure survives that amount of background variation; a 2-5% CCD, graph, pinned-memory, or launcher effect does not.

For future campaigns I would use two host-load classes:

```text
Large-effect discovery:
    foreign CPU <= 15-18%
    useful for >10% changes

Promotion-quality measurement:
    foreign CPU <= 5%
    target <= 2% for effects under 5%
```

You already managed ~1% foreign CPU for the speculative campaign, so the tighter gate appears operationally realistic.

Use **paired blocks rather than batches of all-A followed by all-B**:

```text
warmup

round 1: A B
round 2: B A
round 3: A B
round 4: B A
...
```

For three or four arms, randomize within each block but ensure approximately balanced position over the campaign. This matters because thermal state, filesystem/cache state, model allocator state, background load, and GPU clocks drift over time.

A practical repetition policy for this host is:

| Candidate effect | Suggested valid paired observations |
|---:|---:|
| >10% | 4-5 pairs |
| 5-10% | 6-8 pairs |
| 2-5% | 10-15 pairs |
| <2% | 20+ pairs or a longer fixed-duration experiment |

Those are campaign-design recommendations, not magic significance thresholds. The actual decision should use the observed variance.

For each paired cell compute the **within-pair throughput ratio or log-ratio**, then report:

```text
geometric mean candidate/control ratio
95% paired bootstrap CI
median ratio
minimum / maximum
number of rejected cells and rejection reason
```

A log ratio is convenient because:

```text
50 -> 55 t/s
and
10 -> 11 t/s
```

both become the same +10% effect rather than being weighted by absolute throughput.

I would promote a performance change only when all three conditions hold:

```text
95% CI excludes zero improvement
AND practical gain exceeds your threshold
AND correctness/stability gate is completely clean
```

For your server I would use roughly **2%** as the practical threshold unless a change specifically solves a crash or saves significant memory. There is little value carrying another environmental special case for a statistically significant +0.4%.

Your correctness gate should have several layers:

1. `test-backend-ops`, narrowed to the changed operation for rapid iterations and full SYCL coverage before promotion.
2. Fixed-corpus perplexity with identical tokenizer/context settings.
3. Greedy generation from a fixed prompt, comparing token IDs rather than rendered text.
4. Multi-turn server correctness, because allocator/KV corruption often appears only after the first turn.
5. Kernel log gate: no new xe page fault, timeout, reset, banned context, CAT error, bind failure, or wedged-engine line.

The repeated-turn requirement is not academic. The 2026 SYCL issue tracker contains examples where a first response was correct and later requests corrupted under particular cache/backend configurations.  Your own history of compiler-flag-induced garbage output makes correctness a first-class benchmark result, not a postscript.

Memory should be sampled as a time series, not only "free after load." For each request store at least:

```text
post-load VRAM used/free
pre-request VRAM
peak request VRAM
post-request VRAM
process RSS
pinned host allocation if observable
fit target
model GPU bytes
model CPU bytes
```

The peak-minus-postload value is particularly important for the `--fit-target 1024` investigation.

For GPU utilization, preserve your DRM fdinfo sampling and split it where possible into compute and copy activity. The important question for host-split MoE is not "GPU 95% busy?" but:

```text
Are copy and compute overlapping?
Is the GPU idle waiting for host work?
Is compute saturated while PCIe is idle?
Does a candidate reduce submission gaps?
```

Those observations tell you which branch of the optimization tree to pursue.

The visualizations I would generate from the next campaign are:

**FA-route heat map**

```text
x-axis: context depth
y-axis: (head_dim, GQA)
cell: % throughput delta of MKL / oneDNN / fallback
```

This is likely to reveal the route policy directly.

**Depth curves**

```text
x-axis: KV depth
y-axis: tg
series:
  GRF0 / auto-WG
  GRF1 / auto-WG
  GRF1 / WG16
  GRF1 / WG24
  GRF1 / WG32
```

If the lines cross, you have direct evidence for phase/depth-aware launch geometry.

**Residency frontier**

```text
x-axis: --fit-target
left y-axis: tg
right y-axis: peak VRAM/free margin
marker:
  success
  allocation failure
```

The "knee" is the real production fit target.

**Paired effect plot**

```text
one row per experiment
dot = paired mean %
line = 95% CI
```

This prevents a collection of tiny positive numbers from looking more convincing than their uncertainty warrants.

The overall decision flow should look like this:

```mermaid
flowchart TD
    A[Freeze known-good platform baseline] --> B[Verify ReBAR / PCIe / ccs_mode=1]
    B --> C[Confirm actual FA route]
    C --> D{d=256 MKL active?}
    D -->|Yes| E[Disable MKL FA and remeasure]
    D -->|No| F[Keep current route]
    E --> G[Build route map by D / GQA / depth]
    F --> G

    G --> H{Dense prefill limited?}
    H -->|Yes| I[Test isolated oneDNN XMX SDPA]
    H -->|No| J{Long-context decode limited?}

    I --> J
    J -->|Yes| K[Test GRF x WG and native graph]
    J -->|No| L{Model split across host RAM?}

    K --> L
    L -->|Yes| M[Test fit target / VMM / pinned memory]
    L -->|No| N[Stop tuning memory path]

    M --> O[Real-prompt validation]
    N --> O
    O --> P[Correctness + paired 95% CI]
    P --> Q[Promote only material wins]
```

## Recommended production baseline and research sequence

For **Ornith-1.5-35B-A3B Q4_K_M**, the baseline I would try first is:

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0

export GGML_SYCL_ENABLE_GRAPH=1
export GGML_SYCL_GRAPH_EVICTION_TIMEOUT=300

export GGML_SYCL_FA_LARGE_GRF=1
export GGML_SYCL_MAX_WG_PER_CU=32

# Critical candidate:
export GGML_SYCL_ENABLE_MKL_FA=0

# Keep your validated blitter policy for now:
export GGML_SYCL_XE_COPY_ENGINE_DEFAULT=0
```

Runtime:

```text
--ctx-size 131072
--parallel 1
--fit on
--fit-target 2048        # start with proven headroom, not 1024
--flash-attn on
-ctk q8_0
-ctv q8_0
--moe-cache off
--load-mode none
--threads 12
--jinja
--temp 0.6
--top-p 0.95
```

and **remove `--spec-type ngram-mod` for normal traffic**.

I would not yet change WG32, graph, copy-engine behavior, or pinned-memory policy in that production candidate. That gives you a clean answer to the two highest-confidence changes: MKL route and n-gram speculation.

If CCD0 pinning survives an actual service benchmark, the next production variant becomes:

```bash
taskset -c <CCD0_PHYSICAL_CPUS> \
  llama-server ... --threads 6
```

with Plex/Postgres preferentially kept off those cores.

For **Llama-3.1-8B**, do almost the opposite on FA policy: your own measurements say MKL is excellent for its d=128 shape. Keep MKL enabled there while testing oneDNN SDPA independently:

```bash
export GGML_SYCL_ENABLE_MKL_FA=1
```

for the existing good route, then use the separate DNN-on binary for the oneDNN-SDPA comparison.

For **Qwen4Exp**, retain MTP; the numbers are decisive. Sweep around the existing optimum rather than searching widely:

```text
draft max: 2, 3, 4
chain:     off, then the smallest useful chain
fit-target: 2048, 3072
```

Measure not only t/s but:

```text
drafted tokens
accepted tokens
accepted / drafted
target verification rows
time per verification
target calls per output token
peak VRAM
```

The fact that `n=3` beat `n=6` in your campaign indicates verification cost is already overtaking additional draft depth. PR #90's chained-draft and on-device-state machinery gives you the tools to optimize that balance, but there is little reason to test very deep chains when the empirical optimum is already shallow.

For the codebase itself, my priority would be:

```text
First:   route policy for MKL FA by actual attention shape
Second:  isolate oneDNN SDPA from generic oneDNN GEMM
Third:   phase-specific WG planning for 256-GRF prefill vs decode
Fourth:  fix fit accounting / reserve peak temporary allocations
Fifth:   only then look for individual kernel fusions
```

I would explicitly **not** prioritize:

```text
XMX gather ON
ccs_mode 2/4 for parallel=1
global oneDNN ON
global fusion OFF
prefetch slots
SMT / -t24
lower GPU frequency
larger ubatch than your current region
generic n-gram speculation
switching back to i915 as a production strategy
```

because your existing campaign has already given enough evidence against those directions.

The one external sanity check I would complete before the next long campaign is ReBAR. Intel continues to state that Arc A-series needs Resizable BAR enabled for optimal performance.  Assuming that checks out, there is no sign here of a basic motherboard, CPU, oneAPI, or AOT configuration problem.

The larger picture is encouraging: **the A770 itself does not appear to be the bottleneck in the sense of "XMX unavailable, therefore no more speed."** Your work has exposed that the current SYCL backend is increasingly about choosing the right specialized route for the right shape. The upstream project is moving in exactly that direction: fused XMX SDPA, model/architecture-specific FA dispatch fixes, graph replay work, and focused occupancy tuning have all landed or been actively tested during 2026.

The highest-value sequence from here is therefore:

**Ornith MKL-off -> no n-gram -> ReBAR sanity -> oneDNN SDPA isolation -> GRF/WG factorial -> Gemma4 regression test -> fit/VMM -> host-pinned policy -> native graph.**

That sequence answers the big question first. If `GGML_SYCL_ENABLE_MKL_FA=0` is not already effectively present, your next benchmark may show that the largest remaining A770 gain was not another kernel at all--it was simply preventing the wrong one from being selected.
