# Local evidence and unresolved provenance

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

**Evidence update:** [The raw-matrix comparison](matrix-comparison.md) adds the previously missing campaign and resolves MKL arm identity. This file remains the earlier targeted review of adjacent notes; its raw-data-unavailable and label-unresolved conclusions are superseded for the newly inspected matrix.

Reviewed 2026-10-07. This is a targeted cross-check of the adjacent `../notes` evidence, not a fresh benchmark or a complete audit of that directory. This review did not move any adjacent originals; links follow their current archive locations. Source links include line numbers for the workspace viewer.

## What the adjacent files can establish

The 23 top-level `../notes/*.txt` files contain captured reports, GitHub material, and source/documentation excerpts. A text search found **no `MKLFA0`, `DNN0`, `DNNON`, or `DNNOFF` arm definitions** in them. The reviewed Markdown notes summarize local observations and name underlying harnesses elsewhere, but are not the campaign's raw command/output records. Numerical results below are therefore **reported local observations**, not independently reproduced measurements.

### MKL: the switch is supported; the performance direction remains disputed

The dated production note (external source: `../notes/done/a770-mkl-fa-ornith-prod.md:7`) says `GGML_SYCL_ENABLE_MKL_FA` defaults to 1 and reports a **10-53% prefill loss with MKL at d=256**. It says no Ornith service drop-in disabled the route. In contrast, the Anthropic report in this review says the off arm loses on Ornith and wins on Llama. Its stated figures imply:

| Reported shape/depth | MKL on, tok/s | Alleged off arm, tok/s | Off versus on |
|---|---:|---:|---:|
| Llama, d=128, 8K | 219.3 | 344.0 | +56.9% |
| Llama, d=128, 32K | 63.5 | 103.7 | +63.3% |
| Ornith, d=256, 8K | 307.8 | 235.0 | -23.7% |
| Ornith, d=256, 32K | 208 | 118 | -43.3% |

Those arithmetic deltas are sound **if the labels are correct**. Adjacent evidence does not authenticate the labels. Neither the production note nor the secondary report overrides the other by being more emphatic. Do not adopt a head-dimension routing rule from this conflict.

Captured fork documentation (external source: `../notes/done/b7nkkv7kc.txt:50`) does independently support the switch and gate: default on; non-turbo K/V; mask present; no sinks, ALiBi, or softcap; GQA ratio >=2; matching K/V head dimension a multiple of 64 in [64,512]; query rows >=32; KV rows >=1024; compatible strides and batches. The captured environment table (external source: `../notes/done/b7nkkv7kc.txt:98`) says setting it to 0 selects TILE/VEC for comparison. These are captured documentation statements, not a current binary trace.

This distinction matters: `-fa off` disables attention functionality more broadly and is not an isolated MKL-route experiment. `GGML_SYCL_ENABLE_DNN`, `GGML_SYCL_FA_ONEDNN`, and `GGML_SYCL_ENABLE_MKL_FA` are separate documented controls (external source: `../notes/done/b7nkkv7kc.txt:74`). `GGML_SYCL_DNN=OFF` in a **build** also does not prove that the runtime MKL route is off. The note's warning against substituting `GGML_SYCL_MKL` or `MKL_FA_DISABLE` is consistent with the captured supported switch list.

**Needed to resolve:** the actual campaign arm definitions, exact executable and loaded libraries, complete environment/CLI, model checksum and KV types, and route diagnostics (`GGML_SYCL_MKL_FA_DEBUG` or profiling) for both arms. At least one paired rerun must enter the documented gate. A paper about FlashAttention cannot settle which local arm was labeled backwards.

### Ornith: residency is a plausible lever, not an established speedup

The local model note (external source: `../notes/done/ornith-a770-tuning-2026-09-26.md:8`) identifies **Ornith-1.5-35B-A3B**, architecture `qwen35moe`: 40 trunk blocks with 10 attention and 30 GDN blocks, plus a distinct MTP head; head dimension 256; 2 KV heads; 8 selected of 256 experts. It names a 21.71 GB Q4_K_M file and a 12.54 GB IQ2_M control. These are local descriptions; no GGUF checksum or header dump was authenticated here.

Crucially, the subsequent control (external source: `../notes/done/ornith-a770-tuning-2026-09-26.md:19`) did **not** find all-GPU IQ2_M faster:

| Model placement, depth 1024 | pp1 latency | pp2 latency | pp4 latency |
|---|---:|---:|---:|
| Q4_K_M, partial host | 59.5 ms | 145.0 ms | 191.7 ms |
| IQ2_M, all GPU | 102.5 ms | 175.7 ms | 268.3 ms |

That run changed quantization and placement together, so it neither isolates residency's benefit nor proves residency cannot help. It **does refute treating "fits in VRAM" as sufficient evidence of a gain**. Kernel speed, launch count, quality, workspace and KV capacity remain relevant. The note attributes multi-token cost to the then-current `mul_mat_id` dispatch loop; that implementation diagnosis is dated and must be checked against the candidate binary.

The same note (external source: `../notes/done/ornith-a770-tuning-2026-09-26.md:12`) identifies the September campaign as package `b10146.c83464b8d-2`, while the worktree was 2,104 commits ahead. Its old code result for ngram speculation, 31 versus 16.6 tok/s, is not a contradiction of a later chat/temperature-0.6 loss: workloads and builds differ. It warns that adaptive runs changed context and draft behavior simultaneously. Acceptance and nominal draft count alone do not predict throughput.

### Qwen4Exp is a local architecture label, not a demonstrated Qwen4 model identity

The local load record (external source: `../notes/done/flash-next-coder-on-fork-a770.md:11`) names `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` IQ1_M, two shards totaling 54.4 GiB, on build 12321 (`5b1eb7c34`) and xe. It discusses `src/models/qwen4exp.cpp` and an upstream-format MTP head. This establishes what the **note calls** the checkpoint and architecture; it does not externally authenticate that model repository or justify substituting a Qwen3/Qwen4 paper as its exact model card.

The rerun note (external source: `../notes/done/flash-next-coder-on-fork-a770.md:25`) explicitly used a different SYCL binary, build 12336, `GGML_SYCL_DNN=OFF`, after MTP fixes. It reports 13.1-13.9 tok/s without speculation versus 17.2-18.2 on code with fixed MTP. The earlier build's 14.3-14.6 baseline is 5-9% higher, and the note itself calls that gap **unpaired and unexplained**. Greedy output also varied between launches, so acceptance was not measured on identical generated text. This cannot isolate oneDNN, the fixes, or draft length as the cause of the cross-build difference.

### Driver, kernel and adapter comparisons are not interchangeable

The October kernel comparison note (external source: `../notes/done/a770-kernel-compiler-bench-command.md:46`) records substantial host load and changing runtime packages. It says valid same-build GCC-versus-AOCC comparison still needed another GCC boot. Its attribution of a 7-9% loss specifically to host load is itself stronger than the controls establish: host load is a confound, not a proven exclusive cause. These rows cannot establish xe-versus-i915 performance either.

The September second-queue probe (external source: `../notes/done/sycl-second-queue-overlap-a770.md:11`) was on **i915**, compute-runtime 26.35.39758, oneAPI 2026.1. It reports 53 ms overlapped versus 77 ms serial for a 512 MiB copy and compute kernel under the v1 adapter. The v2 arm had zero overlap and a blocking cross-queue barrier in that probe. That is relevant counterevidence to a guaranteed v2 win, but it is not an end-to-end v2 inference benchmark and does not predict a universal slowdown.

The later SYCL capability probe (external source: `../notes/done/a770-sycl-limits.md:11`) was on **xe**, a different runtime, and oneAPI 2026.1.1. Its 4 GiB allocation limit, relaxed larger allocations, and missing free-memory aspect are explicitly dated observations. The note says only allocation--not successful kernel access--was tested at 6 and 12 GiB. A general recommendation to allocate most of VRAM as one buffer exceeds that evidence.

## Consequences for the ranked action list

1. **High confidence / low complexity:** recover and retain per-arm provenance before applying claimed percentage gains; preserve model/build/runtime/CLI/environment together. Separate current production configuration from historical notes.
2. **High information value / low-to-moderate complexity:** pair MKL on/off with route logging and correctness checks. The correct environment variable is supported locally; which setting wins remains unresolved.
3. **Potentially high impact / moderate complexity / uncertain win:** test a fully resident candidate with quality and kernel-speed checks. The available low-bit control already demonstrates a possible slowdown.
4. **Moderate potential / moderate complexity:** retest MTP and ngram on the intended code/chat mix, measuring accepted tokens and complete request latency on one binary. Historical acceptance is not a throughput guarantee.
5. **Uncertain impact / moderate-to-high complexity:** adapter or kernel changes deserve controlled comparisons, not predicted gains transplanted from other cards or builds.

No production services, kernels, drivers, model files, or configuration were changed. No local benchmark was run. This evidence supplement does not resolve raw arm identity, current installed state, model authenticity, or quality/speed reproducibility.
