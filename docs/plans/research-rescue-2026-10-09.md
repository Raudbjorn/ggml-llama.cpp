# Research rescue: retained work and disposition - 2026-10-09

The relevant rescued work is consolidated into six plans and three targeted
Kmic amendments. Existing corrected research remains canonical. This recovery
compares the archive with repository revision `77bd2604c`; it does not execute
the plans or establish new hardware, quality or performance results.

Follow-up: the [October 10 Hindsight recovery](../research/hindsight-recovery-2026-10-10.md)
adds sources outside this rescue archive, including later multi-CCS and MKL
evidence. Read that recovery before relying on this ledger's historical gaps.

## Archive integrity and coverage

Source: `/mnt/mrgr/research-rescue/`. Every one of the 2,652 entries in its
`manifest.json` was independently rehashed against the copied file, with zero
mismatches. Its manifest records 16 files recovered from git and no missing
entries. That verifies this rescue against its manifest, not completeness of
the original checkouts or authenticity of their measurements.

The directory contains 281 Markdown files representing 92 distinct contents.
At the comparison revision, 51 contents already matched a repository document
byte for byte. The [inventory](research-rescue-inventory.json) records all 92
hashes, all 281 archive paths, canonical counterparts and recovery destinations.
It also records the manifest hash so provenance can be checked later.

Most remaining variants are older Kmic drafts, documentation relocations or
versions missing later corrections. The only missing substantive research
narrative by subject was the dense-weight-prefetch design. RR01 preserves its
measurements, unfinished design and safety constraints with explicit caveats.
The archive also includes JSON/JSONL, logs, CSV/TSV, model templates, a copy
probe and a runtime patch. Those supporting files remain in the rescue or
existing research corpus; they are not duplicated into the plans directory.
The archive README, checkout inventory and old agent definition are provenance
or tooling material, not new implementation plans.

## Retained work

| Destination | Recovered work | Decision gate |
| --- | --- | --- |
| [RR01](rescue-01-dense-weight-prefetch.md) | Dense prefill copy attribution, slot/bounce design, multi-use guard, graph UID invalidation, quantized padding, budget and statistics | Current placement benefit and safe-copy eligibility before implementation |
| [RR02](rescue-02-decode-attribution.md) | Q4_K n=4/n=8 cliffs, grouped routed-expert fallback, executable-update compatibility, conditional queue/async-copy work | Current dispatch and bottleneck evidence; same-boot paired controls |
| [RR03](rescue-03-backend-capability-gaps.md) | Advertised TQ routed-matrix support, OpenVINO -1 semantics, JIT/AOT target coverage | Truthful support predicates and executed-path oracle evidence |
| [RR04](rescue-04-quality-and-capacity.md) | Architecture/context quality matrix, effective per-layer KV types, InnerQ finalized consumer proof, applicable historical skips | Preserve thresholds; separate quality, capacity and speed claims |
| [RR05](rescue-05-stack-copy-engine-and-placement.md) | Copy-runtime provenance, prefetch lifecycle, mmap/pinned placement, expert locality and bounded paging, multi-CCS hypotheses | Safe defaults, current traces and full allocation costs |
| [RR06](rescue-06-speculative-validation.md) | Partial/quantized/device checkpoint matrix, growth/failure recovery, reservation residual, long-context MTP attention, chained-head evidence | Reproduce residuals and pin model contracts before repair |
| [P09](kmic68-09-padded-verify.md) | Padding exclusion from draft KV/recurrent/deferred state and hidden-state injection; original feature-row mapping | Drafter-specific coverage or all-or-none unpadded fallback |
| [P10](kmic68-10-pcum-draft-width.md) | Correct the chained MTP host-loop observation | Keep chained mode outside P10; selection occurs after chain compute |
| [P11](kmic68-11-fp32-vkq-fold.md) | TILE half2 precision remains independent of the global F16 build flag | Separate experiment with both flag values; do not expand P11 |

## Already present or superseded

These subjects remain useful history; restoring them as unimplemented work
would lose source-verified progress or later corrections.

| Subject | Current disposition and retained reference |
| --- | --- |
| FA occupancy governor and Llama coverage | Landed; retain the [preregistration and closure](../research/sycl/fa-occupancy-prereg-2026-07-25.md). Reopening packed GQA requires evidence addressing its measured loss even after grid repair. |
| q8 quants-first and MKL consumer | Shipped layout and consumer fix; whole-row scale planes remain a separate parked idea in RR02. |
| Qwen asymmetric K and per-cache adaptive mode | Current policy includes Qwen-family protection and per-cache selection. RR04 validates effective behavior rather than reimplementing it. |
| Graph/FA capture crash and per-step rerecording | [Crash fix](../research/sycl/p6.6b-graph-profile-crash-fix-2026-08-15.md), replay lifetimes and eligible MoE capture landed. RR02/RR05 cover remaining compatibility, multirow synchronization and locality questions. |
| Second-queue expert prefetch | Implemented; [existing report](../research/sycl/sycl-prefetch-second-queue-2026-09-28.md) leaves lifecycle/placement cases open. Dense prefetch remains separate. |
| Ngxson skip-ID and batch-helper ports | Ports landed; the [evaluation](../research/sycl/ngxson-branch-evaluation-2026-09-27.md) still motivates OpenVINO parity coverage. No wholesale branch replay. |
| XMX gather build policy | AUTO/ON/OFF policy, mixed images and fallbacks exist. [Supported-target linking/execution](../research/sycl-xmx-gather-dg2-aot-2026-09-28.md) remains distinct from A770 fallback success. |
| FA large-GRF | Per-kernel/tile-only knob exists. The [report](../research/sycl/sycl-fa-large-grf-2026-09-30.md) leaves its AOT combination and f16/turbo timing unverified; use the existing knob and RR03/RR04 gates if that claim is pursued. |
| oneDNN SDPA | Capability/routing-gated path exists; old C11 is not a new port request. |
| InnerQ calibration | Producer exists; finalized real-model consumption and useful nonidentity effects remain RR04 evidence gaps. |
| Turbo4 dense capacity | Existing [dense low-GQA GO](../research/turbo/p4.5a-turbo4-capacity-reopen-2026-08-13.md); no universal MoE or throughput conclusion. |
| Checkpoint guard and MTP setup | Growth/device-identity checks, borrowed tables, preflight and catch-up reservation exist. RR06 retains failure, partial-state and residual-allocation coverage. |

The old Ornith variant omits the correction that successful DG2 probes used
fallback GEMM, not SG16 XMX gather. The SDK-trim P5 variant omits the f16
speculative-exactness retraction. Keep the corrected
[Ornith](../research/sycl/ornith-a770-perf-research-2026-09-27.md) and
[P5](../research/sycl/sycl-a770-p5-performance-campaign-2026-07-19.md) reports:
neither f16 nor q8 guarantees identical speculative free-prose token hashes.

Older Kmic drafts must not overwrite PR99's source pin, calibrated P100/A770
separation, memory-only arm, P03 proxy qualification, attempted-cycle stream,
P07 expectation formula, explicit ubatch caps or P12's bounded claim. The
three amendments above recover narrow useful details without undoing those fixes.

## Parked and rejected avenues

| Subject | Required change before reopening |
| --- | --- |
| q8 packed GQA, split-KV, quants-first plus TILE, ordinary q8 prefetch | A new profile or mechanism that addresses recorded occupancy, combine, scratch or traffic costs; see [round2 results](../research/sycl/sycl-a770-round2-report-2026-07-26.md). |
| Global/VEC large-GRF, alternate MMVQ geometry, direct-upload and dense-proxy MoE reorder | A changed compiler/hardware condition or workload-specific bottleneck, not the original rejected generalization. |
| Whole-row/page q8 scale planes | Current memory-access evidence and a complete writer/reader/repack/serialization contract; block-local quants-first is not that design. |
| Reusable activation quantization | Material remaining cost plus mutation/lifetime tracking; pointer and shape alone are insufficient. |
| Sparse V, TriAttention, canonical QJL | RR04's numerical, workload and codec/ABI reopening gates; retain the [advanced-ideas audit](../research/turbo/p4.6-canonical-advanced-ideas-2026-07-11.md). |
| Vision MTP branch | A usable pinned change, actual multimodal demand and restored allocation-test coverage; the rescued revision disabled `test-batch-alloc`. |
| Remote WebRTC/connect | A concrete use case and source-built connector replacing the old PoC/prebuilt-binary assumptions in the ngxson evaluation. |
| Persistent/megakernel approaches | Measured remaining launch cost and a feasible lifetime/resource design; old speculative estimates do not justify implementation. |
| Driver/cache/package recommendations in stack surveys | Current primary-source and loaded-stack verification, A770-specific evidence and an isolated reproduction; no automatic driver switch, cache disable or copy-engine override. |

## Execution and evidence rules

RR02-RR06 can start independently. RR01 profiling can proceed while RR05
checks safe copy eligibility; staging must wait for that gate. The Kmic
instrumentation plans remain reusable inputs, not automatic prerequisites.
Use the [project agent contract](../development/agents.md) for delegation and
the [shared verification floor](README.md) for affected code.

July/August and the identified September i915 measurements are historical.
The unique dense-prefetch note does not name its driver; do not infer it from
the date. All new timing comparisons require the same current boot, driver,
compiler/runtime, placement and model. Record executed dispatch, effective KV
policy, sole tenancy, timeout and readable before/after fault checks. Keep
instrumented memory runs separate from timing. An xe stall can be silent.

Recovery verification covers archive hashes, source comparisons, local links,
ASCII and requirement identifiers. No build, GPU run, new quality campaign,
upstream refresh, service operation or host-stack change was performed.
Raw historical artifacts have not been independently rerun. These plans do
not certify the rescued measurements or authorize changing production defaults.
