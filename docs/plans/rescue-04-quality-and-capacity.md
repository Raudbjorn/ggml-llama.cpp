# RR04 - Close applicable KV quality and capacity evidence gaps

**Kind:** quality/capacity validation and conditional research ledger
**Depends on:** none; reuse Kmic P02 memory observations when available
**Owners:** turboquant-engineer, a770-benchmarker, verification-runner

## Provenance and current state

Recovered sources are indexed in [the rescue ledger](research-rescue-2026-10-09.md)
and `research-rescue-inventory.json`. Rescue-relative paths under
`ggml-llama.cpp-re-tom/docs/research/` include
`2026-07-09-a770-skipped-cases-ledger.md`,
`p4.5a-turbo4-capacity-reopen-2026-08-13.md`, and
`p4.6-canonical-advanced-ideas-2026-07-11.md`.
Use the canonical [skip ledger](../research/sycl/2026-07-09-a770-skipped-cases-ledger.md),
[turbo4 capacity result](../research/turbo/p4.5a-turbo4-capacity-reopen-2026-08-13.md),
[advanced-idea audit](../research/turbo/p4.6-canonical-advanced-ideas-2026-07-11.md),
and [turbo3 quality gate](../research/turbo/turbo3-quality-gate-llama31-8b-2026-09.md).

Turbo4 already passed the recorded dense low-GQA capacity campaign. That
does not imply a universal throughput benefit or MoE quality result.
The recorded Llama-3.1 turbo3 result exceeded the 5% PPL threshold at +5.11%;
the response was to preserve the threshold and defaults, not redefine PASS.

`llama_kv_cache_auto_asymmetric_turbo_k` now covers Qwen-family models as
well as high GQA. `llama_kv_cache_adaptive_mode` selects per-cache policy;
those fixes are implemented and are not new RR04 tasks. Effective K/V types
can differ from CLI requests and can differ by layer.
The InnerQ capture path in `llama-context.cpp` computes a profile and calls
`turbo_innerq_publish_scale_inv`. Historical debt concerns observed finalized
consumer use, not an absent producer. Runtime-state unit tests alone do not
prove that an applicable real model consumes the published tensor.

## EARS requirements

- **RR04.1 (Ubiquitous):** The RR04 quality report shall record effective K and V types for every tested layer.
- **RR04.2 (Ubiquitous):** The RR04 quality evaluator shall apply the existing versioned quality thresholds without adjusting them to observed results.
- **RR04.3 (Unwanted behaviour):** IF a required PPL result is nonfinite, THEN the RR04 quality evaluator shall fail that configuration.
- **RR04.4 (Ubiquitous):** The RR04 capacity evaluator shall compare completed workloads with identical model, context and placement controls.
- **RR04.5 (Event-driven):** WHEN an InnerQ end-to-end case is reported as covered, the RR04 report shall include evidence of finalized scale-tensor consumption.
- **RR04.6 (Unwanted behaviour):** IF KV policy makes InnerQ inapplicable, THEN the RR04 report shall mark that case inapplicable rather than passed.
- **RR04.7 (Ubiquitous):** The RR04 report shall separate measured quality, measured capacity, and measured throughput conclusions.
- **RR04.8 (Event-driven):** WHEN a parked research proposal is reconsidered, the RR04 ledger shall record evidence satisfying each named reopening condition before assigning implementation work.
- **RR04.9 (Unwanted behaviour):** IF a required corpus, model or hardware case is unavailable, THEN the RR04 report shall retain that case as unverified.

## Phases and scope

1. Reconcile historical skips with current source and retained artifacts.
   Select cases needed by a present codec/policy change or an explicitly
   broadened support claim; do not rerun the entire archive without a reason.
   Pin model/corpus hashes, context, chunk counts, seeds, build and policy.
2. Use dense low-GQA and Qwen-family controls to distinguish requested from
   effective precision. Include a MoE claim only with its own applicable
   evidence. Preserve canonical versus quants-first q8 controls where used.
3. For a changed policy or codec, run the existing strict quality gate and
   applicable full-corpus/deep-context validation. Compare matched protocols;
   eight chunks at context 512 do not establish full-corpus long-context PPL.
4. Validate capacity through successful allocation and completion at the
   specified context, with placement and fit decisions recorded. Derive
   analytic bytes separately; observed free memory is not a capacity proof.
   Reuse [P02](kmic68-02-min-free-memory.md) instrumentation where available.
5. For InnerQ, choose an applicable non-Qwen turbo-K control and observe
   publication, finalized consumer attachment, reset, abort and freeze paths.
   Compare disabled/enabled quality with the existing state-machine and WHT
   oracle coverage. Identity-like scales do not establish a useful benefit.
6. Preserve the distinction between generic `LLAMA_TEST_FA256` coverage and
   passing turbo D256 probes. Exercise only cases required by the supported
   claim, with the documented hang precautions and bounded execution.

## Parked ideas and reopening conditions

| Idea | Evidence required before implementation |
| --- | --- |
| Sparse V | A bound valid for online softmax, an adversarial late-maximum CPU oracle, a measured V-dequant bottleneck and a preregistered quality gate. |
| TriAttention | A real fixed-budget long-reasoning workload, model calibration, a full-attention baseline and a separate token-eviction/lifecycle design. |
| Canonical QJL | An explicit fidelity goal, pinned reference, estimator and residual-layout specification, and measured Arc traffic/capacity costs. |
| Boundary/asymmetric policy changes | Architecture-diverse quality/capacity evidence with effective per-layer types; the existing policies are already shipped. |

Active turbo4 is not canonical QJL. Do not use historical naming as evidence
that its Gaussian projection/residual estimator exists. Sparse-V interim
weights are not final normalized attention weights. No parked item is an
implicit authorization to add a kernel, format, eviction policy or default.

## Verification and stop conditions

Use existing strict quality/capacity harnesses and applicable oracle opt-ins;
record exact environment gates and prove the selected path ran. Missing rows,
skips, timeouts and nonfinite results cannot become passes. Keep raw outputs
and a dated report naming every excluded case and its reason.

Historical July/August and September 5 runs used i915. Rebaseline throughput
on the current driver boot with sole tenancy, matched placement and the same
compiler/runtime. Apply the [agent contract](../development/agents.md) lock,
timeout and readable before/after fault-log gates; agents do not stop services.
Shared-tenancy quality observations do not establish timing improvements.

Stop promotion after a failed quality/capacity gate or missing consumer proof.
Do not relax thresholds, bypass protective Qwen policy as a production fix,
or turn a capacity result into a general speed claim. RR04 does not change
codec ABI, calibration algorithms, layer defaults or speculative sampling.
