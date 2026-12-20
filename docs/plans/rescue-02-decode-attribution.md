# RR02 - Attribute remaining A770 decode costs

**Kind:** measurement-led backend investigation
**Depends on:** none; reuse Kmic P01 and P04 results when available
**Owners:** a770-benchmarker, sycl-backend-engineer, runtime-memory-engineer

## Provenance and current state

Recovered sources are indexed in [the rescue ledger](research-rescue-2026-10-09.md)
and `research-rescue-inventory.json`. Rescue-relative paths include
`strt/ggml-llama-plans/docs/research/ornith-a770-perf-research-2026-09-27.md`
and `ggml-llama.cpp-re-tom/docs/research/sycl-a770-round2-decode-candidates-2026-07-25.md`.
Use the corrected canonical [Ornith report](../research/sycl/ornith-a770-perf-research-2026-09-27.md),
[round2 candidates](../research/sycl/sycl-a770-round2-decode-candidates-2026-07-25.md),
[follow-up probes](../research/sycl/round2-decode-probes-2026-08-13.md), and
[occupancy results](../research/sycl/fa-occupancy-prereg-2026-07-25.md).

The Ornith report identifies Q4_K MMVQ cliffs at four and eight columns. Its
shared-tenancy probes are leads, not promotion evidence. The current
`reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols` still pairs rows at columns three
and four; `mul_mat_vec_q_reorder_ncols` includes a shared-weight path.
`mmid_counting_sort_rows` supplies the expert mapping for grouped work.
The corrected report says SG16 XMX gather was rejected on DG2: passing
operator probes exercised fallback GEMM, not that kernel.

Graph record-once/replay-many already exists. `ggml_sycl_graph_update_required`
detects changed properties; `ggml_backend_sycl_graph_compute` can then call
`exec_graph->update`, with exception fallback. Update topology compatibility
requires a separate audit; tensor-property comparison is not that proof.
`ggml_backend_sycl_cpy_tensor_async` exists but its backend interface slot is
NULL. None of these observations establishes a current timing improvement.

## EARS requirements

- **RR02.1 (Ubiquitous):** The RR02 campaign report shall identify the executed kernel or fallback for every measured operator shape.
- **RR02.2 (Ubiquitous):** The RR02 campaign report shall record graph direct, record, replay, update, and update-fallback counts for every graph experiment.
- **RR02.3 (Unwanted behaviour):** IF a measurement arm lacks dispatch evidence, THEN the RR02 campaign evaluator shall exclude that arm from promotion evidence.
- **RR02.4 (Event-driven):** WHEN a graph change violates an executable-update compatibility condition, the SYCL graph executor shall finalize a replacement graph instead of updating the existing executable.
- **RR02.5 (Unwanted behaviour):** IF executable-update compatibility cannot be established, THEN the SYCL graph executor shall finalize a replacement graph.
- **RR02.6 (Ubiquitous):** The RR02 timing evaluator shall compare candidate and baseline samples collected on the same driver boot.
- **RR02.7 (Optional feature):** WHERE a conditional queue experiment is enabled, the SYCL backend shall preserve dependency ordering across queue transitions.
- **RR02.8 (Unwanted behaviour):** IF a required correctness case fails, THEN the RR02 evaluator shall reject promotion of that candidate.
- **RR02.9 (Event-driven):** WHEN an RR02 investigation ends, the RR02 report shall assign each candidate a supported, rejected, or deferred disposition with its evidence.

## Phases and scope

1. Reproduce Q4_K columns 1 through 8, plus the first GEMM-routed shape and
   representative prefill. Include the reported rectangular and square
   projection shapes. Profile production model verification widths and
   placement; do not transfer the old absolute timings to xe.
2. Attribute the reproduced cliff to actual code before trying row pairing,
   shared-weight changes or a routing threshold. Vary one mechanism per arm.
   Include grouped `MUL_MAT_ID` with the production weight types and routed
   token counts; record fallback and matrix-capability decisions explicitly.
3. Audit graph update conditions against the installed SYCL implementation.
   Cover changed node counts, dependencies, operation parameters, kernel
   specializations, and scratch-buffer generations. Use existing graph
   profile counters; finalize safely when compatibility is unknown.
4. Only if current profiling identifies material submission overhead, cross
   immediate/batched submission with graph replay before designing queues.
   Measure their interaction; do not sum old speedups. Any queue design
   includes buffer lifetime, synchronization and error-unwind ownership.
5. Only if split copies remain material, inspect the unregistered async-copy
   helper and supported source/destination pairs. An implementation needs
   events and lifetime tests; removing a wait without its dependency is not
   an optimization.

Kmic [P04](kmic68-04-cycle-log.md) can supply cycle attribution; [P09](kmic68-09-padded-verify.md)
owns padded verification. RR02 does not implement padding or retune draft
width. Whole-row/page q8 scale planes and reusable activation quantization
remain parked until a current profile justifies them. Pointer plus shape is
not a valid activation cache key without mutation and lifetime tracking.

## Verification and stop conditions

- Before timing, register model hashes, build commits, driver/runtime/compiler,
  tested shapes, primary metric and protected latency/prefill cases. Use the
  existing paired harness and its promotion gate; do not relax it after runs.
- Run the CPU-vs-SYCL oracle and affected `test-backend-ops` operations.
  Shape-specific output tolerances must be fixed before candidate evaluation.
  Prove graph replay, update or fallback actually ran in the relevant case.
- Exercise graph topology changes, eager scratch growth and failed recording;
  stale executable pointers must never survive those transitions.
- Apply the [agent contract](../development/agents.md) GPU lock, timeout,
  tenancy and readable before/after fault-log gates. Service changes belong
  to the dispatcher. A clean xe log alone does not establish completion.
- Stop a performance branch if its baseline cliff or bottleneck does not
  reproduce, or if protected cases fail. Preserve a negative result.

July/August evidence and the September 27 probes used i915. The current xe
stack needs its own baseline; no concurrent-compute benefit is assumed.
Packed GQA, split-KV rewrites, ordinary q8 prefetch and global large-GRF stay
closed absent new evidence addressing their recorded failures. RR02 promises
attribution and safe dispositions, not a speedup or a new default.
