# RR03 - Align backend support with expert-routing semantics

**Kind:** backend correctness and supported-target validation
**Depends on:** none
**Owners:** sycl-backend-engineer, backend-parity-engineer, verification-runner

## Provenance and current state

Recovered sources are indexed in [the rescue ledger](research-rescue-2026-10-09.md)
and `research-rescue-inventory.json`. Rescue-relative paths include
`strt/ggml-llama-plans/docs/research/ngxson-branch-evaluation-2026-09-27.md`
and `strt/ggml-llama-plans/docs/research/ornith-a770-perf-research-2026-09-27.md`.
Use the canonical [ngxson evaluation](../research/sycl/ngxson-branch-evaluation-2026-09-27.md)
and corrected [Ornith report](../research/sycl/ornith-a770-perf-research-2026-09-27.md).

The SYCL support switch in `ggml-sycl.cpp` accepts TQ3_1S/TQ4_1S in its
combined `MUL_MAT`/`MUL_MAT_ID` case. The documented ID matvec abort and
absence of TQ cases in `mmvq.cpp` require a shape-specific support audit.
Ordinary matrix multiplication support is not proof of routed-expert support.

OpenVINO `translate_mul_mat_id` and `translate_add_id` explicitly document
that their Gather lowerings interpret -1 as the last expert/bias. The ggml
contract instead requires a zero result for the skipped MUL_MAT_ID slot and
an unchanged input for skipped ADD_ID. Historical end-to-end models did not
emit -1; their successful generation did not validate this contract.

Existing XMX gather target selection already avoids unsupported DG2 AOT
instantiations. This plan validates supported targets and fallbacks; it does
not restore rejected SG16 kernels or treat compilation as runtime evidence.

## EARS requirements

- **RR03.1 (Ubiquitous):** The SYCL support query shall reject each TQ3_1S or TQ4_1S MUL_MAT_ID shape without an implemented execution path.
- **RR03.2 (Ubiquitous):** The SYCL capability regression test shall compare advertised TQ support with dispatch availability for its enumerated shapes.
- **RR03.3 (Event-driven):** WHEN an OpenVINO MUL_MAT_ID input contains a skipped expert ID of -1, the OpenVINO lowering shall produce zero for that selected slot.
- **RR03.4 (Event-driven):** WHEN an OpenVINO ADD_ID input contains a skipped expert ID of -1, the OpenVINO lowering shall preserve that slot's input value.
- **RR03.5 (Unwanted behaviour):** IF an OpenVINO lowering cannot implement skipped-slot semantics for a supported shape, THEN the OpenVINO support policy shall reject that shape before execution.
- **RR03.6 (Ubiquitous):** The RR03 regression suite shall verify unchanged results for valid nonnegative expert IDs.
- **RR03.7 (Ubiquitous):** The RR03 validation report shall distinguish compile success from observed backend dispatch.
- **RR03.8 (Unwanted behaviour):** IF a target cannot execute a required validation case, THEN the RR03 report shall mark that case unverified.
- **RR03.9 (Event-driven):** WHEN backend support declarations change, the backend support documentation generator shall regenerate the affected tables from fresh support output.

## Phases and implementation boundary

1. Enumerate TQ matrix and routed-matrix shapes, source types and dispatch
   branches. Verify against current upstream and fork source before editing.
   Add a failing capability/dispatch regression case for each mismatch.
2. Prefer a narrow support rejection where no kernel exists. Preserve working
   ordinary MUL_MAT paths; adding a new TQ MoE kernel is a separately justified
   follow-up, not required to make the capability contract truthful.
3. Implement OpenVINO skipped-ID semantics for each advertised lowering,
   including packed MXFP4 when supported. Replace skipped indices with safe
   indices before Gather, then mask their results. Masking only after an
   invalid Gather is not an adequate trust-boundary design.
4. Where semantics cannot be implemented, reject the affected shape. A shape
   query cannot discover future tensor values, so it must not claim support
   on the assumption that the graph will never contain -1.
5. Check the relevant JIT/AOT configurations and target capability fallback.
   Reuse the existing target policy and build tests. Report unavailable
   target hardware explicitly; compile-only evidence is a separate result.

Primary source surfaces are `ggml/src/ggml-sycl/ggml-sycl.cpp`, `mmvq.cpp`,
and `ggml/src/ggml-openvino/openvino/op/{mul_mat_id,add_id}.cpp`, with the
OpenVINO support policy and existing backend-op tests. Test expected values
against the ggml CPU semantics, not the previous incorrect Gather output.

## Verification and stop conditions

- Cover mixed valid/skipped IDs, all skipped IDs, repeated IDs and ordinary
  nonnegative IDs. Test one-token and multi-token shapes and supported weight
  formats; verify both selected values and untouched/zeroed slots.
- Use `test-backend-ops` for MUL_MAT, MUL_MAT_ID and ADD_ID as applicable.
  Require evidence of the intended backend, and distinguish a legitimate
  scheduler fallback test from a backend-kernel correctness test.
- Validate invalid-ID handling against the public ggml precondition; do not
  silently broaden -1 semantics to arbitrary negative or out-of-range IDs.
- Check supported-target AOT configuration and link results separately from
  execution. Run the relevant oracle on the actual A770 configuration and
  record the runtime capability-selected path.
- Follow the [agent contract](../development/agents.md): permitted build
  directory and parallelism cap, bounded GPU commands under the shared lock,
  tenancy checks, and readable before/after fault logs. No service operations
  are delegated by this plan.
- Stop if a support rejection breaks valid ordinary MUL_MAT, or if a new
  lowering masks invalid accesses only after they occur. Retain fail-closed
  support until the missing case is implemented and tested.

Historical reports used i915 and older compiler/runtime versions. Record the
current driver and stack; this is semantic validation, not a cross-driver
performance comparison. Kernel speed, expert partitioning, removed backends
and new model routing features are outside scope. No claim of all-backend
parity follows from testing the enumerated SYCL and OpenVINO cases.
