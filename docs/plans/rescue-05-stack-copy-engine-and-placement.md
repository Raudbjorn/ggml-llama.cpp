# RR05 - Copy-path safety, expert staging and MoE placement

**Kind:** stack validation and measurement-gated memory planning
**Status:** open evidence gaps; safe defaults retained
**Owners:** intel-stack-engineer, runtime-memory-engineer,
sycl-backend-engineer, a770-benchmarker
**Depends on:** none; supplies the safe-copy gate for RR01

## Evidence and current boundary

Recovered inputs already have canonical copies:
[BCS failure analysis](../research/software-stack/xe-kmd-bcs-copy-engine-2026-09-30.md),
[second-queue experiment](../research/sycl/sycl-prefetch-second-queue-2026-09-28.md),
[MoE paging research](../research/sycl/sycl-moe-expert-paging-research-2026-09-27.md),
and [stack pins](../research/software-stack/sycl-build-runtime-pins.md).
Archive paths and hashes are in the [recovery inventory](research-rescue-inventory.json).

`ggml/src/ggml-sycl/xe-kmd.cpp` defaults DG2/xe to copy-engine off.
The private-stream hook in `ggml-sycl.cpp` declines disabled-copy-engine and v2
configurations. Preserve both gates. The local read-only userptr retry patch
addresses the documented `EPERM` trigger; it does not prove every eviction
failure fixed. The BCS note explicitly leaves a Battlemage `EBUSY` trigger open.
Installed versions and loaded libraries must be probed anew before experiments.

The scheduler already has private queues, events, pinned mmap bounce storage,
device-change handling and teardown. Eligible fused single-token `MUL_MAT_ID`
graphs can replay; the old paging note's blanket exclusion and per-step
rerecord premise are obsolete. Generic multirow processing still reads routed
IDs on the host and waits. Measure that path before designing another cache.

## EARS requirements

- **RR05.1 (Event-driven):** WHEN a copy-path campaign begins, the campaign recorder shall capture the kernel driver, adapter, loaded runtime/compiler identities, copy policy, placement and allocation provenance.
- **RR05.2 (Unwanted behaviour):** IF the installed stack lacks evidence that the tested copy path is safe, THEN the campaign shall leave production copy-engine defaults unchanged.
- **RR05.3 (Ubiquitous):** The GPU campaign runner shall bound each workload with a timeout.
- **RR05.4 (Event-driven):** WHEN a workload finishes or times out, the campaign fault gate shall inspect failures naming either xe or i915 in either event/driver order.
- **RR05.5 (Event-driven):** WHEN expert staging is disabled, resized or moved to another device, the scheduler shall retire its outstanding consumers before releasing their storage.
- **RR05.6 (Unwanted behaviour):** IF a staging allocation cannot satisfy the requested slots, THEN the scheduler shall report the effective slot count or ordinary-copy fallback used by the workload.
- **RR05.7 (Event-driven):** WHEN an MoE locality trace is recorded, the trace collector shall associate each expert access with its layer, routed token group and resident-byte cost.
- **RR05.8 (Ubiquitous):** The paging experiment shall include device, pinned-host and promotion-scratch storage in its memory budget.
- **RR05.9 (Event-driven):** WHEN an expert mapping is promoted or evicted, the paging scheduler shall preserve the old mapping until its last consumer completes.
- **RR05.10 (Unwanted behaviour):** IF a candidate exceeds its preregistered fault, memory, latency or quality limits, THEN the campaign report shall reject production promotion.

## Work packages

1. **Stack provenance and reproduction.** Check the installed runtime's patch
   provenance and source against the canonical failure mechanism. Use bounded
   reproductions for file-backed mappings and pinned owned RAM. Distinguish
   kernel, allocation and copy failures; a clean log after a silent LR-mode
   stall is not success. Driver switches, sysfs tuning and runtime replacement
   are separate host operations, not prerequisites to recovering these plans.
2. **Existing prefetch lifecycle.** Cover enable/disable/count transitions,
   allocation pressure and slot reduction, incompatible buffers, multiple
   devices, Vulkan declining the hook, `--moe-cache` coexistence and large
   batched decode. Compare staged/ordinary output and actual queue/event paths.
   These are coverage gaps, not assertions that each path is broken.
3. **Placement baseline.** Compare mmap and `--load-mode none` under equal
   placement and memory constraints. Record host RAM cost and minimum device
   headroom over the workload, not just startup availability. Historical
   i915-to-xe comparisons do not establish a production-placement regression:
   the rescued record lacks an i915 measurement for that placement.
4. **Locality before paging.** Collect representative routed-expert traces and
   compare static/LRU/heat hit-rate curves at equal resident bytes. Re-estimate
   transfer/compute cost on the current boot. The note's 75% hits at 60%
   residency and 60% break-even were proposed or inferred from old timings;
   they are not current acceptance criteria. Stop if locality cannot overcome
   lookup, promotion, synchronization and reduced model/KV residency costs.
5. **Conditional prototype.** Only after the locality gate, design bounded
   host-USM/device paging with ordered pointer-table updates, promotion and
   eviction, allocation-failure cleanup, and fit-visible memory costs. Reuse
   existing expert-cache machinery before adding a policy. RR02 owns compute
   fallback and submission attribution; RR01 owns dense-weight staging.

## Parked stack hypotheses

The rescued software-stack surveys remain background in
`docs/research/software-stack/`. Cross-device Mesa/B70 numbers, generic cache
advice and older package versions are not A770 SYCL evidence. Refresh primary
sources and installed binaries before using any recommendation.

The [October 6-7 campaign](../research/sycl/a770-matrix-2026-10-07/FINAL-REPORT.md),
recovered after this plan was written, already exercised multiple CCS modes
and reports losses on its workloads. Read its
[later audit](../research/sycl/a770-report-review-2026-10-07/secondary-findings/matrix-runtime.md)
before scheduling a new experiment. Reopening needs a changed workload or
mechanism, with actual `ccs_mode`, DRM clients, runtime queue behavior and slice
allocation recorded. A listed engine does not prove concurrent compute or a
speedup. Keep topology changes
separate from copy-path A/B; do not bake a reboot or compositor shutdown into
routine tests. Persistent-cache changes likewise need a reproduced failure,
not the checkpoint note's one observed warmup crash.

## Verification and closure

Use the canonical standalone copy/compute probe before whole-model overlap
claims, then repeat the actual placement workload with sole GPU tenancy and
service restoration. Capture timeout/fault outcomes, completion evidence, queue
selection and output parity. Report same-boot paired intervals for timing and
separate instrumented memory runs. P02 supplies telemetry when implemented;
without valid memory provenance, leave headroom unclaimed.

Close each package independently with a reproducible command, source/build
identity, raw outputs, effective defaults and explicit exclusions. No new GPU,
stack or service experiment was performed during this document recovery.
