# RR01 - Prefetch host-resident dense weights

**Kind:** gated scheduler/backend experiment
**Status:** design recovered; implementation and GPU verification outstanding
**Owners:** runtime-memory-engineer, sycl-backend-engineer; a770-benchmarker
**Depends on:** RR05 copy-path eligibility and lifecycle checks before GPU staging

## Evidence and current boundary

The unique rescued note is
`worktrees/pr-21067-dense-prefetch/docs/research/sycl-prefetch-dense-weights-2026-09-28.md`,
SHA-256 `35bb88f68346d4046be1a503360296b09aeff1cae78b47aee4504fd5ae13b149`.
It ends with verification pending. Its descriptions of new flags and tail clearing
are an unfinished design, not evidence that those changes exist in this tree.
See the [recovery ledger](research-rescue-2026-10-09.md) for the comparison revision.

The current `try_fire_prefetch` lambda in `ggml/src/ggml-backend.cpp`
selects host expert weights consumed by the first `MUL_MAT_ID` node, with at least
`2 * n_expert` routed IDs. The public setter remains
`ggml_backend_sched_set_prefetch_experts_slots`. The proposed dense flag, generic
setter, tail-check and statistics variables are absent. SYCL defines an async
tensor-copy helper but leaves the backend interface entry unregistered.

The recoverable opportunity is prefill that repeatedly copies dense host weights
to GPU-offloaded operations. Establish actual placement and dispatch first.
The note's under-32-row CPU-offload boundary excludes its decode case; this is
not a general decode acceleration claim. Its Ornith workload was predominantly
expert weights already covered by the experts path.

## Historical Phase 0 data

Installed build 12305 (`4e7400c3a`), IntelLLVM 2026.1.1, A770,
`llama-bench -p 2048 -n 0 -r 3 -fa 1`, production server stopped.
One launch per cell with three internal repetitions; driver and full placement
commands were not recorded in this note. These are historical observations only.

A = all GPU; B = first-half FFN weights on CPU with mmap; C = B with
`--load-mode none`; D = whole-layer half offload. Values are tokens/second.

| Model, ubatch | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.1-8B Q4_K_M, 512 | 825.1 | 553.5 | 573.6 | 524.8 |
| Llama-3.1-8B Q4_K_M, 2048 | 1090.1 | 942.4 | 974.8 | 928.1 |
| phi-4 Q4_K_M, 512 | 460.9 | 232.7 | 243.6 | 218.9 |
| phi-4 Q4_K_M, 2048 | 708.2 | 517.1 | 515.8 | 463.5 |

Host weights per ubatch were 1613.1/1980.8 MiB for Llama B/D and
3178.7/3976.4 MiB for phi-4 B/D. The A/B ratios motivated the experiment;
they do not isolate copy cost or bound a new implementation's speed. D also
pays activation/KV transfers and CPU work. The original 15% projected-gain
gate is a historical screening rule, not a demonstrated gain or current default.
An additional Qwen3.8-27B probe reported pp512 319.5 t/s with
`-fitt 1024 -fitc 131072`, but did not establish placement; exclude it from
prefetch attribution.

## EARS requirements

- **RR01.1 (Event-driven):** WHEN a dense-prefetch experiment starts, the benchmark harness shall record actual tensor placement and the consumer operations that trigger host-weight copies.
- **RR01.2 (Unwanted behaviour):** IF the backend declines a safe private copy stream, THEN the scheduler shall retain the ordinary copy path.
- **RR01.3 (Ubiquitous):** The prefetch scheduler shall restrict staging to inputs with a proven copy-tensor lifetime through their last consumer.
- **RR01.4 (Event-driven):** WHEN a staged source address or staging eligibility changes, the scheduler shall invalidate graph reuse before the affected split executes.
- **RR01.5 (Ubiquitous):** The staging allocator shall account for device slots, pinned bounce storage, and padding storage within an explicit experiment memory budget.
- **RR01.6 (State-driven):** WHILE a quantized tensor occupies a staging slot, the staging writer shall keep its backend-required padding bytes zero.
- **RR01.7 (Unwanted behaviour):** IF staging allocation or initialization fails, THEN the scheduler shall restore ordinary input pointers before executing the unstaged path.
- **RR01.8 (Event-driven):** WHEN a staging slot is reused, the copy queue shall wait for the previous consumer before overwriting its storage.
- **RR01.9 (Event-driven):** WHEN a staged split is submitted, the compute queue shall wait for that split's staging completion before reading the slot.
- **RR01.10 (Ubiquitous):** The experiment report shall distinguish staged weights, remaining blocking weight copies, other blocking copies, and host synchronization counts.

## Smallest implementation experiment

1. Reproduce A/B/C/D with explicit placement logs and isolated copy/compute
   evidence on the current boot. Preregister an achievable benefit gate and
   memory ceiling; stop if copies are not a material removable cost.
2. Reuse slots, events, bounce storage, lookahead and pointer restoration from
   the [expert-prefetch path](../research/sycl/sycl-prefetch-second-queue-2026-09-28.md).
   Extend selection to eligible dense consumers anywhere in a split, initially
   staging at most its largest eligible input. Audit each supported operation;
   the old proposal's "any other op" is not a sufficient capability check.
3. Initially exclude inputs shared by multiple splits. A later relaxation
   needs a last-consumer lifetime proof, not just identical tensor metadata.
4. Invalidate splits that use a slot now or used one previously.
   `ggml_sycl_graph_update_required` returns early for a matching graph UID;
   pointer comparison alone cannot protect reused split graphs. Resetting the
   slot cursor per compute may help replay but is not the correctness mechanism.
5. Key sizing to split-graph generation, separately from graph invalidations.
   Evaluate asynchronous tail-only zeroing against current whole-slot clearing
   after smaller tensors. Preserve the backend's allocation size and alignment.
6. Keep the prototype opt-in. If it survives, review the proposed
   `--prefetch-weights-slots` and generic setter across `common/`,
   `llama_context_params`, scheduler headers and `llama-bench`. Preserve existing
   experts-only behavior; define combined kinds/counts before exposing the API.

## Verification and stop conditions

Cover alternating large/small quantized tensors with non-512-aligned widths,
tail readback, multiple consumers, replay with changed addresses, enable/disable
between launches, allocation failure, teardown and device change. Check ordinary
and staged results against the same reference, including repeated graph reuse.
Exercise unsupported backends through the ordinary path.

Only after correctness, run paired A/B prefill and decode controls at ubatches
around the offload boundary and at 512/2048, using actual fit-limited placement.
Include peak device/pinned memory and remaining copies; P02 can supply memory
instrumentation. Follow RR05 and the GPU discipline in `AGENTS.md`. Retain the
ordinary path if benefit disappears with staging memory charged to placement.
No copy-engine default change or new backend interface is justified by this plan.
