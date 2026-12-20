# RR06 - Speculative state, reservation and long-context validation

**Kind:** correctness and failure-recovery validation
**Status:** open coverage and reproduction work
**Owners:** model-spec-engineer, runtime-memory-engineer,
verification-runner; a770-benchmarker for performance only
**Depends on:** none; reuse P02/P04 instrumentation when available

## Evidence and current boundary

Canonical sources are the recovered
[Qwen4Exp MTP correctness report](../research/speculative/qwen4exp-mtp-correctness-2026-10-04.md)
and [checkpoint A/B report](../research/speculative/sycl-a770-spec-checkpoint-on-device-ab-2026-10-04.md).
The [inventory](research-rescue-inventory.json) preserves archive provenance.

`common/speculative.cpp` already reevaluates checkpoint growth and matches fit
margins by device identity. `src/llama-context.cpp` groups copies by buffer type;
the guard remains conservative when comparing aggregate growth against each
device. The free-memory check is not a reservation, and replacing old checkpoint
storage before allocating the new buffer does not provide allocation-failure
recovery. Establish a bounded recovery contract before promising fallback.

Hidden-state preflight, borrowed MTP tables and zero-output catch-up reservation
already exist. The correctness report still records an 8192-byte reservation
shortfall for one shape due to non-monotonic best-fit allocation. Its present
reproducibility is unknown; adding a fixed 8192-byte allowance is not a solution.

`src/models/qwen4exp.cpp` uses ordinary dense attention in its MTP head, while
the trunk has indexer selection and sparse attention. The checkpoint report
identifies a reference divergence above `indexer_top_k + compress_ratio - 1`
(2051 for its recorded model). This is a parity investigation, not proof that
the current head is wrong for every model or reference revision.

## EARS requirements

- **RR06.1 (Event-driven):** WHEN checkpoint growth is evaluated, the checkpoint guard shall account for the allocations charged to each participating device.
- **RR06.2 (Unwanted behaviour):** IF a checkpoint allocation fails after the capacity check, THEN the speculative coordinator shall take a documented recovery or request-failure path before consuming incomplete checkpoint state.
- **RR06.3 (Ubiquitous):** The checkpoint parity test shall verify the restored continuation against an unstaged reference with the same initial state and sampling inputs.
- **RR06.4 (Event-driven):** WHEN a speculative chain fails during allocation or compute, the speculative coordinator shall invalidate partially produced chain outputs before continuing or reporting failure.
- **RR06.5 (Event-driven):** WHEN a reservation test executes a live graph, the test recorder shall report reserved and required storage by buffer type and graph shape.
- **RR06.6 (Unwanted behaviour):** IF a live graph exceeds its reserved storage, THEN the reservation test shall fail with the allocation trace needed to reproduce the excess.
- **RR06.7 (Event-driven):** WHEN MTP attention parity is evaluated, the test recorder shall pin the reference model implementation and attention-selection contract.
- **RR06.8 (Ubiquitous):** The MTP boundary test shall include contexts below, at and above the model-derived indexer transition.
- **RR06.9 (Ubiquitous):** The speculative benchmark report shall preserve all preregistered launches and identify any post-hoc subset separately.
- **RR06.10 (Unwanted behaviour):** IF a checkpoint test does not execute the requested checkpoint mode, THEN the test shall reject the run as coverage for that mode.

## Work packages and scope

1. **Checkpoint matrix.** Exercise host/device checkpoint storage, f16 and
   quantized KV, full-state and `PARTIAL_ONLY`, growing partial-state models,
   multiple slots, target/draft on distinct devices and eager/graph replay.
   Include isolation of `PARTIAL_ONLY | ON_DEVICE`: full-state byte equality
   does not prove partial quantized restoration. Log actual checkpoint flag
   sites and allocation changes; a draft mode name is not execution evidence.
2. **Allocation races and failure.** Inject failure after free-memory queries,
   during buffer replacement, and after partial chain work. Choose whether
   keeping a previous checkpoint, host fallback or clean request failure is
   feasible within bounded memory. Test cleanup, state validity and the next
   request. Do not promise seamless fallback before this contract is designed.
3. **Reservation residual.** Vary cache-mask dimensions, catch-up output counts,
   pooled embeddings, ubatch widths and chained-head shapes. Compare worst-case
   reservations with live allocator traces. Fix reproduced lifetime/placement
   assumptions and add that reproducer; retire the old shortfall if absent.
4. **MTP attention contract.** Pin and read the applicable reference, derive its
   indexer boundary from model metadata, and compare intermediate head features,
   logits and acceptance around that boundary. Separate shared-weight/head
   differences from attention selection. Port a semantic change only after the
   intended model contract and quality effect are established.
5. **Performance after correctness.** Use `scripts/perf/bench_spec.py` with
   fixed prompts, sampling settings, placement and seed reporting. The rescued
   preplanned paired interval included zero; matched-output post-hoc subsets
   do not establish an unconditional speedup. Preserve numerical differences
   and investigate unstable greedy output rather than silently filtering it.

## Verification and closure

Start with `test-qwen4exp-mtp` default and `--q8-kv` plus
`scripts.test_bench_spec`, following the [shared gates](README.md).
Add focused reproductions in the existing model/state tests for the selected
package. Preflight rejection alone does not cover allocation/compute failure.
Record exact flags, executed branches, state/logit comparisons, memory traces,
failure outcomes and restart behavior; mark unavailable models/devices as gaps.

Timing requires the same current driver/boot and isolated GPU discipline.
Measure memory in separate instrumented launches; one final free-memory sample
does not prove safe growth. End-to-end chained-head acceptance and quality need
their own model runs. A passing synthetic checkpoint test cannot supply them.

The Kmic P06/P07 acceptance algorithms and P09 padding policy remain separate
plans. RR06 supplies state and model evidence without making those features
prerequisites. No new checkpoint, MTP, memory or performance result is claimed
by this recovery.
