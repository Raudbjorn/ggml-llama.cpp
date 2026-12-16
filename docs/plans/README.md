# Repository plans

This directory contains the Kmic-68 plans, the
[research recovery](research-rescue-2026-10-09.md) and the separate
[Adaptive KV adoption plan](raymond-adaptive-kv-adoption.md). Check the
linked evidence for implementation and validation status.

## Recovered research plans

Recovered on 2026-10-09 from `/mnt/mrgr/research-rescue/`, checked against
`77bd2604c`. The [ledger](research-rescue-2026-10-09.md) records retained,
completed, superseded and parked work; the
[inventory](research-rescue-inventory.json) records source paths and SHA-256s.

| Plan | Focus | Prerequisite |
| --- | --- | --- |
| [RR01](rescue-01-dense-weight-prefetch.md) | Dense host-weight prefetch, lifetime and replay safety | RR05 safe-copy and lifecycle gates before staging experiments |
| [RR02](rescue-02-decode-attribution.md) | Q4_K cliffs, grouped fallback, graph update and submission attribution | Current dispatch/profile evidence before optimization |
| [RR03](rescue-03-backend-capability-gaps.md) | SYCL TQ support, OpenVINO skipped IDs, supported-target validation | Enumerate actual support/dispatch mismatches |
| [RR04](rescue-04-quality-and-capacity.md) | Effective KV policy, quality/capacity and InnerQ consumer proof | Applicable model/corpus and unchanged acceptance gates |
| [RR05](rescue-05-stack-copy-engine-and-placement.md) | Copy-path safety, expert staging lifecycle, MoE locality | Current stack and placement provenance |
| [RR06](rescue-06-speculative-validation.md) | Checkpoint failure recovery, MTP parity and reservation evidence | Reproduce each claimed gap before fixing it |

RR02-RR06 can begin independently. RR01 can begin placement attribution while
RR05 checks the safe-copy path. Kmic P01-P04 instrumentation can be reused when
available; it is not a blanket hard dependency for the recovered plans.
The shared verification discipline below applies to both sets, with focused
tests selected for each change. Historical measurements are not current gates.

## Kmic-68 findings and provenance

Source of findings: `Kmic-68/llama.cpp`, branch `p100-optimizations` at tip
`ae35056eba07a52dc85c91b035170013d5e46220`, compared at merge base
`f46bc30cb6a7f68a67e34a00061e20a4ad1eff43`. The twelve plans select findings
and excerpts from that pinned tip; the merge base is only the comparison point.
This source pin applies to the twelve Kmic plans' provenance below.
CUDA/Pascal-SASS-only work (`fattn-gemm`, `gemm-fold`,
`fattn-q4p`, `mmvq`, and `gdn-chunked`) remains out of scope.

Each included finding belongs to exactly one plan. Thresholds and defaults from
the P100 source are evidence, not A770 defaults; each A770 value must be derived
and recorded by the plan that consumes it.

Execution outcome: [2026-10-11 campaign ledger](../research/kmic68-campaign-outcomes-2026-10-11.md) records all twelve dispositions, final verification, retained evidence and unresolved prerequisites.

## EARS contract

Requirements use the five forms from Mavin et al., *Easy Approach to
Requirements Syntax (EARS)*:

- Ubiquitous: `The <system> shall <response>.`
- Event-driven: `WHEN <trigger>, the <system> shall <response>.`
- Unwanted behaviour: `IF <trigger>, THEN the <system> shall <response>.`
- State-driven: `WHILE <state>, the <system> shall <response>.`
- Optional feature: `WHERE <feature included>, the <system> shall <response>.`

Angle brackets above are template notation only. A final requirement shall use
a stable `RNN.M` identifier for Kmic plans or `RRNN.M` for recovered plans,
exactly one of the five structures, one concrete
repository component, and one testable response. Final requirement text shall
not contain template placeholders. Implementation rationale, scope notes,
measurement gates, and rollback policy belong outside the requirement sentence.

## Kmic plan inventory

| Plan | Title | Kind | Hard dependency | Evidence input |
| --- | --- | --- | --- | --- |
| P01 | [Bench token count at depth](kmic68-01-bench-token-count.md) | measurement methodology | none | none |
| P02 | [Minimum free memory over a run](kmic68-02-min-free-memory.md) | measurement methodology | none | none |
| P03 | [Memory-path timing proxy](kmic68-03-memory-only-floor.md) | experimental methodology | none | none |
| P04 | [Speculative cycle log and phase profile](kmic68-04-cycle-log.md) | instrumentation | none | none |
| P05 | [Guarded CPU sampler top-k prefilter](kmic68-05-topk-prefilter.md) | common-layer feature | none | none |
| P06 | [Distribution-recording speculative acceptance](kmic68-06-speculative-sampling.md) | common-layer feature | P04 | P04 cycle dataset |
| P07 | [Block verification](kmic68-07-block-verify.md) | common-layer feature | P06 | P06 distributions |
| P08 | [Draft-context ubatch cap](kmic68-08-draft-ubatch-cap.md) | common-layer feature | none | none |
| P09 | [Fixed-width padded verification](kmic68-09-padded-verify.md) | common-layer feature | none | none |
| P10 | [Cumulative-probability draft-width clamp](kmic68-10-pcum-draft-width.md) | common-layer feature | P04 | P01 re-baseline |
| P11 | [Per-tile fp32 fold for F16 FA output](kmic68-11-fp32-vkq-fold.md) | SYCL backend feature | P03 | P03 proxy report |
| P12 | [Prefix-length causal-mask representation](kmic68-12-non-materialised-mask.md) | core/backend feature | P08 | P08 effective draft width |

P01, P02, P03, P04, P05, P08, and P09 are independently executable. P01 is an
evidence dependency for P10 rather than an implementation dependency.

## Dependency graph

Hard implementation dependencies:

```text
P04 -> P06 -> P07
  +-----> P10
P03 -> P11
P08 -> P12
```

Evidence dependency:

```text
P01 -- re-baselined long-depth results --> P10
```

P02 supplies shared measurement discipline but is not a hard dependency. P05
and P09 are independent; P09 is deliberately not coupled to P10. The graph is
acyclic.

## Recommended execution order

1. Run P01, P02, P03, P04, P05, P08, and P09 independently or in parallel.
2. After P04, run P06. P10 needs P04, the P01 re-baseline and resolution of
   the [position-zero calibration blocker](../research/kmic68-a770-pcum-ramp.md).
   After P03, run P11. After P08, run P12.
3. After P06, run P07.

The order controls prerequisites, not ownership: every plan remains an
independently executable document once its named dependencies are complete.

## Shared verification and A770 regression floor

- Before and after a plan that changes `common/` speculative or sampling
  behavior, run these exact gates plus the plan's focused test:
  `timeout 240 ./build-sycl/bin/test-qwen4exp-mtp`,
  `timeout 240 ./build-sycl/bin/test-qwen4exp-mtp --q8-kv`, and
  `timeout 240 python3 -m unittest scripts.test_bench_spec`.
- Before and after P11 or P12 backend work, run
  `timeout 180 ./build-sycl/bin/test-sycl-turbo-correctness`. Run the Turbo FA
  path only with the exact opt-in
  `LLAMA_TEST_TURBO_FA=1 timeout 180 ./build-sycl/bin/test-sycl-turbo-correctness`
  and its documented hang precautions. Use
  `ctest --test-dir build-sycl -L sycl --timeout 180 -V` when the full SYCL
  label is applicable.
- P05, P06, and P07 require seeded output-distribution parity against their
  disabled or predecessor path, not only a passing build.
- Every timing run follows the mandatory GPU discipline in `AGENTS.md`: stop
  the service, verify sole tenancy on `/dev/dri/renderD128`, wrap the workload
  in `timeout`, restart the service afterward, and apply the two-driver fault
  gate. A clean `dmesg` is not proof of health on `xe`.
- Every recorded A770 result names the kernel driver, complete command, build,
  model, repetition count, and observed output. A plan may not copy a P100
  threshold as an A770 default.

## Parallel implementation contract

Start from `2f623c6607c078d1069dac23e9d8af9cb146e771` on
`codex/kmic68-integration`, with at most three agents in exclusively owned
worktrees. The coordinator integrates logical changes serially. All dependency
and acceptance gates remain mandatory; blocked/rejected work is recorded.

- P04 owns proposal identity. P06 attaches single-use distributions. P10 trims
  finalized tokens/distributions together, preserving attempted diagnostics.
  P06 sampled tokens remain distinct from P10 top-1 confidence.
- Integrate P09 before P12. Padded microbatches use materialized masks.
- Preserve stable public batch/context and backend-vtable layouts, using
  internal/opaque state and additive experimental entry points.
- Complete or record P11's outcome before integrating P12 VEC changes; blocked
  P03/P11 work is not a hard P12 dependency.
- Calibrate P10 against final binaries and matching sampling/acceptance settings.
- Serialize GPU runs with the shared lock. Restore initial service state;
  initially inactive services remain inactive.
- Exact Qwen4Exp weights remain required for real MTP campaigns. Other
  architectures and synthetic tests do not replace that evidence.
