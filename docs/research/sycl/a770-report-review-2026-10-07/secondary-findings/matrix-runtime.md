# Runtime findings checked against the saved matrix

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

Reviewed 2026-10-07 against `/mnt/nvme1/oneapi-ab/matrix-1006/`. These are independently recalculated **historical benchmark results**, not a new hardware run. No campaign files, services, settings, or packages were changed. This supplement supersedes the earlier review's "raw results unavailable" caveat for the settings covered below.

The saved records substantially strengthen the case for preserving CCS mode 1, immediate command lists, host-pinned memory, and `--moe-cache off` on the tested build. They also contain a material correction: **disabling VMM was tested against the prefetch-plus-speculation allocation failure, and it failed too**. "VMM off fixes it" is contradicted by the recorded test, while the allocation root cause remains unresolved.

## Provenance and how the numbers were calculated

The shared harness sets explicit model paths, clears inherited tuning variables, then establishes graph on, graph eviction timeout 300, the xe copy-engine-default hook disabled, and large-GRF attention enabled. The ordinary benchmark uses 512 prompt tokens, 64 generated tokens, depths 0/8192, three internal repetitions, 12 threads, q8_0 K/V, and FA on. Ornith additionally uses fit target 1024 and fit context 32768. See environment reset (external source: `/mnt/nvme1/oneapi-ab/matrix-lib.sh:32`) and base commands (external source: `/mnt/nvme1/oneapi-ab/matrix-lib.sh:117`). The phase-2 command (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:7`) explicitly turns MoE cache off and load mode to none.

Representative raw output (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs1.r0.md:3`) identifies `c4b9d6430 (12327)` and the 20.21 GiB, 35.51 B Ornith GGUF. Its environment log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/ILCL0.r0.err:2`) identifies F16 and graph support, **oneDNN disabled at compile time**, and the MKL attention route enabled separately. A repeated printed commit is better provenance than a summary label, but it is not an executable checksum or proof that all loaded libraries were identical.

matrix-runtime-check.py (external source: `matrix-runtime-check.py`) reads the raw timing rows and archived indexes, checks its parser, and prints CSV means and ranges. Run `python matrix-runtime-check.py` to reproduce the benchmark tables. It does not invoke a benchmark. A sample is one per-launch mean; the table's *n* is launches, not the internal repetitions or individual tokens. Percent changes below are `arm_mean / reference_mean - 1`. Failed indexed launches are excluded wholesale, and empty successful files are reported rather than counted. No confidence intervals are inferred from the printed within-launch +/- values.

## CCS mode: a reproducible local association

The Ornith harness (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:29`) rotates modes 1, 2 and 4 over four rounds using one benchmark command. The [index](../../a770-matrix-2026-10-07/index.tsv) records all twelve launches as exit 0. Raw files contain the following means:

| Model and mode | n | pp512, depth 0 | tg64, depth 0 | pp512, depth 8192 | tg64, depth 8192 |
|---|---:|---:|---:|---:|---:|
| Ornith, 1 | 4 | 377.27 | 49.31 | 308.12 | 42.26 |
| Ornith, 2 | 4 | 330.08 | 42.81 | 273.62 | 34.87 |
| Ornith, 4 | 4 | 243.47 | 31.76 | 210.97 | 24.23 |
| Llama 8B, 1 | 3 | 1636.25 | 62.30 | 219.45 | 45.28 |
| Llama 8B, 2 | 3 | 1163.74 | 50.78 | 206.32 | 32.75 |
| Llama 8B, 4 | 3 | 623.90 | 30.24 | 179.37 | 18.57 |

Units are tokens/s. Representative source files are Ornith mode 1 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs1.r0.md:3`), mode 2 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs2.r0.md:3`), mode 4 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs4.r0.md:3`), and 8B mode 1 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ccs/ccs1.r0.md:3`). Early CCS exit statuses are in [index-part1.tsv](../../a770-matrix-2026-10-07/index-part1.tsv), not the current index alone.

For Ornith, mode 2 is -12.51% prefill and -13.18% decode at depth 0, and -17.50% decode at depth 8192. Recovering from mode 2 to mode 1 would therefore be **+15.18%** shallow decode or **+21.22%** at depth 8192, not +13.18%/+17.50%; reverse comparisons have different denominators. This is a high-confidence local performance association, not proof of its microarchitectural cause. Capacity fields in mode-2 fdinfo (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs2.r0.fdinfo:7`) and mode-4 fdinfo (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mode/ccs4.r0.fdinfo:7`) corroborate the changed mode; cumulative busy counters alone do not prove one engine is the bottleneck.

**Action:** preserve mode 1 and investigate anything that silently restores mode 2. The campaign says it already changed the live mode to 1, so this is principally regression prevention, not an unclaimed future gain. Persistence across boot was not established.

## Immediate lists, pinned memory, fusion and graph replay

The arm definitions (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:38`) map ILCL0/1 to `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0/1`. They are **not** a v1-versus-v2 adapter comparison. PINNED0 maps to `GGML_SYCL_ENABLE_HOST_PINNED_MEM=0`, while the baseline runtime log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/base.r0.err:51`) prints pinned memory enabled.

| Ornith arm | n | tg64 | Change | tg64 at 8192 | Change |
|---|---:|---:|---:|---:|---:|
| Baseline | 3 | 48.97 | -- | 41.85 | -- |
| ILCL0 | 3 | 37.43 | -23.58% | 33.26 | -20.54% |
| ILCL1 | 3 | 49.47 | +1.01% | 42.49 | +1.51% |
| PINNED0 | 3 | 45.26 | -7.58% | 38.05 | -9.08% |
| FUSION0 | 3 | 43.63 | -10.91% | 37.95 | -9.33% |
| GRAPH0 | 3 | 48.98 | +0.01% | 42.61 | +1.82% |

Representative rows: baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/base.r0.md:3`), ILCL0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/ILCL0.r0.md:3`), pinned off (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/PINNED0.r0.md:3`), fusion off (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/FUSION0.r0.md:3`), graph off (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/GRAPH0.r0.md:3`). The earlier Ornith phase independently puts pinned-off decode at 45.48 versus 49.73 tokens/s; the precise percentage varies with the comparison campaign.

The baseline's ordinary decode varies 48.13-49.79 across launches; the roughly 1% ILCL1 increase is not evidence of a meaningful improvement over unset. Conversely, the large ILCL0 loss is consistent across launches. Llama's GRAPH0 mean is 57.97 versus 62.11, a **6.67% loss**, reinforcing the model dependence. Treat "neutral ILCL" in the Anthropic drop list as misleading wording; disabling it was materially worse. No decomposition of total latency or guaranteed adapter-v2 gain follows from these toggles.

## VMM and prefetch: the failure was not removed

Ordinary benchmark VMM-off results are close to baseline for completed launches, but one Ornith attempt is incomplete. [Index line 203](../../a770-matrix-2026-10-07/index.tsv) records `VMM0.r0 rc=1`; its error log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/VMM0.r0.err:67`) ends in `UR_RESULT_ERROR_OUT_OF_RESOURCES` after three timing rows. Excluding that launch leaves **two** VMM0 rounds: prefill 383.21/301.53 and decode 49.33/42.12 at depths 0/8192. A success-only speed average cannot support a stability claim.

More decisively, matrix4-run.sh (external source: `/mnt/nvme1/oneapi-ab/matrix4-run.sh:103`) explicitly tests the original Ornith combination: 131072 context, ngram-mod, four prefetch slots, fit target 1024, with and without VMM. The saved first-request outcomes are:

| Arm | Free memory reported after loading/processing | Recorded result |
|---|---:|---|
| Prefetch + ngram, fit 1024, VMM default | 104.7 MiB | Failed to allocate physical memory |
| Same, VMM off | 84.3 MiB | `UR_RESULT_ERROR_OUT_OF_RESOURCES` |
| Prefetch + ngram, fit 3072 | 2098.9 MiB | Completed prompt set |
| Ngram without prefetch, fit 1024 | 951.6 MiB | Completed prompt set |

Sources: default failure (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_fit1024.r0.server.log:48`), VMM-off failure (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_vmm0.r0.server.log:48`), larger margin (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_fit3072.r0.server.log:48`), no-prefetch control (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_noprefetch.r0.server.log:48`). The VMM-off client also records a disconnected response, not a successful request.

Thus our previous "crash retest still missing" assessment needs correction. **VMM-off was not sufficient for this recorded failure.** A larger margin or removing prefetch avoided it in these trials, but the campaign acknowledges a previously leaked server and missing per-process VRAM accounting. Neither a leak-free root-cause diagnosis nor universal stability is established. Different allocator error messages do not turn one failed request into a fix.

For prefetch alone, averaging both launches and ten prompts per launch in spec2/results.jsonl (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec2/results.jsonl:1`) gives 45.35 tokens/s without slots versus 44.55 with four slots at fit target 1024, **-1.78%**. At target 3072, the matched no-slot/four-slot means are 41.41/41.80; launch variation is comparable to that small difference. The harness (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:201`) explicitly enables the copy engine in these arms. These phases lack the later clean-host acceptance accounting. They support **no demonstrated useful prefetch win**, not impossibility of a better prefetch implementation. Raising the margin also changed placement and cost throughput in these runs; it is not a free optimization.

## Cache, fit context, CPU placement and clocks

**Cache:** the cache arm definitions (external source: `/mnt/nvme1/oneapi-ab/matrix-run.sh:85`) and raw rows make the regression concrete. With load mode none, `--moe-cache off` averages 49.73 tokens/s shallow and 42.56 at depth 8192, versus **12.05/11.33** for auto, **12.04/11.33** for on, and **19.62/18.19** for soft. Auto loses **75.77%** shallow decode. The auto log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornith/mcauto_none.r0.err:66`) also shows it changes fit placement and projects cache capacity for roughly 52-56% of expert weights. The comparison validates the end-to-end setting result, not "caching algorithms are inherently bad." Preserve cache off on this setup; published offloading papers do not override the local evidence.

**Fit context:** the raw headers confirm that 32768 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/fitc/q4_fitc32k.r0.md:3`) and 131072 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/fitc/q4_fitc128k.r0.md:3`) were actually passed. Their shallow decode means are 49.38/49.68, and at depth 8192 they are 42.29/42.41. This verifies a near-neutral **benchmark parameter** change. The logs do not contain a complete allocation/tensor-placement comparison proving that a 131K server cache is costless. The initial Q8 fit-context files are empty despite recorded exit 0; they are not usable measurements.

**Threads and affinity:** the harness (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:151`) restricts CCD0 arms to CPUs `0-5,12-17` and CCD1 arms to `6-11,18-23`, with two rotated launches. The assignments are named V-cache/non-V-cache in the script; no topology capture in these cells independently proves that physical mapping. Means are:

| Ornith CPU setting | tg64 | Change from unpinned 12 threads | tg64 at 8192 |
|---|---:|---:|---:|
| 12 threads, unpinned | 49.57 | -- | 42.33 |
| 6 threads, unpinned | 47.79 | -3.58% | 41.11 |
| 6 threads, CCD0 mask | 50.77 | +2.42% | 43.14 |
| 12 threads, CCD0 mask | 49.25 | -0.64% | 42.15 |
| 6 threads, CCD1 mask | 47.81 | -3.54% | 41.02 |
| 12 threads, CCD1 mask | 46.76 | -5.67% | 39.84 |
| 24 threads, unpinned | 44.39 | -10.45% | 38.31 |

Representative 12-thread (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/host/t12.r0.md:3`) and CCD0-six-thread (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/host/ccd0_t6.r0.md:3`) rows support a small affinity candidate, not an immediate mandate to reschedule unrelated services. [The index](../../a770-matrix-2026-10-07/index.tsv) records intermittent foreign processes, including compilation during batch trials. `-ub 256` reduces shallow prefill 376.77->250.61 (-33.48%); 1024 and 2048 are essentially flat shallow, then -1.34%/-4.10% at depth 8192. Because the timed query is only 512 tokens, these do not settle large-microbatch throughput on long new prompts. The 2048 arm's depth-8192 decode loss is 3.93%, but the logs do not isolate its allocation cause.

**Clocks:** the verified-write `freq2` campaign averages 62.280/45.350 tokens/s decode at default and 62.295/45.480 pinned to 2400 MHz: **+0.02%/+0.29%**, not meaningful new headroom. Pinning 2000 gives 57.960/41.855, or -6.94%/-7.71%. `power_saving` gives 62.270/45.390. The master log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/master.log:522`) preserves the selected sysfs profile in brackets, verifying that the power-saving arm actually applied. The separate readback helper strips those brackets and falsely logs profile mismatches; use the intact master-log readback. Frequency samples (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/freq2/def.r0.freq:7`) show the default reaching 2400 MHz. Lower the priority of clock/profile tuning for performance; no energy-efficiency conclusion follows because energy was not measured.

## Remaining limitations in the controls

- The source scripts evolved during the campaign; their current text is not an immutable per-launch revision. Early index rows have fewer fields, and some attempts were rerun or superseded. Do not apply the late "clean" label retroactively.
- The current shared `cpu_snap()` helper (external source: `/mnt/nvme1/oneapi-ab/matrix-lib.sh:54`) reads `/proc/self/stat` in `sed`, so its child-time fields belong to `sed`, not the benchmark-owning shell. Its stated subtraction of benchmark CPU is not implemented by that snapshot. This tends to count benchmark work as foreign work and reject useful runs; it does not by itself invalidate timing rows. Exact historical helper revisions are not preserved here.
- The later server-specific phase-6 accounting (external source: `/mnt/nvme1/oneapi-ab/matrix6-run.sh:63`) instead reads the server PID's own CPU times; the shared-helper defect must **not** be used to discard those server results. Both retry helpers can retain their final attempt even when the threshold is exceeded, so actual recorded metadata matters more than the directory name.
- Early fault counters are acknowledged broken and early kernel logs are missing. Later monitor evidence (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/monitor/FAULTS.txt:1`) includes resets; absence of a selected regex match is not general correctness proof. No cache/pinned/ILCL speed row establishes output equivalence by itself.
- [FINAL-REPORT.md](../../a770-matrix-2026-10-07/FINAL-REPORT.md) starts by saying flags/drop-ins were unchanged, but later says a WG32 drop-in was applied. That is an editing/version-history inconsistency; the saved campaign cannot establish today's effective service state without a separate read-only check.

## Revised action priority for this subset

| Priority | Action | Impact | Complexity | Likelihood and limit |
|---|---|---|---|---|
| 1 | Preserve CCS mode 1, cache off, immediate lists and pinned memory | Large regression avoidance | Low | High for this exact workload/build; most already baseline |
| 2 | Remove optional prefetch from the failing combination, or budget measured extra headroom | Avoid observed request failures | Low-moderate | Supported historical workaround; retain stress tests and holder accounting |
| 3 | Correct the VMM recommendation and exclude failed/empty runs from summaries | Prevent a false fix and misleading evidence | Low | Directly supported by saved failures |
| 4 | Trial six threads on the recorded CCD0 mask with verified topology | Around 2% candidate | Low | Modest evidence from only two launches; requires confirmation |
| 5 | Measure long-query batching and actual server context allocation | Potential workload-dependent gain | Moderate | Open; existing 512-token/fit-context arms do not settle it |
| 6 | Benchmark adapter v2 separately if overhead remains relevant | Unknown | Moderate | ILCL evidence provides no v2 result |
| 7 | Further clock/profile and current prefetch/cache sweeps | Little demonstrated performance upside | Low-moderate | Deprioritize unless workload, implementation or objective changes |

These ranks cover the runtime/configuration subset. They do not replace the separate MKL, WG32, speculation, model-quality or quantization analyses. No untested improvement is presented as a measured gain.
