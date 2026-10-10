# Raw matrix audit: speculation, real-text timings and related allocation failures

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

Reviewed 2026-10-07. Read-only scope: `/mnt/nvme1/oneapi-ab/matrix-1006/{realtext,spec2,spec3,spec4,spec6}`, their raw responses and server logs, and the corresponding parent-directory harnesses. No models, services, settings or source evidence were changed or rerun.

**The raw archive now supports the central recommendations to disable general-purpose Ornith ngram-mod and prefer three MTP draft tokens over six on the tested Qwen checkpoint. However, the published percentages describe averages of request rates, not aggregate throughput. The ngram-mod average hides two severe stalls, and the MTP headline uses only its first launch.** These findings supersede the earlier review's "reported only" status for the existence of these local observations; they do not establish a universal backend rule or a causal hardware diagnosis.

## Reproduction and metric definitions

Run the read-only calculation script (external source: `matrix-speculation-check.py`):

```bash
python matrix-speculation-check.py /mnt/nvme1/oneapi-ab/matrix-1006
```

It parses all **980 summary records** across spec2/spec3/spec4/spec6, checks each against its saved raw response, and asserts the recorded rate formula. It also recomputes the realtext completion timings. Its built-in unequal-duration fixture prevents accidentally treating an average of rates as pooled throughput.

For every saved response checked here:

```text
reported predicted_per_second = (predicted_n - 1) / (predicted_ms / 1000)
pooled decode rate = sum(predicted_n - 1) / sum(predicted_ms / 1000)
output/evaluation-second = sum(predicted_n) / sum((prompt_ms + predicted_ms) / 1000)
```

The server excludes the first generated token from its decode-rate numerator. We retain that convention for direct comparison. Counting all predicted tokens instead changes these pooled decode rates by roughly 0.3%, without changing the conclusions. The arithmetic mean and median of per-request rates describe a request distribution; they are legitimate descriptors but **not** the number of tokens this sequential workload generated per elapsed decode second.

The client saves response timings, tokens and text but **does not measure HTTP wall time**, startup time or queue delay. "Output/evaluation-second" below includes the reported prompt and generation evaluation times, not complete client-perceived latency. See client timing collection (external source: `/mnt/nvme1/oneapi-ab/matrix2-spec.py:23`).

## Ornith: clean spec6 results

The final experiment uses three launches for each of none/ngram-mod/ngram-simple, rotating their order, with ten prompts per launch at T=0 and T=0.6. These are **30 requests per arm per temperature**, not 30 independent hardware trials. Actual aggregate context is short: prompts range from 30 to 1,606 tokens, although the server reserves a 131,072-token context. Server flags are one slot, 12 generation/batch threads, Q8_0 K/V, FA on, fit-target 1024, MoE cache off and load-mode none. Arm definitions (external source: `/mnt/nvme1/oneapi-ab/matrix6-run.sh:82`), request settings and prompt corpus (external source: `/mnt/nvme1/oneapi-ab/matrix2-spec.py:11`).

| Temperature | Arm | Mean request rate, tok/s | Median request rate, tok/s | Pooled decode, tok/s | Pooled versus none | Output/evaluation-second |
|---|---|---:|---:|---:|---:|---:|
| 0 | none | 45.353 | 45.400 | 45.344 | baseline | 32.247 |
| 0 | ngram-mod | 45.325 | 45.487 | 44.310 | -2.28% | 31.748 |
| 0 | ngram-simple | 43.854 | 44.446 | 42.100 | -7.15% | 30.615 |
| 0.6 | none | 45.301 | 45.248 | 45.307 | baseline | 32.201 |
| 0.6 | ngram-mod | 42.512 | 40.866 | 11.927 | -73.67% for this captured mix | 10.815 |
| 0.6 | ngram-simple | 44.045 | 45.458 | 42.009 | -7.28% | 30.647 |

Source: accepted spec6 results (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec6/results.jsonl:1`), paired with `spec6/raw/{cfg}.{prompt}.json`. The previously stated -0.1%/-6.2% for ngram-mod and -3.3%/-2.8% for ngram-simple reproduce as **mean-request-rate differences**: -0.062%, -6.157%, -3.305%, -2.772%. They should be labelled that way. They understate the sequential time cost because fast requests cannot cancel the duration of a very slow request by averaging their rates.

### The large pooled loss is a tail finding, not a universal 74% penalty

The two worst T=0.6 ngram-mod requests are both `summarize`:

| Launch | Tokens produced | Decode seconds | Recorded tok/s | Drafts accepted/generated |
|---|---:|---:|---:|---:|
| r0 | 384 | 578.460 | 0.662 | 0/128 |
| r1 | 384 | 89.695 | 4.270 | 0/64 |
| r2 | 384 | 10.848 | 35.3 approximately | See saved response |

The r0 value is not merely a JSON anomaly: server log lines 174-187 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec6/ngmod.r0.a1.server.log:174`) place the request at elapsed 3:04.976 and completion at 12:49.320, agreeing with 584.343 seconds of total evaluation. Its final decode duration is 578.460 seconds. The first progress update after the stall reports 100 generated tokens; subsequent intervals resume around 45 tok/s. The r1 server log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec6/ngmod.r1.a1.server.log:175`) likewise confirms 89.695 seconds of decode and zero accepted drafts. Neither event is an allocation abort or a request retry in those logs. Their internal cause is not established by these records.

At T=0.6, ngram-mod's median request decode duration is 9.212 seconds, versus 8.454 for none, but its maximum is 578.460 versus 8.583. Per-launch pooled rates are **5.538, 22.000, 40.078 tok/s**, versus baseline **45.087, 45.451, 45.381**. Thus the observed tail is highly variable and dominates this finite workload's aggregate. It is not sound to forecast a -73.67% loss for every future prompt mix.

A sensitivity calculation excluding **all summarize requests from both arms** gives ngram-mod 42.681 versus baseline 45.342 tok/s, or **-5.87%**. This is not a replacement result or permission to discard failures; it shows how much of the overall result is driven by that task. The captured evidence supports disabling the general-purpose setting more strongly than the mean -6.2% suggests, while separately investigating its pathological tail if that speculative route remains valuable for particular tasks.

### Controls that are stronger than the earlier review could establish

The clean environment helper (external source: `/mnt/nvme1/oneapi-ab/matrix-lib.sh:32`) removes tuning variables and restores a documented baseline. The spec6 launch helper (external source: `/mnt/nvme1/oneapi-ab/matrix6-run.sh:46`) checks for stray llama GPU holders, records CPU activity, and rotates the three arms across rounds. All accepted spec6 records report foreign CPU between **0.7% and 1.0%**. The global idle readings of 55-67% include the benchmark's own CPU activity and should not be mistaken for equivalent foreign load.

The implementation accepts a second attempt even if it still exceeds the foreign-load threshold; "clean" is therefore not guaranteed by the function name alone. Here the retained rows satisfy the reported foreign-load criterion. `ngsimple.r2` uses attempt 2; raw-response values match the accepted summary. The check only filters llama processes holding the render node and does not establish exclusive GPU ownership or exact per-process VRAM accounting.

The corpus is a fixed ten-prompt sequence dominated by local code/configuration tasks, plus summarization and prose. Each temperature includes a warmup, `cache_prompt=false`, a 384-token cap, two top log probabilities, and thinking disabled in the template. T=0 runs before T=0.6 within each process, and the server stays alive between them. A server-side prompt cache remains visible in logs despite request cache flags; this review does not assume all speculative or graph state is reset between requests. Source-file prompts are constructed at runtime; the harness does not freeze the full prompt strings in the raw response files. No fixed sampling seed is supplied. Client implementation (external source: `/mnt/nvme1/oneapi-ab/matrix2-spec.py:10`), temperature loop (external source: `/mnt/nvme1/oneapi-ab/matrix6-run.sh:65`).

Exact greedy text matches against the corresponding none arm occur in only **9/30 ngmod comparisons and 6/30 ngsimple comparisons**. That is not proof of a correctness bug: the baseline itself can vary, and the run does not implement a numerical equivalence oracle. It does mean the timing experiments did not hold generated text and expert routing identical. There is also no scoring of semantic quality or task success. The control supports an observed workload-level decision, not a proof that speculative output is invariant.

## Qwen4Exp MTP: the win survives, the headline needs correction

The source identifies the actual Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M trunk and Q8_0 MTP head. It tests two launches per arm, ten prompts each, context 16,384 and fit-target 1024, with an extra n=6/fit3072 arm. **The successful MTP arms use fit-target 1024; the failed Qwen experiments at 1024 are n-gram arms.** Raising every MTP service to 2048 is not required by these successful measurements. MTP arm definitions (external source: `/mnt/nvme1/oneapi-ab/matrix3-run.sh:89`).

Despite server defaults of T=0.6/top-p=0.95, the spec3 client explicitly sends its default **T=0/top-p=1**. This is a greedy MTP experiment. It is not evidence for a +32% improvement at the production T=0.6 sampling. Server defaults and invocation (external source: `/mnt/nvme1/oneapi-ab/matrix3-run.sh:61`), request override (external source: `/mnt/nvme1/oneapi-ab/matrix2-spec.py:24`).

| Arm, both launches | Mean request rate | Median request rate | Pooled decode tok/s | Pooled gain vs none | Output/evaluation-second | Gain including prompt evaluation |
|---|---:|---:|---:|---:|---:|---:|
| none | 13.196 | 13.195 | 13.214 | baseline | 10.017 | baseline |
| MTP n=3 | 17.289 | 17.753 | 16.701 | +26.39% | 11.670 | +16.51% |
| MTP n=6 | 16.127 | 15.340 | 14.410 | +9.05% | 10.248 | +2.31% |
| MTP n=6, chain=4 | 16.817 | 16.880 | 15.793 | +19.52% | 11.091 | +10.73% |
| MTP n=6, fit-target=3072 | 16.962 | 17.713 | 15.035 | +13.78% | 10.741 | +7.23% |

Source: spec3 results from row 181 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec3/results.jsonl:181`) and corresponding raw timing records. Changing fit-target also changes placement, so that arm is not an isolated draft-length test.

The original **13.3 / 17.6 / 16.8 / 17.4 / 17.0** figures match the **r0 arithmetic request means**: 13.313 / 17.633 / 16.755 / 17.441 / 17.035. They omit r1. Across both launches, the n=3 arithmetic-mean gain is **+31.01%**, close to the quoted +32%, but the pooled gain is +26.39% and the evaluation-time-inclusive gain +16.51%. Three drafts beat six in each launch's pooled rate: **17.114 vs 14.864** in r0 and **16.308 vs 13.982** in r1. This preference has firmer support than "three is globally optimal" or "MTP is the only speculation worth pursuing."

Acceptance across both launches is 5,069/6,414 (**79.03%**) for n=3 versus 5,642/9,313 (**60.58%**) for n=6. These are accepted/generated draft-token ratios, not wall-time savings. Arm order is fixed rather than rotated in this phase, and no spec6-style per-launch foreign-CPU data is stored here. Model loading and warmup happen before the measured prompt set; the huge trunk and differing draft/placement memory demands remain relevant confounds. The recorded outputs do not constitute a task-quality evaluation.

## Why the completion and server figures differ

realtext (external source: `/mnt/nvme1/oneapi-ab/matrix4-run.sh:8`) uses `llama-completion`, a single man-page continuation, no conversation formatting, temperature 0/top-k1, context 16,384, and 256 output tokens. The server experiments use chat templates, different prompts, one warmup and up to 384 output tokens; Ornith server context is 131,072. They are not the same workload or necessarily the same memory placement. A difference does not by itself prove DDR5, PCIe or server overhead as the cause.

The completion logs show 591 prompt tokens and 255 timed decode runs per trial:

| CCS mode | Recorded trial decode tok/s | Pooled rate over three trials |
|---|---|---:|
| 1 | 37.06, 38.76, 34.85 | 36.822 |
| 2 | 35.21, 34.15, 34.47 | 34.605 |

Sources: CCS1 r0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs1.r0.err:35`), r1 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs1.r1.err:40`), r2 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs1.r2.err:40`); CCS2 r0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs2.r0.err:40`), r1 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs2.r1.err:40`), r2 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/realtext/ccs2.r2.err:40`).

The pooled mode1 advantage is **6.41%** over mode2; mode2 is **6.02%** below mode1. The small sample and mode1 trial spread matter. A roughly 49 tok/s tg64 microbenchmark can coexist with ~37 tok/s for this continuation and ~45 tok/s for the short chat mix. Calling completion the sole "real" metric discards relevant serving behavior; calling tg64 a guaranteed service rate is equally unjustified.

## Earlier phases and memory failures

**Spec2/spec4 are not additional clean replications of spec6.** The campaign itself marks earlier n-gram readings as superseded because it cannot vouch for those runs. [Campaign qualification](../../a770-matrix-2026-10-07/FINAL-REPORT.md). Raw spec2 mean/pooled Ornith rates are 43.908/43.770 without speculation and 32.710/27.045 with ngmod; spec4 T=0.6 is 40.963/40.902 without speculation and 40.261/39.003 with ngmod. Those differences do not invalidate the final paired workload result, but they preclude treating all phases as one homogeneous sample. Spec2 also tests ngram-map-k4v, which spec6 does not; categorical claims about every possible speculative method exceed the final arm set.

| Observation | Raw support | What follows |
|---|---|---|
| Ornith ngmod + four prefetch slots at fit1024 fails | 104.7 MiB free followed by physical allocation failure (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_fit1024.r0.server.log:48`) | Actual allocator failure is now verified from logs. It is not merely a secondary report's allegation. |
| Without prefetch, same fit target reports 951.6 MiB free and completes | No-prefetch checkpoint log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_noprefetch.r0.server.log:48`) | Difference is 846.9 MiB, consistent with the report's "~850 MiB." This is runtime free memory at a checkpoint decision, after a warmup/request has begun--not a comprehensive at-load memory ledger. |
| Raising fit-target to 3072 leaves 2098.9 MiB and completes 20 requests | Headroom log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_fit3072.r0.server.log:48`), arm definitions (external source: `/mnt/nvme1/oneapi-ab/matrix4-run.sh:103`) | More headroom is an observed mitigation for this case. It can change residency and throughput; not a free speed optimization. |
| Disabling VMM does not rescue the prefetch+ngmod configuration | VMM0 reports 84.3 MiB and UR out-of-resources (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_vmm0.r0.server.log:48`) | Failure is not confined to the VMM allocation path. This strengthens a memory-pressure explanation but does not exonerate all memory accounting or allocator behavior. |
| Re-enabling copy engines also fails | UR1 failure (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/pfng_ur1.r0.server.log:48`) | A copy-engine environment change is not a demonstrated fix for this configuration. |
| Qwen ngram-mod/simple at fit1024 fail in both rounds | ngmod r0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec3/mtp_ngmod.r0.server.log:29`), simple r0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec3/mtp_ngsimple.r0.server.log:29`) | About 953 MiB free does not prevent this first substantive request's allocation failure. These are **not MTP draft-head failures**. |
| Qwen n-gram arms run at fit2048/3072 | Definitions (external source: `/mnt/nvme1/oneapi-ab/matrix4-run.sh:115`), saved spec4 results (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/spec4/results.jsonl:161`) | Conditional headroom mitigation. No matched no-spec arm at those fit targets isolates the cause or permits ranking them above MTP based on a 19 tok/s request mean. |

Prefetch alone completes in the non-speculative tests, and ngmod alone completes. Across spec2's 20 requests per arm, no-prefetch versus four-slot prefetch has mean rates **45.354 versus 44.544** and pooled rates **45.347 versus 44.539**, with no demonstrated gain. Earlier report values 44.7/45.5 are approximate rather than exact all-round aggregates. The later prefetch discriminators also do not show a stable broadly beneficial setting. Do not conflate this streaming-prefetch option with every hot-expert-cache design.

The [campaign's own limitation](../../a770-matrix-2026-10-07/FINAL-REPORT.md) is appropriately cautious: a leaked server could hold VRAM during earlier failures, and per-process VRAM was not logged. No controlled experiment here separates every possible foreign-allocation, accounting, fragmentation or runtime cause. Successful fit3072 also changes placement; it does not prove an allocator defect is impossible.

The quoted 4-token/8-token verification-cost ratios describe small synthetic batches. They support the general point that acceptance is not sufficient for speed, but they do not quantitatively explain the **128-draft, zero-acceptance, 578-second** tail. Diagnosing that event requires its own trace, not simply repeating the four-token cost ratio.

## Changes to the prior review and actionable priority

1. **Upgrade "reported only" to verified-from-artifacts:** the n-gram loss on this captured mix, MTP n=3 advantage, completion rates, allocation errors, the approximate prefetch memory difference, and success of the tested larger-headroom configurations.
2. **Correct the estimators:** keep mean-request and median rates as descriptors, but use pooled evaluation time and tail latency when deciding whether a serial serving workload benefits. Record the 580-second-scale ngmod request explicitly; do not hide it in a -6.2% average-rate headline.
3. **Scope the surviving recommendation:** disabling general-purpose Ornith ngmod is well supported for this build/corpus; keeping MTP n=3 over n=6 is supported for this checkpoint under greedy requests. Neither establishes universal optimality or production-temperature MTP gains.
4. **Retain the causal cautions:** DDR5 as the exclusive bottleneck, zero-cost MTP, "all other speculation is dead," and full allocator exoneration remain unsupported. No task-quality or numerical-equivalence test is supplied by these timings.
5. **Highest-value follow-up, if future performance work is wanted:** preserve exact prompts, response-level client wall times and route/state diagnostics; investigate the ngmod tail separately. This review itself ran only the read-only calculator, not a model benchmark.
