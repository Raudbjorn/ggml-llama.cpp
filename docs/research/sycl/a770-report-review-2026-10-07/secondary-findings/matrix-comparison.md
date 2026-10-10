# Comparison with the October 6-7 A770 matrix

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

Reviewed 2026-10-07 against `/mnt/nvme1/oneapi-ab/matrix-1006/`. This supplements and, where stated, supersedes [my initial review](review.md). The initial review had the secondary reports and selected adjacent notes; this comparison has the benchmark archive and harnesses that were missing from that evidence set.

**The matrix resolves the MKL dispute in Anthropic's favor, substantiates several previously unverified local measurements, and reveals two important omissions from the reports: VMM-off already failed on an allocation-crash workload, and averaging speculative-decoding rates hides extremely slow requests.** The next steps should therefore change. Recovering the basic MKL arm labels is no longer the first priority.

I inspected summaries, harness definitions, effective-setting logs, relevant raw timing/correctness records and speculation responses. I recomputed the comparisons using the scripts linked below. This is independent analysis of archived measurements, **not a new hardware replication**. The source directory remains in place; none of its files was moved into `done/`, and no benchmark or configuration command was executed.

## 1. MKL: now resolved, with important limits

The harness explicitly maps `mkl0`/`MKLFA0` to `GGML_SYCL_ENABLE_MKL_FA=0`; corresponding `.err` logs print the effective setting. It is not necessary to guess what the arm name means. The clean 32k rerun contains two launches per arm:

| Model / occupied depth | MKL on, tok/s | MKL off, tok/s | Off relative to on | Decision for this tested configuration |
|---|---:|---:|---:|---|
| Llama-3.1-8B Q4_K_M, q8 KV, 32,768 | 63.510 | 103.725 | **+63.3%** | MKL-off improves prefill |
| Ornith Q4_K_M, q8 KV, 32,768 | 207.850 | 117.975 | **-43.2%** | Keep MKL-on |
| Ornith Q4_K_M, q8 KV, 65,536 | 150.280 | 70.460 | **-53.1%** | Keep MKL-on; this depth has only one launch per arm |

These are `pp512` measurements with an existing KV depth, not the throughput of processing an entire 32k/64k prompt. Recomputed results: [attention calculations](evidence/matrix-attention-recomputed.txt). The [issue draft](../../a770-matrix-2026-10-07/issues/01-mkl-fa-default-head-dim.md) is not needed to interpret the raw labels; see the exact source paths in [the attention evidence report](matrix-attention.md).

**Changes to my review:** A02-A04, OA02-OA03 and the Google/GLM "conflicted" rows are no longer unresolved as to direction. Anthropic's reversal is supported. OpenAI's proposed immediate Ornith MKL-off change, and the matching Google/GLM advice, would substantially reduce prefill speed in these measurements. The supposed opportunity to recover more than 100% Ornith throughput by disabling MKL was the inverse of the actual result.

This still does not justify a universal rule for all d=128 models. The Qwen2.5-Coder-7B Q6_K curve changes sign at 4k. Its model, quantization and GQA differ from the Llama case. This archive does not test the recommended Mistral-7B, Phi-4 or Qwen2.5-14B cases. The source issue itself acknowledges that head dimension is correlated with other model differences.

Numerical coverage remains incomplete. MKL-off's six oracle failures are dispatch-expectation failures--the test requires MKL--not six demonstrated numerical failures of the fallback. Conversely, d=256 and the 7:1 shape lack the relevant oracle coverage. A small perplexity difference does not prove which implementation is closer to a reference. [Detailed attention/correctness evidence](matrix-attention.md).

## 2. Speculation: the recommendation survives, but the headline understates the problem

The final `spec6` dataset contains three accepted launches per configuration, ten prompts at each of two temperatures, and 180 response records. Its arithmetic mean of each request's tok/s reproduces the familiar result: ngram-mod is approximately neutral at temperature 0 and loses 6.2% at temperature 0.6.

That estimator is not total useful tokens divided by total elapsed evaluation time. Two accepted temperature-0.6 summarize requests spend **578.460 seconds** and **89.695 seconds** in decode, with zero accepted draft tokens. Their saved response timings agree with the server logs; the longer case is a completed request, not a crash or a discarded retry. The fast requests dilute those failures in a mean of rates.

| Temperature 0.6, same 30-request set per arm | Mean request rate | Median request rate | Pooled decode rate | Longest request's decode |
|---|---:|---:|---:|---:|
| No speculation | 45.301 tok/s | 45.248 tok/s | **45.307 tok/s** | 8.583 s |
| ngram-mod | 42.512 tok/s | 40.866 tok/s | **11.927 tok/s** | **578.460 s** |
| ngram-simple | 44.045 tok/s | 45.458 tok/s | **42.009 tok/s** | 13.641 s |

Pooled decode here is `sum(predicted_n - 1) / sum(predicted_ms / 1000)`, matching this server's recorded rate convention, which excludes the first generated token from decode-rate work. Across these captured requests, ngram-mod loses **73.7%** by this estimator. That is an archive-specific result dominated by two severe stalls, **not a forecast that all traffic is 74% slower**. It is sufficient reason to stop describing this as only a small mean-throughput penalty.

Including recorded prompt evaluation, output tokens per evaluation-second are 32.201 without speculation versus 10.815 with ngram-mod. These exclude HTTP overhead, queueing and client wall-clock timing, which the harness did not save. The greedy runs also do not establish identical text across paths: only 9/30 ngram-mod and 6/30 ngram-simple responses exactly match their no-spec counterparts. That does not by itself prove incorrectness, but it prevents treating every arm as identical generated work.

**Changed priority:** testing/removing ngram-mod from general temperature-0.6 traffic becomes the strongest practical action. Preserve workload-specific copy/edit experiments. Investigating the zero-acceptance stalls is a targeted engineering task; it is better motivated than another generic speculative-decoding sweep. [Speculation evidence](matrix-speculation.md), [recomputed data](evidence/matrix-speculation-recomputed.json).

## 3. MTP works here, but the reports quote one launch

The 17.6 versus 13.3 tok/s headline reproduces the first launch's arithmetic means. The archive has two launches. Combining both gives:

| Qwen4Exp arm | Mean request tok/s | Pooled decode tok/s | Pooled change versus none |
|---|---:|---:|---:|
| None | 13.196 | 13.214 | -- |
| MTP, 3 drafts | 17.289 | 16.701 | **+26.4%** |
| MTP, 6 drafts | 16.127 | 14.410 | +9.0% |
| MTP, 6 drafts plus chain 4 | 16.817 | 15.793 | +19.5% |

The two-launch request-mean gain for draft 3 is 31.0%; including prompt evaluation, its output-token/evaluation-time gain is 16.5%. These are different questions, not interchangeable estimates. Draft 3 beats draft 6 in both launches, which strengthens that local choice.

The client requests temperature 0 and top-p 1, overriding the server's temperature-0.6 defaults. These MTP runs do not establish the same gains under production stochastic sampling. The successful draft-head arms use fit target 1024; the Qwen arms that fail at that target use n-grams, so the archive does not require a blanket MTP reserve increase. Their fixed ordering and smaller control set also warrant less confidence than a fully randomized, repeated workload trial. [Harness and aggregation details](matrix-speculation.md).

## 4. Memory: VMM-off was tried and did not fix the important failure

My earlier recommendation treated VMM-off as an untested crash experiment, following Anthropic's description. The archive corrects that:

- Ornith with four prefetch slots, ngram-mod and fit target 1024 aborts with VMM enabled.
- The explicit VMM-off arm for that configuration also aborts, now reporting `UR_RESULT_ERROR_OUT_OF_RESOURCES`.
- The larger fit-target 3072 arm completes, with substantially more free VRAM at the logged checkpoint decision. These figures are not a complete at-load allocation ledger.
- The perplexity recovery changes **both** batch 2048 -> 512 and fit reserve 1024 -> 3072; it does not isolate reserve as the cause of recovery.

The evidence supports reducing memory pressure and retaining a stable fit budget. It rejects "disable VMM and the problem is fixed" for that captured workload. It does not exonerate every allocator path: competing holders, transient peaks and accounting are still incompletely distinguished. The ordinary environment sweep also contains a failed VMM-off launch with partial timing rows; my recomputation excludes the entire failed launch instead of averaging its partial results with successful runs. [Runtime evidence](matrix-runtime.md).

## 5. Several tuning results deserve promotion from reported claims to supported archival observations

| Topic | What the matrix supports | What still does not follow |
|---|---|---|
| CCS | On Ornith, mode 2 loses about 13.2% decode and 17.5% at 8k relative to mode 1; mode 4 is worse. Dense 8B also loses substantially. | A universal multi-client result or a proven contention/engine cause. The archive itself calls fdinfo suggestive. |
| ILCL | The explicit off arm loses about 23.6% Ornith decode; explicit on is close to the baseline. | A universal runtime default inferred from "unset," or applicability of a B70 guide to this stack. Google-3's prescription is directly contradicted here. |
| Expert cache | Auto, on and explicit 4096 arms are substantially slower than cache-off; explicit 4096 loses about 75.8% decode. | Every expert cache implementation must fail; nor does another system's 5000/+30% claim justify overriding this result. |
| Workgroups | WG32 versus WG16 yields about +5.2%, +10.3% and +18.0% Ornith decode at 16k/32k/64k. Three retained launches support the pattern. | The same benefit on dense 8B, or an optimum at 131k, which was not measured by these cells. |
| WG32 correctness | Four dense PPL values are identical; selected long-context outputs are consistent within observed baseline variation. | Comprehensive equivalence. One completed output check also has shutdown errors; completed generation is not clean process teardown. |
| Threads/affinity | CCD0 six-thread arm improves about 2.4%; 24 threads loses about 10.5%. | A large or universal gain, correct core identity on another host, or elimination of every shared-memory contention path. |
| Frequency | Pinning 2400 MHz has essentially no benefit; lower pins lose throughput. | Proof that VM_BIND or scheduler latency causes the historical xe/i915 gap. |
| GRF | Large-GRF baseline improves shallow prefill over the off arm, particularly for the dense model. | A proven optimal GRF x WG interaction; that factorial was not fully isolated. |
| oneDNN | The matrix's effective startup logs identify a build with DNNL disabled. | A controlled oneDNN ON/OFF or isolated SDPA experiment inside this matrix. The 45-65% claim belongs to separate evidence and cannot be inferred from these cells. |
| Real text | Both slower completion runs and approximately 45 tok/s server baselines actually exist. | One universal "real-text" rate or proof that synthetic decode is always a third too optimistic. Different prompts, flags, context and sampling require reconciliation. |

The [runtime report](matrix-runtime.md) and [attention report](matrix-attention.md) give exact source anchors and recomputed values. The thread effect remains a smaller, less thoroughly replicated result than the MKL/CCS/ILCL differences.

## 6. Contrast by report source

| Source | Promoted or vindicated | Corrected or still overstated |
|---|---|---|
| Anthropic | MKL direction; skepticism about completion/server equivalence; model-specific tuning; draft 3 preference | VMM crash retest was already present and failed; MTP headlines use one launch; universal d=128 switching and residency certainty still exceed evidence |
| OpenAI | Many quoted magnitudes, CCS/WG/pinning observations, speculation economics and memory concerns now have inspectable records | Ornith MKL direction is reversed; the proposed giant prefill gain would be a loss; generic oneDNN conclusions are not established by this matrix; engineering ideas remain experiments |
| GLM | Local cache losses, scope of WG32, thread and ngram measurements, need for memory accounting | MKL direction/depth errors; categorical allocator exoneration and oneDNN rejection; all-knobs-exhausted and only-MTP-is-worthwhile claims |
| Google-1/2 | Preserve CCS1, WG32 for Ornith, avoid losing ngram/prefetch, conservative headroom | MKL direction; clock-negative test turned into a proven driver cause; universal profile recommendations |
| Google-3 | Controlled backend/model comparisons remain possible future work | ILCL-off and explicit cache advice directly conflict with this matrix; universal F16-KV speedup remains unsupported; quant/model/memory mistakes from the first review remain mistakes |
| My first review | Correctly refused to choose MKL direction by majority vote; distinguished mechanisms from measurement; identified arithmetic/model errors | "Raw evidence unavailable" no longer applies after this addition. MKL label recovery should leave the top of the action list. VMM-off should be demoted, and speculation should be evaluated by elapsed time and tail behavior, not only mean rates. |

## 7. What remains uncertain in the matrix itself

1. **It is an evolving harness on a shared desktop.** A validation recheck also found that `wgclean-aborted-relaunch/wg16.r0.vmstat` grew during this read-only review, so the entire directory is not a frozen snapshot. None of the timing/response files used in the recomputations changed. See [validation details](evidence/matrix-comparison-validation.json). Scripts and logs are much better evidence than prose, but the current script files are not versioned snapshots of every executed cell. Early and late index formats differ, and discarded/retried runs must not be pooled indiscriminately.
2. **"Clean" is a qualification, not isolation.** The shared `cpu_snap` helper reads `/proc/self/stat` through `sed`, which refers to the reader process rather than the benchmark-owning shell. Its claimed subtraction of benchmark CPU therefore is not established. The final server speculation harness uses a different, direct server-PID accounting method; this defect must not be projected onto it. Large, repeated speed differences survive this caveat better than marginal percentage gains.
3. **Failure accounting needs raw logs.** Some cells returned failure after printing partial results; some early Q8-path cells contain no timing rows despite an indexed zero status. Per-cell fault counting was known broken early, and the final report explicitly says early kernel evidence was lost. Zero fault counts cannot certify fault-free execution.
4. **Correctness tests have coverage boundaries.** Route-gating failures, explicit skipped shapes, perplexity and selected generated strings are distinct forms of evidence. They are not a universal numerical proof.
5. **Deployment prose is inconsistent.** The final report says no drop-in changed, but later says WG32 was applied. Timing may explain the stale opening, but this archive alone does not certify current service state or reboot persistence.
6. **No controlled xe/i915, V2-adapter, or new resident-model comparison is established by these matrix cells.** Those questions remain open. The MKL sweep does include F16 and q8 KV prefill pairs: at 8k, Ornith with MKL-on gives 310.02 versus 311.96 tok/s, while Llama gives 221.64 versus 219.07. These are close, not evidence of a broadly broken q8 cache. They do not settle decode, memory residency or every cache/context combination. Separately, `q8clean` names Q8 model weights; it is not an isolated KV-precision experiment.

The papers and current-source checks in the first review still supply context, not replacements for these controls. They cannot resolve local failures or transform a small set of tested architectures into universal routing rules.

## 8. Revised action order

This is advice for subsequent work; no changes were deployed. Likelihood is qualitative and scoped to reproducing the archived stack/workload.

| Rank | Action | Impact | Complexity | Likelihood / limit |
|---:|---|---|---|---|
| 1 | Remove or tightly restrict general-chat ngram-mod at temperature 0.6; separately diagnose zero-acceptance stalls | High latency/tail benefit on captured mix | Low for profile change; medium for diagnosis | High evidence of loss here; exact future gain depends on traffic |
| 2 | Preserve MKL-on for the tested Ornith configuration; trial MKL-off for the tested Llama profile | Avoid a 43-53% Ornith prefill loss; recover about 63% Llama prefill at 32k | Low | High for recorded shapes; no universal d=128 rule |
| 3 | Preserve CCS1, effective immediate lists, pinned memory and cache-off; confirm the existing Ornith WG32 profile | Avoid large regressions; retain measured long-context WG gains | Low inspection/configuration | High historical evidence; current deployment still needs checking |
| 4 | Retain stable headroom and avoid the failing prefetch/spec combination; measure actual allocation peaks | High stability value | Low-medium | High evidence for tested mitigation, incomplete causal accounting |
| 5 | Prefer MTP draft 3 over 6 on the tested model; validate at actual production sampling | Moderate demonstrated decode gain | Low-medium | Medium-high at temperature 0; temperature-0.6 benefit not established |
| 6 | Add missing attention shape/route correctness tests before broad dispatch policy changes | High correctness value | Medium | High information value; not a speed forecast |
| 7 | Fix measurement aggregation/provenance and the CPU-accounting helper; retain tail latency and failed attempts | High decision value | Low-medium | High; concrete defects and omissions identified |
| 8 | Isolate current oneDNN SDPA, production context allocation and GRF x WG only where still relevant | Potentially moderate/high, workload dependent | Medium | Unknown; avoid retesting settled defaults without a reason |
| 9 | Evaluate alternate quants/models/backends or driver changes against the corrected baseline | Potentially high, with quality/compatibility costs | Medium-high | Unknown; matrix does not validate forecasts |
| 10 | Pursue new kernels or native graphs only after profiling and operation/graph compatibility checks | Uncertain | High | Low until the implementation covers the actual bottleneck |

## Reproduce this comparison

These scripts only read archived files:

```bash
python matrix-attention-check.py
python matrix-runtime-check.py
python matrix-speculation-check.py
```

Saved outputs: [attention](evidence/matrix-attention-recomputed.txt), [runtime CSV](evidence/matrix-runtime-recomputed.csv), [speculation JSON](evidence/matrix-speculation-recomputed.json). Their checks validate parser behavior, arm labels, selected sign claims, aggregation and response/summary consistency; they do not independently reproduce GPU performance. Input inventory (external source: `evidence/matrix-1006-inventory.json`) records hashes for all 3,394 matrix files and 14 adjacent harnesses. An inventory is not a claim that every kernel-log line was individually audited.

Detailed reports: [attention](matrix-attention.md), [runtime and memory](matrix-runtime.md), [speculation and real text](matrix-speculation.md). The seven original secondary reports remain unchanged in `done/`.
