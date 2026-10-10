# A770 secondary reports: evidence audit and action ranking

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

**Updated with raw matrix evidence:** [The matrix comparison](matrix-comparison.md) supersedes the unresolved MKL verdict and the original ranking below. Archived arm definitions confirm **MKL-on for tested Ornith, MKL-off for tested Llama at depth**. VMM-off was tested and failed on the allocation workload. Speculation averages conceal severe stalls. The remainder preserves the initial, narrower-scope audit.

**Review date: 2026-10-07.** Scope: all seven original `report-*.md` files in this directory, grouped by the source indicated in their filenames: Anthropic, GLM, Google and OpenAI. These labels identify report provenance, not independently authenticated authorship or model versions. Original text is preserved in `done/`; it has not been silently corrected.

**The reports are useful experiment lists, but unsafe as a combined production recipe.** Their central MKL recommendation is contradictory; several percentages are repeated from the same unavailable benchmark campaign; and some advice confuses weight quantization, KV-cache quantization, attention implementation and driver/runtime behavior. Papers support the mechanisms behind several experiments. They do not validate these local timings or choose the correct switch settings.

## Read the results

| Deliverable | Contents |
|---|---|
| [Anthropic audit](audit-anthropic.md) | Claim ledger A01-A36, arithmetic, controls and methodological limits |
| [Google and GLM audit](audit-google-glm.md) | Individual report claims, incorrect hardware/model generalizations, primary-source checks |
| [OpenAI audit](audit-openai.md) | Both long reports, upstream PR/source verification and limitations of implementation advice |
| [Local evidence supplement](evidence-local.md) | Targeted checks of adjacent historical notes; unresolved arm labels and contrary residency evidence |
| Paper index (external source: `papers/README.md`) | Downloaded research, relevance and limits |
| Review manifest (external source: `review-manifest.json`) | Every reviewed original, SHA-256, destination and corresponding audit |
| Arithmetic check (external source: `check-metrics.py`) | Reproducible percentage, units, KV-cache and weight-memory calculations |

There were no additional substantive top-level notes or documents in the starting directory. `.remember/` contains session bookkeeping and was excluded. Adjacent `../notes` was consulted only where it helps establish provenance; those files were not moved or declared fully reviewed. This audit did not run inference or alter any service, driver, model or tuning setting.

## The corrections that change decisions

### 1. Neither MKL direction is established

OpenAI, GLM and Google say d=256 Ornith loses with MKL; Anthropic explicitly reverses that interpretation. For example, the pair **208 versus 118 tok/s at 32k** appears in both directions. Anthropic calls 208 the MKL-on result; Google calls the faster route the fallback. The adjacent production note agrees with the latter direction but does not contain the campaign's raw arm definitions. Agreement between summaries of one experiment is not independent replication.

Both arithmetic conversions can be right: 118 is 43.27% below 208, while 208 is 76.27% above 118. Which setting produces which number remains unresolved. A head-dimension rule must wait for logged, matched on/off runs that actually enter the MKL dispatch path. **Do not substitute `-fa off` for `GGML_SYCL_ENABLE_MKL_FA=0`: those interventions have different scope.** The captured fork gate also depends on query length, KV length/type, masks, GQA and absence of sinks/softcap/ALiBi. [Local gate and provenance](evidence-local.md); [FlashAttention-2](https://huggingface.co/papers/2307.08691).

### 2. Model and memory claims need exact identities and units

| Claim in reports | Correct assessment |
|---|---|
| Qwen2.5-14B Q4_K_M ~8.4 GB + F16 KV at 32k ~4.9 GB, therefore comfortably fits | Official GGUF shards total 8,988,110,496 bytes = 8.371 GiB. At 32,768 tokens, 48 layers, 8 KV heads and 128 head dimension, F16 K+V is **6GiB**. Weight+KV~ **14.371 GiB**, before compute buffers, allocator peaks, desktop use and concurrency. It may fit a controlled configuration; "fits perfectly" is unjustified. |
| Q4_K_M is uniform/pure 4-bit, unlike mixed Q4_K_XL | **Incorrect.** Q4_K_M is already a mixed tensor quantization policy. Compare actual tensor types and backend kernels, not names alone. |
| Phi-4 has problematic d=96 | **Incorrect.** Official config has 5120 hidden size / 40 attention heads = d=128. |
| Q8_0 bandwidth problem proves q8 KV is broken | Weight Q8_0 and KV Q8_0 are different paths. A B70 weight-kernel report cannot diagnose the A770 cache kernel. |
| F16 doubles q8_0 KV | Approximation: Q8_0 payload has 32 values plus a 2-byte scale; F16 uses 64 bytes for 32 values, versus 34 bytes. Ratio ~1.882 before allocation overhead. |
| gpt-oss-20b universally fits 11.3 GiB | Official paper lists a 12.8 GiB checkpoint; converted GGUF can differ. Add KV/workspace and verify runtime support. Head dimension 64 is correct; attention sinks can exclude the suggested MKL route. |
| 35B at 3 bits weighs 13.1 GB | Correct idealized arithmetic: 13.125 GB = 12.224 GiB. Not an actual quant's full resident footprint or quality guarantee. |
| Qwen4Exp is a public model name whose properties can be inferred from "Qwen4" | It is an implementation architecture label here. Official Qwen3.8-Flash-Next configuration uses `qwen4_exp`; the local note names a specific derivative GGUF. Do not substitute a different Qwen paper/checkpoint. Ornith variants likewise need exact repository/revision/GGUF metadata. |

Sources: [official Qwen2.5-14B configuration](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json), [GGUF files](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/tree/main), [Phi-4 configuration](https://huggingface.co/microsoft/phi-4/blob/main/config.json), [llama.cpp quantization policy](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp), [gpt-oss paper](https://huggingface.co/papers/2508.10925), [Qwen3.8 model/config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), and [detailed Google/GLM audit](audit-google-glm.md).

### 3. Some advice is valid only for a particular code revision

- **oneDNN GEMM, oneDNN SDPA and oneMKL FA are separate paths.** `GGML_SYCL_DNN` is a build option; runtime controls and dispatch determine what executes. Reports disagree even on whether ON or OFF lost 45-65%. That magnitude cannot select a path without the missing build/arm provenance. Current upstream attention source includes quantized-KV conversion, so the blanket "oneDNN SDPA is F16-only; q8 requires porting the rejected PR" is stale for current master. An older installed fork may still lack it. [Current attention source](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-sycl/fattn-onednn.cpp).
- **Native graph recording is not a safe drop-in environment tweak.** The inspected Intel extension disallows updatable finalization/update in native-recording mode, while inspected llama.cpp graph code uses these features. Check compatibility before timing it. [Intel extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc), [OpenAI audit](audit-openai.md).
- **The cited MMVQ PR is a useful lead, not a direct fix for MoE verification.** PR #29864's proposed path does not cover `MUL_MAT_ID`, and its standard backend tests do not reach the new kernels. PR #29245's cited A770 ~15.5% example is IQ2_XXS, not Ornith Q4_K_M. PR #28450's Gemma improvement is genuine implementation evidence but measured on B70. [#29864](https://github.com/ggml-org/llama.cpp/pull/29864), [#29245](https://github.com/ggml-org/llama.cpp/pull/29245), [#28450](https://github.com/ggml-org/llama.cpp/pull/28450).
- **Persistent JIT cache is not hidden VRAM.** Current llama.cpp docs warn about persistent-cache crashes; disabling it can be a targeted workaround. The Google explanation that disk kernel caching creates phantom VRAM reservations is unsupported. [SYCL documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md), [Intel cache variables](https://intel.github.io/llvm/EnvironmentVariables.html).

Live source was inspected on the review date; snapshots are retained under `papers/` and `evidence/`. Installed-binary behavior was not verified.

### 4. Similar performance symptoms do not prove a bottleneck

No benefit from pinning 2400 MHz does not prove VM_BIND/submission latency caused a xe regression. Comparing two different models' prefill speeds does not isolate expert offload. A long-context decode decline does not by itself prove insufficient parallelism. VMM-off preventing one crash would implicate allocation behavior but would not isolate the complete cause or prove stability. Split CPU/GPU execution may compute host experts on the CPU; it need not transfer all active expert weights over PCIe each token. [Fiddler](https://huggingface.co/papers/2402.07033) and [MoE offloading](https://huggingface.co/papers/2312.17238) support measuring placement and communication separately.

## Central claims by report prefix

| Prefix / report | Primary claims extracted | Comparison and evidential weight |
|---|---|---|
| **Anthropic** | MKL direction was reversed in prior advice; use MKL on for Ornith and off for d=128; standardize server measurements; V2 is a cheap next experiment; whole-model residency is the major upside; retain MTP and remove general-chat ngram | Strong attention to benchmark confounds, but the decisive reversal is not authenticated. Universal dense-backend superiority and residency certainty exceed evidence. Its "ILCL neutral" summary conflicts with its own reported loss. |
| **GLM** | Bank model-specific gains; establish a real-text baseline; try resident gpt-oss, driver A/B and quantized kernels; account for free VRAM; stop exhausted tuning | Correctly acknowledges the unverified driver gap and model-specific WG32 result. Overclaims that the pool is exonerated and oneDNN is dead; the latter contradicts its own slower-DNN-OFF observation. |
| **Google-1** | Preserve tuned settings; full residency is the next major gain; prefer MTP/draft speculation; recover a possible driver regression; upstream MKL gating and allocator accounting | Useful candidates, but DDR5 causation and residency superiority are not established. Its openness to draft models conflicts with the later categorical dismissal. |
| **Google-2** | Disable general Ornith ngram; gate MKL away from d=256; use more fit headroom and no prefetch; pin CCD0; investigate xe submission and compare a resident 14B | Mostly aligns with OpenAI-1. "Clock test proves submission," fixed CPU numbers, universal MKL gating and predicted 14B quality/throughput are unsupported. |
| **Google-3** | Disable ILCL and persistent cache; force F16 KV; enable expert cache 5000; disable FA for selected shapes; prefer allegedly uniform Q4_K_M; test Vulkan and 14B | Most corrective work required. Conflicts with Google-2 on ILCL; mixes B70/A770, weights/KV and MKL/global FA; wrong Phi dimension and KV math. Targeted cache workaround and controlled backend/model trials survive. |
| **OpenAI-1** | Large Ornith prefill gain possible from MKL-off; ngram-off gives a modest decode gain; isolate oneDNN SDPA; test GRF x WG and VMM/headroom; preserve CCS1; follow model-specific fixes | Broad useful inventory. MKL sign unresolved, F16-only limitation stale for current upstream, and percentages depend on missing campaign inputs. Correctly distinguishes implementation paths. |
| **OpenAI-2** | Prioritize allocator correctness, matched xe/i915 testing, grouped MoE kernels and small-batch matvec; profile before tuning; consider native graphs | Valuable source leads, but dense MMVQ does not cover indexed MoE; cited grouped A770 result uses another quant; native recording conflicts with updatable graphs. Engineering backlog, not an apply-now plan. |

**No source earns blanket trust.** Anthropic is useful for experimental design; OpenAI for implementation leads; Google/GLM for candidate lists. Their repeated numbers mostly share provenance. Google-3 is particularly unsuitable for direct production use. Agreement on ngram-off is encouraging but still one reported campaign, not four independent measurements.

## Where they agree and disagree

| Topic | Agreement/conflict | Resolution |
|---|---|---|
| General-chat ngram | Broad agreement it loses about 6.2%; specialized copy/code can win | High-priority matched test; do not ban all speculation. |
| MTP | Broad agreement; 17.6 versus 13.3 repeated | Reported +32.33% versus none. Draft 3 versus 6 has several reported baselines; keep each workload/build distinct. |
| MKL | Anthropic opposite to OpenAI/GLM/Google; GLM also places the 208/118 pair at a different depth | Route-labeled rerun required. |
| oneDNN | ON/OFF wording conflicts; GEMM/SDPA conflated | Inspect build and route; current upstream capability differs from old statements. |
| ILCL | Google-3 says disable; Google-2/Anthropic say preserve | Preserve the known-good baseline; compare effective queue behavior. An unset variable does not establish a universal default. |
| Expert cache | Google-3 recommends 5000/+30%; Anthropic reports -76% | Cross-system caching does not override a local loss. Revisit with a new implementation or measured reuse. |
| F16 versus q8 KV | Google-3 mandates F16; others retain q8 or propose A/B | Test memory, accuracy and actual dispatch together. |
| Full residency | Most expect major upside | Old IQ2_M control lost; optimize measured quality/latency, not residency alone. |
| Driver/backend | xe blamed by some, build-confounded by others; Vulkan generalized both ways | Match model, build, runtime and settings; defer disruptive changes. |

## Ranked actions

Ranking balances practical value, effort and evidence. **Likelihood is qualitative judgment, not a statistically estimated probability.** "High" for a diagnostic means likely to resolve uncertainty, not guaranteed acceleration. Complexity assumes an existing harness. Percentages are reported candidates or arithmetic, never new measurements.

| Rank | Action | Potential impact | Complexity | Likelihood / condition | Acceptance evidence |
|---:|---|---|---|---|---|
| 1 | Recover raw arms and establish a reproducible server baseline | Very high decision value; prevents choosing the wrong switch | Low-medium | High diagnostic value; unknown speed gain | Model/hash, build, libraries, environment, CLI, route, context, prompt-cache policy and repeated timings |
| 2 | Resolve MKL on/off per model and depth, leaving FA enabled | Potentially very high prefill; little direct decode gain for a prefill-only route | Low-medium | High information value; direction unknown | Both routes actually execute; compare quality/logits and prefill; no head-only gating |
| 3 | Test no-ngram for ordinary Ornith chat; retain separate copy/edit testing | Reported roughly +6.6% recovery; possibly lower peak memory | Low | Medium-high if production matches campaign | Identical representative prompts, temperature, output limits and cache state; request latency; no assumed OOM cure |
| 4 | Inspect and preserve CCS1, effective ILCL, pinned memory, fusion and tested profiles | Avoid reported 13-35% CCS or 23.6% ILCL losses | Low inspection; changing CCS may need maintenance | High for preserving a validated baseline; no gain if already correct | Live state and boot persistence; installed kernel/runtime semantics; no mode writes with active DRM clients |
| 5 | Test fit headroom 1024 -> 2048 -> 3072 with the crash workload | High stability value; speed may fall as weights move to host | Low-medium | Medium-high as mitigation, not root-cause proof | Peak memory, holders, repeated requests, production context and concurrency |
| 6 | Compare MTP draft 0/3/6 on the identified checkpoint | Reported +32.3% versus none and +4.8% versus one draft-6 baseline | Low-medium | Medium-high for that workload; not portable | Request latency, accepted tokens, verification cost and correctness on one build |
| 7 | Retest VMM on/off under identical memory pressure | High if failure disappears; ordinary speed benefit may be small | Low-medium | Medium; related closed PR does not prove the A770 fix | Reproduce and repeat; log allocations/offload; measure both stability and speed |
| 8 | Size production context to actual need, logging placement and buffers | Potentially high if it crosses an offload boundary | Low-medium | Medium; allocated context can matter at shallow occupied depth | Compare 32k/64k/131k only where requirements allow; retain required context capacity |
| 9 | Isolate oneDNN SDPA from GEMM/MKL with revision-aware KV support | Potentially high prefill; modest decode | Medium | Medium/unknown; implementation lead, not guarantee | Route confirmation, supported KV, bounded memory, correctness and request time |
| 10 | Test GRF x workgroups at real depths; retain WG32 baseline | Reported 5-18% long-context candidate | Medium | Medium for local shapes; further gain unknown | GRF mode, spills, occupancy, launch limits; start with automatic/16/32 |
| 11 | Increase logical/microbatch only for long enough prompts | Moderate/high prefill potential; memory/decode can worsen | Low-medium | Medium; no justified 30-60% forecast | Prompts of 4096/16384 tokens, resolved batch sizes, allocation logs and subsequent decode |
| 12 | Trial Level Zero V2 with graphs on/off | Small/moderate decode potential | Low-medium | Unknown; old copy probe had worse overlap | Active adapter and graph path, uninstrumented request gain; no assumed 5-15% |
| 13 | Recheck CCD affinity and thread count using actual topology | Small reported gain around 2.4% | Low | Low-medium; potentially near noise | Paired variation, correct CPU/cache map, host load; no assumed core IDs |
| 14 | Try a fully resident quant or smaller/different model | Potentially high latency/stability change, with quality risk | Medium | Unknown; one low-bit control already lost | Exact tensor/kernel types, full memory budget, task quality and latency |
| 15 | Compare F16 and q8 KV under controlled conditions | Variable speed; F16 costs more memory | Medium | Unknown; no universal q8 defect established | Same context/model; document dispatch changes; quality and headroom |
| 16 | Test manual expert placement/cache only with profiling | Potentially moderate; current cache reported harmful | Medium | Low-medium; reuse and implementation dependent | Expert reuse and CPU/GPU costs, actual placement; no arbitrary 5000-slot default |
| 17 | Matched Vulkan comparison | Variable; potentially useful for specific decode workloads | Medium | Unknown | Same GGUF/settings/context/quality; TTFT and decode; retain baseline binary |
| 18 | Profile, then adapt grouped MoE/MMVQ/attention kernels | Potentially high if the covered operation dominates | High | Low-medium until the hot path is identified | Actual operation/quant/GPU coverage; tests enter new dispatch; request-level gain |
| 19 | Matched xe versus i915 test | Uncertain; reliability is a separate question | High/disruptive | Unknown; quoted 25-30% gap is confounded | Matching userspace and workload, rollback path and separate stability evidence |
| 20 | Native graph recording | Uncertain | High if graph lifecycle needs redesign | Low as a drop-in; concrete compatibility concern | Supported graph-update semantics before performance work |
| 21 | Check Gemma D=512/GQA8 dispatch fix, if that exact model is wanted | Potentially high for the affected shape; none for unrelated models | Low-medium | Medium if the fix is absent; B70 gain is not an A770 forecast | Correct model geometry, commit ancestry, operation and request timings |
| 22 | Test pinned-memory 2 GiB chunking or copy mode when traces implicate transfers | Small/moderate conditional benefit | Low-medium | Low-medium; a different control from enabling pinned memory | Fixed placement, startup and request time, overlap and correctness |
| 23 | Compare OpenVINO or vLLM-XPU for a defined supported workload | Unknown; potentially useful for serving/concurrency | High relative to a switch test | Low until current model/backend support and need are established | Conversion/support check, equal quality, concurrency, request latency and memory |

Do not add the candidate gains: most affect the same bottleneck, and a prefill gain may have little value for a decode-heavy request. For a measured phase fraction `f` and its speedup `s`, ideal request speedup is `1 / ((1-f) + f/s)`, before interactions. Doubling a phase that consumed 10% of request time yields only about 5.3% overall.

### Low-priority or rejected advice

Do not deploy head-only global FA disablement, an explicit 5000 expert cache, universal F16 KV, "uniform Q4_K_M," or unconditional ILCL0. Do not infer a driver cause from a clock-negative test. Inspect current oneDNN code before porting quantized KV support. Clock/power resweeps, batches below 512 and prefetch repeats have little value until the workload or implementation changes. ReBAR/PCIe inspection is reasonable if not already recorded; no large gain is claimed without finding an actual misconfiguration.

## Minimum evidence to promote an experiment into advice

Keep one machine-readable record per arm: model repository/revision and GGUF hash; executable commit/build flags; kernel/driver/compiler/runtime; full CLI and effective environment; input token count, occupied KV depth and allocated context; K/V types; actual attention/graph/adapter path; tensor placement and peak memory. Use the same prompt set, output limit, sampling policy and prompt-cache state, rotate arm order, warm up, and retain per-run measurements rather than only averages.

Measure server prefill/decode plus client TTFT and complete-request latency; count actual output tokens and concurrency. For small~2% effects, run until paired uncertainty is smaller than the decision margin rather than assuming three runs suffice. Use correctness checks appropriate to the change: operation-level comparison for kernels, numerical tolerance and sampled quality forprecision changes, task quality forquant/model changes. Greedy string parity and aggregate perplexity are useful but neither alone proves all attention shapes or sampling distributions correct.

## Limits of the evidence

The raw matrix campaign, its arm definitions and the live production environment were not authenticated. Many numbers remain "reported local result," even when arithmetic is correct and multiple summaries agree. Papers mostly establish general mechanisms on other hardware, models and runtimes. GitHub author benchmarks are first-party observations of that implementation, not independently reproduced results here. A current source snapshot proves code content, not the installed binary's behavior. "Reviewed/done" means every original was read and audited with explicit unresolved claims; it does not mean every claim was verified true.
