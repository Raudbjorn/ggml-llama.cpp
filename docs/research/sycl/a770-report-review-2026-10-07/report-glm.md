Good initial results -- there are several highly relevant, recent sources (a May 2026 SYCL performance scoreboard, a July 2026 SYCL-vs-Vulkan throughput issue, and Arc-specific benchmark repos). Let me pull details from the most valuable ones.Strong material already: OpenVINO doubling SYCL throughput on the same card, a 2026 SYCL-vs-Vulkan gap report, xe-vs-i915 driver notes, and gpt-oss-20b fitting in 16 GB. Let me verify a few more specifics: the current SYCL backend docs (env knobs/known issues), the gpt-oss hardware guide, and any upstream discussion of the xe-driver regression they're seeing.Very productive -- the SYCL docs reveal several knobs the user hasn't listed (VMM pool toggle, pinned-memory 2G chunking, MKL FA diagnostics, memory-trace mode), and there's a dedicated research repo diagnosing exactly why Arc underperforms on quantized LLM decode. Two more targeted reads: that diagnosis repo, and the Phoronix xe-vs-i915 Alchemist comparison to contextualize their driver regression.Research budget: 4/5 iterations used. I'll spend the last iteration closing two gaps: a hands-on backend comparison for llama.cpp on Intel Arc, and a real Intel-GPU datapoint for gpt-oss-20b.# A770 status check: what's left on the table

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

Short version of your four questions:

- **One change from a surge?** Not one flag inside your current SYCL setup -- you're already past the typical efficiency of this card's stack. The surges live in four places outside it: a model that fits fully in VRAM, the Q4_0-class decode kernels, the xe-driver regression you've already measured, and the backend switch (OpenVINO/Vulkan) for the right workload.
- **Proven reliable on this card:** SYCL backend (A770 is an officially verified target [^1]), dense models up to ~14B fully resident at Q4 [^2], oneMKL flash attention for prompt processing at head dim <=128 [^1], and IPEX-LLM/OpenVINO as alternate runtimes [^3] [^2].
- **Most promising right now:** small-active MoE fully resident in VRAM, OpenVINO/vLLM for serving dense models, and -- the real long-term unlock -- getting quantized decode off the dp4a vector path onto the XMX matrix engines, which currently sit idle during token generation [^4].

## 1. Where you already stand

Your 62 tg64 on Llama-8B is ~53% of the ~117 t/s bandwidth ceiling for that model on the A770's 560 GB/s bus [^3]. Community research on Arc puts quantized decode at typically only 21-40% of theoretical bandwidth [^4], and the reference A770 SYCL numbers are far below yours (e.g. Mistral-7B Q4_K_M at 25.6 t/s on a stock build) [^2]. So your fork is already running at roughly 2x the reference stack. Calibrate accordingly: remaining SYCL-side headroom on a dense 8B is incremental, not multiplicative.

The important root-cause finding from independent A770 profiling: quantized decode kernels **don't use XMX/DPAS at all** -- they run integer dp4a (dot-product-accumulate) through the vector pipes, and Q4_0 needs two dp4a ops per byte, so decode is compute-bound before it's bandwidth-bound [^4]. That's consistent with your XMX-gather-crashes observation: the matrix engines are effectively dark during tg no matter what you do with the current kernels.

## 2. The ranked test list

| # | Test | Evidence | Expected |
|---|------|----------|----------|
| 1 | **gpt-oss-20b, fully in VRAM** (MXFP4, ctx <=32k, `-ub 4096 -b 4096`) | 12.0 GB weights + 2.7 GB compute + 0.2 GB KV per 8k -> 14.9 GB @8k, 15.5 GB @32k; won't fit at 131k [^5] | V100-16GB reaches 117 t/s tg128 [^5]; but given the dp4a ceiling, plan for ~35-55 t/s. Wins: no PCIe dependency, speed holds at depth, tiny sliding-window KV. Beating your Ornith 37 t/s real-text at depth is the success criterion |
| 2 | **Q4_0-family quants + wider DMMV reorder** on Ornith and the 8B | A770: `vdr_mmvq` 2->4 gave +19% Q4_0 tg (29.4->35.96), while Q4_K_M sat at 25.32 [^4]; Q4_0 has optimized SYCL kernels ~30% faster than Q4_K_M [^2] | +10-40% tg; your production runs Q4_K_M everywhere. Check perplexity before committing |
| 3 | **`GGML_SYCL_HOST_PINNED_MEM_2G=1`** | Upstream docs: pinned USM allocations above 2 GiB take the large-allocation path, which "serializes H2D copies with compute and prevents copy/compute overlap" [^1] | Directly targets your split-MoE expert fetches; may interact with your #88 copy-engine hook. Cheap env test |
| 4 | **OpenVINO for the dense models** | On an A770, OpenVINO beat SYCL by +59% to +140% (avg +113%) on INT4 exports: Phi-4 13.5->31.1, Mistral-7B 25.6->57.3, Qwen3-14B 14.7->23.3 t/s [^2] | ~2x for dense serving; needs OpenVINO INT4 exports, not GGUFs [^2]. A llama.cpp OpenVINO backend is also in development [^6] |
| 5 | **Vulkan backend A/B** on your own models | On Arc Pro B60 (gpt-oss-20b): Vulkan 19.8-22.2 vs SYCL 12.9-13.3 t/s [^6] [^6]; one report shows Vulkan 2.88x faster tg [^7]. But SYCL used to win on the A770 [^8], and Intel cooperative-matrix has known correctness/TDR issues [^9] [^10] | Inconsistent -- but it's one extra CMake build to find out per-model |
| 6 | **vLLM XPU for serving** | On B60, vLLM v0.14.0 hit 78.25 t/s on gpt-oss-20b vs 12.9 for stock llama.cpp SYCL [^6] | Continuous batching suits your shared desktop; untested publicly on A770 16GB |
| 7 | **`GGML_SYCL_MMVQ_WIDE=1`** on your Q8_0 Ornith runs | Wide-load Q8_0 mat-vec variant in upstream docs [^1] | Small; Q8_0 measured 28.6->30.8 t/s in the A770 profiling work [^4] |

## 3. Untested upstream knobs for your current stack

| Knob | Why it matters to you |
|------|----------------------|
| `GGML_SYCL_ENABLE_VMM=0` | Your pool abort is literally in `ggml_sycl_pool_vmm::alloc`; this switches the device-pool implementation [^1] |
| `GGML_SYCL_MEMTRACE=1`/`2` + `-lv 4`, `DEBUG_SYCL_POOL` | Allocation diagnostics to pin down that abort [^1] [^1] |
| `GGML_SYCL_GET_MEM_API` / `ZES_ENABLE_SYSMAN=1` | The legacy SYCL memory API **cannot report free VRAM on the A770 and returns total-as-free** [^1] -- over-optimistic fit accounting is a plausible contributor to your fit-target-1024 abort under a leaked competing server |
| `GGML_SYCL_MKL_FA_DIAG` / `_DEBUG` | Dumps output fingerprints labeled MKL/TILE/VEC -- exactly what your MKL d=256 issue draft needs [^1] |
| `GGML_SYCL_FA_ONEDNN_MAX_KV` | Watchdog/DEVICE_LOST cap at depth; only relevant if your fork ever routes through oneDNN SDPA [^1] |

Skip: `SYCL_CACHE_PERSISTENT` (docs explicitly warn it's crash-prone and only speeds startup) [^1], and `GGML_SYCL_USM_SYSTEM` (Xe2/Battlemage-only, not for DG2) [^1].

## 4. The xe regression -- your biggest recoverable chunk

Your -25-30% decode vs old i915 is not a universal xe property: Phoronix's Linux 6.19 Alchemist comparison found llama.cpp Vulkan tg effectively driver-neutral (i915 ahead 3/4 models, "no real performance difference"), while xe wins the overall composite on graphics/OpenCL workloads [^11] [^12]. So the gap is specific to your Level Zero/USM path. Two suspects:

1. The read-only-userptr retry patch itself -- fault-and-retry is a slow path; benchmark an unpatched runtime with write-through staging.
2. xe scheduler/copy-engine interaction -- which your #88 hook already touches.

Isolate it: boot the same 7.3-rc kernel with i915 (force-probed for DG2, as modern setups do in reverse [^13]) and an unpatched runtime. If the gap persists -> KMD, and it's bisectable and worth filing upstream -- that's 25-30% for every Arc LLM user. If it vanishes -> your runtime patch is the cost, and you can trade it deliberately. Note community guidance that both drivers claim Alchemist on recent kernels and mixed states cause hangs [^3], and remember your #88 hook only exists on xe -- measure xe+hook against i915 before concluding.

## 5. Your on-disk backlog, prioritized

- **gpt-oss-20b** -- top priority (row 1 above); use the original MXFP4 files, not requants [^5].
- **Phi-4, Qwen2.5-14B** -- both fit at Q4_K_M with ~7 GB to spare for context [^3], and A770 reference numbers exist for both classes [^2].
- **Mistral-7B** -- dense, expect your-8B-class numbers.
- **gemma4** -- check before benching: a 2026 SYCL tg pathology was reported on gemma-4-E4B [^7].
- **gpt-oss-120b** -- 61 GB; only viable with `--n-cpu-moe`, and on 16GB+PCIe it will crawl [^5].

## 6. File your findings upstream

Your MKL head-dim sign flip (+30-63% at d=128, -10-53% at d=256) is a genuinely useful upstream bug report: attach `GGML_SYCL_MKL_FA_DIAG` fingerprints for both head dims and propose gating the MKL route on head_dim <= 128 -- the docs confirm the route auto-triggers on quantized KV + batch >=1024 [^1]. Post your noise-gated A770 dataset to the Intel GPU SYCL scoreboard discussion [^14]. And note the A770 profiling repo has vdr_mmvq patches "prepared against llama.cpp HEAD, ready for submission" [^4] -- your fork could trial them immediately.

## 7. Not worth more time

oneDNN (your 45-65% loss), XMX gather on acm (the matrix engines aren't used by quantized decode anyway [^4]), ngram spec on varied prompts, prefetch slots, and IPEX-LLM for models your fork already beats -- it's the low-friction container path, not the fast one [^3].

**Bottom line:** within SYCL you're near the practical ceiling for this card; the genuine surges are (1) fully-resident MoE, (2) Q4_0-class decode kernels, (3) recovering the xe regression, and (4) OpenVINO/vLLM for the workloads where they've been proven 2x on this exact GPU. The deepest prize -- and the one that fits your fork's trajectory -- is DPAS/XMX integration for quantized decode, which upstream identifies as requiring substantial kernel rewrites and blocking all further gains [^4].

**References**

[^1]: [docs/backend/SYCL.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) (21%)
[^2]: [diunox/arc-inference-bench GitHub Repo](https://github.com/diunox/arc-inference-bench) (7%)
[^3]: [Intel Arc A770 Local AI Guide: 16GB VRAM, SYCL, Ollama](https://localaimaster.com/blog/intel-arc-a770-local-ai) (17%)
[^4]: [sleepyeldrazi/intel-gpu-llm-diagnosis GitHub Repo](https://github.com/sleepyeldrazi/intel-gpu-llm-diagnosis) (7%)
[^5]: [guide : running gpt-oss with llama.cpp * ggml-org/llama.cpp * Discussion #15396 * GitHub](https://github.com/ggml-org/llama.cpp/discussions/15396) (11%)
[^6]: [Marvin Damschen | llama.cpp for running local LLMs on Intel GPUs](https://marvin.damschen.net/post/intel-arc-llama.cpp/) (18%)
[^7]: [[SYCL] Low generation throughput on Intel Arc compared to Vulkan backend](https://github.com/ggml-org/llama.cpp/issues/26010) (1%)
[^8]: [llama.cpp benchmarks of Llama-3.1-8B on Arc A770 ...](https://www.reddit.com/r/IntelArc/comments/1enunga/llamacpp_benchmarks_of_llama318b_on_arc_a770/) (1%)
[^9]: [Weekly GitHub Report for Llama.cpp: March 31, 2025 - April 07, 2025...](https://buttondown.com/weekly-project-news/archive/weekly-github-report-for-llamacpp-march-31-2025/) (1%)
[^10]: [Vulkan/Intel bug: VK_KHR_cooperative_matrix causes ...](https://github.com/ggml-org/llama.cpp/issues/20554) (0%)
[^11]: [Intel Xe vs. i915 Driver Performance On Linux 6.19 For Arc Alchemist GPUs - Phoronix](https://www.phoronix.com/review/intel-xe-i915-linux-619/4) (6%)
[^12]: [Intel Xe vs. i915 Driver Performance On Linux 6.19 For Arc Alchemist GPUs - Phoronix](https://www.phoronix.com/review/intel-xe-i915-linux-619/5) (8%)
[^13]: [Issue #916 * intel/compute-runtime](https://github.com/intel/compute-runtime/issues/916) (0%)
[^14]: [Performance of llama.cpp on Intel GPU with SYCL backend * ggml-org llama.cpp * Discussion #23313](https://github.com/ggml-org/llama.cpp/discussions/23313) (1%)
