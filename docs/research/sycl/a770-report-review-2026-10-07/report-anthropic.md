# Intel Arc A770 (DG2/acm-g10) LLM Inference: What to Test Next, What Is Proven, and Where the Headroom Is (October 2026)

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

You are not one configuration change away from a large jump on your current SYCL production path. Your dense numbers already match the best public A770 results, and your MoE decode is limited by host-RAM expert traffic, not by a missing flag. The biggest gains you have not measured are outside your current tuning: (1) a same-build xe-vs-i915 A/B, because public data contradicts your belief that xe costs you 25-30%; (2) the Unified Runtime Level Zero v2 adapter, which gave one A770 user +14% tg; (3) the Vulkan backend on current Mesa for MoE decode; and (4) switching your production model to one that fits in VRAM (gpt-oss-20b or a <=15 GB quant of a 30-35B-A3B).

## TL;DR

- **No single-flag surge on SYCL.** Your Llama-3.1-8B Q4_K_M at ~62 t/s tg is ~54% of the 560 GB/s ceiling, in line with the best public A770 SYCL results (~64-68 t/s on the smaller Llama-2-7B Q4_0). Your Ornith decode is bounded by expert bytes read from DDR5. The only lever that plausibly gives a >=1.5x decode jump is getting the whole MoE into VRAM, through a smaller quant or a model that fits.
- **Re-check your xe-vs-i915 assumption first.** On one A770, SYCL decode on llama-2-7B Q4_0 went from 34.5 to 55.5 t/s (FA off) and from 39 to 64.5 t/s (FA on) after switching i915 -> xe.\[1\] Phoronix (Michael Larabel, Dec 28, 2025, Linux 6.19) found "no real performance difference" in llama.cpp Vulkan between the two drivers on an A580. Your 25-30% gap more likely comes from a build or config difference than from the kernel driver. Prove it with a same-binary A/B before acting on it.
- **Most promising now:** `SYCL_UR_USE_LEVEL_ZERO_V2=1` (+14% tg measured on an A770); Vulkan on Mesa >=26.1 as an MoE decode competitor (gpt-oss-20b at 61-72 t/s, Qwen3-30B-A3B Q4_K_M at ~48-49 t/s on A770 Vulkan);\[2\]\[3\] gpt-oss-20b MXFP4 as your first untested model; and `GGML_SYCL_ENABLE_VMM=0` as a likely fix for the pool abort.\[4\]

## Key Findings

### Ranked experiments you have not run

| # | Experiment | Expected gain | Evidence strength | How to run it |
|---|---|---|---|---|
| 1 | Unified Runtime L0 v2 adapter | +5-15% tg, +3-6% pp | Medium (one A770 report, controlled same-build) | `SYCL_UR_USE_LEVEL_ZERO_V2=1 llama-bench ...`. Compare against `=0` on 8B and Ornith at depth 0/16k/64k. |
| 2 | Production model that fits VRAM: gpt-oss-20b MXFP4 (11.27 GiB)\[2\] | MoE tg 60-70+ t/s vs your 37 real-text | Strong (several A770 Vulkan runs)\[2\]\[3\] | `llama-bench -m gpt-oss-20b-mxfp4.gguf -ngl 99 -fa 0,1 -p 512 -n 128` on SYCL and on Vulkan |
| 3 | Same 30-35B-A3B in a quant <=~14.5 GB (IQ3_XXS/IQ3_S/Q3_K_S/UD-Q3_K_XL), fully resident | Plausibly 1.3-1.8x real-text tg vs partially offloaded Q4_K_M | Medium (inferred from bandwidth math plus offload data). Quality cost not measured. | `-ngl 99 --n-cpu-moe 0 -c 32768 -ctk q8_0 -ctv q8_0` and verify nothing spills to host |
| 4 | Vulkan backend on Mesa >=26.1 (ANV, KHR_coopmat / int-dot) for MoE decode | 0 to +30% tg on MoE. Likely lower pp than SYCL. | Medium (A770 numbers exist but are mostly Windows; B70/B580 Mesa 26.1 gains are documented)\[5\] | `cmake -DGGML_VULKAN=ON`, then `llama-bench -fa 0,1 -ctk q8_0 -ctv q8_0 --n-cpu-moe N`. Also try `GGML_VK_DISABLE_MMVQ=1`. |
| 5 | Same-binary xe vs i915 A/B | Settles your 25-30% claim. Public data says xe is faster for SYCL. | Strong that xe >= i915 for SYCL decode\[1\] | Boot with `i915.force_probe=56a0 xe.force_probe=!56a0` vs the reverse. Same build, same env. |
| 6 | `GGML_SYCL_ENABLE_VMM=0` for the `--fit-target 1024` abort | Removes the abort, may recover margin | Medium (upstream PR describes VMM pool pinning committed pages)\[4\] | `GGML_SYCL_ENABLE_VMM=0 llama-server ... --fit-target 1024` |
| 7 | f16 KV vs q8_0 KV at depth | Possibly +10-40% tg past 16k context | Low-Medium (B70 SYCL observation; you have not swept it)\[5\] | `llama-bench -ctk f16,q8_0 -ctv f16,q8_0 -d 0,16384,65536` |
| 8 | `-ub 1024/2048` for prefill | +30-60% pp on long prompts | Medium (B70: 1,131->1,824 t/s with ub 512->2048)\[5\] | `llama-bench -ub 512,1024,2048 -p 2048 -n 0` |
| 9 | Host-pinned staging buffers (upstream PR #26789) on the offloaded Ornith | +5-13% pp, small tg gain | Low-Medium (B70 + DS4F only)\[6\] | Rebase onto a build containing #26789. Check that `GGML_SYCL_ENABLE_HOST_PINNED_MEM` is not 0. |
| 10 | Explicit `-ot` placement instead of `--fit` | 0-10% tg | Low (depends on model) | `-ngl 99 -ot "blk\.(2[4-9]|3[0-9])\.ffn_(up|down|gate)_exps\.=CPU"`. Keep attention, shared experts and norms on GPU. Sweep the boundary. |

Notes on the top items:

- **L0 v2 adapter.** On an A770 under xe (Ryzen 5 7500F, kernel 7.0, compute runtime 26.22.38646.4, build 683f0c72e/9941), llama-2-7B Q4_0 moved:
  - FA0: tg 51.39 -> 58.68 t/s, pp 1,619 -> 1,713 t/s
  - FA1: tg 60.98 -> 68.18 t/s, pp 1,089 -> 1,127 t/s\[1\]

  This is the cheapest test on the list, and it targets launch and submission overhead, which your fork's own notes identify as the n=1 MoE decode bottleneck.\[7\] Expect the gain to be larger on MoE than on dense if your graph path does not already hide submission cost. It may also interact with `GGML_SYCL_ENABLE_GRAPH=1`, so test with graph on and off.
- **Real-text vs llama-bench tg on MoE.** Random-token decode spreads routing roughly uniformly across experts. Real text routes in correlated ways, and the experts it favours may be the ones `--fit` placed in host RAM, so the share of bytes read over DDR5 and PCIe differs between the two. Real-text runs also include sampling, the `--jinja` template, and ngram-mod drafting overhead (which you measured at -6%). That explains much of the 45-49 vs 37 t/s gap. This is reasoning, not a published measurement: test it by logging expert-hit histograms or by comparing tg with `--spec-type none` on identical prompts. A fully VRAM-resident model removes the routing-placement part of the gap.

### Where your findings agree or conflict with public data

| Your finding | Public data | Verdict |
|---|---|---|
| xe decode ~25-30% below old i915 | digitalscream's A770 SYCL: i915 tg 34.47/39.09 -> xe 55.53/64.49 (FA0/FA1).\[1\] noise-field (Aug 17, 2026): "Xe driver gives a huge boost over i915, with decode rivaling Vulkan."\[1\] One maintainer reply (NeoZhangJianyu, May 22, 2026) said "i915 has better performance, but not recommended due to it's old driver" but gave no numbers.\[1\] | **Conflict.** The measured evidence favours xe. |
| oneDNN OFF (45-65% slower pp with it) | Upstream's oneDNN fused FA path (PR #25222) is limited to Battlemage because oneDNN returns wrong results on xe_hpg (oneDNN#5510)\[1\] | **Consistent.** oneDNN is not a DG2 win today. |
| oneMKL FA: d=128 win, d=256 loss | No public report of this head-dim sign flip found | **Unreported publicly.** Worth upstreaming as an issue with your data. |
| Pool VMM abort at fit-target 1024 | PR #29265: the SYCL VMM pool "keeps committed physical pages for the lifetime of the pool"; with VMM on and an over-VRAM model, pp collapsed to 0.7 vs 6.2 t/s (B570, Ornith-1.5-35B-A3B Q4_K_M). The PR proposed `GGML_SYCL_ENABLE_VMM=0` by default and USM fallback.\[4\] | **Likely the same mechanism.** Batched verification raises the peak temporaries the pool then pins. |
| Speculative ngram neutral/negative on varied prompts | A770 multi-column verification is expensive. Q5_K MMVQ row pairing roughly halved A770 throughput at n=3-5 (275->529 us at n=3),\[8\] and the fork notes host/driver launch cost "about 10x larger with draft-mtp".\[9\] | **Consistent.** Verify cost on DG2 limits draft gains. |
| MTP +26-32% on Qwen4Exp | OpenVINO Gemma-4 E4B MTP on A770: 23.5% acceptance, ~86% of decode time outside `infer()`\[10\] | **Consistent.** MTP is the only speculation path with clear wins on this card. |
| SYCL vs Vulkan MoE | Feb 2026 (b8157, Windows): savvadesogle reported in issue #19918 ("[SYCL][Intel] Low performance on MoE models - SYCL is slower than VULKAN (A770)") SYCL "PP: 600 vs 1100 t/s, TG: 10 vs 68 t/s" vs Vulkan on unsloth/gpt-oss-20b-GGUF and lmstudio-community/Qwen3.5-35B-A3B-GGUF. A maintainer replied: "SYCL backend is slower than Vulkan is the truth." | **Open question for your fork.** Your SYCL MoE work may have closed the gap. Only a side-by-side will tell. |

## Details

### 1. xe vs i915 on DG2

- **Status.** DG2 still defaults to i915. xe requires `i915.force_probe=!56a0 xe.force_probe=56a0`.\[11\]\[12\] The kernel Xe plan states that force_probe is lifted only for platforms productised on xe, so expect DG2 to stay opt-in.\[13\] HuC/media support for DG2 on xe was still being posted as patches in 2026, which is a reason to stay on i915 only if you need AV1 or HEVC encode.\[14\]
- **Compute runtime.** Compute-runtime issue #905 reported A770 not enumerated under xe on runtime 26.05.\[15\] Issue #916 reports a 25.40 -> 26.09 regression in two-A770 USM allocation under xe.\[16\] Your read-only-userptr retry patch fits this pattern: xe compute on DG2 works, but it is still the less-tested path.
- **Performance evidence.**
  - Phoronix, Aug 2025 (Linux 6.17, A770): switching to xe "can be rather dramatic" for OpenCL compute.\[11\]
  - Phoronix, Dec 28, 2025 (Michael Larabel, Linux 6.19, A580; A750/A770 would not light up on 6.19-git at the time): llama.cpp Vulkan "saw no real performance difference" between the two drivers, though i915 was faster on 3 of the 4 tg128 tests (Tulu-3-8B, Mistral-7B and R1-Distill-8B, all Q8_0) and xe on granite-3b-a800m.
  - Community SYCL A770 data (above) favours xe by 40-60% on decode.
- **ccs_mode.** Your issue #92 is correct and matches the driver design: both drivers default to one CCS owning all four slices, and xe only adds a knob.\[17\] ccs_mode=1 is the right setting for single-tenant inference.
- **Would reverting to i915 recover 25-30%?** Probably not. The public evidence points the other way. Run a same-binary A/B (experiment #5) before spending time on GuC/SLPC tuning. If you do probe frequency, check the xe GT frequency sysfs and confirm the card holds its boost clock during decode with `intel_gpu_top` or `xe` hwmon. There are no published reports of SLPC capping A770 decode.

### 2. Cross-backend comparison on A770

| Stack | Model / quant | pp512 | tg128 | Source / date / build |
|---|---|---|---|---|
| SYCL (xe) | llama-2-7B Q4_0, FA1, L0 v2 | 1,127 | 68.18 | fdkevin0, Jul 2026, b9941\[1\] |
| SYCL | llama-2-7B Q4_0, FA1 | 707 | 67.09 | arthw, May 29, 2026, 19e92c3\[1\] |
| SYCL (oneDNN FA PR test) | llama-2-7B, f16 KV | 975 | 71.00 | arthw, Aug 5, 2026, PR #25222\[1\] |
| SYCL | llama-8B Q4_K_M | 1,702 | 29.26 | PR #13109 (2025, historical)\[18\] |
| SYCL (yours) | Llama-3.1-8B Q4_K_M | ~1,600 | ~62 | your fork, Oct 2026 |
| Vulkan (Windows) | Llama-3.1-8B Q4_K_M, FA0 | 918 | 53.63 | Issue #17628, b7189\[2\] |
| Vulkan (Windows) | gpt-oss-20B MXFP4, FA1, `GGML_VK_DISABLE_MMVQ=1` | 973 | 66.08 | Issue #17628, b8234\[2\] |
| Vulkan (Windows) | gpt-oss-20B MXFP4, FA0 | 884 | 60.95 | Issue #17628, b7189 |
| Vulkan (Windows, 2xA770 visible) | Qwen3-30B-A3B Q4_K_M 17.28 GiB | 215 | 48.60 | Issue #17628, b8429\[2\] |
| Vulkan (Fedora 44) | gemma4 E4B Q4_K_M | 809 | 50.31 | Discussion #26823, Aug 2026, b10068\[19\] |
| SYCL (Fedora 44) | gemma4 E4B Q4_K_M | 1,096 | 32.80 | Discussion #26823, Aug 2026, b10335\[19\] |
| OpenVINO (Windows) | gpt-oss-20B | -- | 13 | openvino #35199, Apr 2026\[3\] |
| OpenVINO 2025.4.1 | Qwen3-8B INT4 | -- | 28.1 | rick-stevens-ai benchmarks, Jan 2026\[20\] |

What the table shows:

- **SYCL vs Vulkan.** SYCL wins pp on dense models. Vulkan has historically won tg, especially on MoE and gemma. Your SYCL tg on 8B (~62) is already above the best A770 Vulkan 8B Q4_K_M result found (53.6).
- **Prefill.** Upstream Vulkan's Qwen3-30B-A3B pp of ~215 t/s on A770\[2\] is far below SYCL-class prefill, so Vulkan is a decode play only.
- **Mesa.** On Battlemage, Mesa 26.1 roughly doubled Vulkan decode (37.8 -> 76 t/s, Qwen3.6-35B-A3B on B70).\[5\] There is no equivalent published A770 measurement, but Arch ships current Mesa, so the test is cheap.
- **Stability caveat.** A770 Vulkan llama-server degraded after ~7-8 h (fence timeouts, empty EOS replies; issue #29526, Sep 2026). The same reporter filed a separate SYCL decode-fence deadlock after ~18 h (issue #29527, A770, build 11100/7ab4ee7ba, oneAPI 2026.1), with "41 of 42 process threads are stuck in futex_wait_queue"; after a restart tg returned to ~21.19 t/s.
- **IPEX-LLM** was archived by Intel on Jan 28, 2026 and is now read-only; Intel cited "known security issues". Its portable llama.cpp/Ollama zips are frozen (Ollama v0.5.4 in the zip). Do not use it.
- **OpenVINO GenAI.** The OpenVINO 2026.4 release notes (Sep 16, 2026) and the OVMS v2026.4.0 notes state "Added support for Xe GPUs for MoE models, including Intel Arc A770", along with Qwen3-30B-A3B and Gemma4-26B-A4B MoE support, after the earlier 13 t/s gpt-oss result; 2026.4.1 followed on Oct 1, 2026. This is untested by the community at scale, so it is worth one benchmark of gpt-oss-20b if you want a non-llama.cpp data point.
- **llm-scaler (vLLM)** officially targets Arc Pro B60/B70.\[21\] For A770, its README points to the older `intelanalytics/multi-arc-serving` image.\[22\] One A770-specific harness pins `intel/llm-scaler-vllm:0.26.0-b2` (Oct 2026),\[23\] but no A770 throughput numbers were found. It is batch-oriented, so it is unlikely to beat llama.cpp at batch 1.
- **Fastest today.** pp: SYCL. Dense tg: your SYCL fork. MoE tg: unresolved between your SYCL fork and Vulkan.

### 3. MoE larger than VRAM on 16 GB

- **Find the knee.** The fastest configuration is the smallest `--n-cpu-moe` (or tightest `-ot`) where nothing overcommits VRAM. Overcommit causes driver paging and collapse; one published sweep went from 11.09 to 54.04 t/s tg by moving from overcommit to explicit expert offload.\[24\]
- **Placement differs between `--fit` and `-ncmoe`.** One multi-GPU sweep shows `--fit` offloads the last layers' experts while `-ncmoe` offloads the first: -fitt 1 gave 30.24 +/- 7.31 t/s vs `-ncmoe 11` at 35.38 t/s for Qwen3.6-35B-A3B UD-Q4_K_M.\[25\] That is Vulkan on a 7800 XT, but placement order is backend-agnostic. **Test `-ncmoe` explicitly against your `--fit on`.**
- **Context costs VRAM.** At `--ctx-size 131072`, every KV byte is VRAM not given to experts.\[26\] If your real sessions rarely pass 32k, a 32k production context with fewer CPU experts will decode faster.
- **PCIe.** Weights are not streamed. Activations cross the bus and experts run on the CPU.\[27\] PCIe 4.0 x16 (~32 GB/s)\[28\] is therefore not the decode limit. DDR5 bandwidth and CPU matmul are, which is why your CCD0 `-t 6` result (+2.4%) makes sense.
- **Smaller quant vs offload.** No A770-specific head-to-head was found, so this is inference (see the theoretical ceiling below). A fully resident IQ3/Q3_K version of the same model removes all host traffic, which is why it ranks #3.
- **Host memory duplication.** PR #29265's author also saw host RSS grow by ~7 GB for a 5.4 GB model at `-ngl 99`, which suggests weights stay resident in both places.\[4\] Use `--no-mmap` and measure RSS, especially with Plex/Postgres competing for page cache.

### 4. Quant formats on Arc

- **Reorder layouts.** Q4_0 (PR #12035) and Q4_K MMVQ (PR #13109) have optimized paths, controlled by `GGML_SYCL_DISABLE_OPT`.\[18\]\[29\]\[30\] A Q5_K reorder MMVQ and fused GLU is in PR #29375, open as of Sep 2026.\[8\] Your fork gates its row pairing on acm_g10 because pairing halves A770 throughput at n=3-5.\[8\]\[31\]
- **Q8_0 cliff.** On B70, Q8_0 reaches only 21-24% of bandwidth vs 53-64% for Q4_K_M, so Q8_0 tg was 4-5x slower despite 1.7x more data (SYCL Q4_K_M 20.56 vs Q8_0 4.97 t/s).\[32\] Treat Q8_0 on DG2 as suspect until you measure bandwidth efficiency. Your Ornith Q8_0 result should be checked against this.
- **Q4_0.** On A770, llama-2-7B Q4_0 posts the highest public tg (64-71 t/s). For gpt-oss-20b, upstream docs say Unsloth's Q4_0 mix (Q4_0 + Q8_0 + MXFP4) performed better than MXFP4_MOE on OpenCL/Adreno.\[33\]\[34\] That is not proven on SYCL.
- **IQ quants.** Your fork has a grouped MoE XMX GEMM for IQ weights.\[7\] Benchmark IQ3_S/IQ4_XS decode before assuming IQ is slower than K-quants on DG2.

### 5. SYCL tunables and upstream work (2025-2026)

- Flash attention landed in the SYCL backend in March 2026.\[35\]\[36\] Maintainers acknowledge that "after the flash-attention feature is added, the PP is decreased and TG is increased",\[37\] which matches the FA1 rows above.\[37\]
- SYCL graph record-once/replay (upstream #28725) is the basis for your `GGML_SYCL_ENABLE_GRAPH`.\[38\]
- `GGML_SYCL_ENABLE_VMM` and host pinned memory (#26789) are the newest memory-path changes.\[4\]\[6\]
- `GGML_SYCL_PRIORITIZE_DMMV` and other older knobs are superseded on Q4_0/Q4_K by reorder MMVQ.
- Maintainer NeoZhangJianyu wrote in issue #19918 that "SYCL was decreased the performance in last year" and that "There is no commercial support for SYCL backend and less developer for it." Expect upstream improvements to come slowly, and expect your fork to remain ahead on A770.

### 6. Speculative decoding

- **Evidence on DG2.** Verification of k>1 tokens is not cheap on DG2. Small-n MMVQ costs scale poorly, and per-launch host overhead multiplies with draft depth.
- **MTP heads are the proven path** (your +26-32%). Draft models and EAGLE-3 (OpenVINO 2026.4 adds EAGLE-3 to GenAI)\[39\] are unproven on A770.
- **Recommendation.** Keep `--spec-type none` for general chat. Enable ngram only for copy/edit endpoints. Spend speculation effort on MTP-capable models.

### 7. System-level tuning

- **ReBAR is required.** One A380 user notes SYCL needs ReBAR to use xe.\[1\] Your BAR is 16 GB, so this is satisfied.
- **Level Zero.** Test `SYCL_UR_USE_LEVEL_ZERO_V2=1` (above). Keep `ONEAPI_DEVICE_SELECTOR=level_zero:0`. The Fedora 44 SYCL user's tg went from ~4.8 to ~33 t/s only after excluding the iGPU with `--device SYCL0`.\[19\] You have no iGPU in use, but `ZES_ENABLE_SYSMAN=1` is needed for accurate free-memory reporting,\[36\] which `--fit` relies on.
- **`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`.** Relevant only if allocations exceed 4 GB on non-L0 paths.\[35\]\[36\]
- **Static linking.** arthw reported on Jun 8, 2026 (Discussion #23313): "When add -DBUILD_SHARED_LIBS=0 in building, I find the performance is reduced on Arc770. tg: 58->53 without FA." Another A380 user saw static builds faster. Check your packaging choice.

### 8. Theoretical ceiling

- **8B dense.** Llama-3.1-8B Q4_K_M is 4.58 GiB ~ 4.92 GB,\[2\] so the 560 GB/s ceiling is ~114 t/s.\[2\]\[40\] Your 62 t/s is ~54% of peak. CUDA on equivalent hardware typically reaches 60-70%; the B70 Vulkan state of the art is ~44-49%.\[5\] Realistic remaining headroom: ~10-20%, mostly in MMVQ kernel efficiency and launch overhead, not configuration.
- **35B-A3B MoE fully resident** (B70 analogue): ~3-3.5 GB read per token\[5\] gives a ceiling of ~160-185 t/s on an A770. At the B70's ~44% efficiency, that is ~70-80 t/s.
- **Your offloaded case.** Roughly a quarter or more of expert bytes come from DDR5 at an effective ~50-70 GB/s, so host-side time dominates per token. Real-text 37 t/s is plausible near-optimal for this placement.
- **Where the headroom is.** Residency (quant/model choice) is worth ~1.5-2x. Expert placement and context size are worth ~10%. Submission overhead (L0 v2, graphs) is worth 5-15%.

### 9. Models to run first

| Priority | Model | Why |
|---|---|---|
| 1 | gpt-oss-20b MXFP4 | 11.27 GiB, fully resident, 61-72 t/s tg on A770 Vulkan.\[2\]\[3\] A direct test of SYCL MoE kernels with no offload. |
| 2 | Qwen3.x-30/35B-A3B in IQ3/Q3_K <=14.5 GB | Isolates the offload penalty on your production architecture |
| 3 | gemma4 (E4B / 12B) | Public A770 SYCL vs Vulkan numbers exist (32.8 vs 50.3 t/s tg on E4B).\[19\] Shows whether your fork fixed the SYCL tg gap. |
| 4 | Qwen2.5-14B Q4_K_M (~9 GB) | Dense mid-size baseline. Expect ~30-35 t/s by bandwidth math. |
| 5 | Phi-4 (14B), Mistral-7B | Lower priority. Mistral-7B is a d=128 model, so expect the MKL-FA win. |

### 10. Multi-GPU and upgrade (brief)

- Two A770s with `--split-mode tensor` on SYCL with xe + IOMMU passthrough "can give usable speeds" (pp512+tg128 39.59 t/s).\[1\] Multi-A770 under xe hit a USM allocation regression in runtime 26.09 (compute-runtime #916).\[16\]
- A second 16 GB card mainly fixes residency for 30-35B MoE; it does not speed up decode per token.
- B70 (32 GB, 608 GB/s) runs Qwen3.6-35B-A3B fully resident at 76 t/s and is Intel's actively supported target (llm-scaler, oneDNN FA).\[5\]\[21\] For MoE throughput that is a clearer upgrade than a second A770.

## Recommendations

1. **This week:** run experiments 1, 2 and 6 (L0 v2, gpt-oss-20b, VMM off). Each takes minutes and either delivers a measurable gain or removes a blocker.
2. **Next:** run the same-binary xe/i915 A/B (experiment 5) before attributing anything more to the driver, and set up the Vulkan side-by-side (experiment 4) on Ornith with an explicit `-ncmoe` sweep.
3. **Production decision:** if a fully resident <=14.5 GB quant of your 35B-A3B keeps acceptable quality, switch to it and reduce context to what you use. That is the only change with a credible path to ~1.5x real-text decode.
4. **Upstream:** file the oneMKL FA head-dim sign flip and the pool-VMM abort with your data. Both are unreported or under-documented.

## Caveats

- Many A770 Vulkan numbers come from Windows (driver 8250)\[2\] and may not transfer to Linux ANV.
- The Qwen3-30B-A3B Vulkan run had two A770s visible,\[2\] so its placement is unclear.
- xe-vs-i915 evidence comes from a handful of community reports, not controlled studies. One reporter changed kernel and OS at the same time.
- The +14% L0 v2 result is a single report.
- Mesa 26.1 gains are documented on Battlemage, not DG2.\[5\]
- All MoE ceiling and real-text-gap figures are estimates from bandwidth math, not measurements.
- This stack changes weekly; re-benchmark after any Mesa, compute-runtime or oneAPI update.

## Sources

1. [Performance of llama.cpp on Intel GPU with SYCL backend * ggml-org/llama.cpp * Discussion #23313](https://github.com/ggml-org/llama.cpp/discussions/23313)
2. [Misc. bug: Vulkan's performance degradation(TG) on A770 from b7189 and FA problem](https://github.com/ggml-org/llama.cpp/issues/17628)
3. [GPT-OSS 20B A770 Low performance MoE * Issue #35199 * openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino/issues/35199)
4. [ggml-sycl : fix VMM pool pinning VRAM and collapse performance when the model does not fit](https://github.com/ggml-org/llama.cpp/pull/29265)
5. [Don't trust your old benchmarks: a weekend of testing on the Intel Arc B70 -- Jonathan Mann](https://jonathanmann.tech/blog/intel-arc-b70-llama-cpp-benchmarks/)
6. [Feature Request: Improve SYCL Host-to-Device Memory Access](https://github.com/ggml-org/llama.cpp/issues/26752)
7. [docs: A770 research note for Ornith and README performance notes with unbacked claims pruned by Raudbjorn * Pull Request #73 * Raudbjorn/ggml-llama.cpp](https://github.com/Raudbjorn/ggml-llama.cpp/pull/73)
8. [sycl : Q5\_K reorder-layout MMVQ and fused GLU by NickM-27 * Pull Request #29375 * ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/pull/29375)
9. [Re resync by Raudbjorn * Pull Request #55 * Raudbjorn/ggml-llama.cpp](https://github.com/Raudbjorn/ggml-llama.cpp/pull/55)
10. [Gemma 4 E4B MTP on Intel Arc A770 (StatefulGemma4MTPLLMPipeline): plugin option errors, full-prompt logits allocation, \~86% of decode time outside infer() * Issue #4594 * openvinotoolkit/openvino.genai](https://github.com/openvinotoolkit/openvino.genai/issues/4594)
11. [Switching From i915 To Xe Linux Drivers Can Yield Some Big Gains For Intel Arc A-Series - Phoronix](https://www.phoronix.com/review/intel-i915-xe-linux-2025)
12. [Intel Xe vs. i915 Driver Performance On Linux 6.19 For Arc Alchemist GPUs - Phoronix](https://www.phoronix.com/review/intel-xe-i915-linux-619)
13. [Xe](https://docs.kernel.org/6.5/gpu/rfc/xe.html)
14. [Patches Posted To Improve Linux Media Acceleration On Intel Alchemist GPUs - Phoronix](https://www.phoronix.com/news/Intel-HuC-DG2-Alchemist-Xe)
15. [\[GSD-12441\] DG2 (Arc A770) not detected by compute-runtime when using xe kernel driver * Issue #905 * intel/compute-runtime](https://github.com/intel/compute-runtime/issues/905)
16. [\[GSD-12641\] USM device allocation fails with UR\_RESULT\_ERROR\_OUT\_OF\_DEVICE\_MEMORY when Level Zero context spans 2 discrete Arc A770 GPUs (regression from 25.40 to 26.09) * Issue #916 * intel/compute-runtime](https://github.com/intel/compute-runtime/issues/916)
17. [xe on the A770: ccs\_mode is unreachable while the desktop runs, ZEX\_NUMBER\_OF\_CCS cannot work on xe, and the tenancy gates miss the compositor * Issue #92 * Raudbjorn/ggml-llama.cpp](https://github.com/Raudbjorn/ggml-llama.cpp/issues/92)
18. [sycl : Implemented reorder Q4\_K mmvq by sgeor255 * Pull Request #13109 * ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/pull/13109)
19. [Best Llama.cpp Backend for NUC 12 Extreme + Intel Arc A770 * ggml-org llama.cpp * Discussion #26823](https://github.com/ggml-org/llama.cpp/discussions/26823)
20. [GitHub - rick-stevens-ai/openvino-arc-a770-llm-benchmarks: OpenVINO LLM benchmarks on Intel Arc A770 GPU - Performance data for Qwen models * GitHub](https://github.com/rick-stevens-ai/openvino-arc-a770-llm-benchmarks)
21. [GitHub - intel/llm-scaler * GitHub](https://github.com/intel/llm-scaler)
22. [llm-scaler/vllm/README.md at main * intel/llm-scaler](https://github.com/intel/llm-scaler/blob/main/vllm/README.md/)
23. [Pin the vLLM image to the Intel scaler digest by KanenasInGreece * Pull Request #18 * KanenasInGreece/a770-builder](https://github.com/KanenasInGreece/a770-builder/pull/18)
24. [--n-cpu-moe (llama.cpp): the CPU-offload flag explained * Aliteq](https://aliteq.com/n-cpu-moe-llama-cpp-what-it-actually-does)
25. [MoE offload to second (slower) GPU rather than to CPU * ggml-org/llama.cpp * Discussion #22183](https://github.com/ggml-org/llama.cpp/discussions/22183)
26. [--n-cpu-moe Explained: llama.cpp MoE Offload Flags (2026)](https://openclawdc.com/blog/llama-cpp-moe-offload-flags-explained/)
27. [DEV Community](https://dev.to/someoddcodeguy/understanding-moe-offloading-5co6)
28. [llama.cpp n-cpu-moe performance: why speedups happen -- PartnerInAI](https://partnerinai.com/blogs/llamacpp-n-cpu-moe-performance-why-speedups-happen)
29. [\[SYCL\] Optimize mul\_mat for Q4\_0 on Intel GPU by NeoZhangJianyu * Pull Request #12035 * ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/pull/12035)
30. [llama.cpp: docs/backend/SYCL.md](https://fossies.org/linux/llama.cpp/docs/backend/SYCL.md)
31. [sycl: A770 gate for the Q5\_K MMVQ row pairing from #68, plus README performance notes and A770 research note by Raudbjorn * Pull Request #71 * Raudbjorn/ggml-llama.cpp](https://github.com/Raudbjorn/ggml-llama.cpp/pull/71)
32. [\[SYCL\] Q8\_0 quantization \~4x slower than Q4\_K\_M on Intel Arc Pro B70 (Xe2/Battlemage) -- kernel efficiency issue * Issue #21517 * ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/issues/21517)
33. [llama.cpp for OpenCL](https://huggingface.co/CrashOverrideX/Quillan-Ronin/blob/main/llama.cpp/docs/backend/OPENCL.md)
34. [github.com](https://github.com/ggml-org/llama.cpp/pull/17011/files)
35. [llama.cpp/docs/backend/SYCL.md at master * ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
36. [prism-ml-llama.cpp/docs/backend/SYCL.md at prism * bmaltais/prism-ml-llama.cpp](https://github.com/bmaltais/prism-ml-llama.cpp/blob/prism/docs/backend/SYCL.md)
37. [\[SYCL\]\[Intel GPU\] Long Term Features & Issues Tracking * ggml-org/llama.cpp * Discussion #5277](https://github.com/ggml-org/llama.cpp/discussions/5277)
38. [sycl: add graph record-once/replay-many (port of ggml-org#28725, #27689, #29338) by Raudbjorn * Pull Request #62 * Raudbjorn/ggml-llama.cpp](https://github.com/Raudbjorn/ggml-llama.cpp/pull/62)
39. [OpenVINO Release Notes -- OpenVINO(TM) documentation](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino.html)
40. [Intel(R) Arc(TM) A770 Graphics (16GB) - Product Specifications](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html)
