# A770 report review: accuracy, central claims, actionable ranking

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

Date: 2026-10-07. Reviewed: 9 reports from 5 sources (anthropic, openai x2, google x3, glm,
inceptionlabs x2). Ground truth used, in priority order:

1. Fork source at `/mnt/mrgr/strt/ggml-llama.cpp` (branch `strata`, 750765d80) and its `docs/research/`.
2. The installed production service (`llama-gpu@Ornith-1.5-35B-Q4_K_M` plus drop-ins) and `/usr/lib/libggml-sycl.so`.
3. Upstream GitHub state of every cited PR/issue (`gh`), checked today.
4. Model configs on the Hugging Face Hub, and 23 papers saved under `papers/` (index: `papers/README.md`).

No benchmark was run for this review. Every "impact" below is either a figure measured by someone else
(source named) or an estimate (marked as such).

---

## 1. Headline findings

1. **Probable live production loss nobody flagged as live.** The oneMKL FA route is on by default
   (`GGML_SYCL_ENABLE_MKL_FA=1`, `ggml-sycl.cpp:458`). Its gate (`fattn.cpp:776`) admits Ornith prefill:
   GQA 16:2, d=256, mask, no sinks, >=32 query rows, KV >=1024. No Ornith drop-in sets it to 0, and the
   installed `libggml-sycl.so` contains the route. Your own measurement says this route costs -10 to -53%
   pp at d=256. So production Ornith prefill very likely pays that today. The fix is one env line.
   Every source discussed the d=256 effect. None checked the default, and the two that proposed a switch
   named the wrong one (Inception: invented flags. Google-3: `-fa off`, which kills all FA).
2. **No source found a single config surge, and the ones claiming one are wrong.** Google-3's "one or two
   changes from a massive surge" rests on four recommendations that are false or harmful on this fork
   (section 3).
3. **Residency is real but smaller than claimed.** The fork already benchmarked a fully resident
   Ornith IQ2_M (11.68 GiB, on disk): tg128 53.5 t/s at d0, 48.3 at d8192
   (`docs/research/sycl-fa-large-grf-2026-09-30.md`). Against the 45-49 t/s llama-bench figure you
   reported for spilled Q4_K_M, that is +10-20%, not the 1.5-2x Anthropic and OpenAI project. The
   real-text gap may be larger and is unmeasured.
4. **Ornith's architecture undercuts two popular recommendations.**
   - KV is tiny: only 10 of 40 layers are attention (2 KV heads, d=256). 128k q8_0 KV ~ 1.4 GiB. Going to
     q4 frees ~0.7 GiB, about 1.4 of 40 expert layers (498 MiB each). OpenAI-2's top-ranked item is small.
     Google-3's "drop to f16 KV" costs 1.4 GiB of experts for a penalty that was never shown for KV.
   - Ornith has a shared expert (`shared_expert_intermediate_size: 512`). The routing-consistency paper
     (2505.16056, 20 MoE models) finds shared experts lower local routing consistency, which caps expert
     cache hit rates. Together with the fork's own `MOE-CACHE.md` warning (regresses with `--fit`), this
     argues against Google/Google-3's `--moe-cache` advice.
5. **Two evidence chains the reports lean on are confounded.**
   - xe vs i915: Anthropic's strongest datum (34.5->55.5 t/s after "switching to xe") came from a machine
     with i915 and xe both loaded. The maintainer named that dual-driver state as the root cause. Your own
     25-30% gap compares historical i915 numbers against current xe builds. Neither side has a clean A/B.
   - VMM pool: PR #29265 (disable VMM by default) was **closed unmerged**. Its author now suspects a
     different root cause, and the maintainer wants VMM kept on. `GGML_SYCL_ENABLE_VMM=0` stays a cheap
     experiment, not a known fix.

---

## 2. Per-source accuracy

Grades reflect factual accuracy against fork source, upstream state, configs and papers. They do not
grade writing.

| Source | Grade | Verified correct | Wrong or unsupported |
|---|---|---|---|
| **anthropic** | A- | Issue/PR citations exist and quotes match (#19918 "SYCL backend is slower than Vulkan is the truth", #17628, #29526/#29527, #21517). Reads "sign flip" correctly as a perf sign flip. oneDNN gate rationale. ngram verify-cost reasoning matches fork notes. Fit vs `-ncmoe` placement point. Hedged caveats section. | Ranks L0 v2 adapter #1, but the fork measured that adapter serializing queues and blocking copy overlap (`sycl-prefetch-second-queue-2026-09-28.md`). Presents xe>i915 as strong evidence; it is confounded (above). "1.5-2x from residency" contradicted by the on-disk IQ2_M result. "Weights are not streamed" holds for decode only; op-offload streams experts over PCIe during prefill (fork lever #3). |
| **openai** (1) | B | Graph-replay verification, geometry-based FA routing, soak testing, staged elimination, WG sweep shape. Correctly treats PR numbers as audit targets. | States #21992/#21995/#21996 are "present in the upstream project". All three were **closed unmerged**. Ranks grouped MoE XMX (#29245) as most promising; the fork ported it and measured no gain at Ornith shapes. Overweights q4 KV for Ornith. |
| **openai-2** | B+ | PR states correct as of today (#29500 merged today, #21992/5 closed, #29809 open B70-only). `GET_MEM_API` check. WGxlarge-GRF 2x2 is a sound interaction test. Vulkan GDN fix (#29476) relevance to Ornith's 30 GDN layers is the best Vulkan argument in any report. | Top-ranked item (q4 KV to change residency) is small on Ornith (~0.7 GiB). Suggests K-only q4 as the compromise; KVTuner/KIVI/KVQuant all find keys *more* sensitive, so V-only q4 is the safer half. `GET_MEM_API=0` is already the default in the fork, so that check passes by construction. |
| **glm** | B+ | Real repo citations. Points to `GGML_SYCL_MKL_FA_DIAG` for the upstream issue (exists, `fattn.cpp:946`). `HOST_PINNED_MEM_2G` exists and defaults 0. dp4a-not-XMX decode diagnosis is consistent with fork findings. gpt-oss memory math sensible (model card: MXFP4 ~4.25 bpw, fits 16 GB). | `GGML_SYCL_MMVQ_WIDE=1` is already default (`ggml-sycl.cpp:464`). OpenVINO "+113%" compares INT4 OpenVINO exports with GGUF quants, not like-for-like. B60 Vulkan/vLLM numbers are not A770. |
| **google** (1) | C+ | Hints at testing immediate command lists `=0` (agrees with fork lever #1). CCD pinning syntax. Q4_0 vs K-quant decode cost. MTP as best spec path. | Says A770 bandwidth is 512 GB/s; the 16 GB A770 is 560 GB/s. Calls `radv` a Mesa Intel driver (radv is AMD). `--moe-cache 2048/4096` contradicts fork docs. `ZE_ENABLE_PCI_ID_DEVICE_ORDER` has nothing to do with allocation limits. Claims Vulkan "often rivals or exceeds SYCL tg"; the fork measured Vulkan slower on dense (52.6 vs 55.5-59.0 t/s). |
| **google-2** | C | MoE spill is the bandwidth problem. oneDNN off. | Assumes the xe gap is driver-caused ("recover 20-30%"). Draft-model 1.5-2x is unproven on DG2, where multi-column verify is the known weak point. "DeepSeek-V3 (Small/Distill)" is not a real model line. |
| **google-3** | D | Vulkan as diagnostic baseline. MTP over ngram. Qwen2.5-14B as a resident dense baseline. | See section 3: at least 12 false technical claims, several of which would hurt production if applied. Citations are mostly blogs/Reddit and B70 sources reused as A770 evidence. |
| **inceptionlabs** (1) | C | Reasonable short test list. Clock check is cheap. | "Hardware-supported multi-token prediction": MTP is a model feature, not hardware. |
| **inceptionlabs-2** | D | The idea of gating MKL by head dim is right. | Invents `GGML_SYCL_MKL`, `MKL_FA_DISABLE`, `-DGGML_SYCL_FATTN_MKL`, `GGML_SYCL_FORCE_MALLOC`, `GGML_SYCL_POOL_SIZE`, `GGML_SYCL_AUTO_DISPATCH`, `GGML_SYCL_FORCE_SYCL` (none exist; grep-verified). Claims `GGML_SYCL_DNN` controls MKL FA; it controls oneDNN only. Treats "sign flip" as output corruption. Says rebasing brings fix `e8ec7ab` "fattn-mkl: fix interleaved dst layout"; that is a sub-commit squashed into #25025, the PR that added MKL FA, so the fork already has it. Contradicts itself (first "no patch exists", later "a proven fix exists"). Wrapper script is broken (`SHIFT 1`, a nonexistent `gguf` API call, sets a nonexistent variable). |

### Errors repeated across sources

- **"Immediate command lists = 1"** (google-3, google). On Linux DG2 the v1 adapter already uses immediate
  lists. The fork's own lever is the opposite: `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` + `UR_L0_BATCH_SIZE=64`
  (dense Mistral +32% tg, paired, `ornith-a770-perf-research-2026-09-27.md` section 6).
- **"Draft-model speculation will give 1.5-2x"** (google x2, inceptionlabs-2). Leviathan et al.
  (2211.17192) assume verification of k tokens costs about one forward pass on memory-bound hardware.
  On DG2 that assumption fails: multi-column MMVQ was measured 2-3x slower than ideal (#29500 microbench;
  fork Q5_K row-pairing gate). This is why MTP wins here and ngram/draft lose.

---

## 3. Google-3: claims that are false on this stack

| Claim | Reality |
|---|---|
| `--moe-cache auto` gives +30-50% decode | Fork help text and `MOE-CACHE.md`: auto/on can regress decode with `--fit`. Ornith's shared expert lowers routing locality (2505.16056). The +30-50% source is a Reddit post about a different model on AMD. |
| q8_0 KV drops bandwidth efficiency to 21-24% | That figure is issue #21517: **weight** Q8_0 matmul on a **B70**. Nothing about KV. The fork has dedicated q8_0 KV paths (quants-first layout). |
| Set `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` | Already effectively default; fork evidence points to `=0` + batching. |
| Large GRF halves occupancy and causes the -50% Ornith pp loss | Fork measured large GRF at +3.3% pp / +3.6% tg on Ornith d=256. The -10 to -53% is the MKL route, a different kernel. |
| Disable MKL FA with `-fa off` | `-fa off` disables every FA kernel. The real switch is `GGML_SYCL_ENABLE_MKL_FA=0`. |
| d=256 tile is 4x a d=128 tile (dxd) | FA tiles are B_rxd (FlashAttention-2, 2307.08691: block sizes {64,128}x{64,128} chosen by d and SRAM). Footprint grows linearly, 2x. |
| Phi-4 has a non-power-of-2 head dim | Hub config: Phi-4 head_dim 128. Phi-3-mini is 96. |
| Qwen2.5-14B 32k f16 KV = 4.9 GB, total 13.3 GB fits | Hub config (48 L, 8 KV heads, d=128): 192 KiB/token, 5.86 GiB at 32k. Total ~14.3 GiB before compute buffers; f16 at 32k is tight. With q8_0 KV ~3.1 GiB it fits. |
| VMM pool needs contiguous physical pages | VMM exists precisely to map non-contiguous physical pages into a contiguous virtual range. |
| `SYCL_CACHE_PERSISTENT=0` frees hidden VRAM | It controls an on-disk kernel binary cache. No VRAM effect. |
| GPU page-faults host expert weights over PCIe every token | In llama.cpp, host-resident experts run on the CPU during decode (the Fiddler design, 2402.07033). PCIe carries activations. |
| `GGML_SYCL_DISABLE_OPT` must stay 0 | The variable is `GGML_SYCL_ENABLE_OPT` (default 1). The named one does not exist. |
| "Qwen 2.5" embeds MTP heads | Qwen2.5 has no MTP heads (tech report 2412.15115). |

---

## 4. Central claims per source, and how they compare

| Question | anthropic | openai / openai-2 | glm | google / -2 / -3 | inceptionlabs / -2 |
|---|---|---|---|---|---|
| One config change from a surge? | No | No / "probably not" | No single flag | -1: "15-35% from 3 levers". -2: no. -3: **yes** | -1: maybe clocks. -2: MKL routing |
| Main bottleneck for Ornith | Host-RAM expert traffic | Residency + placement + quantized GEMV | dp4a-bound decode kernels, residency | -1/-2: PCIe/DDR5 spill. -3: moe-cache off, q8 KV, FA occupancy | VMM stability, MKL routing |
| Top action | L0 v2 adapter | Drop ngram-mod and re-fit (1). q4 KV re-fit (2) | gpt-oss-20b resident | -1: lock clocks. -2: xe vs i915. -3: moe-cache auto | -1: clocks. -2: rebase + MKL wrapper |
| xe vs i915 | Doubts your gap; A/B needed | One rigorous A/B | Gap specific to L0 path; A/B | -2: driver is the surge | Clock throttling |
| Vulkan | Test for MoE decode | Test per model; GDN fix matters | Test, inconsistent evidence | -3: test as baseline | not covered |
| Speculation | MTP only | MTP; route ngram per endpoint | not central | MTP; -1/-2 add draft models | MTP |
| moe-cache | not recommended | re-test after ngram drop | not covered | -1, -3: turn on | -2: test with Q3 |
| KV cache | f16 vs q8 sweep | q4 for residency | not covered | -2: q4. -3: f16 | not covered |

**Where they agree, and the agreement survives verification:**
- No hidden flag gives a step change on dense models. Your Llama-3.1-8B (~62 t/s, ~54% of the 114 t/s
  bandwidth ceiling for a 4.92 GB file at 560 GB/s) is at or above the best public A770 numbers.
- MTP beats n-gram and draft-model speculation on DG2, because verification is the weak kernel.
  DeepSeek-V3 (2412.19437) reports 85-90% second-token MTP acceptance and 1.8x TPS. Your +26-32% sits
  well under that, which fits DG2's expensive verify.
- oneDNN stays off on DG2.
- Ornith decode is a placement problem more than a kernel problem.
- An xe vs i915 comparison must be same-binary to mean anything.

**Where they disagree, and who is right:**
- moe-cache: anthropic/openai (skip or re-test only) beat google/google-3 (enable). Fork docs and
  2505.16056 side against enabling.
- Immediate command lists: google (1) and fork (test `=0`) beat google-3 (`=1`).
- KV direction: q4 (openai-2, google-2) vs f16 (google-3). On Ornith both effects are small. If changing
  anything, V-only q4 is the paper-backed choice.
- Grouped MoE XMX: openai ranks it high. Fork measured no gain at 256-expert shapes. Fork wins.

---

## 5. Paper cross-reference

| Report claim | Paper evidence | Verdict |
|---|---|---|
| Spec decoding helps when decode is memory-bound and compute is idle | Leviathan 2211.17192 states exactly this premise | Premise holds for dense; DG2 verify kernels break the "verify is free" assumption |
| MTP > n-gram | DeepSeek-V3 2412.19437 (85-90% acceptance); Gloeckle 2404.19737; Lookahead 2402.02057 shows n-gram gains depend on repetition | Supported |
| Draft model 1.5-2x (google x2) | EAGLE-3 2503.01840 gains are on GPUs with cheap batched verify | Unsupported for A770 |
| Expert cache gives +30-50% (google-3) | 2505.16056: shared experts lower routing consistency; cache ~2x active experts suffices *when* locality exists. Eliseev & Mazur 2312.17238: LRU expert cache helps Mixtral (8 experts, no shared expert) | Unsupported for Ornith (256 experts + shared expert) |
| Host experts should run on CPU, not stream over PCIe | Fiddler 2402.07033; HybriMoE 2504.05897 (1.70x decode via CPU/GPU scheduling + caching in kTransformers) | Supports llama.cpp's design and anthropic's decode claim; HybriMoE's gain is framework vs framework, not a llama.cpp flag |
| Quantize K or V to q4? | KVTuner 2502.04420 ("key cache is generally more important"), KIVI 2402.02750, KVQuant 2401.18079 (key outlier channels) | Keep K at q8; V-only q4 is safer than openai-2's K-only suggestion |
| 3-bit to fit VRAM is a modest quality cost | 2601.14277 (llama.cpp quants, Llama-3.1-8B): Q3_K_S avg 69.47->65.49, PPL 7.32->8.96; largest GSM8K drop | Quality cost is real on dense 8B; likely worse for a 3B-active MoE with 512-wide experts; IQ formats not in that study |
| d=256 FA tiles pressure on-chip memory | FlashAttention-2 2307.08691: block size chosen by d and SRAM | Mechanism plausible; google-3's "quadratic" sizing is wrong |
| Decode ceiling = bytes/bandwidth | Roofline survey 2402.16363 | Supports the 114 t/s 8B ceiling math |
| gpt-oss-20b fits 16 GB | Model card 2508.10925 (MXFP4 4.25 bpw, "as little as 16GB"); Hub config head_dim 64, SWA 128, sinks | Supported. Note: sinks exclude it from the MKL route |
| Intel GPU fusion/segment-KV gains | 2401.05391 (Intel, IPEX-era) | Background only; no A770 llama.cpp numbers |

Papers not used directly but saved for context: microscaling formats 2310.10537 (MXFP4), QuIP# 2402.04396
(lattice codebooks behind IQ quants), Gemma 2 2408.00118, Qwen2.5 2412.15115, spec-decodingxquantization
2505.22179, Open-TQ-Metal 2604.16957 (cited by google-3; Apple Silicon, does not support its A770 claims).

---

## 6. Actionable items, ranked

Scoring: **Impact** = plausible gain on the production Ornith service or on stability. **Cost** = effort to
test. **Odds** = likelihood the test produces the claimed effect on this stack. Ordered by
impact x odds / cost.

| # | Action | Impact | Cost | Odds | Basis |
|---|---|---|---|---|---|
| 1 | `Environment=GGML_SYCL_ENABLE_MKL_FA=0` drop-in for d=256 services (Ornith, Qwen3.5-class); keep default for d=128 | Recover up to 10-53% pp on Ornith prefill; tg unaffected (route is prefill-only) | 1 line + restart + one pp A/B | High | Your measurement + fork gate code + service config |
| 2 | Remove `--spec-type ngram-mod` from the general endpoint; keep it on a copy/edit endpoint (88% acceptance, 34.4 t/s on code) | ~+6% on mixed traffic; may free VMM scratch and stop the fit-target-1024 abort | Drop-in change | High | Your -6% measurement; openai's upstream ~2.2 GiB scratch report (not verified here) |
| 3 | Batched submission 2x2: `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64` x `GGML_SYCL_ENABLE_GRAPH` 0/1 | Dense Mistral +32% tg measured (paired); Ornith gain unknown, likely smaller | Env A/B | Medium | Fork lever #1. Caveat: measured on i915; graph deltas are 5-8x smaller on xe |
| 4 | Resident Ornith IQ2_M (on disk) real-text A/B vs Q4_K_M, plus a quality check | tg128 +10-20% measured; real-text unknown; quality cost unknown | Low; file exists | Speed high, quality uncertain | Fork large-GRF campaign; 2601.14277 for quality risk |
| 5 | `--fit-target` 1536/2048/2560/3072 sweep with logged placement; `GGML_SYCL_ENABLE_VMM=0` as one cell | Stability; placement discontinuities | Low | Medium | #29265 mechanism (closed PR); fork logs |
| 6 | Diagnostic run: `-lv 4 GGML_SYCL_GRAPH_PROFILE=1` to read real placement and `replay_calls` vs `direct_calls` | Tells you whether graphs replay on Ornith at all | Low | High (information) | Fork lever #2; openai graph-replay point |
| 7 | `-ub 1024/2048` and `--no-op-offload` A/B for prefill | pp gain; check tg | Low | Medium | Fork lever #3; anthropic B70 data |
| 8 | Vulkan build of current master on Ornith (has #29476 GDN Intel fix) | -?% to +30% tg; A770 Qwen3.6-35B Vulkan +8.4% tg / +26-38% pp from the fix | Medium (second build) | Medium-low | Fork measured Vulkan slower on dense; #19918 says Vulkan faster on MoE |
| 9 | Same-binary xe vs i915 boot A/B (only one driver bound) | Settles the 25-30% question; either a bisectable KMD bug or a closed door | Medium (reboot, desktop) | Information high | All evidence so far confounded |
| 10 | Port #29500 (IQ3_S multi-column MMVQ, merged today) | 2.71x on N=4 IQ3_S matmul; only matters for IQ3_S weights + MTP/ngram verify | Low-medium cherry-pick | High in niche | Upstream PR, A770 data |
| 11 | gpt-oss-20b on SYCL (on disk) as a resident-MoE diagnostic; #29809 later | Diagnostic; #29809 is 1.9x on B70 only | Low / medium | Medium | GLM, anthropic, openai-2 |
| 12 | WG {16,24,32} x large-GRF {0,1} on Ornith at depth | 0-10% | Low | Medium | openai-2; fork large-GRF data |
| 13 | Shrink context 131k -> what sessions use (e.g. 32k) | Frees ~1 GiB ~ 2 expert layers | Trivial | Medium (small gain) | Ornith KV arithmetic |
| 14 | V-only q4 KV | Frees ~0.35 GiB at 128k | Trivial | Low (small gain) | KVTuner/KIVI |
| 15 | Read `act_freq` under decode on xe | Rules out clock droop | Trivial | Low | google, inceptionlabs; no published SLPC capping reports |
| 16 | L0 v2 adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=1`) | +14% in one dense report | Trivial | Low here | Fork found it serializes queues; conflicts with copy-engine path |
| 17 | File upstream issue: MKL FA d=256 regression with `GGML_SYCL_MKL_FA_DIAG` output | None locally; helps upstream | Low | n/a | anthropic, glm |

**Do not do:**
- `--moe-cache auto|on` with `--fit` (fork docs, 2505.16056).
- f16 KV on Ornith (costs 1.4 GiB of expert residency for no shown gain).
- Inception's wrapper or any of its invented flags.
- `-fa off` for d=256 models.
- Forcing XMX gather, more CCS, global oneDNN (all sources and your data agree).
- Draft-model speculation as a general accelerator on DG2 (verify cost).
- OpenVINO/vLLM migration as a performance play for single-stream llama-server use; no A770 MoE data.

---

## 7. Not claimed

- **Not tested:** no benchmark was run. Item 1's gain is your earlier measurement applied to the current
  production config. Whether it still holds on the installed build was not re-measured.
- **Verified from source vs observed once:** the MKL default, gate conditions, env-var existence and
  defaults, service config and PR states are verified from source or API today. The IQ2_M 53.5 t/s figure
  is a fork campaign result (4 reps), but at d0/d8192 llama-bench, not real text. The 45-49 t/s Q4_K_M
  figure comes from your prompt as quoted by the reports, so the two numbers may come from different builds.
- **Not verified:** openai's ~2.2 GiB ngram-mod scratch report, digitalscream/fdkevin0 numbers beyond the
  driver-state detail, OpenVINO 2026.4 release-note claims, and every B60/B70 number.
- **Residual risk:** KV and quant-quality conclusions come from papers on other models. Ornith's hybrid GDN
  layout and tiny experts may behave differently.
- **New state:** this file, `papers/` (23 markdown papers from hf.co/papers) and `papers/README.md`. Nothing
  in the fork, the services or the system was changed.
