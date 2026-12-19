# Fork cannibalization survey (2026-09-27)

Question: which other llama.cpp forks, branches or in-flight PRs carry pieces
worth porting into Raudbjorn/ggml-llama.cpp (Intel Arc A770 16 GB, SYCL first,
Vulkan second)? Read-only survey: GitHub API, local diffs of TheTom's repo, and
the fork's own sources. Nothing built or run.

Production facts that decide relevance (unit `llama-gpu@Ornith-1.5-35B-Q4_K_M`):
Ornith-1.5-35B, arch `qwen35moe`, 41 layers of which 10 are attention
(`full_attention_interval 4`), 16 Q heads over 2 KV heads (GQA 8:1), head dim
256, 256 experts with 8 used, 20.22 GiB Q4_K_M. Served with `--parallel 1`,
`--fit on --fit-target 1024` (fit leaves part of the expert stack on the CPU),
ctx 131072, `-ctk q8_0 -ctv q8_0`, `--spec-type ngram-mod`, `--moe-cache off`.
KV at 131072 tokens is roughly 1.4 GB at q8_0, so VRAM pressure is the expert
weights, not the KV cache.

Already integrated or evaluated, not revisited here: TheTom lineage to pin
80007e715 (PR 51), Madreag/turbo3-cuda TCQ (CUDA only), sarashin65 MoE cache,
FellypeMelo SYCL TurboQuant, EngramHalo, and the
[Starrzan evaluation](https://github.com/Raudbjorn/ggml-llama.cpp/blob/45015b7339c093f78ad187adac0eec0070861f0f/docs/research/sycl/starrzan-fork-eval-2026-09-27.md)
in the SYCL recovery archive.

## A. TheTom/llama-cpp-turboquant since our pin (80007e715, 2026-09-04)

115 commits ahead of the pin on `feature/turboquant-kv-cache` (tip a3d5603d1,
2026-09-23), 9 open PRs. Checked each non-CUDA or backend-neutral item against
the fork:

| Item | What | Fork state | Verdict |
| --- | --- | --- | --- |
| afee2cd88 "sycl: dequantize strided TurboQuant KV safely" | adds turbo2/3/4 cases to `ggml_get_to_fp16_nc_sycl` (`ggml-sycl/convert.cpp`), i.e. non-contiguous turbo -> f16 | Absent: `ggml/src/ggml-sycl/convert.cpp:911-934` returns `nullptr` for turbo. Callers: `fattn-onednn.cpp:313,347`, `fattn-mkl.cpp:351`, `ggml-sycl.cpp:4050`. Turbo K/V normally dispatch to the VEC FA cases (`fattn.cpp:57-155`) | NOTE, not a fix here: the SYCL route selector sends turbo K/V to VEC (or opt-in XMX) before the MKL and oneDNN checks (`ggml-sycl/fattn.cpp:660-670`), and the mul_mat caller converts src1 only, so the null converter is unreachable. It is the building block the outstanding "turbo-V prefill via MKL f16 shadow" item needs. |
| Issue #384 / PR #387 "turbo3 codebook differs on Vulkan" | Vulkan used +-0.021460/0.065717/0.117832/0.190685; reference Lloyd-Max is +-0.021663/0.066822/0.118786/0.190207 | Fork already on the reference table everywhere: `ggml-turbo-quant.c:48`, `ggml-sycl/turbo-quants.hpp:28-36`, all Vulkan copies (`copy_to_quant.comp:272`, `dequant_funcs.glsl:762,790`, `dequant_funcs_cm2.glsl:1423`, `dequant_turbo3_0.comp:14`, `flash_attn_dequant.glsl:153`) and midpoints +-0.154496 | Nothing. PR 51 did this. The PR's other half (#383, coopmat2 FA read turbo as zeros) is NV_coopmat2 only: n/a on A770/RADV. |
| PR #373 Vulkan generic dequant path for turbo2/4 + hoisted `dequantize4` | | Present: pipelines at `ggml-vulkan.cpp:3177-3179, 3210-3212, 3243-3245, 3415-3417`; hoisted loads in `dequant_funcs.glsl` turbo sections | Nothing |
| e25ef8299 `TURBO_LAYER_ADAPTIVE` resolved per cache construction | function-local static bug | Present by different code: `src/llama-kv-cache.cpp:194, 413` resolve per constructor call | Nothing |
| a6b74b178 offer the device pinned host buffer to `--override-tensor` | 7 lines in `common/arg.cpp` | Present: `common/arg.cpp:271` | Nothing. Same mechanism the outstanding SYCL_Host zero-copy spike would use (USM host experts read in place). |
| 47127cf5a `reasoning_effort` to template | | Present: `common/chat.cpp:944-946`, `tools/server/server-common.cpp:1348` | Nothing |
| b0bc437b1 perplexity respects explicit `-np` | 3 lines | Absent: `tools/perplexity/perplexity.cpp:352,505` still derive `n_seq` from `n_batch / n_ctx` | NOTE, trivial; only matters for single-sequence experiments |
| 82016d2f8, 4deec5587, 518f437f4, 5edc0f85e qwen4exp draft-only MTP export and quantizer floors | | Fork carries qwen4exp (`src/llama-model.cpp`, `src/llama-kv-cache.cpp`, ...) in a different file layout | NOTE for the next pin refresh; only if qwen4exp models are run |
| PR #364 (merged) TQ MoE expert paging: per-tensor expert address table on device, direct-mapped residency cache with n_slots expert-sized slots, policy runs inside the graph, misses read in place from pinned host | CUDA only: `ggml-cuda/common.cuh`, `ggml-cuda.cu`, `mmvq-tq.cu` (+492). MI210, 91 GB TQ3 Qwen3.8-Flash-Next, 4 expert layers in host: 22.9 -> 32.6 t/s at 64 slots, ceiling 34.2; PPL identical at 4/16/64 slots | Fork's SYCL cache (PR 61) is provider-based | CANDIDATE as the design reference for the SYCL expert-cache redesign already decided on ("keep MUL_MAT_ID on GPU with host-paged cold experts"): the address-table indirection is the piece that keeps graph capture. Kernels need SYCL twins. |
| PR #357 (merged) kv-stream: block KV streaming from a host arena (`--kv-stream-arena-mib`) | CUDA runtime plus a backend-agnostic planner; needs `-fa on`, `-np 1`, head dim 256 for the accelerated path, not bit-identical, prompt cost grows about n^1.7 with the arena on (`docs/kv-stream.md`) | n/a | SKIP for Ornith: KV is ~1.4 GB at 131k, weights are the pressure. NOTE for dense long-context models. |
| PR #392 (open) native turbo routing, width-gated MMA, batched H2D for deep-spill decode | CUDA | n/a | SKIP |
| PR #381 (open) turbo5/turbo6 KV types, ids 51/52, 5.125/6.125 bpv, 70 files | reuses the turbo4 pipeline with 32/64-entry codebooks | n/a | NOTE; would need SYCL kernels and collides with our id 51 = COUNT |
| PR #368 (draft) TriAttention KV pruning | | n/a | NOTE; long-context method, Ornith has 10 attention layers |
| 915e4a65e, 15895ba7d Vulkan turbo dequant work (Fenix46) | | present (see PR #373 row) | Nothing |
| 501524e5a, 5d2d183ca `test-backend-ops` rejects 0/0 as FAIL | test hygiene | not checked | NOTE, cheap; check upstream first |

## B. In-flight upstream pull requests worth early cherry-picks

Open on ggml-org/llama.cpp at 2026-09-27 unless stated. Upstream content in the
fork is current to the 2026-09-26 resync (#55), so merged work up to then is
already ours (for example #24406, the Intel Xe Vulkan FA kernels: files present).

| PR | What | Relevance | Verdict |
| --- | --- | --- | --- |
| #29186 cwriter "SYCL: Q8_0 DMMV ESIMD and MMVQ wide load" (+193) | wide (4-dword) loads in MMVQ, ESIMD DMMV for Q8_0; Qwen3.8-Flash-Next IQ4_XS with Q8_0 KV: TG +5.6 % from wide-load MMVQ alone, +7.3 % with ESIMD; hardware not named in the body | decode on A770; MMVQ wide load is type-generic | CANDIDATE, small |
| #29245 cwriter "sycl: add grouped MoE XMX GEMM" (+775) | one grouped `joint_matrix` kernel over the active expert tiles instead of a GEMM per expert; dequantizes IQ4_NL/IQ3_S into f16 tiles; pp +34 % on the same model | Ornith prefill (MUL_MAT_ID); needs Q4_K/Q6_K tile dequant and the DG2 sub-group-8 XMX constraint checked | CANDIDATE, design plus extension; matches the fork's MUL_MAT_ID/XMX items |
| #29375 NickM-27 "sycl : Q5_K reorder-layout MMVQ and fused GLU" (+117/-81, B70) | multi-token decode for Q5_K, fused GLU | fused GLU is model-wide if generic | CANDIDATE, read the GLU part first |
| #28414 leshchukandrej "--prefetch-experts-slots" (draft, `ggml-backend.cpp` +297, plumbing +30) | lookahead host->device prefetch of host-resident experts before the MUL_MAT_ID split that consumes them | fit leaves experts on the CPU; prefill uploads them per layer | CANDIDATE, backend-neutral scheduler change; the fork's slow cold prefill is exactly this path |
| #21067 am17an "allow prefetching tensor overrides" (draft, scheduler +238, CUDA impl only, needs `--no-mmap`) | overlap next-layer weight upload with current-layer compute | same problem, PoC | NOTE, design; SYCL implementation missing |
| #29454 goodbadwolf "fill the unwritten rollback snapshot slot on short ubatches" (`src/models/delta-net-base.cpp` +12, test +97) | rolling back a ubatch shorter than K restores a snapshot slot the ubatch never wrote; hits draft-model speculation (MTP, EAGLE3) and split multi-sequence verify batches | fork's `src/models/delta-net-base.cpp:621` says "trailing slots are left unwritten"; `llama-memory-recurrent.cpp:254-263` bounds rollback by `n_rs_seq`, not by tokens written | CANDIDATE, verification first: port the test; production uses ngram-mod on one sequence (rollback <= tokens-1, so within written slots), but any return to draft-mtp exposes the draft context's whole-ubatch rollback |
| #26001 BLSharda CUDA GDN chunked prefill kernel; #22587 Neroued CUDA row-per-warp GDN decode; #27973 Vulkan fuse GDN state write into the recurrent cache | | fork has `ggml-sycl/gated_delta_net.cpp`; ingredient mode falls back to CPU | NOTE, design references for the SYCL GDN item (31 of Ornith's 41 layers) |
| #29338 newjordan "sycl: guard DMMV reads at row tails" | | fork's PR 62 added its own DMMV row-tail guard | NOTE, compare, take upstream's form when it merges |
| #27689 Pratyush-gg SYCL FA KV buffers via device allocation helpers | | PR 62 fixed FA buffer allocation its own way | NOTE, compare |
| #29062 Titaniumtown large GRF for D=512 FA vec | | D=256 turbo VEC FA is our hot kernel; GRF mode is the lever the July occupancy campaign discussed | NOTE, technique |
| #29506 a1batross SYCL as ExternalProject (icpx for ggml-sycl only; tested icpx 2026.1 with ROCm and Vulkan on RX 9070 XT + A770) | | Arch packaging (`packaging/arch-pkgbuild`), mixed-backend builds | CANDIDATE for packaging |
| #29273 CI to oneAPI 2026.1 | | toolchain pin in `docs/research/sycl-build-runtime-pins.md` | NOTE |
| #29459 stolk Level Zero p2p crash workaround (`-sm tensor`) | | single GPU here | SKIP |
| #29357 sliu39 Intel Vulkan FA prefill kernel | "For A770 (XE1 dGPU) ... keep it disabled as the shader requires coopmat" | | NOTE: excluded upstream for A770; a later spike could force it |
| #17374 Xe2 subgroup defaults; #27332 density gate for MUL_MAT_VEC_ID; #26595 nc mat-vec chunked dispatch | Vulkan | Vulkan build on A770 | NOTE |
| #27692 kilofox speculative prefill | | | NOTE |
| #25352 jagmarques E8 lattice 2-bit KV (closed 2026-08-04) | alternative 2-bit KV codec | fork has no `E8_2` | NOTE, compare with turbo2 if 2-bit KV becomes a target |
| #29476 0cc4m "vulkan: Tune GDN kernel, fix Intel performance" (open 2026-09-26, `ggml-vulkan.cpp` +20/-10) | sub-group 16 and full-width reduction for the GDN scan on Intel; A770 `test-backend-ops` GDN 9-12x faster; Qwen 3.6 35B Q2_K on A770: pp +26.1/+32.7/+37.7 % at ub 512/1024/2048, tg 49.97 -> 54.18 (+8.4 %) | our card, Ornith's architecture family, Vulkan build; every line the diff removes is present verbatim in the fork | CANDIDATE, highest confidence: maintainer PR, 30 lines, clean cherry-pick |
| #27861 csantiago78 "GPU-resident LRU cache for host-offloaded MoE expert weights" (draft, +645: `src/llama-moecache.cpp` +407, `llama-graph.cpp` +69, `ggml-cpu.c` +52) | backend-neutral GPU side: `get_rows` remaps ids to slots for a second `mul_mat_id` chain, CPU `mul_mat_id` skips cached ids via `src[3]`; Qwen3.8-Flash-Next UD-Q4_K_XL on 2x RTX 3090: 18.4 -> 24.2 t/s (+31 %) with 48 slots/layer; `n_tokens == 1` guard bypasses speculative decode | the most direct external comparison for the fork's SYCL cache (PR 61); Xtopia5616, Tiel and moe-autopilot all build on it | CANDIDATE as comparison and design; not a port |

## C. Andrei-Dr/local-ai patch series (mainline llama.cpp e613ef2 + patches 0001-0033)

GTX 1650 SUPER 4 GB box serving Qwen3.6-35B-A3B; everything CUDA-tuned, but a
third of the series lives in `ggml/src/ggml-backend.cpp` or the model graph and
is backend-neutral. Ledger with switches and evidence: `research/patches/SERIES.md`.

| Patch | What | Backend-neutral? | Verdict |
| --- | --- | --- | --- |
| 0010 sched enqueues host->device split input copies on the split backend's stream (13 lines, `ggml-backend.cpp`) | replaces a host-blocking copy with `ggml_backend_tensor_set_async` for host-buffer inputs | yes (SYCL has `set_tensor_async`) | CANDIDATE, small; part of a measured +5.4 % decode with 0008/0009 |
| 0017 whole-tensor expert upload without router readback (>= 8 tokens/expert) | prefill: upload the whole expert tensor instead of reading the router back to pick rows | scheduler | CANDIDATE, prefill |
| 0018/0020 skip the host sync before stream-ordered split input copies | host overhead per MoE layer 89 -> 63 us | scheduler; needs the backend's copy ordering guarantee | CANDIDATE, verify SYCL queue ordering first |
| 0024 upload/compute overlap for prefill (hoisted host-weight copies on a second stream), 0029/0030 fixes | prefill 3.2x with 0011 on their box | scheduler plus a second backend stream | CANDIDATE, design; SYCL twin needs a second queue |
| 0011-0013 prefill mode: release expert-cache slots for a big prefill ubatch | | tied to their cache | NOTE (`--moe-cache off` in production) |
| 0022 FR-Spec draft vocabulary for the Qwen3.5/3.6 MTP head (`src/models/qwen35moe.cpp`, +84; `LLAMA_MTP_VOCAB_FILE`) | draft LM head computes only the ~32k listed token rows; target verifies against the full vocabulary | yes | CANDIDATE if draft-mtp returns; production uses ngram-mod today |
| 0003 size `n_rs_seq` for short n-gram drafts | | yes | CANDIDATE, compare with the fork's ngram-mod sizing |
| 0008 shared expert built inside the cache split (qwen35moe graph) | overlaps the shared expert on the GPU with routed experts on the CPU | graph, but depends on their cache split | NOTE, design |
| 0009 CUDA concat flat kernel for the delta-net conv state | | kernel | NOTE: measure SYCL concat cost on Ornith before deciding |
| 0032/0033 FA vec reads each K/V once for the 8 GQA heads; row-owning K walk | CUDA | kernel | NOTE: the fork tried GQA packing on SYCL in July and refuted it under the occupancy cap (`fa-occupancy-prereg-2026-07-25.md`, Phase 2b, +7.6 % d16384 / -1.8 % d4096, reverted); Ornith's geometry (GQA 8:1, D=256) differs from the July fleet (4:1, D=128) |
| 0007 deterministic cache publish as an identity-test tool | byte-identical A/B gate | method | NOTE, worth copying as a validation practice |
| 0014-0016, 0019, 0021 CUDA MMQ/FA knobs | | CUDA | SKIP |

## D. Community repositories by theme

Three read-only probe agents covered 25 repositories (API only, no clones).
Their raw reports are in the session scratch; the rows below keep only what
was verified or is quoted with its source.

### D1. Intel Arc repositories (8 probed; none is a GitHub fork)

| Repo | What it is | Evidence | Verdict |
| --- | --- | --- | --- |
| da3dsoul/Qwen3.8-Flash-Next-LlamaCpp-MoE-Cache-Arc-Experiments (pushed 2026-09-19) | one 387 KB patch on upstream 6d9c82ea2 (2026-09-09): 44 files, 7 new SYCL files (`moe-cache.cpp` 910, `topk-radix.cpp` 459, `mmid-hybrid.cpp` 439, `fattn-sparse.cpp` 281, `expert-pool.cpp` 165, `hyper_connect.cpp` 93, `moe-cache.hpp` 190); cold experts in pinned host, hot in a VRAM slot pool exposed as buffer type `SYCL_MoE_Cached`; env `GGML_SYCL_MOE_CACHE_SIZE`, `GGML_SYCL_EXPERT_VRAM_MIB`, hybrid CPU/GPU MUL_MAT_ID via `GGML_SYCL_MMID_HYBRID_FRACTION`; also `--mlock-experts-only`, `--context-tiers`, a YaRN trick to lift `n_ctx_train`; radix top-k since upstream #28670 | Arc Pro B70, Qwen3.8-Flash-Next (qwen4exp, 512 experts) UD-IQ3_XXS: cache 23.1 t/s versus `-ncmoe 20` 19.7-25.3 and `--cpu-moe` 15.6; the author made `-ncmoe` the default | CANDIDATE to read, not to port: a second SYCL expert-cache tie (after sarashin) caps what a cache buys; the hybrid MUL_MAT_ID fraction and `--mlock-experts-only` are the reusable pieces |
| Xtopia5616/llama.cpp-vulkan-b390-tuned (pushed 2026-09-05) | +5.4k lines over upstream c7bda030e7: B390-gated Vulkan FA shaders, `compact_experts.comp`, GDN cache-write fusion (`ggml_vk_try_gdn_cache_fusion`, not gated; upstream form is #27973), SSM_CONV state-copy fusion, `src/llama-moecache.{cpp,h}` from the #27861 lineage | Arc B390 iGPU on Windows, Qwen3.6-35B-A3B IQ3_XXS: pp512 765.8 -> 871.6, tg128 34.2 -> 37.7 at d=0; at d=15808 pp 218.6 -> 608.7, tg 24.7 -> 30.0; no per-change attribution; the cache was never measured (UMA) | NOTE: take the GDN fusion from #27973; the FA work is Xe2-gated |
| Hal9000AIML/arc-pro-b70-ubuntu-gpu-speedup-bugfixes (2026-05-10) | 11 cherry-picks on upstream 073bb2c20 | 8 are pre-base upstream (#21391, #21920, #21700, #22150, #21638), 2 are Vulkan Xe2/Xe3 tweaks from the closed #21431, 1 is an empty stub. Env advice: `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` for single allocations over 4 GB; `GGML_SYCL_DISABLE_OPT=1` "mandatory for MoE" (April 2026, Xe2), contradicted by JohnTDI below | NOTE; check the allocation-limit env against the unit |
| chaosmonkies/llamacpp-vulkan-intel-arc-slow-quant (2026-09-23) | notes: a glslc without `GL_EXT_integer_dot_product` (shaderc 2023.8) compiles out the q8_1 int-dot MMVQ shaders, so every quantized mat-vec dequantizes | B70, Mesa ANV 26.x: decode 3.4 -> 33 t/s after moving to shaderc 2026.1 | NOTE: n/a here, `/usr/bin/glslc` is 2026.3 |
| snailium/llama.cpp-sycl-intel-b70 (2026-09-25) | Docker/CI, untouched llama.cpp subtree | v0.5.0 pins: oneAPI 2026.1.2, compute-runtime 26.35.39758.10, IGC 2.41.5, Level Zero loader 1.32.0, oneDNN 2026.0; golden Qwen3.8-27B config: q8_0 KV, FA, draft-mtp n_max 3, p_min 0.1 | NOTE, pins |
| JohnTDI-cpu/Battlemage-B70-SYCL-Optimization-Log (2026-08-23) | notes on stock master 63b64a50a, B70, Qwen3.8-27B Q8_0 | `GGML_SYCL_F16=ON` pp2048 389 -> 1447 (3.7x); `-ub 2048` +34.8 % pp; `-fa 1` +6-9 % pp; `GGML_SYCL_ENABLE_OPT=0` tg 15.79 -> 5.07 (-68 %) and the corruption it guards against did not reproduce (PPL 6.4750 vs 6.4747); `GGML_SYCL_FA_ONEDNN=0` -5 % pp, +3 % tg; `SYCL_UR_USE_LEVEL_ZERO_V2=0` +1.4 % tg; MTP n_max 6 best for short answers, 3 for long; Vulkan spec-decode returned a lone EOS on a third of requests | NOTE: cheap A/Bs for the A770 (our build has F16 on; production runs default `-ub`); bears on the outstanding `GGML_SYCL_ENABLE_OPT=0` A/B |
| egorcherkasoff/local-ai (2026-09-27) | config for Ornith-1.5-35B on CUDA | 524288 ctx via `--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144`, `--n-cpu-moe 38 -fit off -ub 1500 -b 8192`, "`-ub 4096` pathologically slow"; KV at 512K: 5440 MiB q8_0 | NOTE, Ornith config intelligence; our 131072 is inside the native 262144 |
| offbyonebit/arc-llama (2026-09-22) | Python wrapper; A770 profile marked "needs community confirmation" | | SKIP |

Premise check from this probe: upstream SYCL has had `GATED_DELTA_NET` since
#20455/#22149/#23174 (March-May 2026). The fork's "GDN falls back to CPU on
SYCL" note applies only to the opt-in ingredient-replay mode: `gdn_replay` is
off unless requested (`src/llama-cparams.h:17`,
`src/llama-memory-recurrent.cpp:46-47`), and SYCL accepts the op when
`op_params[1] == 0` (`ggml/src/ggml-sycl/ggml-sycl.cpp:7968-7969`). Production
GDN runs on the GPU; the SYCL kernel already uses sub-group 16 with one column
per lane (`ggml-sycl/gated_delta_net.cpp:39,208`).

### D2. MoE cache and speculative-decoding repositories (9 probed)

| Repo | What it is | Evidence | Verdict |
| --- | --- | --- | --- |
| ikawrakow/ik_llama.cpp (3260 stars, active) | detached fork; SYCL directory frozen at the 2024-08-12 mainline merge (27 files untouched); own `ggml_delta_net` API; fused MoE (`-fmoe`, CPU/CUDA), IQK CPU GEMMs (36 files, 2.26 MB), Q8_KV and Hadamard KV work, MoE offload strategy (PR 520) | PR 1724: keep per-step recurrent checkpoints when delta-net layers are split CPU/GPU, Qwen3.6-27B-MTP `-ngl 12` draft 4: 6.01 -> 7.47 t/s; PR 1362 AVX512 delta-net +3-4 % pp on a 7950X; PR 2101 expert page-cache prefetch helps only when the model exceeds RAM | NOTE: no merge path; lift the PR 1724 and 1362 ideas; an IQK Q4_K CPU GEMM transplant is multi-week and needs a Zen4 benchmark first |
| VeroFess/llama.cpp_3090x2_qwen3.8_q8_opt (2026-08-19) | spiritbuun lineage (170 of 337 commits) plus fused MTP (c435e6c71666: `handle_mtp_for_ubatch`, `pending_h`, `keep_intermediates` per-token GDN snapshots) and CUDA paged KV | Qwen3.8-27B Q8_0 on 2x 3090: 64.0 t/s at 60.4 % acceptance | NOTE: the fork already has per-token snapshot rollback and TCQ from the same lineage |
| biggiehorizon/llamacppMoEMaster (thecodacus patches, 2026-08-14) | 0001 `cudaHostRegister` mmap pages (CUDA); 0002 above a batch threshold upload whole expert tensors through a second backend instance with two event-ordered staging slots so upload N+1 overlaps compute N (`GGML_SCHED_PREFETCH_EXPERTS=1`, `ggml-backend.cpp` +102, needs `op_offload`); 0003 three slots per layer and a use-after-free fix (+90/-19) | RTX 3060, Qwen3.6-35B-A3B pp2048 with `-ncmoe 26 -ub 2048`: 1144 -> 1385 -> 1663 -> 1880 (mainline 1143); decode unaffected; token-identical output | CANDIDATE, prefill: smallest member of the "overlap host-expert uploads" family (with upstream #28414, #21067 and Andrei-Dr 0017/0024); needs SYCL events and a second SYCL backend instance on one device, and must coexist with the PR 61 provider registry in `ggml-backend.cpp:55-87` |
| Haz4rdovisk/llama.cpp-tiel-vulkan (2026-09-10) | on #27861's head: single Vulkan MUL_MAT_ID dispatch reading cold experts from `Vulkan_Host` memory directly plus hot VRAM slots (packed ids, no CPU chain); per-layer adaptive LRU published at graph boundaries; four residency lanes so batches of 1-4 (MTP verify) use the cache; long-prefill residency; tool-boundary checkpoints | RX590 8 GB, Tiel-Coder-35B-A3B-MTP IQ3_XXS: tg 33.6-35.6; 27,473-token prompt pp 86.3 -> 152.9; "dual CPU/GPU chains lost to the single hybrid chain"; tool checkpoints: incremental request 11.40 s -> 6.59 s, reused tokens 603 -> 1601 | CANDIDATE x2: (a) tool-boundary checkpoints, `common/chat.h` +7/-4 (`is_checkpoint_start(pos, include_tools)`) and `tools/server/server-context.cpp` +14/-10 behind `LLAMA_SERVER_TOOL_CHECKPOINTS=1`, mapping one-to-one onto our `server-context.cpp:3907-3997`; (b) the single-dispatch host-read design is direct evidence for the SYCL USM-host zero-copy spike |
| kdheeraj-p/bridgespec (2026-08-26) | Windows HIP sidecar for Qwen3.8-27B drafting next to a Vulkan target; model-hardcoded | findings: KV-only MTP catch-up 1.49/1.38 -> 0.69/0.56 ms; `--spec-draft-p-min 0.75` suppressed useful drafts; verify widths 2-8 need small-batch MMVQ tuning | NOTE: check whether our MTP catch-up skips Q/attention/FFN; the wide-verify MMVQ point is the SYCL analogue of #29375/#29500 |
| JigSawPT/moe-autopilot (2026-09-23) | static load-time hot-expert split (`llama-model.cpp` +234, `llama-graph.cpp` +159) | RTX 5090: Qwen3.6-35B-A3B `--n-cpu-moe 16` 115.8 -> 128.3 t/s (+10 %); its own A/B: LRU (#27861) beats static | NOTE |
| ap03906101/moe-hotcache (2026-09-02) | all experts in pinned host; MMVQ reads a per-expert pointer table (hot = VRAM slot, cold = host over PCIe); in-graph frequency counter that survives graph replay; background scorer swaps at most 2 per tensor per 300 ms, copy then flip, old slot quarantined one cycle | 2x RDNA4, Qwen3.8-Flash-Next Q3_K_XL: +15 % verified after a corruption fix (the +67 % headline was retracted) | NOTE: the replay-safe counter and copy-then-flip protocol are the reusable ideas for a graph-capture-safe SYCL cache |
| ongunm/llama-moe-cache (FATE) | AGPL plus commercial licence; CUDA; contradictory numbers | | SKIP (licence) |
| mbx10br/llama-moe-lru-pinned-vision | CUDA-only patches, no licence | | SKIP |

## E. Not worth chasing

- intel/ipex-llm: last release v2.3.0-nightly on 2025-04-16, last push 2026-01-28; its
  llama.cpp portable predates every SYCL change we care about. Upstream SYCL is
  where Intel's work lands now (#29245, #29186, #29375, #24406 all from 2026).
- kv-stream (TheTom #357) for Ornith: KV is not the VRAM pressure at 131072.
- FATE (AGPL plus commercial) and mbx10br (no licence): cannot enter an MIT tree.
- koboldcpp, llamafile, ollama: wrappers or already-upstreamed pieces; not probed.
- Xe2/Xe3-gated Vulkan work (Hal9000AIML's #21431 picks, Xtopia5616's FA shaders,
  #29357): the A770 is Xe-HPG and is excluded or unmeasured in each.

### D3. KV-compression and TurboQuant-variant repositories (8 probed)

Headline: no repository has TCQ that runs outside CUDA/HIP. destroyor's
"Vulkan + TCQ" fork carries TCQ only as enum values and zero-writing CPU
stubs; spiritbuun's tree has TCQ as CUDA/HIP kernels plus the codebooks and
training scripts (spot-checked here: `ggml/src/ggml-cuda/turbo-tcq-alpha.cuh`,
`fattn-*turbo*_tcq*` instances, `scripts/tcq_train_*.py`,
`turbo1_tcq_codebooks/`; nothing under `vulkan-shaders/` or `ggml-sycl/`).
The planned TCQ port stays original work.

| Repo | What it is | Evidence | Verdict |
| --- | --- | --- | --- |
| spiritbuun/buun-llama-cpp (875 stars, pushed 2026-09-27) | turbo2/3/4/8 and turbo1/2/3_tcq, VBR per-layer KV ladder as default cache, MoE cache, server resume, DFlash, MTP sidecar, EXL3 weights; upstream base 2026-09-14 (newer than ours); type ids 43-53 collide with ours | TCQ layout: turbo3_tcq 52 B per 128 values (fp16 norm + 49 B bitstream, k=3, L=9, 3.25 bpv), turbo2_tcq 36 B (k=2, L=8, 2.25 bpv), decode `state_t = read_9_bits(qs, t*3)`, `recon_t = codebook[state_t] * norm`; warp-per-group Viterbi encoder 09814cb5d1 (2026-09-25); Qwen3.6-27B Q6_K at 16K on an RTX 3090: f16 PPL 5.683, turbo3 5.730, turbo3_tcq 5.668 (KLD 0.00163), turbo2_tcq 5.711; TCQ "up to ~40 % slower" on a Strix Halo iGPU | CANDIDATE as the TCQ reference (codebooks, encoder, decode, alpha) for the planned port; not a code donor for SYCL/Vulkan/CPU |
| destroyor/llama-vulkan-dflash (2026-05-04) | squashed buun snapshot (late April 2026) with every backend but CPU and Vulkan deleted; Vulkan DFlash shaders (`gated_delta_net_tree.comp`, `argmax_ext.comp`, `topk_ext.comp`, `cross_ring_interleave.comp`) | TCQ types exist only as enums and structs; CPU functions write zeros | SKIP for TCQ; DFlash-on-Vulkan needs buun's DFlash llama layer we do not carry |
| tsuyu122/TurboQuant-Vulkan (2026-05-06, AGPL, marked DEPRECATED) | own block-32 types without rotation (`TQ3_0` = 42, redefines upstream `TQ2_0`); a dedicated scalar Vulkan FA that reads packed K/V from global memory with register-constant codebooks (`semi_quant_qk_dot`, `semi_quant_pv_accum`, no `kvsh[]` staging) | RX 6750 XT, gemma-4-26B-A4B Q4_K_M: 20.07 vs 15.78 t/s f16; quality measured as coherence/Jaccard, not PPL/KLD | NOTE: the no-staging scalar FA is an idea for the A770's dedicated turbo3 FA (still deferred at `ggml-vulkan.cpp:2094-2095`); AGPL means reimplement, never copy |
| AmesianX/TurboQuant (93 stars, discontinued 2026-06-29) | own TBQ*/TBQP* types per head dim, CUDA-only kernels, a CUDA TriAttention port; type ids clash with ours; never attempted an upstream PR | | SKIP |
| scrya-com/rotorquant (1,049 stars, no licence) | Python/Triton/CUDA research code; block-diagonal rotations (Clifford rotors, quaternions, Givens) instead of the d x d WHT; llama.cpp port in johndpope/llama-cpp-turboquant branch `feature/planarquant-kv-cache` (fork of TheTom): CPU refs ~600 lines, CUDA set_rows/FA, deferred K quantization | Llama 3.1 8B Q4_K_M, RTX 5090, ctx 2048: PPL iso3 6.91, planar3 7.05, turbo3 7.07, f16 6.63; K stays F16 during prefill, and `llama-perplexity` runs entirely in prefill, so the PPL comparison likely never read quantized K | NOTE: the rotation idea could be checked offline for KLD against WHT; evidence confounded, code unlicensed |
| desmondreedhf-afk/llama.cpp-triattention-mtp (2026-05-15) | TheTom lineage plus TriAttention KV eviction (arXiv 2604.04921): host-side scoring of RoPE-inverted keys against pre-RoPE query statistics, `--triattention-budget` 512, prune every 64 decode tokens; MTP part is upstream #22673 (in our base) | ~120 KB llama-layer C++; scoring reads K back with `ggml_backend_tensor_get`; no quality numbers published; godzilla ships the same code labelled "not recommended" | NOTE: trades quality for context we already fit at 131K |
| NovNovikov/llama-cpp-turboquant-mtp (2026-07-05) | backend-neutral server fixes on a 2026-07-03 base: persist draft-mtp state across checkpoint restore (67a6dee52b), retain anchor checkpoints under the limit (898777b6bb), bound checkpoint invalidation by divergence (bfb12da211), qwen MTP reserve out_ids fix (764ac6af74) | | NOTE, largely covered: the fork's checkpoint sidecars already stash the draft's speculative state (`tools/server/server-context.cpp:2538-2704`, PR 51 "Checkpoint sidecars include target, draft, and speculative state"), and min-step eviction was reworked in 5d806aa25 (2026-09-08); compare 764ac6af74 against the fork's MTP reserve path |
| atomicmilkshake/godzilla-llama.cpp (2026-07-28) | squashed tree on Anbeeld/beellama.cpp for Windows MSVC+CUDA; the advertised "long-context KV placement" flags are a plan document, not code | | SKIP; the lead is BeeLlama itself (below) |

Side finding: upstream SYCL FWHT gained Kronecker sizes 384/640/768/1280
(#28016, merged 2026-09-01, in our resync) and block widths above 512 (#29243,
merged 2026-09-27, not yet ours). The fork's turbo path uses its own
`ggml-sycl/turbo-wht.cpp`; `fwht.cpp` serves upstream's `GGML_OP_FWHT` users.

### D4. Anbeeld/beellama.cpp (follow-up lead from D3)

| Repo | What it is | Evidence | Verdict |
| --- | --- | --- | --- |
| Anbeeld/beellama.cpp (MIT, 1,126 stars, GitHub fork of ggml-org, pushed 2026-09-26, 1,030 ahead / 392 behind, base 465e49b9c 2026-09-06) | KVarN: Huawei's calibration-free variance-normalized KV quantizer (per-head Hadamard after RoPE, both axes of each 128-token tile normalized, 2/3/4/5/6/8-bit records with scale metadata, first 128 sink tokens and newest 128 tokens kept exact, independent K/V widths); KV precision tail `--kv-tail-tokens` (newest entries exact in F16/BF16 over a quantized body, for standard and KVarN caches); KVarN for owned MTP/DFlash/EAGLE3/DSpark draft caches; DFlash with profit adaptation; reasoning loop guard; INI presets; KLD tooling. Sources: `src/llama-kvarn.{cpp,h}`, `src/llama-kv-cache-kvarn.{cpp,h}`, `src/llama-kv-cache-tail.{cpp,h}`, `src/llama-kv-tail-request.{cpp,h}`; Vulkan `kvarn_flash_attn.comp`, `kvarn_store.comp`, `kvarn_materialize.comp`, `kvarn_wht{,_parallel}.comp` (D256 and D512 per the godzilla probe); CUDA +473 lines; no KVarN code under `ggml-sycl/`; `GGML_TYPE_COUNT = 49`, so its seven runtime types collide with our ids 43-50 | `docs/beellama-features.md` "Backend routes": CUDA, CPU and Vulkan KVarN routes hardware-verified; "Metal, SYCL, and generic OpenCL contain the required generic operator families but are not hardware-verified"; "generic long-context attention can be substantially slower". KV ladder measured on Qwen 3.6 27B with KLD (for example q8_0/q8_0 at 1024: 2272 MiB, KLD 0.000897) | CANDIDATE (design and quality reference), not a port yet: (1) run its KLD tooling offline against the fork's turbo3/turbo4 on Ornith before any port decision; (2) the precision tail is the cheapest lift (backend-neutral llama layer; on SYCL it would take the generic route); (3) KVarN itself would need type-id renumbering and SYCL kernels to be more than a Vulkan-only feature |

Errata folded in from the probe agents: da3dsoul's model-side half depends on
upstream's `src/models/qwen4exp.cpp` (#27742, 2026-08-27), which the fork has
through the 2026-09-26 resync; #29476's A770 numbers are the author's own, and
the clean-apply claim above is this session's check of the removed lines, not a
build.

## F. Ranking: what to cannibalize, in order

Each item needs its own design note and approval before code moves; this list
is the recommendation, not a plan.

1. **Upstream #29476, Vulkan GDN tune** (30 lines, applies cleanly). Ornith's
   architecture on our card: pp +26-38 %, tg +8.4 % as measured by the author.
   Only the Vulkan build benefits; cherry-pick now, it will merge anyway.
2. **Tool-boundary checkpoints** (Tiel a40e826e8103, `common/chat.h` +7/-4,
   `tools/server/server-context.cpp` +14/-10, env-gated). Our MCP traffic is
   tool-round heavy and Ornith is a recurrent hybrid, so every tool result
   without a checkpoint re-processes from the last user message. Measure on a
   real agent session first: reused-token counts in the server log.
3. **Prefill expert-upload overlap** for host-resident experts (fit leaves
   them on the CPU): upstream #28414 (`ggml-backend.cpp` +297) or thecodacus
   0002+0003 (+192) or Andrei-Dr 0010/0017/0024. One implementation, chosen by
   what SYCL events and a second SYCL backend instance allow; must coexist with
   the PR 61 provider registry.
4. **Upstream #29454 GDN rollback snapshot fix**: port its test
   (`tests/test-recurrent-state-rollback.cpp`) against
   `src/models/delta-net-base.cpp:621`. A must before draft-mtp returns to
   production; ngram-mod on one sequence stays inside the written slots.
5. **Upstream SYCL perf PRs** as they merge: #29186 MMVQ wide load (+5.6 % tg
   alone), #29375 fused GLU, #29245 grouped MoE XMX GEMM (needs Q4_K/Q6_K tile
   dequant and the DG2 sub-group-8 check), #29506 ExternalProject for packaging.
6. **Expert-cache redesign references**, not ports: TheTom #364 (device-side
   address table plus residency slots, policy inside the graph), upstream
   #27861 (backend-neutral LRU with two chains), Tiel's single dispatch reading
   cold experts from host memory (the SYCL USM-host zero-copy spike's design),
   moe-hotcache's replay-safe counter and copy-then-flip protocol. da3dsoul's
   SYCL cache tying `-ncmoe` on a B70 is the second negative result after
   sarashin: expectations stay at the +8-13 % ceiling already recorded.
7. **TCQ port**: spiritbuun is the reference (codebooks, Viterbi encoder,
   52 B / 36 B layouts, alpha); no non-CUDA kernels exist anywhere. TheTom's
   afee2cd88 (non-contiguous turbo -> f16 on SYCL) is the building block the
   "turbo-V prefill via MKL f16 shadow" item needs, not a bug fix.
8. **BeeLlama KVarN and precision tail**: KLD comparison against turbo3/turbo4
   first; the tail is the cheap lift; KVarN needs Vulkan-only acceptance or
   SYCL kernels.
9. **Knob A/Bs, no code**: `-ub 2048`, `GGML_SYCL_FA_ONEDNN=0`,
   `SYCL_UR_USE_LEVEL_ZERO_V2=0`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`
   (check against the unit), keep `GGML_SYCL_ENABLE_OPT` on (JohnTDI: off is
   -68 % tg), MTP n_max 3 for long answers, FR-Spec draft vocabulary
   (Andrei-Dr 0022) and KV-only catch-up if draft-mtp returns.
10. **Housekeeping**: perplexity `-np` (b0bc437b1), `test-backend-ops` 0/0
    (501524e5a), qwen4exp draft fixes at the next TheTom pin refresh, #29243
    FWHT widths above 512 at the next resync.

## Not claimed

- Nothing was built or run; every number is the cited author's, on their
  hardware, and is quoted with that hardware where the source gave it.
- Four probe agents' repository reads were not re-verified line by line here
  except where stated (TheTom delta, #29476 diff, Tiel checkpoint hunks,
  thecodacus 0002 header, spiritbuun and destroyor TCQ file presence, BeeLlama
  backend statements, Andrei-Dr patch index). Their raw reports are in the
  session scratch and vanish with the job.
- PR states are as of 2026-09-27; BeeLlama's compare file list is truncated at
  300 files; ik_llama.cpp's SYCL freeze is inferred from file dates and its
  README.
- The NovNovikov overlap with the fork's checkpoint sidecars was judged from
  commit subjects and the PR 51 document, not by diff.
- Whether tool-boundary checkpoints pay depends on how the chat template
  re-renders assistant tool calls; only a server-log measurement settles it.
- The A770 was busy with a benchmark campaign throughout; no GPU-side check
  was attempted.
