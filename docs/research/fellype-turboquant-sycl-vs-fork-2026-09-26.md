# FellypeMelo/llama-cpp-turboquant-SYCL versus this fork (2026-09-26)

**Verdict.** A second, independent SYCL port of TheTom's TurboQuant, smaller than ours in scope but
unusually disciplined about evidence. Same upstream root (fb30ba9a6, 2026-07-09), no shared fork
commits: our master is 2090 commits ahead of the common base, his branch has 52 of its own. It reached
the same headline conclusion we did (protect K, compress V), and it carries four things worth taking:
a fix for a crash our tree still has (reproduced today), a prefill routing that removes the turbo-V
prefill penalty, two silent-fallback fixes, and a chunked VEC combine. Everything else we already have,
or have more of.

## Provenance and scope

Clone `/mnt/mrgr/llama-cpp-turboquant-SYCL`, origin FellypeMelo/llama-cpp-turboquant-SYCL, branch
`feature/turboquant-kv-cache`, HEAD 968840f2c (2026-09-17). Base: upstream fb30ba9a6 merged on
2026-07-09 (b76ddd343); Metal/CUDA turbo code is TheTom's. Author commits 2026-07-04 -> 09-17 (as
"Fellype Samuel" then "Fellype Melo"), about 16 of them in `ggml/src/ggml-sycl/` (+2153/-171 versus the
base): `turbo-quants.hpp`, `turbo-wht.{cpp,hpp}`, `set_rows.cpp`, `mmvq.cpp`, `fattn.cpp`,
`fattn-vec.hpp`, `fattn-tile.hpp`, `fattn-common.hpp`, tile/vec template instances. Llama side:
`llama-kv-cache.cpp` (padding both sides, `get_can_shift` false for turbo, per-layer adaptive mode 8,
load-time fallback warnings), a 4103-line `turbo-rotation-data.h`. Tests: `test-sycl-turbo.cpp`
(1134 lines, on-device golden parity incl. sinks, logit_softcap, ne[3] > 1, ncols = 2, asymmetric
pairs), `test-sycl-turbo-hd64.cpp`, `test-e2e-turbo-kv.sh` (real generation, 11 configs),
`turbo-quality-gate.sh` (PPL within 1.05x of q8_0, speed > 0.95). CI: GitHub-hosted static checks
(`scripts/check-fattn-lockstep.py` keeps the VEC case table, the prefill allowlist and the test's
`mixed_ok` in sync; ASCII-only; gate scripts must exit 77 when dependencies are missing) plus
self-hosted Arc B580 GPU gates. Eleven ADRs in `docs/en/decisions.md`. Hardware: Arc B580 12 GB
(Battlemage, `bmg_g21` AOT), Windows/oneAPI; models Qwen3-4B (D = 128), Qwen3.5-9B (D = 256).
Type ids and block layouts are identical to ours (TURBO2/3/4 = 43/44/45, QK 128), so bitstreams match.

## Conclusions both trees reached on their own

| K / V | his PPL delta (Qwen3-4B, c512 x 32, vs f16 9.054) | our PPL delta (Llama-3.1-8B, c512 x 8, vs q8_0 7.986) |
|---|---:|---:|
| q8_0 / turbo3 | +0.4% | +0.54% |
| f16 / turbo3 | +0.6% | - |
| turbo3 / q8_0 | +30.1% | +4.49% |
| turbo3 / turbo3 | +31.7% | +5.11% (gate FAIL at 1.05x) |
| turbo4 / turbo4 | +5.1% | - |
| turbo2 / turbo2 | +41.6% | - |

Turbo on V is nearly free on both models; turbo on K is the cost, and Qwen is far more K-sensitive
than Llama. Both trees ship a K-protection mechanism: his adaptive mode 8 (q8_0 on boundary layers
for turbo2-V) plus a documentation reversal; ours `llama_kv_cache_auto_asymmetric_turbo_k` (K -> q8_0
when GQA >= 6 or the model is a Qwen), which his Qwen numbers vindicate. Both inherited TheTom's
`TURBO_LAYER_ADAPTIVE` modes 1/2/5/6/7. His hard-won lesson is worth keeping verbatim: "coherence is
not quality" - a golden test that quantizes K and V identically is blind to the K error, and an e2e
gate that checks fluent text is blind to +32% perplexity. Our gate is PPL-based, which is why it
caught the same thing.

## What his tree has that ours lacks (ranked)

1. **Context shift with a quantized K cache crashes in our tree.** Reproduced today on the deployed
   build (b12255.d37dd50bb), CPU backend only:
   `llama-completion -m Qwen3-1.7B-Q8_0.gguf -ngl 0 -fa on -ctk q8_0 -ctv q8_0 -c 256 -n 700 --context-shift`
   -> SIGSEGV at the first shift, backtrace `llama_kv_cache::build_rope_shift` <-
   `build_graph_shift` <- `update` <- `llama_context::decode`. The same run with `-ctk f16 -ctv f16`
   completes. Cause: the fork's `build_rope_shift` quantized branch (`src/llama-kv-cache.cpp:2567-2582`)
   calls `llama_mul_mat_hadamard(ctx, tmp, rot)` unconditionally; `rot` is `inp->k_rot`, which is
   `nullptr` unless `LLAMA_ATTN_ROT_K_OVERRIDE=1`; the helper dereferences `rot->ne[0]`. Upstream's
   branch has no Hadamard. Fellype hit the same class on 2026-07-06 (76fe21c3f, turbo K) and made
   `get_can_shift()` return false for turbo K. Fix for ours: guard both Hadamard calls on `rot`
   (restores upstream behaviour for q8_0/q4_0 K); for turbo K a null guard is not enough - RoPE must
   run un-rotated (turbo_rotation_inv -> RoPE -> turbo_rotation -> requantize), so either implement that
   or refuse shift for turbo K as he does; and take 7367adf for padded K. Exposure: anyone passing
   `--context-shift` (off by default) with a quantized K cache. Production Ornith does not pass it.
2. **Turbo-V prefill through a batched kernel** (ADR-0006, ADR-0009). His shim dequantizes turbo K/V
   into transient f16 shadows and runs the unmodified f16 TILE when Q has >= 16 columns; measured on
   Qwen3.5-9B (D = 256), q8_0 x turbo3 pp2048 139 -> 1475 t/s (10.6x, 99.9% of f16), and prefill at
   f16 parity for symmetric and asymmetric pairs on Qwen3-4B. Our `fattn.cpp` routes any turbo K/V to
   VEC exclusively and the MKL path is gated "non-turbo only", although `convert.cpp:779-784` already
   provides turbo -> f16 converters and `mkl_fa_dequant_chunk` dequantizes per chunk through
   `ggml_get_to_fp16_sycl`. Rules to carry over: precise K (q8_0/f16) with turbo V only; turbo K only
   below D = 256 (f16 accumulation over 256 rotated terms drifts to rel-MSE 2.2e-2; precise-K x turbo-V
   measures 2-3e-4). Our own Ornith numbers (turbo4 V: -15% prefill at 8K, -40% at 56K) are this
   routing; the chunked MKL path would not even need his full-cache scratch.
3. **Silent CPU fallback made audible, and both-sides padding** (ADR-0008, ADR-0011, ed3d0b120,
   a4fc5935a). When `ggml_sycl_flash_attn_ext_supported` returns false, ggml runs the whole attention
   op on the CPU: correct, ~10x slower, no log line. Ours pads only a turbo K
   (`llama-kv-cache.cpp:568-577`) and gates on `K->ne[0] % 128`, so `-ctk q8_0 -ctv turbo*` on a
   head-dim 64/96 model lands on the CPU silently. His fix pads both sides whenever either is turbo and
   warns at load on the effective post-padding dims. Cheap; matters for Llama-3.2 (64) and Phi (96).
4. **Chunked VEC combine** (ADR-0009 defect 2): partials staged `combine_warp_chunk` warps at a time.
   Our `ne_combine = nwarps*V_cols_per_iter*D` is unchunked with a stale "128KB SLM" comment; already on
   the hardening list in the scrutiny doc section 3.
5. Golden-test cases for ne[3] > 1 and ncols = 2 on the vec path. Sinks and softcap we already cover for
   turbo through test-backend-ops (the FA loops include TURBO types).
6. `check-fattn-lockstep.py` and the self-hosted GPU-gate workflow shape. Optional.
7. His F16 + AOT build measured 2x pp512 on the B580 versus JIT (1247 -> 2529 t/s, the two flags
   conflated). Our package is SPIR-V/JIT (`libggml-sycl` carries 50k SPIR-V module names; the
   `ggml-sycl-f16-git` recipe has `-DGGML_SYCL_DEVICE_ARCH=acm-g10` commented out). One rebuild with AOT
   for `acm-g10` and a pp512 comparison would settle whether any of that applies here.

## What ours has that his lacks

Everything from upstream between 2026-07-09 and 09-26 (GDN rsqrt normalization, checkpoint and
restore fixes, Qwen4Exp/DFlash/MTP-adaptive speculation, fused single-token MoE MMVQ); InnerQ;
TQ3_1S/TQ4_1S and Q8/Q5/Q6_CR types; the XMX FA path (opt-in); MKL/oneDNN prefill; sparse FA; the
turbo LUT in SLM; graph buffers and PR #58; the MoE-cache infrastructure (Vulkan provider); turbo
cases in test-backend-ops; a PPL gate with a full policy sweep; the production harness. His tree can
load qwen35moe (July upstream had Qwen3.5) but not Qwen4Exp or gpt-oss.

## Not comparable across the two boxes

B580 versus A770, Qwen3-4B/9B versus Llama-3.1-8B/Ornith, Windows versus Linux. His t/s are not
targets for us; only his ratios and his routing rules transfer.

## Not claimed

Nothing from his tree was built or run. The crash repro is one model (Qwen3-1.7B Q8_0), CPU backend,
`-c 256`; not run with turbo K, not run on the GPU, not run through llama-server. The prefill gain is
his measurement on Battlemage at D = 256 with turbo3; our MKL path has never been fed a turbo tensor.
The head-dim-64 fallback in our tree is read from code, not executed. The AOT figure is his and
conflates two build flags. The PPL table compares different models, corpora and chunk counts; only
the direction and the K-versus-V ordering are being compared, not the magnitudes.
