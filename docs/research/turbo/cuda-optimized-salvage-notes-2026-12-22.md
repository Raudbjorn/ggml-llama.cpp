# Salvaged TurboQuant Ideas from `release/cuda-optimized` (2026-12-22)

This note preserves the non-CUDA-specific TurboQuant optimizations and research
findings extracted from the archived `release/cuda-optimized` branch (255 commits
ahead of March 2026 upstream, 6,352 commits behind current `master`) before
deleting that stale CUDA-only branch.

## Implemented on This Branch (`exp/sycl-turbo-sparse-v-and-v-alpha`)

1. **Opt-in Sparse V Dequantization in SYCL VEC FlashAttention**
   (`ggml/src/ggml-sycl/fattn-vec.hpp`, ported from `a5efe54d5` + `8e27f54bc`):
   - `GGML_SYCL_TURBO_SPARSE_V` defaults to `0` (off). Modes 1-3 use
     128-thread single-query VEC decode, including on Xe2. The cutoff applies
     to the stored, unnormalized `exp(logit - KQ_max)` at the subgroup's
     running maximum. Weights at or below it contribute to neither the
     weighted V sum nor the denominator. All three modes are approximate.

     | Mode | turbo2_0 | turbo3_0 and turbo4_0 |
     | --- | --- | --- |
     | 1 | 1e-6 | 1e-6 |
     | 2 | 1e-2 | 1e-3 |
     | 3 | 1e-2 | 5e-3 |

   - Targets the central SYCL TurboQuant decode bottleneck (per-element centroid
     gather + multiply at depth) without changing default behavior until A/B
     benchmarked and KLD-gated at 16k-32k depth on Arc A770.

2. **Opt-in Encode-Time V-Norm Alpha Scaling**
   (`src/llama-kv-cache.cpp`, `ggml/src/ggml-sycl/set_rows.cpp`, ported from
   `ae6ee21b9` + `369a73549`):
   - Carries K/V side in `SET_ROWS` `op_params[1]` (`0` = K, `1` = V) next to
     `op_params[0] = 128`, matching `docs/research/tcq-port-2026-09-26/plan.md`
     with no tensor-name sniffing.
   - `GGML_SYCL_TURBO_NORM_ALPHA_V` (`turbo2_0`/`turbo3_0`) and
     `GGML_SYCL_TURBO4_NORM_ALPHA_V` (`turbo4_0`) default to `1.0` and
     require `0 < alpha < 10`. Only SYCL V writes apply the multiplier.
     CPU layers retain `1.0` under partial offload.
   - Important per-model caveat from `369a73549`: Qwen3.5-era models benefited
     from `alpha ~ 1.10`, whereas Qwen3.8-27B preferred `1.00` (`1.10` cost
     2.3x KLD there). Always keep default `1.0` and sweep per model family.

## Opened Separately Against `master`

- Hybrid-architecture KV layer ordinals for `TURBO_LAYER_ADAPTIVE` (`57a42fde7`)
  and extreme GQA (> 8:1) turbo-K warning (`41bfb85de`): opened in PR #172
  (`fix/turbo-kv-hybrid-ordinals-and-gqa-guard`).

## Remaining Reference Ideas (Not Implemented Here)

- **TCQ (`turbo3_tcq` / `turbo2_tcq`, `ae6ee21b9`):** Already has a full
  CPU/SYCL/Vulkan implementation plan and validated reference spikes in
  `docs/research/tcq-port-2026-09-26/plan.md`.
- **`TURBO1_5` ternary KV (`4476a6895`):** 1.5-bit `{-C, 0, +C}` ternary KV
  type (~2.0 bpv, 5-trit byte packing with 5x256 LUT). Deferred unless extreme
  context compression is needed beyond `turbo2_0`.
- **FP16 Attention Sinks (`eae9295c9`, `399549616`):** Preserving the first N
  KV positions at F16 outside quantized KV storage (note `399549616` found V
  sink handling inside the hot V accumulation loop regressed decode -3% short /
  -14% at 32K on CUDA, so any future port should isolate sink handling outside
  the main KV loop).
- **Additional `TURBO_LAYER_ADAPTIVE` modes (`55cdb1356`, `14ad22d4e`, `57a42fde7`):**
  Modes 3-4 and 8-15 (fine-grained last-N / wide first4+last4 Boundary V).
  Easy to add atop PR #172's hybrid KV-ordinal layer addressing if needed.
