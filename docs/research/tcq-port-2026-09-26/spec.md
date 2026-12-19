# TCQ (Trellis-Coded Quantization) KV cache on Intel Arc A770 - feasibility spec

Date: 2026-09-26. Author: Claude Fable 5.1 (spike for svnbjrn). Status: spike complete, verdict below.
See the [corrected implementation plan](plan.md) and [standalone checks](spikes/README.md).
The merge state, estimates and A770 timings below describe September 2026
(i915 era). Recheck the target branch before porting, especially the type IDs
in section 5 and the SYCL dispatch rules.

## 1. Verdict

**Doable.** Full CPU / SYCL / Vulkan port of `turbo3_tcq` and `turbo2_tcq` into
Raudbjorn/ggml-llama.cpp is a bounded engineering job (estimate: 3-4 weeks of one
person, ~2.5k LOC, see plan). The hard part is smaller than it looks: the decoder
is a 9-bit sliding-window lookup, and the Viterbi encoder was implemented and
validated bit-exactly on the A770 during this spike (3 kernel designs, 0 mismatches
over 4096 groups). No CPU reference existed anywhere; one now exists and is
cross-validated against spiritbuun's own numpy Viterbi (0/512 mismatches).

Two corrections to the premise before anything else:

1. **"+13-69% vs TheTom" is not TCQ.** That range is Madreag's *CUDA kernel speed
   optimizations* at 32K context (8-wide LUT scoring, `nthreads_KQ=8`, sparse-V
   skip, `__launch_bounds__`, `__expf`, L2 prefetch) measured on 4 NVIDIA GPUs
   against TheTom's base CUDA implementation (README lines 25 and 151 of
   Madreag/turbo3-cuda). None of it is TCQ, and none of it transfers to SYCL/Vulkan
   (the SYCL VEC centroid LUT is disabled at `555f53b17`). TCQ is a separate,
   quality-only feature that Madreag ported from spiritbuun in PR #1.
2. **TCQ's own claim is quality per bit, paid for with encode compute.** Numbers
   from the two sources (both NVIDIA, both Qwen3.5-era 27B):

   | Source | Metric | scalar turbo3 | turbo3_tcq | Delta |
   | --- | --- | ---: | ---: | ---: |
   | Madreag README | PPL ctx=512, Qwen3.5-27B Q6_K | 6.852 (3.125 bpv) | 6.503 (3.25 bpv) | -5.1% PPL |
   | Madreag README | mean KLD, Qwen3.8-27B, 157 prompts | 0.0182 | 0.0154 | -15% |
   | Madreag README | p99 / max KLD, same | 0.124 / 0.143 | 0.179 / 0.185 | **worse tail** |
   | Madreag README | top-1 agreement, same | 88.5% | 93.6% | better |
   | Madreag README | tg128 decode RTX 5090 | 55.87 t/s | 53.57 t/s | -4% |
   | spiritbuun README | median KLD (their block-32 turbo3 = 3.5 bpv) | 0.00279 | 0.00163 | -42% |
   | spiritbuun README | PPL (f16 = 5.683) | 5.730 | 5.668 | below f16 |
   | spiritbuun README | prefill 16K prompt | 1015 t/s | 818 t/s | -19% |
   | spiritbuun README | decode at 16K depth | 28.1 t/s | 26.6 t/s | -5% |

   In this fork turbo3 is block-128 at **3.125 bpv**, so `turbo3_tcq` at 3.25 bpv
   is +4% bytes, not "fewer bits" as spiritbuun's README says (their turbo3 is
   3.5 bpv). The honest pitch for this fork: ~15-40% lower mean KLD than turbo3
   for +4% bytes, -5% decode and -10..20% prefill, with a tail-KLD caveat that
   must be measured on the models actually run on the A770 (codebooks were trained
   on Qwen3.5-27B rotated KV activations; Llama-3.1-8B / Mistral-7B / Qwen3-1.7B
   transfer is unverified).

The proposed trade still needs the integrated quality and speed tests in Task 9.

## 2. What TCQ actually is (as shipped in Madreag/turbo3-cuda @ 369a73549)

Source of truth: `ggml/src/ggml-cuda/turbo-tcq.cuh` (673 lines; 512+256 codebook
floats plus two kernels), `ggml-common.h` block structs, `fattn-common.cuh` K-dot /
V-dequant (+211 lines), `set-rows.cu` host dispatch (+231), `fattn-vec.cuh` (+84).
Commit `ae6ee21b9`, 87 files, 3673 insertions, of which ~1.2k are the TCQ codec and
the rest are CUDA instance files, D=512 plumbing, Gemma4 model code and a test suite.

### 2.1 Encode (per 128-element group, one per KV head per token)

```
x[128]      = raw K or V head slice (f32)
gnorm       = ||x||;  x /= gnorm
x           = FWHT(x) = signs2 * (1/sqrt(128)) * H128 * (signs1 * x)     # identical to the fork's turbo_cpu_fwht
Viterbi over a right-shift "bitshift" trellis (QTIP family, arXiv 2406.11235):
    states s in [0, 512)  (L = 9 bits);  outputs o in [0, 8)  (k = 3 bits)
    next(s_prev, o) = (s_prev >> 3) | (o << 6)
    predecessors(s) = { ((s & 63) << 3) | p : p in 0..7 }                # 8 contiguous states
    cost_t[s] = min_p cost_{t-1}[pred_p(s)] + (x_t - cb[s])^2 ;  cost_{-1}[*] = 0 (free initial state)
    backtrack from argmin_s cost_127[s]; out_t = S_t >> 6;  S_{-1} = initial state
recon_norm  = sqrt(sum_t cb[S_t]^2)
norm        = fp16( gnorm / recon_norm * alpha )                          # same "corrected norm" trick as turbo3
bitstream   = 6-bit prefix (initial_state >> 3) followed by 128 x 3-bit out_t  = 390 bits in 49 bytes
block       = { fp16 norm; uint8 qs[49]; uint8 pad } = 52 bytes = 3.25 bpv
```

`turbo2_tcq`: L = 8, k = 2, 256 states, 4 predecessors, 262 bits in 33 bytes,
block 36 bytes = 2.25 bpv. Same code with different constants.

### 2.2 Decode (O(1) per element, no trellis traversal)

```
state_t = (qs bits [3t, 3t+9))          # 9-bit window at bit offset 3t: read 2 bytes, shift, mask 0x1FF
value_t = cb[state_t] * norm            # rotated domain, exactly like turbo3's centroid * norm
```

The graph applies the forward WHT to Q and the inverse WHT to the attention output,
exactly as for scalar turbo types, so FA kernels never rotate. Decoding is simpler
than turbo3's (one table lookup, no sign/qs split), but the table is 512 floats
(2 KB) instead of 8, which matters for register/SLM placement in FA kernels.

### 2.3 A property the CUDA port does not exploit (verified)

The predecessor set of state `s` depends only on `s & 63`. Therefore the
per-step minimum is shared by the 8 states `{ (s & 63) | (o << 6) }`, and the
backtrace needs only **64 entries per step, not 512**: 64 x 128 x 3 bits = 3 KB
per group instead of the 64 KB per group the CUDA kernel spills to a 128 MB global
scratch buffer. This was verified in `spikes/tcq_ref.c` (full vs reduced backtrace
produce identical bitstreams on 2000/2000 groups for both types) and is what makes
a barrier-light, SLM-only encoder possible on Intel. It also removes the CUDA
port's `ensure_tcq_bt_buf` global allocation and its 2048-groups-per-launch batching.

### 2.4 Alpha (norm scaling)

Madreag's snapshot bakes alpha into the fp16 norm at encode time: K alpha = 1.00,
V alpha = 1.04 by default, overridable with `TURBO_TCQ_ALPHA` / `TURBO_TCQ_ALPHA_V`.
A decode-time constant `d_tcq_decode_alpha_v_fattn` is declared but never written
(dead code, effectively 1.0). Madreag's README then states alpha is a per-model
calibration and that Qwen3.8 wants 1.00/1.00. spiritbuun's current tree replaces
this with a context-adaptive closed-form alpha and separate K/V codebooks; neither
is in the snapshot being ported. **Decision: port encode-time alpha with defaults
1.00/1.00 and env override; sweep per model in the quality gate; adaptive alpha is
an optional later task.**

### 2.5 Provenance and licensing

spiritbuun (buun-llama-cpp, formerly llama-cpp-turboquant-cuda) wrote the encoder,
trained the codebooks (GLA on Qwen3.5-27B FWHT-rotated KV, "product_mono
iter080/iter090"), and published codebooks + Python trainers + paper PDF as the
HF dataset `spiritbuun/turboquant-tcq-kv-cache` ("Closing the Gap: Trellis-Coded
Quantization for KV Cache at 2-3 Bits"). Madreag ported the CUDA kernels (PR #1,
19 Bugbot findings). The codebook header carries "If you copy these codebooks,
credit spiritbuun!" - keep that line. llama.cpp is MIT; both forks are MIT.

## 3. Standalone spike evidence (historical A770 results on i915)

| Check | Result |
| --- | --- |
| CPU reference encoder/decoder (`tcq_ref.c`), 2000 random groups per type | full-vs-reduced backtrace bitstreams identical: 0 mismatches (3-bit and 2-bit); decoded state sequence equals Viterbi state sequence: 0 mismatches |
| Quality on a synthetic scale mixture (each N(0,1) draw multiplied by an independent uniform factor in `[0.5, 1.5)`) vs the fork's scalar Lloyd-Max centroids with recon-norm correction | rel-MSE 0.0217 vs 0.0337 (**1.90 dB**, 3-bit); 0.0802 vs 0.1184 (**1.69 dB**, 2-bit). This measures reconstruction error only. |
| Cross-check vs spiritbuun's numpy Viterbi (`tcq_train_vectorized.py`, same codebook, same rotated input) | 0 / 512 state-sequence mismatches. The revised checker follows the sequential fp32 norm computation. |
| CPU encode throughput, one Zen4 core, `-O2`, scalar | 47.4 us/group (3-bit), 26.2 us/group (2-bit) |
| SYCL kernel A (CUDA-style 512 work-items, 128 barriers, reduced SLM backtrace) on A770 | bit-exact on 4096/4096 groups (1 norm off by 1 fp16 ulp: summation order); 1.19 us/group at 4096 groups; 120 us kernel time for 16 groups |
| SYCL kernel B (one sub-group per group, registers + shuffles, no barriers) | bit-exact; 1.35 us/group; 363 us for 16 groups (slower: 16 dependent shuffles per step) |
| SYCL kernel C (64 work-items, one per predecessor block, no redundant mins) | bit-exact; **0.44 us/group**; **94 us for 16 groups, 86 us for 8** |

Kernel C is the design to port. Intel work-group barriers are cheap enough that the
register-resident design loses; what matters is not recomputing the 8x-redundant
block minima.

## 4. Cost model on the A770 (i915 kernel timings, integrated numbers must be measured)

Per token, per attention layer, a model with 8 KV heads and D=128 issues two
SET_ROWS ops (K, V) of 8 groups each. Llama-3.1-8B / Mistral-7B: 32 layers.

| Phase | Groups | Kernel C cost | Comment |
| --- | ---: | ---: | --- |
| Decode, one token | 64 launches x 8 groups | 64 x ~86 us ~ **5.5 ms** on the critical path | in-order SYCL queue; launches cannot overlap each other. The existing scalar turbo3 SET_ROWS is not free either (norm + FWHT + reductions, est. 15-25 us), so the *delta* is ~ 4-4.5 ms/token. At 30-40 ms/token decode (A770, 7-8B Q4_K_M) that is **+10-15% decode time** unless the kernel latency is cut further. |
| Prefill, 4096 tokens | 4096 x 32 x 16 = 2.1M groups | 2.1M x 0.44 us ~ **0.9 s** | at ~400-500 tok/s prefill baseline (8-10 s) that is **+9-11%**, in line with spiritbuun's -19% on NVIDIA. |
| CPU backend, one token (if KV lives on CPU) | 512 groups x 47 us | 24 ms single-threaded | must be vectorized (AVX2: the 8 predecessor costs are one 256-bit vector) or split across threads; CPU-only TCQ is a correctness reference first, a serving path second. |

Latency levers for the encoder (ordered by expected payoff): pack the backtrace 3-bit
(3 KB, raises occupancy), parallel bitpack instead of one-thread serial pack
(~5-10 us), fuse K and V SET_ROWS into one launch at the graph level (halves the
launch count; graph change, out of scope for v1), unroll the 128-step loop by 2 to
hide SLM latency.

## 5. Gap analysis: what exists, what must be added

Lineage note (important for the base commit): the working tree of
`/mnt/mrgr/ggml-llama.cpp` is an **unfinished merge** of `origin/master`
(4ce310f10, the A770 line: `ggml_type_is_turbo()`, `fattn-xmx.cpp`,
`tests/test-sycl-turbo-correctness.cpp`, `scripts/turbo-quality-gate.sh`) into
`feature/turboquant-kv-cache` (a3d5603d1, the TheTom-synced line with the fuller
SYCL/Vulkan turbo code). 89 files are unmerged, including `ggml-sycl/fattn-common.hpp`,
`fattn-vec.hpp`, `set_rows.cpp`, `fattn.cpp`, `ggml-vulkan.cpp`, `test-backend-ops.cpp`
- every file the port touches. **The port starts from the commit that resolves this
merge, not from either parent.** Anchors below are given as function/symbol names,
which survive the merge; line numbers are from a3d5603d1 where given.

**Historical IDs only.** Both September lineages had `GGML_TYPE_COUNT = 51`.
The proposed IDs 51 and 52 now belong to TURBO5_0 and TURBO6_0 on the PR
base `51c97cfa4`, where COUNT is 55. Allocate fresh IDs on the target and
update the enum, count, tests and shaders together as described in Task 1.

### 5.1 Core (`ggml/`)

| Item | Exists for turbo2/3/4 | Needed for TCQ |
| --- | --- | --- |
| block structs, `QK_*` | `ggml-common.h` ~L300-335 | add `block_turbo3_tcq` (52 B) and `block_turbo2_tcq` (36 B) with static_asserts |
| enum + `type_traits` | `ggml.h`, `ggml.c` `[GGML_TYPE_TURBO3_0] = {...}` L791 | two enum entries, two traits entries (`to_float`, `from_float_ref`) |
| predicates | `ggml_type_is_turbo()` (master only) | add `ggml_type_is_turbo_tcq()`; make `ggml_type_is_turbo()` return true for TCQ (graph semantics: rotation, padding, FA-required, policies) and audit every caller that switches on layout |
| CPU codec | `ggml-turbo-quant.c` `quantize_row_turbo3_0_ref` / `dequantize_row_turbo3_0` (WHT + Lloyd-Max) | Viterbi encode + window decode from `spikes/tcq_ref.c`; **no reference exists in Madreag (aborts) or in spiritbuun's current tree (zeros)** |
| codebooks | n/a | new header `ggml-turbo-tcq-codebooks.h` (768 floats, shared by CPU and SYCL; Vulkan gets a GLSL copy) |
| WHT signs | `ggml-turbo-wht-signs.h` (identical to Madreag's tables - verified) | reuse |

### 5.2 CPU backend (`ggml/src/ggml-cpu/`)

| Item | Exists | Needed |
| --- | --- | --- |
| `type_traits_cpu` (from_float, vec_dot, vec_dot_type=F32) | `ggml-cpu.c` L467-481 | two entries; `vec_dot` is a 5-line wrapper over `ggml_vec_dot_turbo_f32_impl` (generic over `to_float`, chunked) |
| SET_ROWS group-size global | `ops.cpp` L5324-5332 via `ggml_type_is_turbo` | exclude fixed-size TCQ from the global, select K/V alpha locally from the synchronized pair and pass it explicitly to the row encoder |
| CPU flash attention with quantized K/V | generic (`kq_vec_dot`, `v_to_float`) L8765-8771 | works automatically once traits exist |

### 5.3 SYCL backend (`ggml/src/ggml-sycl/`)

| Item | Exists | Needed |
| --- | --- | --- |
| SET_ROWS encoder | `set_rows_sycl_turbo3<TIdx>` (128-WI cooperative kernel: norm, FWHT, nearest centroid, pack, recon norm) + dispatch switch in `set_rows_sycl` | `set_rows_sycl_turbo3_tcq<TIdx>` = kernel C with the fork's index/stride prologue; alpha and is_v from op_params |
| GET_ROWS | `getrows.cpp` has its own `ggml_sycl_op_get_rows` dispatch | two F32 pair decoders, `get_rows_sycl_f32` cases with `qr = 1`, matching support checks and explicit tests |
| dequant for CPY / to_fp16 | `convert.cpp`: `dequantize_row_turbo3_0_sycl`, `dequantize_turbo_nc_sycl<block_turbo3_0, QK_TURBO3>` (needs a per-element `dequantize_turbo3_0(blk, j, norm)`); `cpy.cpp` `ggml_cpy_turbo3_0_f32_sycl` | `turbo3_tcq_dequant_element(blk, j, norm)` + the three registrations per type |
| FA VEC K-dot / V-dequant | `fattn-common.hpp`: `vec_dot_fattn_vec_KQ_turbo3_0<D, nthreads>`, `dequantize_V_turbo3_0<T, ne>`, dispatch in `get_vec_dot_KQ()` / `get_dequantize_V()` L895-940 | mirror both with 9-bit window decode; dispatch cases |
| FA VEC kernel plumbing | `fattn-vec.hpp` at `555f53b17` uses `n_centroids_lut = 0` and `nthreads_KQ = min(D/4, warp_size)` for quantized K | extend the turbo predicates and keep the LUT disabled. TCQ K uses 16 lanes with 4/8/16 Q pairs per lane at D=128/256/512 |
| FA instances | `template-instances/fattn-vec-instance-<K>-<V>.cpp`, extern declarations in `fattn-vec.hpp` and `FATTN_VEC_CASES_TURBO_D` in `fattn.cpp` | 12 ordered pairs at D=128/256/512. Four TCQ-only pairs plus F16 and canonical Q8_0 with each TCQ type in both orders, including Q8_0 K with TCQ2 V |
| FA kernel selection | `ggml_sycl_get_best_fattn_kernel`: turbo -> VEC only, `K->ne[0] % 128 == 0`, cross-type rules, XMX opt-in | extend predicates; TCQ never mixes with scalar turbo (Madreag rule), may mix with f16/q8_0 |
| XMX FA (opt-in) | `fattn-xmx.cpp` `xmx_kv_kind` {F16, Q8_0, TURBO2/3/4} with `xmx_dequant_elem<KIND>` | add TCQ3/TCQ2 kinds (2 lines each) - optional, gated like the rest |
| supports_op | `ggml-sycl.cpp` L5809-5820 SET_ROWS type list + `% 128` rule; GET_ROWS / CPY lists; FA via `ggml_sycl_flash_attn_ext_supported` | add the two types |
| mmvq exclusion | `!ggml_type_is_turbo(src0->type)` (master) | covered by predicate |

### 5.4 Vulkan backend (`ggml/src/ggml-vulkan/`)

The fork's Vulkan turbo FA works through the standard f16 FA pipelines: K/V type
is a spec constant (`FaTypeK`/`FaTypeV`) and `flash_attn_dequant.glsl` provides
`dequantize4()` cases for turbo types (both scalar and coopmat1 paths;
`ggml-vulkan.cpp` L18392 comment). A dedicated `DATA_A_TURBO3_0` FA shader exists
but its SPIR-V generation is disabled (`vulkan-shaders-gen.cpp` L741-753). ANV on the
A770 reports `VK_KHR_cooperative_matrix`, subgroup sizes 8-32 with
`VK_EXT_subgroup_size_control`, 64 KB shared memory.

| Item | Exists | Needed |
| --- | --- | --- |
| GLSL block struct, `QUANT_K/R`, `A_TYPE` | `types.glsl` L1874-1897 (`block_turbo3_0`) | `block_turbo3_tcq { float16_t norm; uint8_t qs[49]; uint8_t pad; }` (std430 size 52), `QUANT_K_TURBO3_TCQ 128`, `QUANT_R 1`, same for tcq2 |
| type ids for shaders | `fa_types.glsl` L8-12 hard-coded 43-47, `fa_block_elems()` | use the fresh Task 1 IDs and add block-elems cases |
| dequant shader (to_fp16 for mul_mat fallback) | `dequant_turbo3_0.comp` (128 threads, 1 elem each) | `dequant_turbo3_tcq.comp`: same shape with window decode |
| `dequantize()` for get_rows / copy_from_quant | `dequant_funcs.glsl` `#if defined(DATA_A_TURBO3_0)` L729 | TCQ case (2 consecutive elements) |
| SET_ROWS encoder | `copy_to_quant.comp` `#if defined(SET_ROWS) && defined(DATA_A_TURBO3_0)` main (128 threads, subgroup ops, `wht[128]`, `sg_acc`, `gnrm`) L411-512; pipeline created with `{1,1,1}` spec + required subgroup size 32 (L5614-5616); dispatch sizing `ne/128` at L12383 | 64-thread Viterbi main (kernel C in GLSL: `shared float cost[512], cost_b[512]; shared uint bt[128*64]` ~ 37 KB, `barrier()` per step), validate the entire destination row ID before the first barrier. Enable only with sufficient shared memory and subgroup size 32 (one WG per 128-element block) |
| FA fused dequant | `flash_attn_dequant.glsl` `FA_DEQUANT4_TURBO3_0(BUF)` macro + aliased `K_PACKED_*`/`V_PACKED_*` buffer views + `dequantize4()` switch | `FA_DEQUANT4_TURBO3_TCQ` (4 consecutive states from 3 bytes), buffer views, switch cases, block-bytes: `fa_block_bytes` lambda (L3910) already returns `ggml_type_size(t)` = 52/36 |
| host registrations | `pipeline_dequant[]`, `pipeline_get_rows[]`, `pipeline_get_rows_f32[]`, `pipeline_set_rows*[]`, `pipeline_cpy_quant_f32[]` (L5466-5636), `ggml_vk_get_cpy_pipeline` switch (L9125), supports_op FA/GET_ROWS/SET_ROWS/CPY lists (L18392-18530), shaders-gen entries (L841-897, dst list L902) | one line per array per type, mirroring the turbo3 lines |

### 5.5 llama layer and tools

| Item | Where (a3d5603d1) | Needed |
| --- | --- | --- |
| turbo family checks (literal triples) | `llama-kv-cache.cpp` L109, 141, 158-159, 573-598, 629, 1926-2053; `llama-graph.cpp` L2634-2635, 2712-2713, 2908, 2925, 3041, 3057, 3243, 3258; `llama-context.cpp` L4506-4508, 4526, 4544 | replace with `ggml_type_is_turbo()` (semantics: WHT on Q / inverse on output, head padding to 128, FA auto-enable, `TURBO_AUTO_ASYMMETRIC`, `TURBO_LAYER_ADAPTIVE`) |
| K vs V for alpha | SET_ROWS `op_params[0] = wht_group` (L2034, L2085) | write `op_params[1] = is_v` in `cpy_k` / `cpy_v`; kernels read it (no tensor-name sniffing, unlike Madreag's `strncmp(dst->name, "cache_k_", 8)`) |
| CLI type names | `common/arg.cpp` `kv_cache_types` L323-325; `tools/llama-bench/llama-bench.cpp` L602-606 (two parsers) | add `turbo3_tcq`, `turbo2_tcq` |
| docs | `docs/KV-cache-quantization.md` table | two rows |

### 5.6 Tests

| Existing | Reuse for TCQ |
| --- | --- |
| `tests/test-turbo-quant.c` (round trips, `_Static_assert` on ids, chunked-dequant invariant) | add TCQ round trips, full-vs-reduced backtrace check, id assert |
| `tests/test-backend-ops.cpp` `test_set_rows_turbo3` / `_turbo4`, `test_flash_attn_ext_turbo4_vec` | `test_set_rows_turbo3_tcq`, `test_flash_attn_ext_turbo3_tcq_vec` (runs on CPU, SYCL, Vulkan) |
| `tests/test-sycl-turbo-correctness.cpp` (master): `probe_dequant`, `probe_set_rows_turbo`, `probe_mul_mat`, `probe_attn_noflash`, `probe_flash_attn` under `LLAMA_TEST_TURBO_FA=1` | add TCQ to each type loop; SET_ROWS probe compares bitstreams byte-exact and norms within 1 fp16 ulp |
| `scripts/turbo-quality-gate.sh` (master): stage 0 harness, stage 1 PPL turbo3 vs q8_0 (`-c 512 --chunks 8`), stage 2 prefill ratio | add a `turbo3_tcq` arm and an alpha sweep |

## 6. What the sibling repos contribute

`/mnt/mrgr/llama-cpp-spectralquant` (teosssss, branch `feature/spectralquant-kv-cache`)
shares TheTom's CUDA lineage with turbo3-cuda (common commit `9b041de7f`), is
CUDA/Metal-only, has no TCQ, and its concern (calibrated PCA rotation and empirical
per-coordinate variance instead of fixed WHT) is orthogonal. Three things are worth
taking:

1. **`tools/kv-calibrate` + `src/llama-kv-empvar-calibration.{h,cpp}`** - a working
   hook that observes every K and V row written to the cache (`observe_key_row` /
   `observe_value_row`) during a calibration run. Extending it to dump raw
   normalized+rotated 128-blocks gives exactly the input spiritbuun's trainers
   (`tcq_train_vectorized.py`, `compute_centroids.py`) need. This is the mitigation
   for the biggest risk (codebooks trained on Qwen3.5-27B not transferring to the
   models run on the A770) and would otherwise be ~2 days of new work.
2. **K/V kind tagged in the block** (`turbo_block_kv_kind(pad)` encodes 1/2 in the
   turbo4 pad half) - the TCQ block has a spare `pad` byte; tagging K/V there would
   let decode-time alpha or separate K/V codebooks (spiritbuun's newer design) be
   selected per block with no graph plumbing. Not needed for v1 (encode-time alpha),
   noted as the clean path for v2.
3. **`tests/test-wht-empvar-python-parity.py`** - the same C-vs-numpy parity pattern
   this spike used; a template for the TCQ parity test.

Composition (PCA/empvar rotation followed by TCQ) is a research question, not part
of the port: TCQ's codebook assumes the coordinate marginals the FWHT produces.

## 7. Risks

| # | Risk | Likelihood / impact | Mitigation |
| --- | --- | --- | --- |
| 1 | Quality gain does not transfer to Llama-3.1-8B / Mistral-7B / Qwen3-1.7B (codebooks trained on Qwen3.5-27B); tail KLD worse (Madreag saw p99 0.179 vs 0.124) | medium / high (it is the whole point) | quality gate with mean **and** p99 KLD before any perf work; retrain codebooks via item 6.1 if needed |
| 2 | Decode slowdown larger than CUDA's 4% because the 128-step chain is latency-bound and launched 64x per token | high / medium | measured 86-94 us per launch already; levers in section 4; accept if PPL gain justifies, else ship as opt-in |
| 3 | IGC compiler hazards on a barrier-in-loop kernel (the fork's history has IGC hangs/ICEs, `docs/backend/SYCL.md`) | low (kernel C compiled and ran clean on oneAPI 2026.0 / driver 26.35) / high | keep kernel A and B variants as fallbacks in the spike |
| 4 | `ggml_type_is_turbo()` widening routes TCQ into layout-specific turbo code paths that lack a TCQ case | medium / high (silent garbage) | plan Task 3 audits every caller; SET_ROWS/CPY/GET_ROWS/FA dispatch switches get explicit TCQ cases or `GGML_ABORT` defaults |
| 5 | Fork mid-merge; every target file has conflict markers today | certain / schedule | Task 0 waits for the resolved merge commit |
| 6 | fp16 norm 1-ulp differences between sequential CPU sums and GPU reductions | certain / negligible | tests compare bitstreams byte-exact, norms within 1 ulp |
| 7 | Vulkan shader with 37 KB shared memory limits occupancy on ANV | medium / low | pack backtrace to 3 bits (3 KB) in v2 |

## 8. Not claimed

- No integrated llama.cpp measurement exists yet: all A770 numbers are standalone
  kernel timings; PPL/KLD numbers are Madreag's and spiritbuun's on NVIDIA and other
  models. The gate in the plan produces the first A770 quality/speed numbers.
- The Vulkan shaders in the plan are written from the turbo3 shader pattern and the
  validated SYCL kernel but have not been compiled or run.
- Only D=128 was exercised in the spike; D=256/512 (two/four groups per head) reuse
  the same per-group kernel but were not run.
- Tie-breaking in the Viterbi argmin is "lowest state index"; CUDA's warp-shuffle
  argmin may pick a different equal-cost state in degenerate inputs (all-zero
  groups), so bitstreams can differ from CUDA's while reconstructions are identical.
- The adaptive alpha and separate K/V codebooks of spiritbuun's current tree were
  not analysed beyond their README; the port targets Madreag's snapshot semantics.
