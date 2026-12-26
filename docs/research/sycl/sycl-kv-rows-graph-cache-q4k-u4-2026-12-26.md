# SYCL QSA `kv_rows`, Multi-Shape Graph LRU Cache, Exact `Q4_K` u4 oneDNN GEMM, and Arc A770 Model Campaign (2026-12-26)

## Environment & Provenance

- **Host GPU**: Intel Arc A770 16 GiB (`0000:03:00.0`, DG2 / `acm-g10`, Xe-HPG), `16,288 MiB` usable VRAM (`16,268 MiB` free at idle).
- **Host CPU**: AMD Ryzen 9 7900X3D (`taskset -c 0-5 -t 6` for all timed runs).
- **Kernel driver**: `xe` (`basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"`).
- **Software stack**: Intel oneAPI 2026.2 (`icx`/`icpx`), IGC 2.43.9, level-zero-loader 1.34.0, oneDNN 3.13.2.
- **Baseline**: `origin/master` (`ec7fb83465`, JIT build with `GGML_SYCL_XMX_GATHER=AUTO`).
- **Candidate**: `feat/sycl-kv-rows-graph-cache` (`06a0aba69b`, `acm-g10` AOT build with `-DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=acm-g10 -DGGML_SYCL_XMX_GATHER=ON`).
- **GPU tenancy**: Verified sole tenancy via `scripts/perf/gpu_tenancy.py` before timed runs.

---

## 1. Summary of SYCL Backend Changes

1. **`FLASH_ATTN_EXT` K/V row lists (`src[5]` / `kv_rows`, commits `977c9b1ce2` + `361848f5af`)**:
   - Unlocks `qwen4exp` Query-Side Sparse Attention (QSA, `cparams.fused_kv_rows`) and unified-KV slices on SYCL.
   - Single-slice decode (`Q->ne[1] <= 2 && kv_rows->ne[1] == 1`) gathers selected rows into pool scratch without host synchronization (SYCL-Graph safe) and executes on native `fattn-vec` (`q8_0`/`q4_0`/`f16`/Turbo).
   - Multi-query prefill and multi-slice QSA (`Q->ne[1] > 2 || kv_rows->ne[1] > 1`) bypass pool gather and execute directly in `fattn-tile` via `fattn_kv_rows` row indirection, dequantizing `K`/`V` once at their original shape while `flash_attn_mask_to_KV_max` skips trailing `-INFINITY` padding columns.
2. **Multi-shape SYCL Graph LRU cache (`f6629c73ab`)**:
   - Keys `sycl_graphs` by `(first_node_ptr, shape_hash)` with LRU eviction bounded by `GGML_SYCL_GRAPH_MAX_CACHED` (default `16`, `1` restores legacy single-entry behavior).
   - Keeps variable-width speculative verification batches (`draft-dflash`, `ngram-mod`) on SYCL Graph replay instead of repeatedly re-recording the same `cgraph` slot.
3. **Exact `Q4_K` asymmetric `u4` oneDNN GEMM (`518e93bbb6`)**:
   - Implements exact `w = s_g * q - m_g` (`G=32` sub-blocks) for `GGML_TYPE_Q4_K` prefill (`M >= 9`): unpacks nibbles + row-major `f16` scales/mins, computes `-GroupSum_32(X) @ M^T` via `f16` oneDNN GEMM, and accumulates `X @ (S * Q)^T` via oneDNN `dt::u4` matmul with `append_sum(1.0f)`. Controlled by `GGML_SYCL_DNNL_Q4K_U4` (default `1`).
4. **Bounded large-weight `MUL_MAT` scratch + `Q4_K u4` at `M >= 5` + DG2 FFN fusion cliff fix (`596e9ad70d`, `b8162872f4`)**:
   - Routes huge quantized weights (`ne0 * ne1 > 256M` elements, e.g., 202k-vocab `output.weight` which otherwise allocates `2.63 GiB` of FP16 scratch) on speculative verify batches (`M = 9..32`) through `MMVQ` stripped in `MMVQ_MAX_BATCH_SIZE=8` column chunks (`0` bytes weight-dequant scratch), plus caps non-reordered FP16/`u4` dequant scratch via row-tiling (`<= 128 MiB` F16 / `<= 64 MiB` `u4`).
   - Bypasses the register-spilling multi-column fused `Q4_K` MMVQ on DG2 (`acm-g10`) for `M >= 2` (keeping `M == 1` on fast ESIMD `FFN_FUSION`) and lowers `GGML_SYCL_DNNL_Q4K_U4_MIN_M` default from `9` to `5`. This fixes the `M=2..8` verify cliff (`Muse-Glimmer UD-Q4_K_XL` `pp8`: `11.60 -> 38.30 t/s`, `+230.2%`; `Ornith Q4K_DENSE` `ngram-mod` edit: `71.6 -> 97.39 t/s`; `DFlash-Q8` edit: `63.5 -> 90.31 t/s`).
   - Routes non-`Q4_K` narrow dense batches (`M = 9..32`, `GGML_SYCL_PLAIN_ESIMD_MIN_N=9`, `MAX_N=32`) to a dedicated K-split (`<= 8` splits across whole stored blocks, `target_threads=20480` for `M < 65536`) + narrow `BN = 16` (`NT = 2` on Xe-HPG / `NT = 1` on Xe2) register-direct ESIMD DPAS kernel (`ggml_sycl_plain_gemm_esimd`) with direct `plain_esimd_pack_b` (no `tiles_dev` indirection) and deterministic 1D partial reduction. Raises `Muse-Glimmer` `M = 16` / `M = 32` default-flag throughput from `37.1 / 73.3` to **`60.4 / 96.6 t/s`** (`63.8 / 101.6` w/ `KSPLIT=8`, `UD-Q3_K_XL`), **`59.7 / 90.7 t/s`** (`62.8 / 94.8` w/ `KSPLIT=8`, `UD-IQ3_XXS`), and **`69.4 / 100.6 t/s`** (`NVFP4`, `2.10x` vs prior `PLAIN_ESIMD`).
5. **Hybrid QSA prefill/decode routing in `qwen4exp` (`06a0aba69b`)**:
   - Routes `qwen4exp` QSA prefill (`ubatch.n_tokens > 64`) to the dense `TOP_K_MASK` + oneDNN XMX FA path while keeping `kv_rows` on decode and small speculative draft/verify batches (`ubatch.n_tokens <= 8 * n_seqs_unq && <= 64`, overridable via `LLAMA_KV_ROWS_PREFILL=1`). Recovers full prefill speed at depth (`Swift-Qwen4 IQ2_S` `d4k pp512`: `308.2 -> 643.1 t/s`, `+108.7%`; `d16k pp512`: `222.6 -> 580.3 t/s`, `+160.7%`; `d32k pp512`: `480.5 t/s` vs prior timeout) while preserving the `+20-27%` `kv_rows` decode speedup.

---

## 2. Oracle & Unit Verification (`SYCL0`)

| Test Target | Filter / Env | Result |
| --- | --- | --- |
| `test-sycl-graph-update-guard` | default (`MAX_CACHED=16` + multi-shape LRU) | PASS (all cases) |
| `test-sycl-decode-fusions` | default | OK (0 failures) |
| `test-backend-ops` `FLASH_ATTN_EXT` | `-p 'kv_rows=1'` | **19/19 PASS** |
| `test-backend-ops` `FLASH_ATTN_EXT` | `-p 'kv_rows=0.*type_KV=q8_0'` (`FA_ONEDNN=0`, `MKL_FA=0`, TILE forced) | **6/6 PASS** |
| `test-backend-ops` `MUL_MAT` | `-p 'type_a=q4_K'` (`GGML_SYCL_DNNL_Q4K_U4=1`) | **159/159 PASS** |
| `test-backend-ops` `MUL_MAT` | `q3_K`, `iq3_xxs`, `iq3_s`, `nvfp4`, `q6_K`, `q8_0` (`PLAIN_ESIMD` + `Q4K_U4_MIN_M=5`) | **478/478 PASS** (637/637 total) |

---

## 3. Targeted Kernel A/B Benchmarks (Sole Tenancy, `xe` Driver)

### 3.1 Exact `Q4_K` `u4` oneDNN GEMM (`Mistral-7B Q4_K_M` & `Muse-Glimmer-1.5-30B UD-Q4_K_XL`, `r=3`)

| Model | Test | `GGML_SYCL_DNNL_Q4K_U4=0` | `GGML_SYCL_DNNL_Q4K_U4=1` | Delta |
| --- | --- | ---: | ---: | ---: |
| `Mistral-7B-Instruct-v0.3-Q4_K_M` | `pp512` | `1250.47 +/- 1.03 t/s` | **`1420.68 +/- 1.71 t/s`** | **`+13.6%`** |
| `Mistral-7B-Instruct-v0.3-Q4_K_M` | `pp2048` | `1289.48 +/- 2.37 t/s` | **`1477.46 +/- 0.82 t/s`** | **`+14.6%`** |
| `Mistral-7B-Instruct-v0.3-Q4_K_M` | `tg128` | `70.00 +/- 0.04 t/s` | `70.01 +/- 0.03 t/s` | `0.0%` |
| `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (100% `Q4_K`, `-ot token_embd=CPU`) | `pp512` | `457.69 +/- 0.26 t/s` | **`591.59 +/- 0.38 t/s`** | **`+29.3%`** |
| `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (100% `Q4_K`, `-ot token_embd=CPU`) | `pp2048` | `478.36 +/- 0.53 t/s` | **`624.55 +/- 1.02 t/s`** | **`+30.6%`** |
| `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (100% `Q4_K`, `-ot token_embd=CPU`) | `tg128` | `22.56 +/- 0.04 t/s` | `22.59 +/- 0.04 t/s` | `+0.1%` |

*(Isolated ceiling checks on A770: OpenVINO GPU `u4_g32` vs `FP16` MatMul `M=256, N=4096, K=4096`: `1.74x`; standalone oneDNN 3.13.2 `Q4_K` exact `u4` + `-GroupSum @ M^T`: `rel_l2 = 7.39e-4..8.63e-4`, `1.22x..1.70x` with unpack.)*

### 3.2 DG2 `Q4_K` `M=2..8` Cliff Fix, Speculation Recovery, & Multi-Shape Graph LRU Cache

`Muse-Glimmer-1.5-30B UD-Q4_K_XL` (`-ot token_embd.weight=CPU`, `llama-bench`, `r=3`):

| Batch Size | Before `b8162872f4` (`596e9ad70d`) | After `b8162872f4` (default flags) | Delta |
| --- | ---: | ---: | ---: |
| `pp1` | `21.92 t/s` | `21.92 +/- 0.03 t/s` | `0.0%` (`M=1` ESIMD kept) |
| `pp2` | `15.03 t/s` | **`23.62 +/- 0.02 t/s`** | **`+57.2%`** |
| `pp4` | `19.51 t/s` | **`34.43 +/- 0.11 t/s`** | **`+76.5%`** |
| `pp5` | `17.40 t/s` | **`24.03 +/- 0.01 t/s`** | **`+38.1%`** |
| `pp8` | `11.60 t/s` (`690 ms`) | **`38.30 +/- 0.02 t/s`** (`209 ms`) | **`+230.2%` (`3.30x`)** |
| `pp12` / `pp16` | `50.2 / 66.1 t/s` | `50.39 / 66.14 t/s` | `0.0%` |

`Ornith-1.5-35B-A3B` live `llama-server` edit speculation (default flags, `GGML_SYCL_GRAPH_MAX_CACHED=16`):

| Model & Speculation Mode | Prompt | `596e9ad70d` (before `b8162872f4`) | After `b8162872f4` (default flags) | Delta |
| --- | --- | ---: | ---: | ---: |
| `Ornith Q4K_DENSE` `nospec` | `edit` | `78.82 t/s` (`llama-bench`) | `78.03 t/s` (`llama-server`) | -- |
| `Ornith Q4K_DENSE` `ngram-mod` | `edit` | `71.60 t/s` (cliff regression) | **`97.39 t/s`** (`82/84 = 97.6%` acc) | **`+36.0%`** |
| `Ornith Q4K_DENSE` `draft-dflash` (official Q8_0) | `edit` | `63.51 t/s` (`71.00` w/ `MAX_CACHED=16`) | **`90.31 t/s`** (`120/126 = 95.2%` acc) | **`+42.2%`** |
| `Ornith Q4K_DENSE` `draft-dflash` (official Q8_0) | `novel` | `26.07` (`MAX_CACHED=1`) -> `31.52` (`=16`) | -- | `+20.9%` (LRU cache) |
| `Ornith Q6K_SENS_v2` `ngram-mod` | `edit` | -- | **`100.47 t/s`** (`82/84`, `nospec=74.64`) | **`+34.6%` vs nospec** |

`Muse-Glimmer-1.5-30B` non-`Q4_K` K-split `BN = 16` `PLAIN_ESIMD` (`M = 9..32`, `r = 3`, `xe` driver):

| Quant | Test | Baseline (`596e9ad70d`) | Old `PLAIN_ESIMD` (`BN=32, ks=1`) | K-split `BN=16` (default flags) | K-split `BN=16` (`KSPLIT=8` cold) | Default Gain vs Baseline / Old |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `UD-Q3_K_XL` | `pp16` | `31.61 t/s` (`506 ms`) | `37.08 t/s` (`431 ms`) | **`60.38 +/- 0.01 t/s`** (`265 ms`) | `63.77 +/- 0.08 t/s` (`251 ms`) | **`+91.0%` / `+62.8%`** |
| `UD-Q3_K_XL` | `pp32` | `62.44 t/s` | `73.26 t/s` | **`96.57 +/- 0.13 t/s`** | `101.58 +/- 0.11 t/s` | **`+54.7%` / `+31.8%`** |
| `UD-IQ3_XXS` | `pp16` | `27.80 t/s` (`576 ms`) | `37.08 t/s` (`431 ms`) | **`59.65 +/- 0.02 t/s`** (`268 ms`) | `62.83 +/- 0.03 t/s` (`255 ms`) | **`+114.6%` / `+60.9%`** |
| `UD-IQ3_XXS` | `pp32` | `54.98 t/s` | `73.27 t/s` | **`90.74 +/- 0.14 t/s`** | `94.82 +/- 0.06 t/s` | **`+65.0%` / `+23.8%`** |
| `NVFP4` (`-ot token_embd=CPU`) | `pp16` | -- | `33.08 t/s` (`484 ms`) | **`69.40 +/- 0.05 t/s`** (`231 ms`) | `69.07 +/- 0.57 t/s` (`232 ms`) | **`-- / +109.8%`** |
| `NVFP4` (`-ot token_embd=CPU`) | `pp32` | -- | `64.80 t/s` | **`100.55 +/- 0.02 t/s`** | `100.15 +/- 0.61 t/s` | **`-- / +55.2%`** |

*(Crossover checks: `MMVQ` stays faster for `M = 2..8` (`Q3_K_XL` `pp2/4/8 = 25.85/32.97/44.54`, `IQ3_XXS` `26.35/34.58/45.17`) and `row_gemm_q4k_u4` stays faster for `Q4_K` (`38.30/66.14` vs `30.82/59.23`), confirming `MIN_N = 9` and `Q4K = 0` defaults. On live `llama-server` `draft-dflash2` (`n-max 15`, 320 tokens, `reasoning-budget 128`), K-split lifted `UD-Q3_K_XL` edit from `14.26` to **`19.20 t/s`** (`+34.6%`, `53.3%` acc, slightly above `18.79 t/s` nospec) and `UD-IQ3_XXS` edit from `7.90` to **`15.11 t/s`** (`+91.3%`, `40.3%` acc), while novel-code `dflash2` remained `8.61-8.74 t/s` (`19-20%` acc + ~220 ms 2.8B draft overhead). `ngram-mod` remains the recommended zero-VRAM drafter for `Muse-Glimmer` (`23.36 t/s` on `UD-Q3_K_XL` and `25.78-31.77 t/s` on `UD-Q4_K_XL` edits with zero novel regression).)*

### 3.3 `Swift-Qwen4-35B-A3B` (`qwen4exp`, QSA `kv_rows` + Hybrid Prefill `06a0aba69b`, matched `-b 512 -ub 256 -fitt 1024 -fitc 4096 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -r 3`)

| Quant (Size) | Test | Baseline (`ec7fb83465`, no `kv_rows`) | PR v2 (`361848f5af`, `kv_rows` prefill+decode) | PR v3 (`06a0aba69b`, hybrid QSA default) | v3 vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| `IQ2_S` (23.78 GiB) | `pp512 @ d0` | `575.36 +/- 3.43` | `521.88 +/- 1.95` | `565.67 +/- 2.07` | `-1.7%` |
| `IQ2_S` (23.78 GiB) | `tg128 @ d0` | `48.92 +/- 0.03` | `48.21 +/- 0.20` | `48.33 +/- 0.19` | `-1.2%` |
| `IQ2_S` (23.78 GiB) | `pp512 @ d4096` | `560.39 +/- 13.49` | `308.21 +/- 0.35` | **`643.09 +/- 1.13`** (`+108.7%` vs v2) | **`+14.8%`** |
| `IQ2_S` (23.78 GiB) | `tg128 @ d4096` | `35.39 +/- 8.29` | `44.99 +/- 0.17` | **`44.95 +/- 0.12`** | **`+27.0%`** |
| `IQ2_S` (23.78 GiB) | `pp512 @ d16384` | `567.23 +/- 7.60` | `222.55 +/- 0.48` | **`580.27 +/- 0.09`** (`+160.7%` vs v2) | **`+2.3%`** |
| `IQ2_S` (23.78 GiB) | `tg128 @ d16384` | `36.94 +/- 1.88` | `44.46 +/- 0.15` | **`44.42 +/- 0.12`** | **`+20.2%`** |
| `IQ2_S` (23.78 GiB) | `pp512 @ d32768` | -- | timed out (`>120s`) | **`480.46 +/- 0.39`** | fixed |
| `IQ2_S` (23.78 GiB) | `tg128 @ d32768` | -- | -- | **`43.31 +/- 0.13`** | -- |
| `IQ3_XXS` (26.75 GiB) | `pp512 @ d0` | `511.30 +/- 14.26` | **`523.09 +/- 4.14`** | -- | `+2.3%` |
| `IQ3_XXS` (26.75 GiB) | `tg128 @ d0` | `22.34 +/- 10.25` | **`42.91 +/- 0.17`** | -- | `+92.1%` |
| `Q4_K_M` (32.76 GiB) | `pp512 @ d0` | `513.31 +/- 7.69` | `476.19 +/- 6.99` | -- | `-7.2%` |
| `Q4_K_M` (32.76 GiB) | `tg128 @ d0` | `37.47 +/- 0.16` | `37.10 +/- 0.12` | -- | `-1.0%` |

*(Note: on `Swift-Qwen4 IQ2_S` with `mtp-Swift-Qwen4-35B-A3B-Q8_0.gguf` (`--spec-type draft-mtp --spec-draft-n-max 3`), live `llama-server` reached **`61.82 t/s`** at `93.5%` acceptance on code edits and `43.49 t/s` at `55.4%` acceptance on novel code.)*

### 3.4 SYCL vs OpenVINO (`2027.0.0`) vs True `ggml-cpu` (`-ngl 0 -nopo 1`, 6 Zen 4 Cores `6-11`)

Explicit `-nopo 1` (`--no-op-offload 1`) is required to measure pure `ggml-cpu` prefill when built with SYCL (without `-nopo 1`, SYCL offloads `M >= 32` ops to the A770).

| Model | SYCL `GPU` (`pp512 / tg128`) | OpenVINO `GPU.0` (`pp512 / tg128`) | True `ggml-cpu` (`-ngl 0 -nopo 1`) | OpenVINO `CPU` (`INFERENCE_NUM_THREADS=6`) |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B-Q8_0` | `5762.5 / 140.48` | **`11026.9`** / `77.74` | `275.97` / **`29.02`** | **`709.83`** / `18.42` |
| `Llama-3.1-8B Q4_K_M` | `2272.3 / 71.17` | **`4009.9`** / `41.27` | **`155.18 / 11.68`** | `135.81 / 7.18` |
| `Mistral-7B-v0.1 Q4_K_M` | `2278.7 / 75.46` | **`4062.6`** / `42.45` | -- | -- |
| `Muse-Glimmer 30B UD-Q4_K_XL` | **`591.6 / 22.59`** | `71.52 +/- 28.52` (VRAM spill, timeout) | -- | -- |
| `Ornith 35B Q4K_DENSE` | **`952.2 / 78.82`** | crash (`GatherMatmul Prefill stage is not available`) | -- | -- |

*(Summary: OpenVINO `GPU.0` leads `<= 8B` prefill by `1.76-1.91x`, while SYCL leads decode by `1.72-1.81x` and is the only working A770 GPU backend for 30B-95B MoE/dense models. On CPU sidecar models, OpenVINO `CPU` wins `Q8_0` prefill `2.57x` (`709.8 vs 276.0 t/s`), while `ggml-cpu` wins `Q8_0` decode `1.58x` and wins `Q4_K_M` on both prefill and decode.)*

---

## 4. Full Model Throughput & Speculation Survey (AOT PR Build, `xe` Driver)

| Model & Quant | Size (Disk) | Placement | `pp512` (t/s) | `tg128 @ d0` (t/s) | `tg128 @ depth` (t/s) | Speculative Decode Result (`llama-server`) |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `Ornith-1.5-35B-A3B Q3K_EXPS_Q4K_DENSE` | 15.04 GiB | All-VRAM (`-ngl 99`) | `952.18` (`pp2048: 972.55`) | **`78.82`** | `63.73 @ d16k` | **`ngram-mod`: `97.39 edit (97.6% acc)` / `77.8 novel`; `DFlash-Q8`: `90.31 edit (95.2%)`** |
| `Ornith-1.5-35B-A3B Q3K_EXPS_Q6K_SENS_v2` | 15.57 GiB | All-VRAM (`-ngl 99`) | `910.41` (`pp2048: 928.06`) | `75.74` | `61.74 @ d16k` | **`ngram-mod`: `100.47 edit (97.6% acc)`** |
| `Swift-Qwen4-35B-A3B IQ2_S` | 23.78 GiB | `--fit` (lazy PLE) | `521.88` (`672.42` ub512) | `48.21` | **`44.46 @ d16k`** | **`MTP Q8_0`: `61.82 edit (93.5% acc)` / `43.49 novel`** |
| `NemoChonk-Nano-95B-A7B UD-IQ2_XXS` | 24.90 GiB | `--fit` (`moe-cache off`) | `342.45` (`227.21` cache auto) | `29.66` (`19.81` cache auto) | -- | `MTP Q8_0` (3.3 GiB): `16.70 edit (47.5%) / 15.03 novel (39.8%)` (slower) |
| `NemoChonk-Nano-95B-A7B UD-IQ3_XXS` | 38.54 GiB | `--fit` (`moe-cache off`) | `213.89` | `23.90` | -- | -- |
| `NemoChonk-Nano-95B-A7B UD-Q2_K_XL` | 35.68 GiB | `--fit` (`moe-cache off`) | `111.32` | `18.45` | -- | -- |
| `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (INT4 QAT) | 14.60 GiB | All-VRAM (`-ot token_embd=CPU`) | **`591.59`** (`608.9 @ d4k`) | **`22.59`** | **`21.21 @ d4k`** | **`ngram-mod`: `31.77 edit (+41.8%, 100%)` / `22.47 novel`** |
| `Muse-Glimmer-1.5-30B UD-IQ4_XS` | 14.59 GiB | All-VRAM (`-ot token_embd=CPU`) | `510.10` (`580.3 @ d4k`) | `21.18` | `20.01 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B NVFP4` | 15.22 GiB | All-VRAM (`-ot token_embd=CPU`) | `206.98` (`208.5 @ d4k`) | `19.22` | `18.30 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B UD-Q3_K_XL` | 13.13 GiB | All-VRAM (`-ngl 99`) | `346.88` (`530.6 @ d4k`) | `18.95` | `18.01 @ d4k` | `ngram-mod`: `25.68 edit (+36.7%)`; `dflash2 Q4_K_M`: `14.26 edit (n15)` |
| `Muse-Glimmer-1.5-30B UD-IQ3_XXS` | 12.21 GiB | All-VRAM (`-ngl 99`) | `312.31` (`475.9 @ d4k`) | `18.41` | `17.54 @ d4k` | `DFlash Q8_0`: `16.98 edit / 8.12 novel`; `dflash2 Q4_K_M`: `7.90 edit` |
| `Muse-Glimmer-1.5-30B UD-IQ3_M` | 12.42 GiB | All-VRAM (`-ngl 99`) | `313.96` (`514.1 @ d4k`) | `18.31` | `17.44 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B UD-Q2_K_XL` | 11.57 GiB | All-VRAM (`-ngl 99`) | `276.34` (`459.4 @ d4k`) | `17.51` | `16.71 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B UD-IQ2_XS` | 10.71 GiB | All-VRAM (`-ngl 99`) | `277.88` (`403.0 @ d4k`) | `17.50` | `16.69 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B UD-IQ2_M` | 11.40 GiB | All-VRAM (`-ngl 99`) | `272.54` (`471.0 @ d4k`) | `17.40` | `16.62 @ d4k` | -- |
| `Muse-Glimmer-1.5-30B UD-IQ2_XXS` | 9.99 GiB | All-VRAM (`-ngl 99`) | `262.60` (`375.8 @ d4k`) | `16.94` | `16.18 @ d4k` | -- |
| `Nanbeige4.3-33B IQ3_XXS` | 13.49 GiB | All-VRAM (`-ngl 99`) | `223.74` (`382.02 @ d4k`) | `14.91` | `13.60 @ d4k` | -- |

*(Note on `NemoChonk-Nano` baseline: the initial `origin/master` run recorded `49.97 / 17.22 t/s` during concurrent QLC SSD saturation; clean sole-tenancy throughput on `UD-IQ2_XXS` is `342.45 / 29.66 t/s`, as `NemoChonk-Nano` does not use `kv_rows` or `Q4_K` dense GEMMs.)*

---

## 5. Matched Accuracy Leaderboard (`N=50` Strict Tool Calls + `N=100` Hidden-Assert C++17 Coding)

All coding runs used the PR `#183` visible/hidden assert split (`--split-mode hidden`, `--max-tokens 2048`, `bwrap` sandbox). To eliminate the thinking-on vs thinking-off confound, `Ornith Q4K_DENSE`, `Swift-Qwen4 IQ2_S`, and `Swift-Qwen4 IQ3_XXS` were evaluated in matched single-shot thinking-on mode (`arm6_v2_think_single`, `--reasoning-format auto --reasoning-budget 512`) alongside `Muse-Glimmer-1.5` and `NemoChonk-Nano` (`effort=low, b=512`).

### 5.1 Matched Single-Shot Thinking-On (`b=512`, `max-tokens=2048`)

| Model & Arm | Reasoning Mode | Tools (`N=50`) | Coding Solved (`N=100`, Hidden) | 95% Wilson CI | Avg t/s | Wall (s/task) | Pred Tok / Solved | Trunc (`>=2040`) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`Muse-Glimmer-1.5-30B UD-IQ3_XXS` (`arm1`)** | `effort=low, b=512` | **`50/50` (100.0%)** | **`89/100` (89.0%)** | `[81.4%, 93.7%]` | `18.2` | `44.7` | **`888`** | `1` |
| **`Muse-Glimmer-1.5-30B UD-Q4_K_XL` (`arm1`)** | `effort=low, b=512` | `49/50` (98.0%) | **`86/100` (86.0%)** | `[77.9%, 91.5%]` | `22.3` | `36.6` | `918` | `1` |
| **`NemoChonk-Nano-95B-A7B UD-IQ2_XXS` (`arm1`)** | `effort=low, b=512` | `49/50` (98.0%) | **`75/100` (75.0%)** | `[65.7%, 82.5%]` | `29.7` | `35.4` | `1,343` | `0` |
| **`Swift-Qwen4-35B-A3B IQ3_XXS` (`arm6`)** | `think, b=512` | -- | **`51/100` (51.0%)** | `[41.3%, 60.6%]` | `44.3` | `27.9` | `2,325` | `5` |
| `Swift-Qwen4-35B-A3B IQ2_S` (`arm6`) | `think, b=512` | `50/50` (100.0%) | `45/100` (45.0%) | `[35.6%, 54.8%]` | `46.0` | `27.9` | `2,744` | `6` |
| `Ornith-1.5-35B-A3B Q4K_DENSE` (`arm6`) | `think, b=512` | `49/50` (98.0%) | `34/100` (34.0%) | `[25.5%, 43.7%]` | **`74.7`** | **`15.6`** | `3,296` | `5` |

### 5.2 Non-Thinking Single-Shot (`arm1`) and Adaptive Repair (`arm5`)

| Model & Arm | Reasoning Mode | Tools (`N=50`) | Coding Solved (`N=100`, Hidden) | 95% Wilson CI | Avg t/s | Wall (s/task) | Pred Tok / Solved | Trunc (`>=2040`) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `Swift-Qwen4-35B-A3B IQ2_S` (`arm5` adaptive) | `off -> b=512 repair` | `50/50` (100.0%) | `72/100` (72.0%) | `[62.5%, 79.9%]` | `41.7` | `48.2` | `2,788` | `34` |
| `Ornith-1.5-35B-A3B Q4K_DENSE` (`arm5` adaptive) | `off -> b=512 repair` | `49/50` (98.0%) | `60/100` (60.0%) | `[50.2%, 69.1%]` | `~70` | `36.0` | `4,212` | `39` |
| `Ornith-1.5-35B-A3B Q6K_SENS_v2` (`arm5`, PR `#183`) | `off -> b=512 repair` | `50/50` (100.0%) | `56/100` (56.0%) | `[46.2%, 65.3%]` | `~66` | -- | -- | -- |
| `Swift-Qwen4-35B-A3B IQ2_S` (`arm1`) | `enable_thinking=false` | `50/50` (100.0%) | `52/100` (52.0%) | `[42.3%, 61.5%]` | `46.4` | `19.9` | `1,642` | `11` |
| `Ornith-1.5-35B-A3B Q4K_DENSE` (`arm1`) | `enable_thinking=false` | `49/50` (98.0%) | `34/100` (34.0%) | `[25.5%, 43.7%]` | `77.0` | **`8.6`** | `1,765` | `2` |
| `Nanbeige4.3-33B IQ3_XXS` (`arm1`) | `enable_thinking=false` | `49/50` (98.0%) | `32/100` (32.0%) | `[23.7%, 41.7%]` | `14.8` | `48.5` | `2,175` | `3` |
| `Ornith-1.5-35B-A3B Q6K_SENS_v2` (`arm1`, PR `#183`) | `enable_thinking=false` | `50/50` (100.0%) | `27/100` (27.0%) | `[19.3%, 36.4%]` | `~75.7` | -- | -- | -- |

### 5.3 Exact Paired McNemar Tests (`N=100`)

- **`Muse-Glimmer` vs MoE under matched `b=512` thinking**: `UD-IQ3_XXS` (`89`) vs `Swift IQ3_XXS` (`51`): `43 vs 5`, `p = 1.37e-08`; `UD-Q4_K_XL` (`86`) vs `Swift IQ3_XXS` (`51`): `40 vs 5`, `p = 7.88e-08`; `UD-Q4_K_XL` (`86`) vs `Ornith Q4K_DENSE` (`34`): `53 vs 1`, `p = 6.11e-15`.
- **`NemoChonk-Nano` vs smaller MoEs (matched `b=512`)**: `75` vs `Swift IQ3_XXS` (`51`): `35 vs 11`, `p = 5.36e-04`; vs `Ornith` (`34`): `45 vs 4`, `p = 8.23e-10`.
- **Thinking-on vs thinking-off alone**: `Ornith Q4K_DENSE` `34` vs `34` (`17 vs 17`, `p = 1.000`); `Swift IQ2_S` `45` vs `52` (`14 vs 21`, `p = 0.311`). Thinking alone (`b=512`) does not improve single-shot pass rate on Ornith or Swift.
- **Adaptive `llama-fission` repair gain is genuine (not a thinking confound)**: `Ornith arm5` (`60`) vs `Ornith think512` (`34`): `32 vs 6`, `p = 2.43e-05`; `Swift IQ2_S arm5` (`72`) vs `Swift IQ2_S think512` (`45`): `34 vs 7`, `p = 2.53e-05`.
- **`Swift IQ3_XXS` vs `Swift IQ2_S` (matched `b=512`)**: `51` vs `45` (`21 vs 15`, `p = 0.405`; directional `+6 pp` at `44.3 vs 46.0 t/s`, not yet significant at `N=100`).

---

## 6. Key Recommendations for Arc A770 16 GiB

1. **Peak Coding Accuracy & Best Overall Coding Daily Driver (All-VRAM)**: **`Muse-Glimmer-1.5-30B`** (`unsloth/Muse-Glimmer-1.5-30B-GGUF`) beats every tested MoE under matched thinking (`+35 to +55 pp` single-shot, `p <= 7.88e-08`), and even its single-shot `UD-Q4_K_XL` (`86%` in `36.6 s/task`) beats `Swift-Qwen4`'s adaptive `arm5` (`72%` in `48.2 s/task`) on both accuracy and wall time:
   - **`UD-Q4_K_XL`** (Meta INT4 QAT, `14.60 GiB`, `-ngl 99 -ot token_embd.weight=CPU --spec-type ngram-mod`): **`86/100`** single-shot hidden-assert C++17, `49/50` tools, fastest all-VRAM quant (`22.6 t/s` novel, `31.8 t/s` code edits with `ngram-mod`, `591.6 / 624.6 t/s` prefill via PR `#184` `Q4_K u4`).
   - **`UD-IQ3_XXS`** (`12.21 GiB`, `-ngl 99`): **`89/100`** single-shot (`exact McNemar p = 0.5811` vs `UD-Q4_K_XL`, statistically tied), `50/50` tools, `888 tok/solved`, `18.4 t/s`, frees `2.4 GiB` extra VRAM (enough to load `mmproj-Q4_K_M` `1.6 GiB` for multimodal vision/video all-VRAM on A770).
2. **Runner-Up Single-Shot Accuracy (Larger MoE)**: **`NemoChonk-Nano-95B-A7B UD-IQ2_XXS`** (`75/100` single-shot in `35.4 s/task`, `29.7 t/s`, `--fit --moe-cache off`), significantly ahead of 35B MoEs (`p = 5.36e-04`).
3. **Long-Context Interactive MoE**: **`Swift-Qwen4-35B-A3B`** (`IQ2_S` `48.3 t/s` d0 / `44.4 t/s` d16k / `43.3 t/s` d32k, `580-643 t/s` prefill via hybrid QSA, `61.8 t/s` on edits with `MTP Q8_0`; `52/100` no-think / `72/100` adaptive `arm5`; `IQ3_XXS` scores `51/100` at `b=512` and `42.9 t/s`).
4. **Peak Interactive Burst Throughput**: **`Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE`** (`15.04 GiB`, `78.8 t/s` d0, `63.7 t/s` d16k, **`97.4 t/s`** `ngram-mod` edit, **`90.3 t/s`** `DFlash-Q8` edit, `34/100` single-shot / `60/100` adaptive) or **`Q6K_SENS_v2`** (`75.7 t/s` d0, **`100.5 t/s`** `ngram-mod` edit, stronger KLD on held-out corpora).
5. **AOT Build Flag**: On IGC 2.43.9 / oneAPI 2026.2, pass `-DGGML_SYCL_DEVICE_ARCH=acm-g10 -DGGML_SYCL_XMX_GATHER=ON` explicitly so AOT builds retain full XMX gather MoE prefill speed (`952-973 t/s` vs `374 t/s` under `AUTO`).
