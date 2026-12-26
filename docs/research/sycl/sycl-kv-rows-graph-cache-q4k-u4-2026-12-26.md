# SYCL QSA `kv_rows`, Multi-Shape Graph LRU Cache, Exact `Q4_K` u4 oneDNN GEMM, and Arc A770 Model Campaign (2026-12-26)

## Environment & Provenance

- **Host GPU**: Intel Arc A770 16 GiB (`0000:03:00.0`, DG2 / `acm-g10`, Xe-HPG), `16,288 MiB` usable VRAM (`16,268 MiB` free at idle).
- **Host CPU**: AMD Ryzen 9 7900X3D (`taskset -c 0-5 -t 6` for all timed runs).
- **Kernel driver**: `xe` (`basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"`).
- **Software stack**: Intel oneAPI 2026.2 (`icx`/`icpx`), IGC 2.43.9, level-zero-loader 1.34.0, oneDNN 3.13.2.
- **Baseline**: `origin/master` (`ec7fb83465`, JIT build with `GGML_SYCL_XMX_GATHER=AUTO`).
- **Candidate**: `feat/sycl-kv-rows-graph-cache` (`361848f5af`, `acm-g10` AOT build with `-DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=acm-g10 -DGGML_SYCL_XMX_GATHER=ON`).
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
   - Implements exact `w = s_g * q - m_g` (`G=32` sub-blocks) for `GGML_TYPE_Q4_K` prefill (`M >= 32`): unpacks nibbles + row-major `f16` scales/mins, computes `-GroupSum_32(X) @ M^T` via `f16` oneDNN GEMM, and accumulates `X @ (S * Q)^T` via oneDNN `dt::u4` matmul with `append_sum(1.0f)`. Controlled by `GGML_SYCL_DNNL_Q4K_U4` (default `1`).

---

## 2. Oracle & Unit Verification (`SYCL0`)

| Test Target | Filter / Env | Result |
| --- | --- | --- |
| `test-sycl-graph-update-guard` | default (`MAX_CACHED=16` + multi-shape LRU) | PASS (all cases) |
| `test-sycl-decode-fusions` | default | OK (0 failures) |
| `test-backend-ops` `FLASH_ATTN_EXT` | `-p 'kv_rows=1'` | **19/19 PASS** |
| `test-backend-ops` `FLASH_ATTN_EXT` | `-p 'kv_rows=0.*type_KV=q8_0'` (`FA_ONEDNN=0`, `MKL_FA=0`, TILE forced) | **6/6 PASS** |
| `test-backend-ops` `MUL_MAT` | `-p 'type_a=q4_K'` (`GGML_SYCL_DNNL_Q4K_U4=1`) | **159/159 PASS** |

---

## 3. Targeted Kernel A/B Benchmarks (Sole Tenancy, `xe` Driver)

### 3.1 Exact `Q4_K` `u4` oneDNN GEMM (`Mistral-7B-Instruct-v0.3-Q4_K_M`, `r=3`)

| Test | `GGML_SYCL_DNNL_Q4K_U4=0` | `GGML_SYCL_DNNL_Q4K_U4=1` | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | `1250.47 +/- 1.03 t/s` | **`1420.68 +/- 1.71 t/s`** | **`+13.6%`** |
| `pp2048` | `1289.48 +/- 2.37 t/s` | **`1477.46 +/- 0.82 t/s`** | **`+14.6%`** |
| `tg128` | `70.00 +/- 0.04 t/s` | `70.01 +/- 0.03 t/s` | `0.0%` |

*(Isolated ceiling checks on A770: OpenVINO GPU `u4_g32` vs `FP16` MatMul `M=256, N=4096, K=4096`: `1.74x`; standalone oneDNN 3.13.2 `Q4_K` exact `u4` + `-GroupSum @ M^T`: `rel_l2 = 7.39e-4..8.63e-4`, `1.22x..1.70x` with unpack.)*

### 3.2 Multi-Shape SYCL Graph LRU Cache (`Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE`, `llama-server`)

| Speculation Mode | Prompt | `MAX_CACHED=1` | `MAX_CACHED=16` | Delta |
| --- | --- | ---: | ---: | ---: |
| `draft-dflash` (official Q8_0) | `novel` | `26.07 t/s` | **`31.52 t/s`** | **`+20.9%`** |
| `draft-dflash` (official Q8_0) | `edit` | `63.47 t/s` | `63.51 t/s` | `+0.1%` |
| `ngram-mod` | `edit` | `70.92 t/s` | **`71.60 t/s`** | `+1.0%` |
| `ngram-mod` | `novel` | -- | `77.82 t/s` | -- |

### 3.3 `Swift-Qwen4-35B-A3B` (`qwen4exp`, QSA `kv_rows`, matched `-b 512 -ub 256 -fitt 1024 -fitc 4096 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -r 3`)

| Quant (Size) | Test | Baseline (`ec7fb83465`, no `kv_rows`) | PR v1 (`977c9b1ce2`, pool gather) | PR v2 (`361848f5af`, zero-copy TILE) | v2 vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| `IQ2_S` (23.78 GiB) | `pp512` | `575.36 +/- 3.43` | `583.07 +/- 1.80` | `521.88 +/- 1.95` (`672.42` w/ default `-b 2048 -ub 512`) | `-9.3%` (`+16.9%` default ub) |
| `IQ2_S` (23.78 GiB) | `tg128` | `48.92 +/- 0.03` | `48.19 +/- 0.14` | `48.21 +/- 0.20` | `-1.5%` |
| `IQ2_S` (23.78 GiB) | `pp512 @ d4096` | `560.39 +/- 13.49` | `178.55 +/- 0.72` | `308.21 +/- 0.35` (`+72.6%` vs v1) | `-45.0%` (SIMT TILE vs dense XMX) |
| `IQ2_S` (23.78 GiB) | `tg128 @ d4096` | `35.39 +/- 8.29` | `44.16 +/- 0.16` | **`44.99 +/- 0.17`** | **`+27.1%`** |
| `IQ2_S` (23.78 GiB) | `pp512 @ d16384` | `567.23 +/- 7.60` | `128.12 +/- 0.65` | `222.55 +/- 0.48` (`+73.7%` vs v1) | `-60.8%` (SIMT TILE vs dense XMX) |
| `IQ2_S` (23.78 GiB) | `tg128 @ d16384` | `36.94 +/- 1.88` | `44.46 +/- 0.14` | **`44.46 +/- 0.15`** | **`+20.4%`** |
| `IQ3_XXS` (26.75 GiB) | `pp512` | `511.30 +/- 14.26` | `432.87 +/- 2.49` | **`523.09 +/- 4.14`** (`+20.8%` vs v1) | **`+2.3%`** |
| `IQ3_XXS` (26.75 GiB) | `tg128` | `22.34 +/- 10.25` | `41.19 +/- 0.17` | **`42.91 +/- 0.17`** | **`+92.1%`** |
| `Q4_K_M` (32.76 GiB) | `pp512` | `513.31 +/- 7.69` | `398.06 +/- 8.59` | `476.19 +/- 6.99` (`+19.6%` vs v1) | `-7.2%` |
| `Q4_K_M` (32.76 GiB) | `tg128` | `37.47 +/- 0.16` | `35.92 +/- 0.10` | `37.10 +/- 0.12` | `-1.0%` |

*(Note: on `Swift-Qwen4 IQ2_S` with `mtp-Swift-Qwen4-35B-A3B-Q8_0.gguf` (`--spec-type draft-mtp --spec-draft-n-max 3`), live `llama-server` reached **`61.82 t/s`** at `93.5%` acceptance on code edits and `43.49 t/s` at `55.4%` acceptance on novel code.)*

---

## 4. Full Model Throughput & Speculation Survey (AOT PR Build, `xe` Driver)

| Model & Quant | Size (Disk) | Placement | `pp512` (t/s) | `tg128 @ d0` (t/s) | `tg128 @ depth` (t/s) | Speculative Decode Result (`llama-server`) |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `Ornith-1.5-35B-A3B Q3K_EXPS_Q4K_DENSE` | 15.04 GiB | All-VRAM (`-ngl 99`) | `952.18` (`pp2048: 972.55`) | **`78.82`** | `63.73 @ d16k` | `ngram-mod`: `71.6 edit / 77.8 novel`; `DFlash`: `63.5 edit / 31.5 novel` |
| `Ornith-1.5-35B-A3B Q3K_EXPS_Q6K_SENS_v2` | 15.57 GiB | All-VRAM (`-ngl 99`) | `910.41` (`pp2048: 928.06`) | `75.74` | `61.74 @ d16k` | (PR `#183` baseline) |
| `Swift-Qwen4-35B-A3B IQ2_S` | 23.78 GiB | `--fit` (lazy PLE) | `521.88` (`672.42` ub512) | `48.21` | **`44.46 @ d16k`** | **`MTP Q8_0`: `61.82 edit (93.5% acc)` / `43.49 novel`** |
| `NemoChonk-Nano-95B-A7B UD-IQ2_XXS` | 24.90 GiB | `--fit` (`moe-cache off`) | `342.45` (`227.21` cache auto) | `29.66` (`19.81` cache auto) | -- | `MTP Q8_0` (3.3 GiB): `16.70 edit (47.5%) / 15.03 novel (39.8%)` (slower) |
| `NemoChonk-Nano-95B-A7B UD-IQ3_XXS` | 38.54 GiB | `--fit` (`moe-cache off`) | `213.89` | `23.90` | -- | -- |
| `NemoChonk-Nano-95B-A7B UD-Q2_K_XL` | 35.68 GiB | `--fit` (`moe-cache off`) | `111.32` | `18.45` | -- | -- |
| `Muse-Glimmer-1.5-30B UD-IQ3_XXS` | 12.21 GiB | All-VRAM (`-ngl 99`) | `319.63` (`476.65 @ d4k`) | `18.39` | `17.52 @ d4k` | `DFlash Q8_0` (2.8 GiB): `16.98 edit (97.7%) / 8.12 novel (37.4%)` (slower) |
| `Nanbeige4.3-33B IQ3_XXS` | 13.49 GiB | All-VRAM (`-ngl 99`) | `223.74` (`382.02 @ d4k`) | `14.91` | `13.60 @ d4k` | -- |

*(Note on `NemoChonk-Nano` baseline: the initial `origin/master` run recorded `49.97 / 17.22 t/s` during concurrent QLC SSD saturation; clean sole-tenancy throughput on `UD-IQ2_XXS` is `342.45 / 29.66 t/s`, as `NemoChonk-Nano` does not use `kv_rows` or `Q4_K` dense GEMMs.)*

---

## 5. Matched Accuracy Leaderboard (`N=50` Strict Tool Calls + `N=100` Hidden-Assert C++17 Coding)

All coding runs used the PR `#183` visible/hidden assert split (`--split-mode hidden`, `--max-tokens 2048`, `bwrap` sandbox). Models with native `enable_thinking=false` ran non-thinking on single-shot (`arm1`); always-thinking models (`NemoChonk-Nano` `[THINK]`, `Muse-Glimmer-1.5` Harmony `to=self`) ran with `--reasoning-format auto --reasoning-budget 512 --chat-template-kwargs '{"reasoning_effort":"low"}'`.

| Model & Arm | Reasoning Mode | Tools (`N=50`) | Coding Solved (`N=100`, Hidden) | 95% Wilson CI | Visible / Hidden | Avg t/s | Wall (s/task) | Pred Tok / Solved |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`Muse-Glimmer-1.5-30B UD-IQ3_XXS` (`arm1`)** | `effort=low, b=512` | **`50/50` (100.0%)** | **`89/100` (89.0%)** | `[81.4%, 93.7%]` | `92 / 89` | `18.2` | `44.7` | **`888`** |
| **`NemoChonk-Nano-95B-A7B UD-IQ2_XXS` (`arm1`)** | `effort=low, b=512` | `49/50` (98.0%) | **`75/100` (75.0%)** | `[65.7%, 82.5%]` | `80 / 76` | `29.7` | `35.4` | `1,343` |
| **`Swift-Qwen4-35B-A3B IQ2_S` (`arm5` adaptive)** | `off -> b=512 repair` | **`50/50` (100.0%)** | **`72/100` (72.0%)** | `[62.5%, 79.9%]` | `88 / 72` | `41.7` | `48.2` | `2,788` |
| `Ornith-1.5-35B-A3B Q4K_DENSE` (`arm5` adaptive) | `off -> b=512 repair` | `49/50` (98.0%) | `60/100` (60.0%) | `[50.2%, 69.1%]` | `79 / 60` | `~70` | `36.0` | `4,212` |
| `Ornith-1.5-35B-A3B Q6K_SENS_v2` (`arm5` adaptive, PR `#183`) | `off -> b=512 repair` | `50/50` (100.0%) | `56/100` (56.0%) | `[46.2%, 65.3%]` | -- | `~66` | -- | -- |
| **`Swift-Qwen4-35B-A3B IQ2_S` (`arm1`)** | `enable_thinking=false` | **`50/50` (100.0%)** | **`52/100` (52.0%)** | `[42.3%, 61.5%]` | `61 / 54` | `46.4` | `19.9` | `1,642` |
| **`Ornith-1.5-35B-A3B Q4K_DENSE` (`arm1`)** | `enable_thinking=false` | `49/50` (98.0%) | `34/100` (34.0%) | `[25.5%, 43.7%]` | `45 / 35` | `~78.8` | **`8.6`** | `1,765` |
| `Nanbeige4.3-33B IQ3_XXS` (`arm1`) | `enable_thinking=false` | `49/50` (98.0%) | `32/100` (32.0%) | `[23.7%, 41.7%]` | `47 / 36` | `14.8` | `48.5` | `2,175` |
| `Ornith-1.5-35B-A3B Q6K_SENS_v2` (`arm1`, PR `#183`) | `enable_thinking=false` | `50/50` (100.0%) | `27/100` (27.0%) | `[19.3%, 36.4%]` | -- | `~75.7` | -- | -- |

---

## 6. Key Recommendations for Arc A770 16 GiB

1. **Peak Coding Accuracy (All-VRAM)**: **`Muse-Glimmer-1.5-30B-UD-IQ3_XXS`** (`12.21 GiB`, `89/100` single-shot hidden-assert C++17, `50/50` tools, `888 tok/solved`, `18.4 t/s`, ~3.8 GiB VRAM headroom for KV cache). Do not pair with its 2.8 GiB Q8_0 DFlash drafter on 16 GiB VRAM.
2. **Best Speed + Accuracy Balance (Long-Context & Edits)**: **`Swift-Qwen4-35B-A3B-IQ2_S`** (`52/100` non-thinking single-shot, `72/100` adaptive `llama-fission`, `50/50` tools, `48.2 t/s` at d0, `44.5 t/s` at d16k via QSA `kv_rows`, and `61.8 t/s` on edits with `MTP Q8_0`).
3. **Peak Interactive Decode Speed**: **`Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE`** (`15.04 GiB`, `78.8 t/s` d0, `63.7 t/s` d16k, `34/100` single-shot / `60/100` adaptive -- beats `Q6K_SENS_v2` on both speed and task pass rate while freeing `530 MiB` VRAM).
4. **AOT Build Flag**: On IGC 2.43.9 / oneAPI 2026.2, pass `-DGGML_SYCL_DEVICE_ARCH=acm-g10 -DGGML_SYCL_XMX_GATHER=ON` explicitly so AOT builds retain full XMX gather MoE prefill speed (`952-973 t/s` vs `374 t/s` under `AUTO`).
