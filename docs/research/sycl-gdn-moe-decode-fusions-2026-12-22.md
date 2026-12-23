# SYCL GDN and MoE Decode Fusions on Arc A770 (2026-12-22)

## Summary

Porting upstream CUDA `#33868` GDN decode fusions (`ssm_conv_state` + `gdn_prologue`) to `ggml-sycl` and fusing the ESIMD MoE down-projection with the expert weighted reduction (`{MUL_MAT_ID, MUL, PERMUTE, CONT, SUM_ROWS}`) raises single-token decode on `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf` (Arc A770 16 GiB, `xe` kernel driver, sole tenancy) from **68.33 +/- 0.08 t/s** to **76.61 +/- 0.05 t/s** (**+12.1%** at `d0`, **+8.1% to +11.6%** across `d0..32768`, neutral `pp512`), exceeding the 75+ t/s decode target without touching prefill or accuracy. On the heavier `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (`-ncmoe 14`), `tg128` rises from **46.17 +/- 0.32 t/s** to **50.80 +/- 1.46 t/s** (**+10.0%**). Combined with Stage 3 `DFlash-Q8_0` speculative decoding, `llama-server` reaches **74.80 t/s** (`nospec`) and **95.74 t/s** (`dflash-q8-n7`, `code_edit`).

## Environment and Binaries

- Host GPU: Intel Arc A770 16 GiB (`0000:03:00.0`, DG2 / `acm-g10`, Xe-HPG)
- Kernel driver: `xe` (`basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"`)
- Compiler / runtime: Intel oneAPI `icpx` 2026.2.0 (JIT build, `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON`)
- Tenancy: sole tenancy verified via `scripts/perf/gpu_tenancy.py` (exit 0, `llama-sycl.cpp.service` stopped)
- Kernel faults during all benchmark and test runs: `0` (`xe` reset/hang/CAT/page-fault)
- Baseline build (`sycl-s3`, branch `feat/ornith-dflash-speculation` @ `7444a8d631`)
- Candidate build (`sycl-s4`, branch `perf/sycl-gdn-moe-fusions`):
  - `llama-bench`: `43607c359cb113465cf8f48b784df071c6c4fa310791f03056ddaed210edfe5f`
  - `llama-server`: `f55e69dff133e5326a3b24a4acb048c4e5fc3705ef0c8f7fc95fdb6746606d7d`
  - `llama-perplexity`: `d90b40a57d1f336f1dcd5f30318b119c3c1028e5d055430d892f97a5a4f65786`
  - `libggml-sycl.so.1.3.0`: `51eb0563561cf0d276631d9ab15baf42810870d4bb2b553d4770d88089b7c0d2`

## Changes Implemented

1. **GDN conv-state fusion (`ggml/src/ggml-sycl/ssm_conv.{hpp,cpp}`, `ggml-sycl.cpp`)**:
   - Ported upstream CUDA `#33868` `ggml_sycl_ssm_conv_state` with `kernel_ssm_conv_state_f32<128, 4>` supporting both `build_conv_state` (`CONCAT -> VIEW -> CPY -> SSM_CONV -> SILU`) and `build_conv_state_replay` (`GET_ROWS -> ... -> SSM_CONV -> SILU`).
   - Reads the `d_conv - 1 = 3` history window into registers before writing the updated tail so `store` can alias `state` in-place.
   - Controlled by `GGML_SYCL_FUSE_SSM_CONV_STATE` (default `1`).
2. **GDN prologue fusion (`ggml/src/ggml-sycl/gated_delta_net.{hpp,cpp}`, `ggml-sycl.cpp`)**:
   - Ported upstream CUDA `#33868` + `#34076` `ggml_sycl_gated_delta_net_prologue`, folding `{RMS_NORM, SCALE}` (Q and K), `{ADD, SOFTPLUS, MUL, RESHAPE}` (gate), and `SIGMOID` (beta) directly into both `launch_gated_delta_net_esimd<bool prologue>` and `gated_delta_net_sycl<S_v, C, KDA, keep_rs_t, replay, prologue>`.
   - Added `ggml_sycl_gather_ssm_conv_state` and `ggml_sycl_gather_gdn_prologue` in `ggml_backend_sycl_graph_optimize` to cluster prologue/conv nodes and register allocator lifetime dependencies (`add_alloc_dep`).
   - Controlled by `GGML_SYCL_FUSE_GDN_PROLOGUE` (default `1`).
3. **ESIMD MoE down-projection + weighted-sum fusion (`ggml/src/ggml-sycl/dmmv.{hpp,cpp}`, `ggml-sycl.cpp`)**:
   - Added `moe_down_weighted_sum_reorder_esimd_launch<T>` and `ggml_sycl_mul_mat_vec_q_id_weighted_sum_reorder_esimd` (`Q2_K..Q6_K`), collapsing `{MUL_MAT_ID, MUL, PERMUTE, CONT, SUM_ROWS}` into one ESIMD kernel.
   - Parallelizes work-group threads across `flat = 0 .. n_experts_used * num_blocks_per_row - 1` (16 total blocks for Ornith-1.5 `n_ff=512, n_exp=8`, eliminating both the `[2048, 8]` HBM round-trip, the separate `moe_weighted_sum` launch, and the 50% idle lanes when `num_blocks_per_row=2` and `WG=4`).
   - Controlled by `GGML_SYCL_MOE_DOWN_WEIGHTED_SUM_FUSE` (default `1`).

## Benchmark Results

### 1. Per-Fusion Ablation (`Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`, `tg128 @ d0`, `r=5`)

Command flags: `-ngl 99 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 256 -p 0 -n 128 -r 5`, `GGML_SYCL_ENABLE_GRAPH=1`.

| Configuration | `tg128` (t/s) | Delta vs Baseline |
| --- | ---: | ---: |
| Baseline (`sycl-s3` / all 3 OFF) | 68.33 +/- 0.08 | 0.0% |
| Only MoE down + weighted_sum ON | 71.60 +/- 0.05 | +4.8% |
| Only GDN conv-state + prologue ON | 72.48 +/- 0.14 | +6.1% |
| All 3 fusions ON (`sycl-s4` default) | **76.61 +/- 0.05** | **+12.1%** |

`GGML_SYCL_GRAPH_PROFILE=1` (`tg128 r=1`): `record_us` dropped from `2,440 us` to `1,943 us` (`-20.4%`) and total `wait_us` dropped from `1,695,509 us` to `1,512,465 us` (`-10.8%`).

### 2. Depth Sweep (`v2`, `p=512, n=128, r=3`, `sycl-s3` vs `sycl-s4`)

| Depth (`-d`) | `sycl-s3` `tg128` | `sycl-s4` `tg128` | `tg128` Delta | `sycl-s3` `pp512` | `sycl-s4` `pp512` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 68.12 +/- 0.12 | **76.04 +/- 0.20** | **+11.6%** | 921.98 | 925.58 |
| 4096 | 66.10 +/- 0.29 | **73.79 +/- 0.39** | **+11.6%** | 984.20 | 983.51 |
| 8192 | 61.76 +/- 0.28 | **67.86 +/- 0.41** | **+9.9%** | 947.79 | 948.28 |
| 16384 | 56.39 +/- 0.29 | **61.61 +/- 0.15** | **+9.3%** | 883.59 | 883.73 |
| 32768 | 48.43 +/- 0.21 | **52.36 +/- 0.17** | **+8.1%** | 778.95 | 773.85 |

### 3. `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (`-ncmoe 14`, `p=0, n=128, r=3`)

| Binary | `tg128` (t/s) | Delta |
| --- | ---: | ---: |
| `sycl-s3` | 46.17 +/- 0.32 | 0.0% |
| `sycl-s4` | **50.80 +/- 1.46** | **+10.0%** |

### 4. Combined Stage 3 + Stage 4 `llama-server` (`v2`, `-ncmoe 0 -c 16384 -b 256 -ub 128`)

| Mode | Prompt | Throughput (t/s) | Accept Rate |
| --- | --- | ---: | ---: |
| `nospec` (`sycl-s4`) | 4-prompt suite | 74.33 - 74.80 | n/a |
| `dflash-q8-n6` (`sycl-s4`) | `code_edit` | 92.76 | 82.5% |
| `dflash-q8-n6` (`sycl-s4`) | `novel_codegen` | 61.90 | -- |
| `dflash-q8-n7` (`sycl-s4`) | `code_edit` | **95.74** | 78.1% |

## Verification and Correctness

### Unit and Backend Op Gates (`sycl-s4`, `xe`, `0` faults)

- `test-sycl-decode-fusions`: **OK (0 failures, 21/21 cases)** including:
  - `mul_mat_id_weighted_sum (q3_K)`: `nmse=2.120e-08`, `max_abs=7.467e-04`, `cos=1.0000000`, `det=0.0e+00` (identical to unfused SYCL `nmse=2.120e-08`)
  - `mul_mat_id_weighted_sum (q3_K, skip=-1)`: `nmse=8.866e-08`, `cos=0.9999999`, `det=0.0e+00`
  - `mul_mat_id_weighted_sum (q4_K)`: `nmse=2.150e-08`, `cos=1.0000000`, `det=0.0e+00`
  - `mul_mat_id_weighted_sum (q6_K)`: `nmse=2.167e-08`, `cos=1.0000000`, `det=0.0e+00`
  - `gdn_prologue (attn, Hq=16, Hv=32)`: `nmse=5.749e-14`, `max_abs=1.211e-07`, `cos=1.0000000`, `det=0.0e+00` (`ESIMD=1`); `nmse=5.294e-14`, `max_abs=1.341e-07` (`ESIMD=0`)
  - `gdn_prologue (state, Hq=16, Hv=32)`: `nmse=3.031e-14`, `max_abs=2.086e-07`, `cos=1.0000000`, `det=0.0e+00` (`ESIMD=1`); `nmse=2.447e-14`, `max_abs=1.937e-07` (`ESIMD=0`)
- `test-backend-ops -b SYCL0 -o 'SSM_CONV_STATE|GDN_PROLOGUE|SSM_CONV|GATED_DELTA_NET'`: **456/456 passed** (`GDN_PROLOGUE` also verified `10/10` with `GGML_SYCL_ENABLE_ESIMD=0`).
- `test-sycl-graph-update-guard`: **all cases PASS**.
- `test-sycl-turbo-correctness`: **0 GATE-FAIL, 0 XPASS, 0 xfail, 0 SKIP**.

### Paired `-b 1 -ub 1` KLD Parity Gate (`v2`, `wikitext-2-raw/wiki.test.raw`, `--chunks 1`)

Same-binary (`sycl-s4/bin/llama-perplexity`) paired KLD comparing all 3 Stage 4 fusions OFF vs ON (`GGML_SYCL_ENABLE_GRAPH=1`, `GGML_SYCL_ENABLE_ESIMD=1`):

| Comparison | Context | Mean ln(PPL(Q)/PPL(base)) | Median KLD | Same top p | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| All 3 OFF vs All 3 OFF (repeatability) | 2048 | 0.000000 | 0.000000 | 100.000% | Bit-exact baseline |
| `only_conv` (`ssm_conv_state`) | 2048 | 0.000000 | 0.000000 | 100.000% | Bit-exact |
| `only_moe` (`ffn_down + weighted_sum`) | 2048 | -0.000092 +/- 0.003275 | 0.000205 | 98.436% | Cor = 99.93% |
| `only_gdn_pro` (`gdn_prologue`) | 2048 | +0.001835 +/- 0.003172 | 0.000348 | 97.849% | Cor = 99.94% |
| All 3 ON vs All 3 OFF | 2048 | ~0 (within SE) | 0.000278 | 98.534% | RMS dp = 1.234% |
| All 3 ON vs All 3 OFF | 16384 | ~0 (within SE) | 0.000467 | 98.352% | RMS dp = 1.675% |

Baseline sensitivity control at `-c 512 -b 1 -ub 1 --chunks 1` (`PPL = 5.1761`):
- Toggling pre-existing SYCL fusions (`GGML_SYCL_ENABLE_FUSION=0` vs `1`, all Stage 4 fusions OFF): `Mean ln(PPL) = -0.000263 +/- 0.004124`, `Same top p = 99.216%`.
- Stage 4 `only_gdn_pro`: `Mean ln(PPL) = +0.001827 +/- 0.001921`, `Same top p = 100.000%`.
- Stage 4 `only_moe`: `Mean ln(PPL) = +0.000924 +/- 0.002968`, `Same top p = 99.216%`.
- Baseline `ESIMD=0` vs `ESIMD=1` (all Stage 4 fusions OFF): `Mean ln(PPL) = -0.021602 +/- 0.010071`, `Same top p = 96.471%`.

Because single-layer `gdn_prologue` and `mul_mat_id_weighted_sum` agree with unfused SYCL / CPU to ~1 ULP FP32 (`nmse ~ 5e-14` for GDN, identical `nmse = 2.12e-8` for Q3_K MoE), the small zero-mean KLD (`Median KLD = 0.000278..0.000467`, `Mean ln(PPL)` within 1 SE of 0) matches the expected FP32 reduction-order sensitivity of a 40-layer 256-expert Top-8 MoE router.
