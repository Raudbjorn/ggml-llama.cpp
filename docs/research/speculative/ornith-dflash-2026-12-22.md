# Ornith-1.5-35B-A3B-DFlash on Arc A770 SYCL (2026-12-22)

## Summary

- Converted `ornith-ai/Ornith-1.5-35B-A3B-DFlash` (386M, 6-layer non-MoE, `block_size=16`,
  `sliding_window=4096`, `target_layers=[2,7,12,17,23,28,33,38]`, `mask_token_id=248077`)
  to `F16` (747 MiB), `Q8_0` (391.12 MiB), and `Q4_K` (214.33 MiB) GGUF.
- Discovered and fixed a SYCL Graph capture blocker on speculative verification batches
  (`n_tokens = 2..8`): tiny F32 MoE router matrices (`ffn_gate_inp` 256x2048 and
  `ffn_gate_inp_shexp` 1x2048) fell below `SYCL_F32_DNNL_MIN_GEMM_FLOPS` (`256^3`) and
  dropped to uncapturable oneMKL, disabling SYCL Graph for the entire 40-layer verify
  pass (`direct_calls=1952..2092`, `direct_enqueue_us=10.0-10.6s`).
- Added compile-time templated `mul_mat_vec_f32_batched_impl<NCOLS>` (`2 <= NCOLS <= 8`)
  in `ggml/src/ggml-sycl/dmmv.cpp` and enabled it in `can_use_dequantize_mul_mat_vec()`.
  Target verify graphs now capture and replay (`nodes: 3,585 -> 95,195..100,744`,
  `replay_calls: 717..811 -> 1,370..1,811`, `direct_enqueue_us: 10.6s -> 2.3s`).
- With SYCL Graph verify capture enabled, `DFlash-Q8_0` (`n_max=7`) reaches **`94.15 t/s`**
  on `code_edit` (`+42.8%` over `nospec` `65.95 t/s`, `80.2%` acceptance, identical greedy
  output SHA `a98c612fe364dc99`), while `nospec` remains faster on low-acceptance
  `free_prose` (`66.58` vs `43.74 t/s`) and `novel_codegen` (`66.61` vs `60.63 t/s`) due
  to 256-expert MoE verify amplification (`N = 5..8` tokens activate ~3-4x more distinct
  experts per layer).

## Environment and Provenance

- GPU: Intel Arc A770 16 GiB (DG2 / `acm-g10`, `0000:03:00.0`)
- Kernel driver: `xe` (sole tenancy verified via `scripts/perf/gpu_tenancy.py`, exit `0`;
  `0` `xe` kernel faults across all runs via `journalctl -k`)
- Toolchain: Intel oneAPI `icpx 2026.2.0`, Level Zero loader `1.34.0`, oneDNN `2026.1`
- Target model: `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf` (`15.57 GiB`)
- Draft models:
  - `Ornith-1.5-35B-A3B-DFlash-Q8_0.gguf` (`391.12 MiB`, 8.50 BPW)
  - `Ornith-1.5-35B-A3B-DFlash-Q4_K.gguf` (`214.33 MiB`, 4.66 BPW)
- Server flags (100% GPU residency, `-ncmoe 0`, `#34202` shared compute buffers active):
  - Target: `--device SYCL0 -ngl 99 -ncmoe 0 --fit off -fa on -ctk q8_0 -ctv q8_0 -c 16384 -b 256 -ub 128 -np 1 --load-mode none`
  - Draft: `--spec-type draft-dflash -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 32 --spec-draft-n-max <N>`
- Binary SHA-256 (`sycl-s3` after fix):
  - `llama-server`: `d605c0a780bcf82d40d83a9313fd86a938e4ed6b0684a1360271ba864ba8e0ee`
  - `llama-bench`: `8e7340367cca8d9e57949e8d3a6fc26a98494e2d52b954c21f6fc0f93123bf12`
  - `libggml-sycl.so.1.3.0`: `489331e85400602e3418e1026eb6d6bee1042232e3c9de076296404503f7f127`

## Target Verify-Batch Scaling and the `MMVQ_MAX_BATCH_SIZE = 8` Cliff

Sole-tenancy `llama-bench` (`-ngl 99 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -b 256 -ub 128 -r 3`):

| Test (`N` tokens) | `sycl-s2` (t/s) | `sycl-s3` batched F32 DMMV (t/s) | Step ms (`sycl-s3` unless marked) | Notes |
|---|---:|---:|---:|---|
| `pp1` | 54.35 +/- 0.22 | 54.10 +/- 0.33 | 18.48 | 3 reps < threshold 8 (no Graph) |
| `pp2` | 66.44 +/- 0.37 | 66.21 +/- 0.49 | 30.21 | MMVQ MoE batch |
| `pp3` | 67.15 +/- 0.28 | 67.83 +/- 0.62 | 44.23 | MMVQ MoE batch |
| `pp4` | 84.04 +/- 0.35 | 84.63 +/- 0.15 | 47.26 | MMVQ MoE batch |
| `pp5` (`n_max=4`) | 110.43 +/- 0.34 | 111.55 +/- 0.28 | 44.82 | MMVQ MoE batch |
| `pp6` (`n_max=5`) | 123.48 +/- 0.34 | 122.28 +/- 4.80 | 49.07 | MMVQ MoE batch |
| `pp7` (`n_max=6`) | 135.34 +/- 0.47 | 134.03 +/- 0.28 | 52.23 | MMVQ MoE batch |
| `pp8` (`n_max=7`) | 142.12 +/- 0.38 | 143.31 +/- 0.24 | 55.82 | Peak before MMVQ batch cliff |
| `pp9` (`n_max=8`) | 64.56 +/- 2.31 | - | 139.41 (`sycl-s2`) | 2.5x cliff (`> MMVQ_MAX_BATCH_SIZE`) |
| `pp16` | 109.52 +/- 2.68 | - | 146.09 (`sycl-s2`) | Falls off MMVQ fast path |
| `tg128` (Graph=1) | 68.22 +/- 0.11 | 68.34 +/- 0.02 | 14.63 | Graph replaying |

Takeaway: on SYCL, `n_max <= 7` (`N = n_max + 1 <= 8`) must be respected to stay inside
`MMVQ_MAX_BATCH_SIZE = 8`.

## Speculative Sweep Results (`max_tokens=384`, `temperature=0`, median of 2 warm reps)

### Draft Quant Comparison (`sycl-s2`, before batched F32 DMMV)

`DFlash-Q8_0` (`391 MiB`) beat `DFlash-Q4_K` (`214 MiB`) by `20-25%` on every prompt
because `Q8_0` draft execution took half the GPU time (`wait_us`: `5.84s` vs `11.73s`
over ~820 steps, `~7.2 ms` vs `~14.1 ms` per draft step):

| Arm (`sycl-s2`) | `novel_codegen` | `code_edit` | `refactor_cpp` | `free_prose` |
|---|---:|---:|---:|---:|
| `nospec` | 66.87 t/s | 66.13 t/s | 66.21 t/s | 66.65 t/s |
| `dflash-q4-n4` | 45.83 t/s (51.0%) | 70.46 t/s (90.9%) | 50.08 t/s (59.8%) | 34.06 t/s (32.1%) |
| `dflash-q4-n6` | 45.55 t/s (41.0%) | 72.74 t/s (76.4%) | 52.07 t/s (51.5%) | 30.04 t/s (22.5%) |
| `dflash-q4-n7` | 44.82 t/s (39.6%) | 66.28 t/s (65.2%) | 48.53 t/s (43.6%) | 28.63 t/s (20.4%) |
| `dflash-q8-n4` | 54.57 t/s (54.2%) | 80.42 t/s (94.6%) | 58.98 t/s (56.3%) | 39.32 t/s (31.7%) |
| `dflash-q8-n6` | 56.99 t/s (42.9%) | 83.34 t/s (75.5%) | 65.58 t/s (54.5%) | 33.44 t/s (20.8%) |
| `dflash-q8-n7` | 49.95 t/s (34.4%) | 87.16 t/s (77.3%) | 54.03 t/s (37.6%) | 34.57 t/s (20.7%) |

### After Batched F32 DMMV SYCL Graph Fix (`sycl-s3`, `DFlash-Q8_0` `n_max=3..7`)

| Arm (`sycl-s3`) | `novel_codegen` | `code_edit` | `refactor_cpp` | `free_prose` | Graph `replay/direct` |
|---|---:|---:|---:|---:|---:|
| `nospec` | 66.61 t/s | 65.95 t/s | 66.19 t/s | 66.58 t/s | 2845 / 168 |
| `dflash-q8-n3` | 56.48 t/s (60.1%) | 74.09 t/s (87.3%) | 64.00 t/s (73.5%) | 43.74 t/s (40.1%) | 1811 / 1418 |
| `dflash-q8-n4` | 60.63 t/s (54.0%) | 80.79 t/s (86.9%) | 60.50 t/s (52.1%) | 43.66 t/s (33.2%) | 1657 / 1347 |
| `dflash-q8-n5` | 59.74 t/s (49.4%) | 88.47 t/s (85.4%) | 61.89 t/s (52.7%) | 40.39 t/s (25.5%) | 1509 / 1272 |
| `dflash-q8-n6` | 58.95 t/s (41.4%) | 90.20 t/s (81.2%) | 64.99 t/s (52.4%) | 40.29 t/s (23.3%) | 1392 / 1216 |
| `dflash-q8-n7` | 55.37 t/s (36.3%) | **94.15 t/s (80.2%)** | 59.17 t/s (37.4%) | 39.75 t/s (21.7%) | 1370 / 1179 |

### Key Gains from Batched F32 DMMV Graph Capture (`sycl-s3` vs `sycl-s2`)

- `dflash-q8-n7` `code_edit`: `87.16 -> 94.15 t/s` (`+8.0%`, **`+42.8%`** vs `nospec`)
- `dflash-q8-n6` `code_edit`: `83.34 -> 90.20 t/s` (`+8.2%`, **`+36.8%`** vs `nospec`)
- `dflash-q8-n4` `novel_codegen`: `54.57 -> 60.63 t/s` (`+11.1%`)
- `dflash-q8-n6` `free_prose`: `33.44 -> 40.29 t/s` (`+20.5%`)
- `direct_enqueue_us` across the 4-prompt suite dropped `4.1-4.6x` (`10.0-10.6s -> 2.3-2.6s`).

## Notes on `ngram-mod` VRAM Safety on 16 GiB A770

With `-ncmoe 0 -c 16384` on `v2` (`15.57 GiB`), free VRAM is `~698 MiB`. Default
`ngram-mod` (`--spec-ngram-mod-n-min 48`) drafts >8 tokens, which pushes `result_output`
(`248,320 x 2048` `Q6_K`) off MMVQ into a `~969 MiB` dequant scratch allocation and fails
with out-of-memory. DFlash with `--spec-draft-n-max <= 7` and `--spec-draft-n-ubatch 32`
stays safely within `16 GiB` VRAM with `#34202` shared compute buffers and `0` kernel faults.

## Unit Test Gates (`sycl-s3`)

- `test-sycl-decode-fusions`: `OK (0 failures)` (15 cases, including batched F32 `1x2048 n=5`,
  `256x2048 n=5`, `256x2048 n=8` with `nmse <= 5.5e-15`, `cos=1.0000000`, `det=0.0e+00`)
- `test-sycl-graph-update-guard`: `all cases PASS`
- `journalctl -k` `xe` kernel faults: `0`
