# Ornith-1.5-35B-A3B Measurement Hygiene: Held-Out KLD, Matched Depth Curve, VRAM Accounting, and MAX_WG_PER_CU=24 A/B

Date: 2026-12-21
Issue: #140
Hardware: Intel Arc A770 16 GiB (`0000:03:00.0`, PCI ID `0x56a0`, DG2/Xe-HPG, Sysman 16,288 MiB total), AMD Ryzen 9 7900X3D (12 cores)
Kernel / Driver: `xe` (`7.3.0-rc5-273-linux73-tkg-bore-rc5-xe`), Level Zero driver `1.18.24558`, `oneAPI icpx 2026.2.0`
Runtime flags: `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_CACHE_PERSISTENT` unset (`rc=139` hazard per #151), `--moe-cache off`
Binary build: `master` commit `010629453` (`GGML_SYCL_F16=ON`, `GGML_SYCL_DNNL=ON`, `GGML_SYCL_GRAPH=ON`, `GGML_SYCL_SUPPORT_XMX=ON`)

## Conclusions

1. **Zero-overlap held-out KLD confirms `Q3K_EXPS_Q6K_SENS_v2` leads stock `Q4_K_M` on Mean KLD and Top-1 agreement without calibration leakage.** On strictly disjoint held-out C++ (8,160 scored tokens) and held-out prose (`wiki.valid.raw`, 8,160 scored tokens) against `Q8_0` reference logits, `v2` (15.58 GiB) beats stock `Q4_K_M` (20.23 GiB) by `-20.6%` Mean KLD on C++ (`0.03264 +/- 0.00108` vs `0.04112 +/- 0.00130`, `5.0 SE`) and `-12.6%` Mean KLD on prose (`0.07893 +/- 0.00196` vs `0.09033 +/- 0.00218`, `3.8 SE`), with higher Top-1 agreement, lower PPL, and lower Max KLD on both corpora; `v2` does not lead on every single reported metric (prose `99.9%` KLD is higher for `v2`: `2.4232` vs `2.1979`). All five GGUF artifacts share bit-identical F32 norm tensors with `Ornith-1.5-35B-A3B-BF16.gguf`.
2. **Matched depth curve (`d0..d32768`, `q8_0` KV; provisional timing) favors `v2` (`-ncmoe 0`) at every depth, while `Q4_K_M` (`-ncmoe 10`) OOMs at `d=32768`.** Across `d0..d16384`, `v2` is `+23.1%` to `+30.4%` faster on `tg128` and `+53.4%` to `+66.8%` faster on `pp512`. At `d=32768`, `v2` runs cleanly (`980.89 t/s` pp512, `41.37 t/s` tg128) while `Q4_K_M` fails at `-ncmoe 10` (`ffn_moe_gate-0` OOM) and requires `-ncmoe 11` (`653.44 t/s` pp512, `35.93 t/s` tg128; `v2` is `+50.1%` pp512 and `+15.1%` tg128 faster). Timing numbers in Sections 3 and 5 are provisional until re-verified under privileged kernel DRM sole-tenancy checks (see Tenancy Qualification below); the OOM/allocation thresholds are deterministic.
3. **Exact VRAM accounting reconciles the 16 GiB fit and uncovers a cold-start `opt_for_reorder` hazard.** On `v2` (`-ncmoe 0`, single sequence `-np 1`), `token_embd.weight` (`515.31 MiB`) stays on `CPU_Mapped` and unused `blk.40` MTP tensors (`~373 MiB`) are skipped, leaving `15,061.31 MiB` on `SYCL0`. Because Qwen3.5-35B-A3B has only 10 KV-bearing full-attention layers, `q8_0` KV at `c=33280` is only `345.31 MiB` (`q4_0` at `c=66048` is `362.81 MiB`), plus `62.81 MiB` GDN recurrent state (per slot; scales linearly with `n_seq_max`). However, with default `-b 2048 -ub 512`, `sched_reserve` takes `533.52 MiB` (`c=33280`) / `565.52 MiB` (`c=66048`), pushing static+driver VRAM to `16,227+ MiB` of `16,288 MiB` and causing cold-start lazy `opt_for_reorder` (`155.35 MiB` / `32 MiB` device temp alloc) to OOM and fail `output.weight` reorder (`UR_RESULT_ERROR_OUT_OF_RESOURCES`, triggering a `ccs` CAT error in `xe`). Passing `-b 512 -ub 256` with single-sequence (`-np 1`) cuts `SYCL0` compute buffer in half (`266.76 MiB` / `282.76 MiB`), leaving `327 MiB` (`d32768 q8_0`) and `293 MiB` (`d65536 q4_0`) free with zero OOM or fallback. Alternatively, `-ncmoe 1` frees `364 MiB` (`455 MiB` free at `-b 2048 -ub 512`, `-np 1`).
4. **Provisional launch recommendation: omit `GGML_SYCL_MAX_WG_PER_CU=24` from recommended Ornith launch flags.** Across 5 interleaved AB/BA pairs at `d=0` and `d=16384`, `GGML_SYCL_MAX_WG_PER_CU=24` showed no statistically significant gain on any metric (`|t| <= 1.84 < t_0.975,4 = 2.776`; all 95% CIs span `0`). Pending privileged sole-tenancy confirmation, there is no evidence justifying a non-default override over `16` (unset).

## Environment, Provenance, and Tenancy Checks

### Binary Content Hashes

| Artifact | SHA-256 |
| --- | --- |
| `/mnt/mrgr/builds/sycl-bench/bin/llama-bench` | `589a50f8e4b6572269bb6eead5928273d50328bbac130eca6483f2745fe1f18f` |
| `/mnt/mrgr/builds/sycl-bench/bin/llama-perplexity` | `7a08fe0aed8e017930fe57518bab5ff35bb7f14d35e7aaa0e053856cb67681bf` |
| `/mnt/mrgr/builds/sycl-bench/bin/llama-completion` | `a720be5b44be9c22ff53ff7fad492300ca747339e6a335300db2403b2480a3ce` |
| `/mnt/mrgr/builds/sycl-bench/bin/libggml-sycl.so` | `712d4d03122b2199f92cc661f204aa42f7e129d1934a8bfcb92f94a8344b4150` |

Note on throughput baseline: These binaries were compiled from `master` commit `010629453`, not the separate `perf/sycl-ornith-65tps-fusion` branch referenced in the #140 context (`68.53 t/s` vs `58.61-58.90 t/s` here). All comparisons in this report were run on the exact same `010629453` binaries and the same `xe` boot.

### Tenancy and Kernel Fault Qualification

- Pre-run and post-run unprivileged checks: `fuser -v /dev/dri/renderD128 /dev/dri/card0` showed no active compute clients; Sysman (`llama-bench --list-devices`) reported `16288 MiB total, 16268 MiB free` both before (`00:53:47 UTC`) and after (`01:50:07 UTC`) the campaign. Because `/sys/kernel/debug/dri/*/clients` was not accessible without root (`No such file or directory`), **strict sole tenancy per `AGENTS.md` was NOT verified** (unprivileged `fuser` can miss capability-bearing processes, and before/after free VRAM cannot rule out transient contention during a run). Accordingly, all **timing conclusions (Section 3 depth throughput and Section 5 `MAX_WG_PER_CU=24` paired A/B) are marked provisional** and must be re-run under privileged DRM client enumeration or the fail-closed tenancy harness before treating them as sole-tenancy-qualified baselines. Deterministic results (Section 1 provenance, Section 2 KLD logits, Section 3/4 OOM boundaries and static buffer sizes) are unaffected by timing contention.
- Kernel `xe` fault gate (`journalctl -k --since "2026-12-21 00:53:47"`):
  - **Zero** `xe` faults occurred across Part 1 (provenance), Part 2 (all 8 `llama-perplexity` KLD runs), Part 3 (`v2` `d0..d32768`, `Q4_K_M` `d0..d16384` and `-ncmoe 11` `d32768`), Part 4B (mitigated cold-start VRAM runs with `-b 512 -ub 256` and `-ncmoe 1`), and Part 5 (all 10 `MAX_WG_PER_CU` A/B runs).
  - **Two identical lines** occurred at `Dec 21 01:27:48`: `xe 0000:03:00.0: [drm] Tile0: GT0: Engine memory CAT error: class=ccs, logical_mask: 0x1, guc_id=2`, directly coinciding with the unmitigated cold-start `d32768` `-b 2048 -ub 512` `opt_for_reorder` OOM (`UR_RESULT_ERROR_OUT_OF_RESOURCES` on `output.weight` in Part 4).

## 1. GGUF Provenance and v1-vs-v2 Tensor Diff

All five GGUF files report `gguf_version = 3`, `n_tensors = 753`, `general.architecture = qwen35moe`, `general.name = Ornith`, and descend from the single `Ornith-1.5-35B-A3B-BF16.gguf` export (historical build log locations on `/mnt/mrgr/models/gguf/ornith/` as recorded 2026-10-25):

- `convert-text.log` (historical conversion log): exported `/mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-BF16.gguf` (`n_tensors = 753`, `67764.29 MiB`, `16.01 BPW`).
- `quantize-q8.log:68` (historical quantization log line): `llama_quantize: quantizing 'Ornith-1.5-35B-A3B-BF16.gguf' to '/mnt/mrgr/models/gguf/Ornith-1.5-35B-A3B-uncensored-Q8_0.gguf' as Q8_0 using 12 threads` (`36043.97 MiB`, `8.52 BPW`).
- `quantize.log:68` (historical quantization log line): `llama_quantize: quantizing 'Ornith-1.5-35B-A3B-BF16.gguf' to 'Ornith-1.5-35B-A3B-Q4_K_M.gguf' as Q4_K_M using 12 threads` (`20702.48 MiB`, `4.89 BPW`; hardlinked `inode = 7960668981303254000`, `nlink = 2` to `/mnt/mrgr/models/gguf/Ornith-1.5-35B-A3B-uncensored-Q4_K_M.gguf`).

Direct binary SHA-256 verification of six untouched `F32` norm tensors across all five GGUF files returned **`all_f32_norm_probes_identical_to_bf16 = true`**:

| Untouched F32 Probe Tensor | Identical SHA-256 Across BF16, Q8_0, Q4_K_M, v1, v2 |
| --- | --- |
| `output_norm.weight` | `96cb16363442842b72abb3be2c498e1f1b0c6dbb129a1082cdb28ec1359a243b` |
| `blk.0.attn_norm.weight` | `2bf93b2300df59fd2d6be580b9831a949f11360279d6fbb41a0c904608b499ee` |
| `blk.10.attn_norm.weight` | `9eb7b924973086c6980bd2cef035ef5eb9a26730ba1ea23839b2d82b11fcb378` |
| `blk.20.attn_norm.weight` | `401d9081c4af11af72ae1dc283070f449db4a1562ccfe0cb208f7eb2c4791d9f` |
| `blk.39.attn_norm.weight` | `c2c4de94cd7b6918ef28c417cad4a5350a3813e7a7864edb61e4bae6a3ba3035` |
| `blk.40.nextn.enorm.weight` | `f71bc83563a7e32af806f3106bcfc8e2af5d2153b6741d43cfd0ff8e871b9dc0` |

### Model Inventory and Tensor Type Counts

| Variant | File Size (Bytes / GiB) | Tensor Type Counts (753 total) |
| --- | --- | --- |
| `BF16` | `71,066,994,496` (`66.19 GiB`) | `443 BF16, 310 F32` |
| `Q8_0` | `37,805,835,776` (`35.21 GiB`) | `383 Q8_0, 310 F32, 60 BF16` |
| `Q4_K_M` | `21,719,115,264` (`20.23 GiB`) | `319 Q4_K, 64 Q6_K, 310 F32, 60 BF16` |
| `Q3K_EXPS_Q6K_SENS` (v1) | `16,494,143,200` (`15.36 GiB`) | `260 Q6_K, 118 Q3_K, 5 Q4_K, 310 F32, 60 BF16` |
| `Q3K_EXPS_Q6K_SENS_v2` (v2) | `16,724,264,672` (`15.58 GiB`) | `259 Q6_K, 115 Q3_K, 8 Q4_K, 1 Q8_0, 310 F32, 60 BF16` |

### Exact v1 -> v2 Tensor Layout Delta (`+230,121,472 B` = `+219.46 MiB`)

Exactly four tensors changed quantization type between `v1` and `v2` (in addition to `v2` using the `Q8_0` 128-chunk shrunk imatrix `ornith-1.5-35b-a3b-q8-128ch-shrunk.imatrix`):

- `blk.36.ffn_down_exps.weight`: `Q3_K` -> `Q4_K`
- `blk.37.ffn_down_exps.weight`: `Q3_K` -> `Q4_K`
- `blk.38.ffn_down_exps.weight`: `Q3_K` -> `Q4_K`
- `token_embd.weight`: `Q6_K` -> `Q8_0`

Because both the imatrix and these four tensors changed together, the `v1 -> v2` delta below remains a joint effect (no new intermediate control GGUF was quantized in this run).

## 2. Strictly Disjoint Held-Out KLD (vs Q8_0)

### Held-Out Corpora (Zero Overlap with Calibration)

1. **Held-out prose (`heldout_prose.txt`, `160,000 B`, SHA-256 `f17418f66c1fdef0a55068941d1458f24e098a6563bb421c13915c8873074589`)**: first 160 KB of `wikitext-2-raw/wiki.valid.raw`, strictly disjoint from `wiki.test.raw`.
2. **Held-out C++ (`heldout_cpp.txt`, `275,451 B`, SHA-256 `62f5add061ba0976da57d3e3295084d77bb0cd7e374418d1094e893bc687593e`)**: concatenation of 10 source files (`tools/fission/{main.cpp,fission-client.h,fission-prompts.h,fission-verifier.h}`, `tests/test-moe-cache-fit.cpp`, `common/fit.cpp`, `ggml/src/ggml-sycl/{xe-kmd.cpp,mem.cpp}`, `src/{llama-memory.cpp,llama-batch.cpp}`), with zero file overlap against `ornith_calib_interleaved.txt` (`fattn.cpp`, `turbo-wht.cpp`, `schema-decision.cpp`, `llama-kv-cache.cpp`).

### Methodology Note

All KLD evaluations ran `llama-perplexity -ngl 99 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 256 -c 512 --chunks 32` with `LLAMA_PPL_SCORE_TAIL` unset (`ppl_first_scored = n_ctx/2 = 256`, yielding `n_ctx - 1 - 256 = 255` scored positions per chunk, or `32 x 255 = 8,160` scored tokens per corpus). Because `llama-perplexity` evaluates logits for all scored positions in a chunk simultaneously (`>= 9` tokens), SYCL routes `output.weight` (`248320 x 2048`) to oneMKL GEMM, which allocates a `~1.02 GiB` FP16 dequant buffer plus `~254 MiB` logits buffer; running at `-ncmoe 0` (`v1`/`v2`) or `-ncmoe 10` (`Q4_K_M`) OOMs on `result_output`. Therefore KLD scoring used `-ncmoe 28` (`Q8_0`), `-ncmoe 16` (`Q4_K_M`), and `-ncmoe 6` (`v1`/`v2`), keeping `>= 2.5 GiB` VRAM headroom without altering model weights.

### Held-Out C++ KLD (`Q8_0` Base PPL = `2.3624 +/- 0.0527`)

| Variant | Size (GiB) | PPL | ln(PPL(Q)/PPL(base)) | Mean KLD (+/- SE) | Median KLD | 99.9% KLD | Max KLD | RMS dp (%) | Same Top-1 (+/- SE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 20.23 | `2.4163 +/- 0.0548` | `0.02425 +/- 0.00411` | `0.04112 +/- 0.00130` | `0.00292` | `1.2287` | `4.1140` | `6.245 +/- 0.196` | `94.436 +/- 0.254%` |
| `v1` (`Q6K_SENS`) | 15.36 | `2.4125 +/- 0.0542` | `0.02268 +/- 0.00386` | `0.03620 +/- 0.00121` | `0.00222` | `1.3678` | `3.4320` | `6.269 +/- 0.213` | `94.596 +/- 0.250%` |
| `v2` (`Q6K_SENS_v2`) | 15.58 | `2.4094 +/- 0.0543` | `0.02139 +/- 0.00368` | `0.03264 +/- 0.00108` | `0.00215` | `1.0244` | `3.4724` | `5.831 +/- 0.184` | `94.853 +/- 0.245%` |

### Held-Out Prose KLD (`wiki.valid.raw`, `Q8_0` Base PPL = `7.3726 +/- 0.2255`)

| Variant | Size (GiB) | PPL | ln(PPL(Q)/PPL(base)) | Mean KLD (+/- SE) | Median KLD | 99.9% KLD | Max KLD | RMS dp (%) | Same Top-1 (+/- SE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 20.23 | `7.7566 +/- 0.2403` | `0.05172 +/- 0.00613` | `0.09033 +/- 0.00218` | `0.03422` | `2.1979` | `5.9192` | `8.310 +/- 0.217` | `87.708 +/- 0.364%` |
| `v1` (`Q6K_SENS`) | 15.36 | `7.7331 +/- 0.2410` | `0.04868 +/- 0.00580` | `0.08141 +/- 0.00202` | `0.02802` | `2.0861` | `4.5805` | `8.086 +/- 0.215` | `88.039 +/- 0.359%` |
| `v2` (`Q6K_SENS_v2`) | 15.58 | `7.6927 +/- 0.2394` | `0.04345 +/- 0.00565` | `0.07893 +/- 0.00196` | `0.02820` | `2.4232` | `4.1577` | `7.753 +/- 0.203` | `88.554 +/- 0.352%` |

### Key KLD Findings

- **`v2` vs `Q4_K_M` holds under zero-overlap evaluation:** `-20.6%` Mean KLD on held-out C++ (`z = 5.02` assuming independent SEs) and `-12.6%` Mean KLD on held-out prose (`z = 3.88`), while reducing file size by `4.65 GiB` (`22.9%`).
- **`v1` already beats `Q4_K_M`** (`-12.0%` C++ KLD, `-9.9%` prose KLD), confirming that protecting attention/GDN/shared-expert tensors at `Q6_K` while compressing routed experts to `Q3_K` provides the primary quality-per-byte gain.
- **`v1 -> v2` joint delta:** `-9.8%` Mean KLD on held-out C++ (`0.03620 -> 0.03264`, `~2.2 SE`) and `-3.0%` on held-out prose (`0.08141 -> 0.07893`, `~0.9 SE`, with Top-1 `+0.52 pp` and RMS `dp` `-0.33 pp`), while `99.9%` KLD improved on C++ (`1.3678 -> 1.0244`) and slightly regressed on prose (`2.0861 -> 2.4232`, though Max KLD improved `4.5805 -> 4.1577`).

## 3. Matched Depth Sweep (`Q4_K_M` vs `v2`, `q8_0` KV, `-r 3`, Provisional Timing)

*Note: Timing rows below are provisional pending privileged DRM sole-tenancy confirmation; the `Q4_K_M -ncmoe 10` OOM boundary at `d=32768` is a deterministic allocation limit.*

Command: `llama-bench -ngl 99 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0,4096,8192,16384,32768 -r 3 -o json`

| Depth | `v2` (`-ncmoe 0`) pp512 (t/s) | `Q4_K_M` (`-ncmoe 10`) pp512 (t/s) | pp512 Delta (`v2` vs `Q4_K_M`) | `v2` (`-ncmoe 0`) tg128 (t/s) | `Q4_K_M` (`-ncmoe 10`) tg128 (t/s) | tg128 Delta (`v2` vs `Q4_K_M`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `1330.75 +/- 7.66` | `798.01 +/- 42.10` | `+66.8%` | `58.61 +/- 0.35` | `47.29 +/- 0.67` | `+23.9%` |
| `4096` | `1337.62 +/- 12.75` | `826.17 +/- 15.45` | `+61.9%` | `56.43 +/- 0.29` | `43.26 +/- 1.89` | `+30.4%` |
| `8192` | `1262.35 +/- 7.35` | `809.57 +/- 20.24` | `+55.9%` | `52.76 +/- 0.10` | `41.50 +/- 1.34` | `+27.1%` |
| `16384` | `1151.23 +/- 6.52` | `750.28 +/- 28.69` | `+53.4%` | `47.16 +/- 0.03` | `38.32 +/- 0.21` | `+23.1%` |
| `32768` | `980.89 +/- 5.33` | **OOM** (`ffn_moe_gate-0`) | N/A | `41.37 +/- 0.02` | **OOM** (`ffn_moe_gate-0`) | N/A |
| `32768` (`Q4_K_M -ncmoe 11`) | `980.89 +/- 5.33` | `653.44 +/- 8.93` | `+50.1%` | `41.37 +/- 0.02` | `35.93 +/- 0.16` | `+15.1%` |

At `d=32768`, `Q4_K_M` with `-ncmoe 10` fails during warmup with `Failed to allocate physical memory` on `ffn_moe_gate-0 (MUL_MAT_ID)` and requires `-ncmoe 11` to fit on A770 16 GiB.

## 4. Exact Buffer-by-Buffer VRAM Accounting (`d32768 q8_0` and `d65536 q4_0`)

### Reconciling the File Size vs Resident `SYCL0` Model Size

For `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`:

- On-disk file size: `16,724,264,672 B` = **`15,949.50 MiB`**.
- Subtract `token_embd.weight` (`Q8_0`), which stays in **`CPU_Mapped`** host memory: **`-515.31 MiB`**.
- Subtract unused `blk.40.*` MTP tensors (ignored at load without `--spec-type draft-mtp`): **`~-372.88 MiB`** (including `3 x 110 MiB` `ffn_*_exps` + attention/nextn weights).
- Result = **`15,061.31 MiB`** (`14.71 GiB`) resident in `SYCL0` model buffer.
- Total usable physical VRAM reported by Level Zero Sysman on A770 under `xe`: **`16,288 MiB`** (`16,268 MiB` free at idle) -- higher than the earlier `~15,473 MiB` estimate.

### Buffer Breakdown and Live DRM `fdinfo` Peak (`v2`)

| Configuration (`n_ctx`, KV, `-ncmoe`, `-b`/`-ub`) | Status | `CPU_Mapped` Model (MiB) | `SYCL0` Model (MiB) | `SYCL0` KV (MiB) | `SYCL0` RS (MiB) | `SYCL0` Compute (MiB) | Static `SYCL0` Sum (MiB) | Sysman Unaccounted (MiB) | Sysman Free (MiB) | Peak `drm-resident-vram0` (MiB) | Peak `drm-resident-gtt` (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama-bench` cold `c=33280`, `q8_0`, `-ncmoe 0`, `-b 2048 -ub 512` | **FAIL** (`opt_for_reorder` OOM) | `515.31` | `15061.31` | `345.31` | `62.81` | `533.52` | `16002.95` | ~224 | ~61 | `16270.30` | `237.96` |
| `llama-bench` cold `c=66048`, `q4_0`, `-ncmoe 0`, `-b 2048 -ub 512` | **FAIL** (host fallback timeout) | `515.31` | `15061.31` | `362.81` | `62.81` | `565.52` | `16052.45` | ~224 | ~12 | `16196.78` | `457.89` |
| `llama-completion` cold `c=33280`, `q8_0`, `-ncmoe 0`, **`-b 512 -ub 256`** | **PASS** (`rc=0`, `51.50 t/s`) | `515.31` | `15061.31` | `345.31` | `62.81` | `266.76` | `15736.19` | `224` | `327` | `15947.83` | `203.89` |
| `llama-completion` cold `c=66048`, `q4_0`, `-ncmoe 0`, **`-b 512 -ub 256`** | **PASS** (`rc=0`) | `515.31` | `15061.31` | `362.81` | `62.81` | `282.76` | `15769.69` | `224` | `293` | `15981.16` | `219.83` |
| `llama-completion` cold `c=33280`, `q8_0`, **`-ncmoe 1`**, `-b 2048 -ub 512` | **PASS** (`rc=0`, `54.15 t/s`) | `879.31` | `14697.31` | `345.31` | `62.81` | `501.00` | `15606.43` | `225` | `455` | `15834.50` | `231.64` |

### Cold-Start vs Warm-Sweep `opt_for_reorder` Hazard Explained

1. **Why `llama-bench -d 0,4096,8192,16384,32768` succeeded at `d=32768` (`-b 2048 -ub 512`) while cold `c=33280` failed:** In a multi-depth sweep starting at `d=0`, lazy in-place weight reordering (`opt_for_reorder`) runs during `d=0` when `> 600 MiB` of VRAM is free, so `d=32768` reuses already-reordered weights without allocating temporary reorder buffers. On a cold launch directly at `c=33280` or `c=66048` with `-b 2048 -ub 512`, only `12-61 MiB` remains after static buffers + `~224 MiB` Level Zero runtime overhead; `opt_for_reorder` then fails `async_malloc` for its `155.35 MiB` (MoE) / `32.00 MiB` (`output.weight`) scratch buffer (`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`), falls back to host memory, and fails in-place reorder of `output.weight` (`UR_RESULT_ERROR_OUT_OF_RESOURCES`), provoking a `ccs` CAT error in `xe`.
2. **Verified cold-start fixes:**
   - **Keep `-ncmoe 0` with `-b 512 -ub 256`:** cuts `SYCL0` compute buffer in half (`533.52 -> 266.76 MiB` at `c=33280`; `565.52 -> 282.76 MiB` at `c=66048`), providing `327 MiB` and `293 MiB` of free VRAM headroom so `opt_for_reorder` completes on-device with zero fallback and zero `xe` faults.
   - **Or use `-ncmoe 1` with `-b 2048 -ub 512`:** moves one routed MoE layer (`364.00 MiB`) to `CPU_Mapped`, leaving `455 MiB` free at `c=33280`.

## 5. Paired Interleaved A/B: `GGML_SYCL_MAX_WG_PER_CU=24` vs Unset (Default 16, Provisional Timing)

*Note: Timing rows below are provisional pending privileged DRM sole-tenancy confirmation.*

Five interleaved pairs (`r=1..5`, alternating order: `unset -> 24`, `24 -> unset`, `unset -> 24`, `24 -> unset`, `unset -> 24`) on `v2` (`-ngl 99 -ncmoe 0 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0,16384 -r 1`). Two-sided 95% paired t-CI uses `t_0.975,df=4 = 2.7764`.

| Metric | Unset (Default 16) Mean +/- SD (t/s) | `MAX_WG_PER_CU=24` Mean +/- SD (t/s) | Paired Diff (t/s, 95% CI) | Paired Rel. Delta (95% CI) | Paired `t` (`df=4`) | Significant? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `pp512 @ d=0` | `1335.78 +/- 0.59` | `1334.61 +/- 1.21` | `-1.17 +/- 1.77` | `-0.09% +/- 0.13%` | `-1.84` | No |
| `tg128 @ d=0` | `58.90 +/- 0.25` | `58.75 +/- 0.19` | `-0.14 +/- 0.29` | `-0.24% +/- 0.50%` | `-1.36` | No |
| `pp512 @ d=16384` | `1139.92 +/- 26.65` | `1153.65 +/- 1.72` | `+13.73 +/- 31.39` | `+1.25% +/- 2.87%` | `+1.21` | No |
| `tg128 @ d=16384` | `47.41 +/- 0.51` | `47.81 +/- 0.50` | `+0.40 +/- 0.88` | `+0.85% +/- 1.88%` | `+1.25` | No |

Raw paired samples (`r1..r5`):
- `pp512 @ d=0`: unset `[1336.55, 1336.24, 1335.10, 1335.53, 1335.48]`, wg24 `[1333.05, 1335.98, 1334.31, 1335.67, 1334.03]`
- `tg128 @ d=0`: unset `[59.03, 59.08, 58.47, 58.85, 59.04]`, wg24 `[58.93, 58.63, 58.64, 58.57, 58.98]`
- `pp512 @ d=16384`: unset `[1154.15, 1155.55, 1141.18, 1155.25, 1093.47]` (one dip in `r5`; median `1154.15`), wg24 `[1154.16, 1156.10, 1152.89, 1153.67, 1151.42]` (median `1153.67`)
- `tg128 @ d=16384`: unset `[47.72, 47.32, 47.57, 47.88, 46.57]`, wg24 `[47.83, 46.98, 47.82, 48.27, 48.13]`

**Provisional decision:** `GGML_SYCL_MAX_WG_PER_CU=24` produces no statistically significant throughput improvement on `Ornith-1.5-35B-A3B` at either `d=0` or `d=16384` (and trends slightly negative at `d=0`). **Omit `GGML_SYCL_MAX_WG_PER_CU=24` from recommended Ornith launch recipes** and leave it unset (default `16`), subject to re-verification if re-tested under privileged sole-tenancy checks.

## Recommended Single-Sequence Launch Baseline for `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf` on A770 (`xe`)

Pin `--parallel 1` (`-np 1`) to match the measured single-sequence memory budget: `llama-server` defaults to `--parallel -1` (auto = 4 slots), which scales Qwen3.5 hybrid GDN recurrent state from `62.81 MiB` to `~251.24 MiB` (`+188 MiB`) and would consume most of the `~300 MiB` cold-start `opt_for_reorder` headroom. Multi-slot serving at `c=32768` requires `-ncmoe 1` (or smaller context) and separate validation.

```bash
unset SYCL_CACHE_PERSISTENT
unset GGML_SYCL_MAX_WG_PER_CU
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export GGML_SYCL_ENABLE_GRAPH=1
# Explicitly unset GGML_SYCL_MAX_WG_PER_CU (no paired A/B win over default 16).
# Pin -np 1 (--parallel 1) so GDN recurrent state stays 62.81 MiB (not ~251 MiB at default 4 slots).
# For cold 32k (q8_0) or 64k (q4_0) context at -ncmoe 0, use -b 512 -ub 256
# so lazy opt_for_reorder retains ~300 MiB VRAM headroom (or use -ncmoe 1 with -b 2048 -ub 512).
llama-server \
  -m /mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf \
  -ngl 99 -ncmoe 0 --moe-cache off -fa 1 \
  -ctk q8_0 -ctv q8_0 -c 32768 -b 512 -ub 256 -np 1 --jinja
```
