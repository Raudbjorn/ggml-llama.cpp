# Ornith-1.5-35B-A3B (`D=256`) TurboQuant Prefill Collapse Diagnosis, oneDNN Fix, `TURBO3_V4` A/B, and `c=16384` Paired KLD

Date: 2026-12-22
Issue: #138
Hardware: Intel Arc A770 16 GiB (`0000:03:00.0`, PCI ID `0x56a0`, DG2/Xe-HPG, Sysman 16,288 MiB total), AMD Ryzen 9 7900X3D (12 cores)
Kernel / Driver: `xe` (`7.3.0-rc5-273-linux73-tkg-bore-rc5-xe`, `ccs_mode=1`), Level Zero driver `1.18.24558`, `oneAPI icpx 2026.2.0`, `oneDNN 3.13`
Runtime flags: `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_CACHE_PERSISTENT` unset
Model: `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf` (`qwen35moe`, 40 layers, 10 FA layers, `head_dim=256`, `n_head=16`, `n_head_kv=2`, `GQA=8`, `n_expert=256`)
Base commits compared:
- Pre-PR #134/#135/#153/#157 baseline: `25d28ce07` (`/mnt/mrgr/ggml-llama.cpp/build-sycl`)
- `origin/master` head: `0ff1cac44` (already includes PR #134 `df8f13851`, PR #135 `96dd19e17`, PR #153 `7bc4be107` including `TURBO_MOE_V_FLOOR`, and PR #157 `287cba056` which merged `perf/sycl-ornith-65tps-fusion`)
- Candidate fix: `fix/sycl-turbo-d256-prefill-138` (`0ff1cac44` + `ggml/src/ggml-sycl/fattn-onednn.cpp` allowing Turbo-K at `D >= 256`)

## Conclusions

The original timing figures in Sections 1 and 2 are **provisional**. The runs lacked
privileged DRM client enumeration. Section 2a reports a separate repeat with
that check on the same A770 under `xe`.

1. **Routing.** At `0ff1cac44`, PR #134 enabled oneDNN for precise K with Turbo V.
   The `K->ne[0] < 256` guard still sent Turbo K at `D = 256` to VEC. Removing it
   lets eligible prefill use oneDNN SDPA, whose graph declares FP32 scores.
2. **Prefill.** In the gated `turbo4/turbo3` repeat at `d16384`, VEC averaged
   44.85 t/s and oneDNN averaged 1017.48 t/s (22.7x, three samples each).
   Against F16, their mean KLDs were 0.02693 and 0.02608. Directly comparing
   VEC with oneDNN gave mean KLD **0.01575** and **95.397%** top-1 agreement.
   No same-route repeat established the cause of the difference.
3. **Single-query decode.** The provisional `GGML_SYCL_TURBO3_V4` comparison at
   `d16384` showed gains of 5.2% to 15.3% across three KV pairs with Turbo3 V.
   The gated repeat covered only `turbo4/turbo3` (+9.8%). No arm toggled
   `GGML_SYCL_TURBO4_V4`. The Turbo3 comparison at `-b 1 -ub 1`
   gave 100.000% top-1 agreement and a maximum KLD of 0.000057. Raw logits
   were not compared bit for bit.
4. **KV choice.** The [cold-start study](ornith-kld-vram-depth-ab-2026-12-21.md)
   and Section 3 support `q8_0` through 32k and `q4_0` at 64k for this model.
   The provisional `q8_0` decode mean at 32k includes a low sample (38.75 t/s,
   median 47.21 t/s). Section 4 gives the batch sizes needed at cold start.

## Provenance, Tenancy, and Fault Gate

### Branch Reconciliation (`perf/sycl-ornith-65tps-fusion` vs `origin/master`)

At the time of this investigation, `perf/sycl-ornith-65tps-fusion` was already squashed and merged into `origin/master` via PR #157 (`287cba056`), alongside PR #134 (`df8f13851`), PR #135 (`96dd19e17`), and PR #153 (`7bc4be107`, which added `TURBO_MOE_V_FLOOR`). The original sweep therefore used a baseline that already contained the decode fusions.

### Binary SHA-256 Hashes

| Artifact | Commit | SHA-256 |
| --- | --- | --- |
| `/mnt/mrgr/ggml-llama.cpp/build-sycl/bin/llama-bench` | `25d28ce07` | `07efd0413dc63ee95c3fd3d9184718bc6c7bf8508532451021b7f6046d0796d7` |
| `build-sycl/bin/llama-bench` (unmodified `origin/master`) | `0ff1cac44` | `de5ab43aeecb363e34dfeb5774ce4f950e3ac61f0c0c10849aa25c985b66a305` |
| `build-sycl/bin/libggml-sycl.so` (unmodified `origin/master`) | `0ff1cac44` | `f90d553bb8b0bdb1947a8b7adc3d8cc28f71e430da0c2bdb980f8f5537e97cb6` |
| `build-sycl/bin/llama-bench` (patched `fattn-onednn.cpp`) | `0ff1cac44` + fix | `de5ab43aeecb363e34dfeb5774ce4f950e3ac61f0c0c10849aa25c985b66a305` |
| `build-sycl/bin/llama-perplexity` (patched `fattn-onednn.cpp`) | `0ff1cac44` + fix | `9f5995809dd869b5d1494e280bfe4f3dd828934932216f7d117e02201a459f0c` |
| `build-sycl/bin/test-sycl-turbo-correctness` (patched) | `0ff1cac44` + fix | `89ca27e166dfeb6db8dbe6f4a2fba0e428372218ba3a4ebef70dd680a3125636` |
| `build-sycl/bin/libggml-sycl.so` (patched `fattn-onednn.cpp`) | `0ff1cac44` + fix | `cdadf2b1769c89255c1b4b55ad68ac555b4962b65fce3d492c7616ec614cfccc` |

### Tenancy and Kernel Fault Gate

- **Provisional timing.** The original runs found `llama-sycl.cpp.service` inactive,
  no visible clients via `fuser`, and 16,268 MiB free at idle. Only privileged
  DRM enumeration covers both device nodes and clients hidden from `fuser`.
  That check was missing, so these samples cannot establish isolated throughput.
- Kernel fault gate (`journalctl -k --since "2026-12-21 23:52:00 UTC"`): **0 `xe`/`i915` faults, resets, CAT errors, or timeouts** across the entire build, trace, depth-sweep, and `c=16384` KLD campaign.

## 1. Kernel Dispatch Diagnosis (provisional timing, `GGML_SYCL_FA_PROFILE=1`, `d=4096`, `r=1`)

Running with `GGML_SYCL_FA_PROFILE=1` (`-p 512 -n 16 -d 4096 -r 1`, `GGML_SYCL_ENABLE_GRAPH=0`) isolated the exact dispatch behavior before and after PR #134/#153:

| Build & Config | KV Policy Rewrites (`src/llama-kv-cache.cpp`) | Effective K / V | Prefill Route (`q_tokens=512`, `D=256`, `GQA=8`) | `pp512 @ d4096` (t/s) | Decode Route (`q_tokens=1`) | `tg16 @ d4096` (t/s) |
| --- | --- | --- | --- | ---: | --- | ---: |
| `25d28ce07` `-ctk turbo4 -ctv turbo3` (`AA=0`) | none | `turbo4 / turbo3` | `VEC` (`ntiles=4096, parallel_blocks=2, grf=128`) | `141.37` | `VEC` | `33.20` |
| `origin/master` (`0ff1cac44`) `-ctk turbo4 -ctv turbo3` (default) | `moe-v-floor` (`V: turbo3 -> turbo4`) | `turbo4 / turbo4` | **`VEC`** (`ntiles=4096, parallel_blocks=1, grf=128`) | `194.35` | `VEC` (`TURBO4_V4`) | `44.42` |
| `origin/master` (`0ff1cac44`) `-ctk turbo4 -ctv turbo3` (`AA=0 VF=0`) | none | `turbo4 / turbo3` | **`VEC`** (`ntiles=4096, parallel_blocks=1, grf=128`) | `156.71` | `VEC` (`TURBO3_V4`) | `40.34` |
| `origin/master` (`0ff1cac44`) `-ctk turbo3 -ctv turbo3` (`AA=0 VF=0`) | none | `turbo3 / turbo3` | **`VEC`** (`ntiles=4096, parallel_blocks=1, grf=128`) | `191.59` | `VEC` (`TURBO3_V4`) | `42.82` |
| `origin/master` (`0ff1cac44`) `-ctk turbo3 -ctv turbo3` (default) | `auto-asymmetric` (`K -> q8_0`), `moe-v-floor` (`V -> turbo4`) | `q8_0 / turbo4` | **`ONEDNN`** | `1280.73` | `VEC` (`TURBO4_V4`) | `45.37` |
| `origin/master` (`0ff1cac44`) `-ctk turbo3 -ctv turbo3` (`VF=0`) | `auto-asymmetric` (`K -> q8_0`) | `q8_0 / turbo3` | **`ONEDNN`** | `1280.74` | `VEC` (`TURBO3_V4`) | `44.86` |
| `origin/master` (`0ff1cac44`) `-ctk q8_0 -ctv q8_0` | none | `q8_0 / q8_0` | **`ONEDNN`** | `1281.39` | `VEC` | `55.64` |

### Why `origin/master` Still Collapsed on `turbo4/turbo3` at `d=16384`

1. In `src/llama-kv-cache.cpp`, `llama_kv_cache_auto_asymmetric_turbo_k()` requires `type_k == type_v` (by design, so explicit asymmetric requests are honored), and runs before `llama_kv_cache_apply_moe_v_floor()`. Thus `-ctk turbo4 -ctv turbo3` keeps `K = turbo4` even when `TURBO_AUTO_ASYMMETRIC` is unset.
2. In `ggml/src/ggml-sycl/fattn-onednn.cpp`, PR #134 added `return !is_key || K->ne[0] < 256;` citing FellypeMelo's ADR-0009 (which measured drift in an FP16-accumulating TILE kernel). That rejected oneDNN SDPA for every Turbo-K config at `D = 256` and routed `pp512` to `BEST_FATTN_KERNEL_VEC` (`cols_per_block=2`, `ntiles_total=4096`).
3. At `D = 256`, `flash_attn_ext_vec` with `cols_per_block=2` holds `VKQ[2][64]` of `sycl::half2` (`512 B/lane`) plus `Q_reg[2][8]` (`64 B/lane`) inside DG2's 128-GRF budget (`256 B/lane`), spilling heavily on every iteration of the `n_kv` loop without XMX reuse or `TURBO3_V4`/`TURBO4_V4` (which only compile for `cols_per_block == 1`). On unmodified `origin/master` (`0ff1cac44`, `GRAPH=1`), `turbo4/turbo3` (`AA=0 VF=0`) reproduced the collapse directly: `pp512 @ d0 = 720.95 t/s` -> **`pp512 @ d16384 = 44.96 t/s`** (25.7x slower than `q8_0/q8_0` `1156.61 t/s`, timing out a 240 s cap before `tg128 @ d16384`).
4. In `fattn-onednn.cpp:build_sdpa()`, `bmm1` accumulates `score` in `dt::f32` (not FP16), and `VEC` itself already converts `Q` to `sycl::half2` and accumulates `VKQ` in `sycl::half2`. Removing the `K->ne[0] < 256` restriction allows eligible Turbo-K prefill at `D = 256` (`Q->ne[1] >= 32`, `K->ne[1] >= 512`) to use oneDNN SDPA.

## 2. Provisional Depth Sweep (`d0..d16384` and `d32768`, `-r 3`, `GGML_SYCL_ENABLE_GRAPH=1`)

Command (`d0..d16384`): `llama-bench -m Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf -ngl 99 -ncmoe 0 -fa 1 -p 512 -n 128 -d 0,4096,8192,16384 -r 3 -o json`

### Provisional `pp512` Prefill Throughput (t/s, Mean +/- SD)

| Arm (Build / Requested KV / Env) | Effective K / V | Prefill Route | `d=0` | `d=4096` | `d=8192` | `d=16384` | `d=32768` (`-b 512 -ub 256`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `25d28ce07` `q8_0/q8_0` | `q8_0 / q8_0` | `ONEDNN` | `1127.56 +/- 6.19` | `1342.53 +/- 8.09` | `1273.81 +/- 7.22` | `1110.95 +/- 33.44` | -- |
| Fix `q8_0/q8_0` | `q8_0 / q8_0` | `ONEDNN` | `1349.82 +/- 7.39` | `1351.85 +/- 10.84` | `1272.94 +/- 7.48` | `1162.02 +/- 6.83` | `724.63 +/- 3.57` |
| Fix `q4_0/q4_0` | `q4_0 / q4_0` | `ONEDNN` | `1351.13 +/- 6.45` | `1355.94 +/- 7.40` | `1272.53 +/- 12.71` | `1163.34 +/- 6.66` | `723.63 +/- 3.44` |
| Pre-fix `VEC` (`ONEDNN=0`, `r=1`) `t4/t3` (`AA=0 VF=0`) | `turbo4 / turbo3` | **`VEC`** | `723.09` | `157.62` | `86.46` | **`44.94`** | -- |
| Fix `t4/t3` (default) | `turbo4 / turbo4` | **`ONEDNN`** | `1340.77 +/- 8.89` | `1336.40 +/- 27.35` | `1281.48 +/- 6.04` | **`1180.66 +/- 6.49`** | -- |
| Fix `t4/t3` (`AA=0 VF=0 V4=1`) | `turbo4 / turbo3` | **`ONEDNN`** | `1257.22 +/- 53.81`* | `1345.33 +/- 8.53` | `1284.00 +/- 7.41` | **`1182.66 +/- 6.05`** | `722.86 +/- 6.00` |
| Fix `t4/t3` (`AA=0 VF=0 V4=0`) | `turbo4 / turbo3` | **`ONEDNN`** | `1340.69 +/- 7.75` | `1346.00 +/- 8.24` | `1282.33 +/- 8.47` | **`1182.68 +/- 6.63`** | -- |
| Fix `t3/t3` (default) | `q8_0 / turbo4` | **`ONEDNN`** | `1345.77 +/- 8.76` | `1352.96 +/- 9.69` | `1288.05 +/- 7.21` | **`1182.75 +/- 8.33`** | `728.97 +/- 2.36` |
| Fix `t3/t3` (`VF=0 V4=1`) | `q8_0 / turbo3` | **`ONEDNN`** | `1347.10 +/- 7.71` | `1353.55 +/- 7.97` | `1287.36 +/- 7.23` | **`1184.53 +/- 6.25`** | -- |
| Fix `t3/t3` (`VF=0 V4=0`) | `q8_0 / turbo3` | **`ONEDNN`** | `1345.26 +/- 8.60` | `1333.84 +/- 34.42` | `1287.10 +/- 7.51` | **`1183.71 +/- 6.46`** | -- |
| Fix `t3/t3` (`AA=0 VF=0 V4=1`) | `turbo3 / turbo3` | **`ONEDNN`** | `1341.49 +/- 8.76` | `1281.82 +/- 39.47` | `1280.81 +/- 5.69` | **`1181.25 +/- 6.64`** | -- |
| Fix `t3/t3` (`AA=0 VF=0 V4=0`) | `turbo3 / turbo3` | **`ONEDNN`** | `1308.04 +/- 19.70` | `1344.12 +/- 10.44` | `1280.03 +/- 7.40` | **`1156.80 +/- 34.67`** | -- |

### Provisional `tg128` Decode Throughput (t/s, Mean +/- SD) and `GGML_SYCL_TURBO3_V4` A/B

| Arm (Build / Requested KV / Env) | Effective K / V | `TURBO3_V4` | `d=0` | `d=4096` | `d=8192` | `d=16384` | `d=32768` (`-b 512 -ub 256`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `25d28ce07` `q8_0/q8_0` | `q8_0 / q8_0` | N/A | `59.68 +/- 0.10` | `58.58 +/- 0.32` | `52.55 +/- 1.51` | `44.23 +/- 1.79` | -- |
| Fix `q8_0/q8_0` | `q8_0 / q8_0` | N/A | **`68.59 +/- 0.09`** | **`66.62 +/- 0.40`** | **`62.23 +/- 0.40`** | **`56.81 +/- 0.21`** | **`44.72 +/- 5.19`**\* |
| Fix `q4_0/q4_0` | `q4_0 / q4_0` | N/A | `65.99 +/- 0.15` | `63.94 +/- 0.34` | `52.00 +/- 5.32`\* | `52.64 +/- 0.20` | `43.44 +/- 0.37` |
| Pre-fix `VEC` (`ONEDNN=0`, `r=1`) `t4/t3` (`AA=0 VF=0`) | `turbo4 / turbo3` | `1` (default) | `62.46` | `48.91` | `44.46` | `35.54` | -- |
| Fix `t4/t3` (default) | `turbo4 / turbo4` | N/A (`TURBO4_V4=1`) | `63.41 +/- 0.41` | `50.46 +/- 0.33` | `45.97 +/- 0.19` | `37.12 +/- 0.11` | -- |
| Fix `t4/t3` (`AA=0 VF=0 V4=1`) | `turbo4 / turbo3` | **`1`** | `55.59 +/- 5.35`\* | **`48.94 +/- 0.23`** (`+6.3%`) | **`44.51 +/- 0.16`** (`+10.0%`) | **`35.66 +/- 0.11`** (`+15.3%`) | `25.02 +/- 0.08` |
| Fix `t4/t3` (`AA=0 VF=0 V4=0`) | `turbo4 / turbo3` | `0` | `61.45 +/- 0.07` | `46.06 +/- 0.10` | `40.46 +/- 0.20` | `30.94 +/- 0.10` | -- |
| Fix `t3/t3` (default) | `q8_0 / turbo4` | N/A (`TURBO4_V4=1`) | `64.72 +/- 0.20` | `51.45 +/- 0.22` | `46.89 +/- 0.20` | `38.07 +/- 0.09` | `27.67 +/- 0.08` |
| Fix `t3/t3` (`VF=0 V4=1`) | `q8_0 / turbo3` | **`1`** | `64.24 +/- 0.09` | **`50.91 +/- 0.24`** (`+10.5%`) | **`46.39 +/- 0.21`** (`+14.6%`) | **`37.07 +/- 0.48`** (`+14.6%`) | -- |
| Fix `t3/t3` (`VF=0 V4=0`) | `q8_0 / turbo3` | `0` | `61.78 +/- 0.05` | `46.09 +/- 0.34` | `40.48 +/- 1.25` | `32.36 +/- 0.08` | -- |
| Fix `t3/t3` (`AA=0 VF=0 V4=1`) | `turbo3 / turbo3` | **`1`** | `52.22 +/- 4.06`\* | **`47.96 +/- 0.41`** (`+3.2%`) | **`43.61 +/- 0.16`** (`+4.7%`) | **`33.41 +/- 0.31`** (`+5.2%`) | -- |
| Fix `t3/t3` (`AA=0 VF=0 V4=0`) | `turbo3 / turbo3` | `0` | `61.05 +/- 0.18` | `46.49 +/- 0.20` | `41.65 +/- 0.20` | `31.76 +/- 0.19` | -- |

\*High-variance points (raw 3-rep samples, cause unknown):
- `q4_0/q4_0 tg128@d8192`: `[58.06, 48.09, 49.85]`
- `turbo4/turbo3 V4=1 pp512@d0`: `[1253.31, 1312.89, 1205.47]`; `tg128@d0`: `[51.57, 53.54, 61.66]` (separate `-r 1` run gave `1322.89` / `62.36`)
- `turbo3/turbo3 V4=1 tg128@d0`: `[56.49, 48.40, 51.77]` (separate `-r 1` run gave `62.34`)
- `q8_0/q8_0 tg128@d32768`: `[38.75, 48.19, 47.21]` (median `47.21`)

## 2a. Repeat with privileged DRM client checks (2026-12-22, A770, xe)

This repeat used the model and driver above, with the staging fix in
`43300deccc`. The build predates the commit, so its JSON reports the parent
`7b25da2f1c`. The executable SHA-256 matches the patched entry above. The
rebuilt `libggml-sycl.so` SHA-256 is
`92e40da6bdffa423c320d3fe28c5c02e327e5530052386cbeeb984ad11266bed`.

The service was inactive. [gpu_tenancy.py](../../../scripts/perf/gpu_tenancy.py)
read the privileged DRM client list before and after each run and about every
two seconds during it. An initial attempt stopped when another client appeared.
Every run below started and ended with an empty list, showed only the benchmark
at active samples, completed within 600 seconds and had no new `xe` or `i915`
faults in `dmesg`. Other CPU jobs were running. Three repetitions per process
do not measure variation between launches or guarantee a stable speedup.

Common flags were `-ngl 99 -ncmoe 0 -fa 1 -r 3 -o json --progress` with
`GGML_SYCL_ENABLE_GRAPH=1 TURBO_AUTO_ASYMMETRIC=0 TURBO_MOE_V_FLOOR=0`.
ON and V4 below set `GGML_SYCL_FA_ONEDNN` and `GGML_SYCL_TURBO3_V4`.
At `-d 16384 -b 2048 -ub 512` the oneDNN runs used `-p 512 -n 128` and
the VEC prefill control used `-p 512 -n 0`. At `-d 32768` the decode
runs used `-b 512 -ub 256 -p 0 -n 128`.

| Depth | Test | K/V | ON | V4 | Samples (t/s) | Mean +/- SD (t/s) |
| ---: | --- | --- | ---: | ---: | --- | ---: |
| 16384 | pp512 | `turbo4/turbo3` | 1 | 1 | 1060.09, 879.56, 1112.79 | 1017.48 +/- 122.32 |
| 16384 | tg128 | `turbo4/turbo3` | 1 | 1 | 35.42, 31.77, 34.10 | 33.76 +/- 1.84 |
| 16384 | pp512 | `turbo4/turbo3` | 0 | 1 | 44.8488, 44.8454, 44.8534 | 44.849 +/- 0.004 |
| 16384 | pp512 | `turbo4/turbo3` | 1 | 0 | 1106.13, 1108.02, 1115.19 | 1109.78 +/- 4.78 |
| 16384 | tg128 | `turbo4/turbo3` | 1 | 0 | 30.57, 30.90, 30.77 | 30.74 +/- 0.17 |
| 32768 | tg128 | `q8_0/q8_0` | 1 | - | 47.70, 48.33, 47.13 | 47.72 +/- 0.60 |
| 32768 | tg128 | `q4_0/q4_0` | 1 | - | 43.80, 43.39, 43.51 | 43.57 +/- 0.21 |
| 32768 | tg128 | `turbo4/turbo3` | 1 | 1 | 23.86, 22.83, 24.77 | 23.82 +/- 0.97 |

With V4 held on, the oneDNN/VEC prefill ratio was 22.7x. The oneDNN mean
includes the 879.56 t/s sample. With oneDNN held on, the V4 decode means
were 30.74 t/s (off) and 33.76 t/s (on). The V4 switch only affects
single-query decode, so the difference between the two oneDNN prefill
rows also illustrates run variability.

## 3. Correctness and Paired `c=16384` KLD Verification (`D=256`)

### 3a. CPU-vs-SYCL Oracle (`test-sycl-turbo-correctness`, `LLAMA_TEST_TURBO_FA=1`)

Both default (`GGML_SYCL_FA_ONEDNN=1`) and `GGML_SYCL_FA_ONEDNN=0` passed **`0 GATE-FAIL, 0 XPASS, 6 xfail, 0 SKIP`**. Section `[5c]` (`n_q=64, GQA=4:1, n_kv=512, D=256`):

| Probe (`D=256`, `n_q=64`, `GQA 4:1`, `n_kv=512`) | Route | `nmse` | `max_abs` | `cosine` | `norm(test)/norm(ref)` |
| --- | --- | ---: | ---: | ---: | ---: |
| `turbo3_0` (pre-fix `origin/master` / `ONEDNN=0`) | `VEC` | `6.473e-02` | `1.145e-01` | `0.967473` | `0.9946` |
| `turbo3_0` (patched `fattn-onednn.cpp`) | **`ONEDNN`** | `6.473e-02` | `1.146e-01` | `0.967473` | `0.9945` |
| `turbo4_0` (pre-fix `origin/master` / `ONEDNN=0`) | `VEC` | `1.851e-02` | `5.118e-02` | `0.990740` | `0.9992` |
| `turbo4_0` (patched `fattn-onednn.cpp`) | **`ONEDNN`** | `1.851e-02` | `5.115e-02` | `0.990740` | `0.9992` |

The follow-up at `43300deccc` checks the selector and scratch allocation on
the attention node before inverse WHT. With `GGML_SYCL_ENABLE_VMM=0` and
`GGML_SYCL_FA_PROFILE=1`, both oracle runs again had zero gate failures,
zero unexpected passes and six expected failures. The new `D=256` Turbo4
case uses eight query heads and two KV heads interleaved by token. The trace
showed ONEDNN with `GGML_SYCL_FA_ONEDNN=1` and VEC with it set to `0`.
Both runs gave cosine 0.990685 against the CPU F16 reference.

A separate temporary harness called the oneDNN entry point directly with
reservation disabled and a pool that returned null at one allocation per
process (Q, K, V, scale or output). Each of the five `turbo4/turbo3` runs
logged `std::bad_alloc`, set the per-device SDPA failure flag and matched
all 65,536 native VEC output values. The harness simulated allocation
failure without exhausting VRAM.

### 3b. Prefill `c=16384` Paired KLD (`-b 512 -ub 256`, `-ncmoe 8`, `wiki.test.raw`, `--chunks 1`, 8,191 Scored Tokens)

Validates the `ONEDNN` Turbo-K `D=256` prefill fix against `f16`, `q8_0`, and `VEC` (`GGML_SYCL_FA_ONEDNN=0`). Base `f16` `Mean PPL = 4.3112 +/- 0.1082`; base `q8_0` `Mean PPL = 4.3123 +/- 0.1084`.

| Candidate vs Base | PPL | `ln(PPL(Q)/PPL(base))` | Mean KLD (+/- SE) | Median KLD | 99.9% KLD | Max KLD | RMS dp (%) | Same Top-1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q8_0/q8_0` vs `f16` | `4.3159` | `0.00109 +/- 0.00127` | `0.00409 +/- 0.00015` | `0.00092` | `0.1562` | `0.4990` | `1.920` | `97.693 +/- 0.166` |
| `q4_0/q4_0` vs `f16` | `4.3478` | `0.00847 +/- 0.00268` | `0.02018 +/- 0.00058` | `0.00652` | `0.6246` | `1.4835` | `4.525` | `94.323 +/- 0.256` |
| `q8_0/turbo4` (default `t3/t3`) vs `f16` | `4.3343` | `0.00534 +/- 0.00213` | `0.01244 +/- 0.00046` | `0.00392` | `0.6110` | `1.4359` | `3.531` | `95.874 +/- 0.220` |
| `q8_0/turbo4` (default `t3/t3`) vs `q8_0` | `4.3297` | `0.00402 +/- 0.00220` | `0.01190 +/- 0.00040` | `0.00394` | `0.3048` | `1.5362` | `3.507` | `95.678 +/- 0.225` |
| `q8_0/turbo3` (`VF=0`) vs `f16` | `4.3263` | `0.00351 +/- 0.00281` | `0.02347 +/- 0.00075` | `0.00876` | `0.5817` | `3.7339` | `4.854` | `94.262 +/- 0.257` |
| **`turbo4/turbo3` (`ONEDNN` fix) vs `f16`** | **`4.3238`** | **`0.00292 +/- 0.00297`** | **`0.02608 +/- 0.00066`** | **`0.01026`** | **`0.7676`** | `1.8600` | **`5.115`** | **`94.006 +/- 0.262`** |
| `turbo4/turbo3` (`ONEDNN` fix) vs `q8_0` | `4.3280` | `0.00363 +/- 0.00312` | `0.02628 +/- 0.00064` | `0.01000` | `0.6257` | `1.7676` | `5.128` | `93.700 +/- 0.268` |
| **`turbo4/turbo3` (`VEC`, `ONEDNN=0`) vs `f16`** | `4.3215` | `0.00240 +/- 0.00303` | `0.02693 +/- 0.00068` | `0.01032` | `0.7469` | `1.3647` | `5.239` | `93.945 +/- 0.264` |
| `turbo4/turbo3` (`VEC`) vs `turbo4/turbo3` (`ONEDNN`) | `4.3367` | `-0.00068 +/- 0.00241` | `0.01575 +/- 0.00050` | `0.00493` | `0.7179` | `1.2743` | `4.070` | `95.397 +/- 0.232` |
| `turbo3/turbo3` (`ONEDNN` fix) vs `f16` | `4.3112` | `0.00001 +/- 0.00350` | `0.03372 +/- 0.00086` | `0.01274` | `0.8316` | `2.8975` | `5.759` | `93.175 +/- 0.279` |

The two routes had similar mean KLD against F16 (0.02608 for oneDNN and
0.02693 for VEC). Direct VEC versus oneDNN comparison gave mean KLD
0.01575 +/- 0.00050, maximum KLD 1.2743 and 95.397% top-1 agreement.
Without a same-route repeat, the data cannot separate run-to-run variation
from the effects of FP16 staging or other differences between kernels.

### 3c. Single-Query Decode `c=16384` Paired KLD (`-b 1 -ub 1`, `-ncmoe 1`, `wiki.test.raw`, `--chunks 1`, 8,191 Scored Tokens)

Because `GGML_SYCL_TURBO3_V4` only executes when `Q->ne[1] == 1` (`cols_per_block == 1`), single-token decode (`-b 1 -ub 1`) is required to exercise it directly. A `GGML_SYCL_FA_PROFILE=1` probe confirmed `GGML_SYCL_TURBO3_V4: head_dim=256` fires under `V4=1` (60 recorded launches before graph replay on `c=256`) and 0 times under `V4=0`. Base `f16` `Mean PPL = 4.3134 +/- 0.1084`; base `q8_0` `Mean PPL = 4.3123 +/- 0.1084`.

| Candidate (`AA=0 VF=0`) vs Base (`-b 1 -ub 1`, `c=16384`) | PPL | `ln(PPL(Q)/PPL(base))` | Mean KLD (+/- SE) | Median KLD | 99.9% KLD | Max KLD | RMS dp (%) | Same Top-1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `turbo4/turbo3` (`TURBO3_V4=1`) vs `f16` | `4.3499` | `0.00844 +/- 0.00295` | `0.026101 +/- 0.000634` | `0.009857` | `0.649542` | `2.192797` | `5.127` | `93.859 +/- 0.265` |
| `turbo4/turbo3` (`TURBO3_V4=0`) vs `f16` | `4.3499` | `0.00844 +/- 0.00295` | `0.026101 +/- 0.000634` | `0.009857` | `0.649542` | `2.192797` | `5.127` | `93.859 +/- 0.265` |
| `turbo4/turbo3` (`TURBO3_V4=1`) vs `q8_0` | `4.3499` | `0.00869 +/- 0.00303` | `0.026061 +/- 0.000596` | `0.009878` | `0.606705` | `1.639220` | `5.165` | `93.761 +/- 0.267` |
| **`turbo4/turbo3` (`TURBO3_V4=0`) vs `turbo4/turbo3` (`TURBO3_V4=1`)** | `4.3499` | `0.00100 +/- 0.00056` | **`0.000000 +/- 0.000000`** | **`0.000000`** | `0.000049` | `0.000057` | `0.001` | **`100.000 +/- 0.000`** |

The two mean KLDs against F16 agree to six decimal places. The direct mean KLD
rounded to 0.000000, with 100.000% top-1 agreement, maximum KLD 0.000057 and
RMS probability difference 0.001%. [`llama-perplexity`](../../../tools/perplexity/perplexity.cpp)
clamps the reference logit range to 16 and serializes log probabilities as
`uint16_t`. These aggregates do not establish bitwise equality of raw logits.

## 4. Arc A770 KV Settings for Ornith v2

The [cold-start study, Section 4](ornith-kld-vram-depth-ab-2026-12-21.md)
measured the following configurations on a 16 GiB A770. Use `-np 1` for
single-slot serving to stay within the single-sequence memory budget.

| Context | KV flags | Cold-start settings |
| --- | --- | --- |
| Through 32k | `-ctk q8_0 -ctv q8_0` | At 32k use `-ncmoe 0 -b 512 -ub 256` or `-ncmoe 1 -b 2048 -ub 512`. |
| 64k | `-ctk q4_0 -ctv q4_0` | Use `-ncmoe 0 -b 512 -ub 256`. |

At `c=33280`, a cold `q8_0` launch with `-ncmoe 0 -b 2048 -ub 512` ran out of
memory during lazy weight reordering. Starting a depth sweep at zero can hide
that failure because the weights are already reordered by the 32k step.

At `c=16384` the mean KLD against F16 was 0.00409 for `q8_0`, 0.02018 for
`q4_0` and 0.02608 for `turbo4/turbo3` with oneDNN. Those quality measurements
do not extend to 64k. The original speed comparisons in Section 2 are provisional.
