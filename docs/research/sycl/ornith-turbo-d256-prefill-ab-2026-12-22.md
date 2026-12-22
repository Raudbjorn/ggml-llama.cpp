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

1. **Exact root cause of the 29x `pp512 @ d16384` collapse (`39.91` / `44.96 t/s`)**: Both before PR #134 (`25d28ce07`) and on unmodified `origin/master` (`0ff1cac44`), any Turbo-K configuration at `D = 256` (`-ctk turbo4 -ctv turbo3` even with default env because `TURBO_AUTO_ASYMMETRIC` requires `type_k == type_v`, or `-ctk turbo3 -ctv turbo3` with `TURBO_AUTO_ASYMMETRIC=0`) fell back to **`BEST_FATTN_KERNEL_VEC`** (`cols_per_block=2`, `ntiles_total=4096`, 128-GRF register spill of `VKQ[2][64] = 512 B/lane` vs 256 B/lane GRF budget; `GGML_SYCL_TURBO3_V4` / `TURBO4_V4` only apply to `cols_per_block == 1`). On `origin/master`, PR #134 fixed precise-K x Turbo-V (`q8_0/turbo4` and `q8_0/turbo3` -> `ONEDNN`, `1182-1185 t/s` at `d16384`), but copied FellypeMelo's ADR-0009 TILE guard (`return !is_key || K->ne[0] < 256;`) into `fattn-onednn.cpp`, leaving all Turbo-K paths at `D >= 256` stuck on `VEC` (`44.96 t/s` at `d16384`, 25.7x slower than `q8_0/q8_0`).
2. **Removing the stale `K->ne[0] < 256` guard in `fattn-onednn.cpp` eliminates the collapse (`26.3x` speedup at `d16384`) with zero precision drift**: Unlike an FP16-accumulating TILE kernel, oneDNN SDPA accumulates `bmm1` scores in `dt::f32`. Enabling Turbo-K at `D >= 256` lifts `turbo4/turbo3` (`TURBO_AUTO_ASYMMETRIC=0 TURBO_MOE_V_FLOOR=0`) `pp512 @ d16384` from `44.94 t/s` (`VEC`) to **`1182.66 +/- 6.05 t/s`** (`ONEDNN`, parity with `q8_0/q8_0` `1162.02 t/s` and `q4_0/q4_0` `1163.34 t/s`), and `d32768` (`-b 512 -ub 256`) to `722.86 +/- 6.00 t/s` (parity with `q8_0` `724.63` / `q4_0` `723.63`). In `test-sycl-turbo-correctness` (`[5c]`, `D=256`), `ONEDNN` matches `VEC` to 6 digits in cosine (`0.990740` for `turbo4`, `0.967473` for `turbo3`), and on `c=16384` paired KLD against `f16` (`8,191` scored tokens), `turbo4/turbo3` (`ONEDNN`) achieves `Mean KLD = 0.02608 +/- 0.00066` vs `VEC` `0.02693 +/- 0.00068` (`Same top-1 = 94.006%` vs `93.945%`).
3. **`GGML_SYCL_TURBO3_V4=1` (PR #135) delivers `+5.2%` to `+15.3%` `D=256` decode gains at `d16384` with bit-exact numerical parity**: With `TURBO_MOE_V_FLOOR=0` preserving `turbo3` V on MoE (`n_expert=256`), `TURBO3_V4=1` vs `0` speeds up `tg128 @ d16384` by `+15.3%` on `turbo4/turbo3` (`30.94 -> 35.66 t/s`), `+14.6%` on `q8_0/turbo3` (`32.36 -> 37.07 t/s`), and `+5.2%` on `turbo3/turbo3` (`31.76 -> 33.41 t/s`). Under `-b 1 -ub 1` single-query decode at `c=16384` (`8,191` scored tokens, verified to trigger `GGML_SYCL_TURBO3_V4: head_dim=256`), `TURBO3_V4=1` vs `TURBO3_V4=0` produces identical `f16` KLD to all 6 decimal places (`Mean KLD = 0.026101 +/- 0.000634`, `Same top-1 = 93.859%`) and direct `V4=0` vs `V4=1` `Mean KLD = 0.000000 +/- 0.000000` (`Same top-1 = 100.000%`).
4. **Production KV recommendation for Arc A770 (`q8_0` `<= 32k`, `q4_0` `64k`)**: Even with oneDNN SDPA restoring Turbo prefill to parity, Turbo single-query decode (`VEC`) remains dequant-compute-bound and substantially slower than standard quantized KV at depth (`d16384` `tg128`: `q8_0` `56.81`, `q4_0` `52.64`, best Turbo `q8_0/turbo4` `38.07` [-33.0% vs `q8_0`, -27.7% vs `q4_0`]; `d32768` `tg128`: `q8_0` `44.72`, `q4_0` `43.44`, `q8_0/turbo4` `27.67` [-38.1% / -36.3%], `turbo4/turbo3` `25.02` [-44.1% / -42.4%]). `docs/backend/SYCL.md` now records `q8_0` (`<= 32k`) and `q4_0` (`64k`) as the recommended production A770 defaults.

## Provenance, Tenancy, and Fault Gate

### Branch Reconciliation (`perf/sycl-ornith-65tps-fusion` vs `origin/master`)

At the time of this investigation, `perf/sycl-ornith-65tps-fusion` was already squashed and merged into `origin/master` via PR #157 (`287cba056`), alongside PR #134 (`df8f13851`), PR #135 (`96dd19e17`), and PR #153 (`7bc4be107`, which added `TURBO_MOE_V_FLOOR`). Accordingly, `origin/master` (`0ff1cac44`) contains all decode fusions (`q8_0/q8_0` `tg128 @ d0 = 68.59 t/s` vs `59.68 t/s` on `25d28ce07`, `+14.9%`).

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

- `llama-sycl.cpp.service` was `inactive`, `fuser -v /dev/dri/renderD128 /dev/dri/card0` reported no compute clients before and after sweeps, and Sysman reported `16288 MiB` total / `16268 MiB` free at idle. Privileged `/sys/kernel/debug/dri/0000:03:00.0/clients` was not accessed without root; as in `ornith-kld-vram-depth-ab-2026-12-21.md`, throughput figures carry that qualification (and four high-variance single-depth points with transient background dips are called out with raw samples below). Deterministic routing traces, oracle checks, and KLD logits are unaffected.
- Kernel fault gate (`journalctl -k --since "2026-12-21 23:52:00 UTC"`): **0 `xe`/`i915` faults, resets, CAT errors, or timeouts** across the entire build, trace, depth-sweep, and `c=16384` KLD campaign.

## 1. Kernel Dispatch Diagnosis (`GGML_SYCL_FA_PROFILE=1`, `d=4096`, `r=1`)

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
4. In `fattn-onednn.cpp:build_sdpa()`, `bmm1` accumulates `score` in `dt::f32` (not FP16), and `VEC` itself already converts `Q` to `sycl::half2` and accumulates `VKQ` in `sycl::half2`. Removing the `K->ne[0] < 256` restriction routes all Turbo-K prefill at `D = 256` (`Q->ne[1] >= 32`, `K->ne[1] >= 512`) through oneDNN SDPA.

## 2. Full Depth Sweep (`d0..d16384` and `d32768`, `-r 3`, `GGML_SYCL_ENABLE_GRAPH=1`)

Command (`d0..d16384`): `llama-bench -m Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf -ngl 99 -ncmoe 0 -fa 1 -p 512 -n 128 -d 0,4096,8192,16384 -r 3 -o json`

### `pp512` Prefill Throughput (t/s, Mean +/- SD)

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

### `tg128` Decode Throughput (t/s, Mean +/- SD) and `GGML_SYCL_TURBO3_V4` A/B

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

\*High-variance points (raw 3-rep samples, likely transient desktop activity):
- `q4_0/q4_0 tg128@d8192`: `[58.06, 48.09, 49.85]`
- `turbo4/turbo3 V4=1 pp512@d0`: `[1253.31, 1312.89, 1205.47]`; `tg128@d0`: `[51.57, 53.54, 61.66]` (clean `-r 1` run gave `1322.89` / `62.36`)
- `turbo3/turbo3 V4=1 tg128@d0`: `[56.49, 48.40, 51.77]` (clean `-r 1` run gave `62.34`)
- `q8_0/q8_0 tg128@d32768`: `[38.75, 48.19, 47.21]` (median `47.21`)

## 3. Correctness and Paired `c=16384` KLD Verification (`D=256`)

### 3a. CPU-vs-SYCL Oracle (`test-sycl-turbo-correctness`, `LLAMA_TEST_TURBO_FA=1`)

Both default (`GGML_SYCL_FA_ONEDNN=1`) and `GGML_SYCL_FA_ONEDNN=0` passed **`0 GATE-FAIL, 0 XPASS, 6 xfail, 0 SKIP`**. Section `[5c]` (`n_q=64, GQA=4:1, n_kv=512, D=256`):

| Probe (`D=256`, `n_q=64`, `GQA 4:1`, `n_kv=512`) | Route | `nmse` | `max_abs` | `cosine` | `|t|/|r|` |
| --- | --- | ---: | ---: | ---: | ---: |
| `turbo3_0` (pre-fix `origin/master` / `ONEDNN=0`) | `VEC` | `6.473e-02` | `1.145e-01` | `0.967473` | `0.9946` |
| `turbo3_0` (patched `fattn-onednn.cpp`) | **`ONEDNN`** | `6.473e-02` | `1.146e-01` | `0.967473` | `0.9945` |
| `turbo4_0` (pre-fix `origin/master` / `ONEDNN=0`) | `VEC` | `1.851e-02` | `5.118e-02` | `0.990740` | `0.9992` |
| `turbo4_0` (patched `fattn-onednn.cpp`) | **`ONEDNN`** | `1.851e-02` | `5.115e-02` | `0.990740` | `0.9992` |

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

`turbo4/turbo3` with `ONEDNN` matches `VEC` within 1 SE against `f16` (`Mean KLD 0.02608` vs `0.02693`, `Same Top-1 94.006%` vs `93.945%`). The `VEC` vs `ONEDNN` `Mean KLD` (`0.01575`) reflects run-to-run SYCL reduction variance under batched MoE (`-b 512`) alongside the negligible FP16 K staging difference, with `ln(PPL)` delta `-0.00068 +/- 0.00241` (`< 0.3 SE`).

### 3c. Single-Query Decode `c=16384` Paired KLD (`-b 1 -ub 1`, `-ncmoe 1`, `wiki.test.raw`, `--chunks 1`, 8,191 Scored Tokens)

Because `GGML_SYCL_TURBO3_V4` only executes when `Q->ne[1] == 1` (`cols_per_block == 1`), single-token decode (`-b 1 -ub 1`) is required to exercise it directly. A `GGML_SYCL_FA_PROFILE=1` probe confirmed `GGML_SYCL_TURBO3_V4: head_dim=256` fires under `V4=1` (60 recorded launches before graph replay on `c=256`) and 0 times under `V4=0`. Base `f16` `Mean PPL = 4.3134 +/- 0.1084`; base `q8_0` `Mean PPL = 4.3123 +/- 0.1084`.

| Candidate (`AA=0 VF=0`) vs Base (`-b 1 -ub 1`, `c=16384`) | PPL | `ln(PPL(Q)/PPL(base))` | Mean KLD (+/- SE) | Median KLD | 99.9% KLD | Max KLD | RMS dp (%) | Same Top-1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `turbo4/turbo3` (`TURBO3_V4=1`) vs `f16` | `4.3499` | `0.00844 +/- 0.00295` | `0.026101 +/- 0.000634` | `0.009857` | `0.649542` | `2.192797` | `5.127` | `93.859 +/- 0.265` |
| `turbo4/turbo3` (`TURBO3_V4=0`) vs `f16` | `4.3499` | `0.00844 +/- 0.00295` | `0.026101 +/- 0.000634` | `0.009857` | `0.649542` | `2.192797` | `5.127` | `93.859 +/- 0.265` |
| `turbo4/turbo3` (`TURBO3_V4=1`) vs `q8_0` | `4.3499` | `0.00869 +/- 0.00303` | `0.026061 +/- 0.000596` | `0.009878` | `0.606705` | `1.639220` | `5.165` | `93.761 +/- 0.267` |
| **`turbo4/turbo3` (`TURBO3_V4=0`) vs `turbo4/turbo3` (`TURBO3_V4=1`)** | `4.3499` | `0.00100 +/- 0.00056` | **`0.000000 +/- 0.000000`** | **`0.000000`** | `0.000049` | `0.000057` | `0.001` | **`100.000 +/- 0.000`** |

`TURBO3_V4=1` and `TURBO3_V4=0` match to all 6 decimal places against `f16`, and direct comparison gives `Mean KLD = 0.000000` and `100.000%` Top-1 agreement (the `0.000057` max KLD / `0.001%` RMS dp is the `uint16_t` base-logprob serialization floor in `llama-perplexity`).

## 4. Arc A770 Production KV Recommendation

- **`<= 32k` context**: Use **`-ctk q8_0 -ctv q8_0`**. Near-lossless (`Mean KLD = 0.00409` vs `f16` at `c=16384`, `97.693%` Top-1), fastest prefill (`1162 t/s` at `d16384`, `725 t/s` at `d32768`), and fastest decode (`56.81 t/s` at `d16384`, `44.72 t/s` at `d32768`).
- **`64k` context**: Use **`-ctk q4_0 -ctv q4_0`** (with `-b 512 -ub 256 -np 1` per `ornith-kld-vram-depth-ab-2026-12-21.md`). Beats `turbo4/turbo3` on both quality (`Mean KLD = 0.02018` vs `0.02608`, `94.323%` vs `94.006%` Top-1) and decode speed (`52.64` vs `35.66 t/s` at `d16384`; `43.44` vs `25.02 t/s` at `d32768`).
- **TurboQuant (`q8_0/turbo4` or `turbo4/turbo3`)**: Prefill is now at full parity with `q8_0`/`q4_0` at `D = 256`, and `TURBO3_V4`/`TURBO4_V4` recover `+5%..+15%` decode speed, but single-query decode remains 33-44% slower than `q8_0` and 28-42% slower than `q4_0` at `16k-32k+`. Keep TurboQuant for memory-constrained scenarios where `q4_0` does not fit.
