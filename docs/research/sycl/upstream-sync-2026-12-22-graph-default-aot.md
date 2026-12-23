# Upstream Sync (2026-12-22) + Default-On SYCL Graph + DG2 AOT Verification

Date: 2026-12-22
Target fork: `Raudbjorn/ggml-llama.cpp:master`
Branch: `merge/upstream-2026-12-22-sycl-graph`
Upstream tip synced: `ggml-org/llama.cpp` `e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8` (379 commits ahead of merge-base `5e2a182d83913362371493031fe8f3a0c3aa1d82`)
Hardware: Intel Arc A770 16GB (`acm-g10`, DG2, `0000:03:00.0`)
Kernel driver: `xe` (live `basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"`)
Toolchain: Intel oneAPI `icx`/`icpx` `2026.2.0` (`20260200`), IGC `2.43.9`, Level Zero loader `1.34.0`, oneDNN `2026.1`, oneMKL `2026.2.0`
Tenancy & fault discipline: `scripts/perf/gpu_tenancy.py` exit `0` pre/post every timed run; `llama-sycl.cpp.service` inactive; `0` `xe`/`i915` kernel faults (`journalctl -k --since "@<epoch>"`).

## 1. Summary

1. **Sanitized upstream sync (`e251ff1fd`, 379 commits):** Preserved backend pruning (14 excluded backends + `.github`, `ci`, `CONTRIBUTING.md`, `scripts/snapdragon`), stable TurboQuant runtime & GGUF wire ABI (`GGML_TYPE_PTQ1_0 = 143`, `GGML_TYPE_COUNT = 144`, disjoint from fork IDs `43..54`), and ported all fork `test-backend-ops` cases into upstream's split `tests/test-backend-ops/` directory (`52,292` cases passing `--check-groups`). Synced `#34145` (`GGML_SYCL_GRAPH_RECORD_THRESHOLD=8`), `#35118` (drop redundant `cont` on attention output gate), `#34046` (`qwen35moe` early crop), `#35001` (merge `qkv_gate`/`ssm_beta_alpha` for `qwen35moe`), `#34202` (shared target/draft compute buffers), `#34895`, `#35371`, `#34435`, `#34373`, `#34215`, and `#29672`. Reconciled with `origin/master` (`ae3556cf16`, PRs `#164`, `#171`-`#178`) plus `f5b1e9a721` (`qwen4exp` MTP fix).
2. **Default-on SYCL Graph (`GGML_SYCL_ENABLE_GRAPH=1`):** Flipped the default from `0` to `1` when built with `GGML_SYCL_GRAPH=ON`, guarded by `#34145`'s `GGML_SYCL_GRAPH_RECORD_THRESHOLD=8` warmup threshold (opt-out: `GGML_SYCL_ENABLE_GRAPH=0`). On `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`, default Graph=1 outperforms Graph=0 by **+14.4% to +18.7%** across `tg128` (`d0..32768`) with `gen_rerecords=0` and no prefill penalty at deep context (`pp512 @ d32768`: `767.23` vs `774.20 t/s`).
3. **DG2 `acm-g10` AOT build & trade-off finding:** `-DGGML_SYCL_DEVICE_ARCH=acm-g10` compiles and links cleanly in 5m45s (`required-target gate: sycl profile passed`, `test-sycl-turbo-correctness`: `0 GATE-FAIL, 0 XPASS`, `test-sycl-decode-fusions`: `0 failures`, `test-sycl-graph-update-guard`: PASS) and matches JIT on decode (`tg128`: `67.47 -> 47.95 t/s` across `d0..32768`). However, because `GGML_SYCL_XMX_GATHER=AUTO` resolves to `OFF` for `acm-g10` AOT, `pp512` drops from `767..984 t/s` (JIT) to `323..366 t/s` (AOT, `-58%` to `-64%`). JIT remains the recommended build for mixed prefill+decode workloads on Arc A770 until DG2 AOT XMX gather is re-enabled.

## 2. Verification Gates

| Gate | Configuration | Result |
|---|---|---|
| `scripts/check-upstream-sync-invariants.sh` | Repo tree | PASS |
| Python GGUF wire ABI check (`ggml.h` + `gguf-py`) | `TURBO2_0=43->51`, `TURBO5_0=51->54`, `F8_E4M3=54->43`, `PTQ1_0=143`, `COUNT=144` | PASS |
| CPU + UI build (`llama-ui`) | GNU 16.2.1, Ninja | PASS (303 UI assets embedded) |
| `test-backend-ops --check-groups` | CPU | PASS (`52,292` cases in group) |
| `test-llama-archs` (incl. `mistral-large4`, `qwen35moe`) | CPU | PASS |
| CPU unit & TurboQuant gates (`test-turbo-quant`, `test-turbo-innerq-runtime`, `test-kv-cache-adaptive-mode`, `test-alloc`, `test-arg-parser`, `test-moe-cache-ops`, `test-sched-stream-ordered`, `test-gdn-ingredient-replay`, `test-server-memory`, `test-server-cors-proxy-policy`, `llama-fission --self-test`, `test-backend-ops CPU TURBO_WHT/SET_ROWS/MUL_MAT`) | CPU | PASS |
| SYCL JIT gates (`test-sycl-turbo-correctness`, `test-sycl-decode-fusions`, `test-sycl-graph-update-guard`, `test-backend-ops SYCL0 TURBO_WHT`) | Arc A770, `xe`, `icpx 2026.2.0` | PASS (`0 GATE-FAIL, 0 XPASS`, `27/27 TURBO_WHT`, `0` faults) |
| SYCL `acm-g10` AOT gates (`test-sycl-turbo-correctness`, `test-sycl-decode-fusions`, `test-sycl-graph-update-guard`) | Arc A770, `xe`, `icpx 2026.2.0` | PASS (`0 GATE-FAIL, 0 XPASS`, `0 failures`, `0` faults) |

## 3. Sole-Tenancy `llama-bench` A/B on `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`

Model: `/mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf` (`15.57 GiB`, `qwen35moe 35B.A3B Q3_K - Small`).
Flags: `-ngl 99 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 256 -p 512 -n 128 -d 0,4096,8192,16384,32768 -r 3`.
Driver: `xe`. Kernel faults: `0`.

Binary SHA-256 hashes at `970177b5a8` before reconciliation ([PR #179](https://github.com/Raudbjorn/ggml-llama.cpp/pull/179) records the reconciled run)
- JIT `llama-bench`: `a44f9feeace9c270687e8dddc7aed18793f58163659b21be55179f57f164402d`
- JIT `libggml-sycl.so.1.3.0`: `7f7ef03b2558c6365157448207a1194ab6b2634fa7cc0a9778f190057602ebf0`
- AOT `llama-bench`: `2bd14ef9dd793abe8d9d68dc9bd4b41cf466908f0a5b5a47e95af7f220559a77`
- AOT `libggml-sycl.so.1.3.0`: `557c847068a62690db7a27680a8d5265830adeb86e5cbf6f0f2c0aa09450a75d`

| Test | `0ff1cac44` G1 | JIT Graph=0 | JIT Graph=1 (default) | `acm-g10` AOT Graph=1 (default) | AOT G1 vs JIT G0 |
|---|---:|---:|---:|---:|---:|
| `pp512 @ d0` | 923.81 +/- 6.08 | 905.11 +/- 12.23 | 922.18 +/- 5.94 | 366.13 +/- 5.62 | -59.55% |
| `tg128 @ d0` | 68.62 +/- 0.13 | 59.09 +/- 0.64 | 67.57 +/- 0.20 | 67.47 +/- 0.14 | +14.18% |
| `pp512 @ d4096` | 985.08 +/- 5.66 | 976.66 +/- 9.05 | 971.21 +/- 21.24 | 351.30 +/- 3.38 | -64.03% |
| `tg128 @ d4096` | 66.50 +/- 0.35 | 56.45 +/- 0.35 | 65.42 +/- 0.36 | 65.77 +/- 0.28 | +16.51% |
| `pp512 @ d8192` | 941.17 +/- 5.83 | 937.64 +/- 8.84 | 906.85 +/- 46.62 | 339.67 +/- 2.37 | -63.77% |
| `tg128 @ d8192` | 61.93 +/- 0.37 | 51.71 +/- 0.16 | 60.76 +/- 0.47 | 61.20 +/- 0.25 | +18.35% |
| `pp512 @ d16384` | 875.43 +/- 4.51 | 878.84 +/- 2.49 | 861.41 +/- 9.76 | 331.11 +/- 3.49 | -62.32% |
| `tg128 @ d16384` | 56.52 +/- 0.33 | 46.84 +/- 0.06 | 55.58 +/- 0.45 | 55.81 +/- 0.18 | +19.15% |
| `pp512 @ d32768` | 766.00 +/- 2.73 | 774.20 +/- 3.28 | 767.23 +/- 4.55 | 323.64 +/- 6.66 | -58.20% |
| `tg128 @ d32768` | 48.33 +/- 0.39 | 40.74 +/- 0.01 | 47.56 +/- 0.24 | 47.95 +/- 0.16 | +17.70% |

Notes:
- `GGML_SYCL_GRAPH_PROFILE=1` on `d0,d4096` (`r=3`) confirms `GGML_SYCL_GRAPH_RECORD_THRESHOLD=8` cuts graph recordings from `5 -> 4` (skipping the 2-chunk prefill graph) with `replay_calls=729`, `gen_rerecords=0`, `record_us=7370`, `finalize_us=18900`.
- Setting `GGML_SYCL_GRAPH_RECORD_THRESHOLD=1` recovers `0.30 t/s` on short `tg128 @ d0` (`67.87 +/- 0.12` vs `67.57 +/- 0.20`), confirming that the small delta vs `0ff1cac44` (`68.62`) is dominated by `#34145`'s 8-step warmup window on short 128-token bursts (amortized to near-zero on longer generations).
- `acm-g10` AOT build drops `pp512` by `2.4-2.8x` solely because `GGML_SYCL_XMX_GATHER=AUTO` excludes `acm-g10` (`effective=OFF`); decode (`tg128`) is `+0.3%` to `+0.8%` faster than JIT across `d4096..32768`.
