# Objective 2 Follow-Up: llama-fission Reasoning Budget and Adaptive 1x1 -> Bo3 Escalation (N=100)

**Date:** 2026-12-22
**Branch:** `feat/fission-reasoning-budget-adaptive` (base: `0ff1cac44`)
**Hardware:** Intel Arc A770 16 GiB (`acm-g10`, PCI `0000:03:00.0`, `0x56a0`)
**Kernel driver:** `xe` (verified via `basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"`)
**Tenancy proof:** Strict kernel DRM sole tenancy verified pre- and post-run via `python3 scripts/perf/gpu_tenancy.py` (exit `0`, empty `/sys/kernel/debug/dri/0000:03:00.0/clients`)
**Kernel fault gate:** `0` `xe`/`i915` faults (`journalctl -k --since "@1797960736"` across the full 1h15m35s N=100 sweep, and `0` faults across the stratified pilot)
**Toolchain & binaries:** Intel oneAPI `icpx 2026.2.0`, `GGML_SYCL_F16=ON`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_CACHE_PERSISTENT` unset, `GGML_SYCL_MAX_WG_PER_CU` unset
- `build-sycl/bin/llama-server`: `sha256: c21346d85103ab55f9cc19c25fc31fff7c341175536fac95ffb42b7a3784f018`
- `build-sycl/bin/llama-fission`: `sha256: ec51ad4a6d42bb0baecb3791b91182b186b239d8595fe382694e2ce6fdbbd5f4`
- `build-sycl/bin/libggml-sycl.so`: `sha256: b24bdbd47795ca1f74dbd3f2ca3e40bfdcd36a4d7c01fe3f2f3e90338ea3aeea`

## Executive Summary

1. **Adaptive 1x1 -> Bo3 escalation with bounded thinking on repair and escalation (`arm5_fission_adaptive`, `--no-think` R1 + `--repair-reasoning-budget 512`, `--max-tokens 2048`) reaches `75/100` (`75.0%`)** on the Objective 2 C++17 coding suite on `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` (95% Wilson CI `[65.7%, 82.5%]`, Clopper-Pearson `[65.3%, 83.1%]`).
2. **Non-overlapping 95% CI improvement over unconditional Best-of-3 (`arm3_fission_bo3`, `56.0%`, `[46.2%, 65.3%]`)**: `+19.0` percentage points higher solve rate, `+37.0 pp` over `arm4_fission_1x1` (`38.0%`), `+43.0 pp` over single-shot `Q4_K_M` (`32.0%`), and `+48.0 pp` over single-shot `v2` (`27.0%`). Four of ten categories reach `10/10` (`100%`): `dp`, `graphs`, `math_nt`, and `protocols_fsm`.
3. **Higher verified-delivered throughput and lower token cost per solved task than Best-of-3**: `52/100` tasks early-exit without escalating to extra branches (`40` on Phase 1 `--no-think` in `8.17 s` mean / `7.60 s` median; `12` on Phase 2 `repair#1` in `23.75 s` mean), cutting mean generated branches from `3.00` to `1.87`, lowering predicted tokens per solved task (`3,640` vs `3,671`) and total tokens per solved task (`6,357` vs `6,515`), and recording `12.79` vs `7.17` t/s effective verified-delivered throughput (`+78.4%` as measured before excluding hidden thinking tokens from `delivered_tokens`; see methodological notes below).
4. **Why hybrid (`--no-think` R1 + bounded `<think>` on repair/escalation) beats blind single-shot `<think>`**: In the same-session 10-task stratified pilot (1 task per category), blind single-shot bounded `<think>` (`single_think_512` `4/10`, `single_think_1024` `3/10`) did not beat `single_nothink` (`4/10`), because the two modes solved complementary tasks. Combining fast `--no-think` on Branch #1 with `--repair-reasoning-budget 512` on verifier-guided repair and escalated branches adds **reasoning-mode diversity** on top of temperature diversity, jumping from `5/10` (`adaptive_nothink`) to `7/10` (`adaptive_hybrid_512`).

---

## 1. Changes Implemented

- `tools/fission/fission-client.h`: Extracted `build_chat_request_body(...)` to pass `chat_template_kwargs.enable_thinking` and per-request `reasoning_budget_tokens` (consumed natively by `tools/server/server-common.cpp`), and added `start_index` to `run_branches(...)` so adaptive escalation launches Branch `#1` first and Branches `#2..#N` on demand with distinct temperatures and seeds.
- `tools/fission/fission-prompts.h`: Added `predicted_tokens` to `PreparedProposer` so JSON reports emit exact `delivered_tokens` without branch-index mismatch when a branch fails.
- `tools/fission/main.cpp`: Added `--reasoning-budget N`, `--repair-reasoning-budget N`, and `--adaptive` (Phase 1 single branch -> Phase 2 verifier-guided `repair#1` -> Phase 3 escalated branches with early exit on first pass + post-escalation repair over up to 3 most recent failed candidates), plus self-test #11 covering `build_chat_request_body(...)`.
- `scripts/bench-fission-objective2.py`: Added `--reasoning-budget`, `--repair-reasoning-budget`, `arm5_fission_adaptive`, and `arm6_v2_think_single`.

Unit and sandbox verification:
- `./build-sycl/bin/llama-fission --self-test`: `ALL 12 llama-fission SELF-TESTS PASSED`
- Invalid budget CLI checks (`--reasoning-budget -2`, `--repair-reasoning-budget -3`): rejected with exit code `2` (explicit `--repair-reasoning-budget -2` is accepted as the default inherit setting)
- `bash tests/test-fission-verify.sh`: `ALL FISSION-VERIFY SANDBOX TESTS PASSED`

---

## 2. Same-Session Stratified Pilot (N = 10, 1 Task per Category)

Server launch: `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`, `-ngl 99 -ncmoe 0 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -c 8192 -b 512 -ub 256 --jinja -np 1`, `GGML_SYCL_ENABLE_GRAPH=1`. Tasks: `C001, C011, C021, C031, C041, C051, C061, C071, C081, C091`.

| Pilot Config | Policy | Solved | R1 Pass | Escalated | Mean Wall (s) | Pred Tok / Solved |
| --- | --- | --- | --- | --- | --- | --- |
| `single_nothink` | Single-shot, `--no-think`, `max=1536` | 4/10 | 4 | 0 | 9.53 | 1,434 |
| `single_think_512` | Single-shot, `budget=512`, `max=2048` | 4/10 | 4 | 0 | 14.89 | 2,412 |
| `single_think_1024` | Single-shot, `budget=1024`, `max=2560` | 3/10 | 3 | 0 | 20.60 | 4,452 |
| `adaptive_nothink` | `--samples 3 --rounds 1 --adaptive --no-think`, `max=1536` | 5/10 | 4 | 6 | 26.63 | 3,123 |
| **`adaptive_hybrid_512`** | **`--samples 3 --rounds 1 --adaptive --no-think --repair-reasoning-budget 512`, `max=2048`** | **7/10** | **3** | **6** | **43.63** | **3,885** |

---

## 3. Full N = 100 Coding Benchmark Results

Comparing `arm5_fission_adaptive` (`--samples 3 --rounds 1 --adaptive --no-think --repair-reasoning-budget 512 --max-tokens 2048`) against the 2026-12-20 Objective 2 baselines (`docs/research/fission/objective2-coding-tool-bench-2026-12-20.md`):

| Arm | Model / Mode | Solved | Pass Rate | 95% Wilson CI | 95% Clopper-Pearson CI | Mean Wall (s) | p95 Wall (s) | Eff. Delivered t/s | All-Pred Gen t/s | Pred Tok / Solved | Total Tok / Solved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arm1_v2_single` (12-20) | `v2` single-shot (`--no-think`, `max=1536`) | 27/100 | 27.0% | [19.3%, 36.4%] | [18.6%, 36.8%] | 10.69 | 23.86 | 53.05 | 53.05 | 2,099 | 2,766 |
| `arm2_q4km_single` (12-20) | `Q4_K_M` (`-ncmoe 10`, `--no-think`, `max=1536`) | 32/100 | 32.0% | [23.7%, 41.7%] | [23.0%, 42.1%] | 15.84 | 32.28 | 35.89 | 35.89 | 1,776 | 2,338 |
| `arm4_fission_1x1` (12-20) | `v2` `--samples 1 --rounds 1 --no-think` | 38/100 | 38.0% | [29.1%, 47.8%] | [28.5%, 48.3%] | 19.73 | 46.07 | 8.55 | 51.12 | 2,654 | 5,285 |
| `arm3_fission_bo3` (12-20) | `v2` `--samples 3 --rounds 1 --no-think` | 56/100 | 56.0% | [46.2%, 65.3%] | [45.7%, 65.9%] | 39.59 | 93.68 | 7.17 | 51.92 | 3,671 | 6,515 |
| **`arm5_fission_adaptive` (12-22)** | **`v2` `--samples 3 --rounds 1 --adaptive --no-think --repair-reasoning-budget 512`, `max=2048`** | **75/100** | **75.0%** | **[65.7%, 82.5%]** | **[65.3%, 83.1%]** | **45.25 (med 27.71)** | **114.72** | **12.79** | **60.34** | **3,640** | **6,357** |

Methodological notes:
- `Total Tok / Solved` for `arm5_fission_adaptive` (`6,357`) counts full `usage.prompt_tokens` (including cached prompt prefix tokens), whereas the 2026-12-20 baselines counted only uncached `timings.prompt_n`. Despite the stricter prompt-token accounting, `arm5_fission_adaptive` is still lower in both `Pred Tok / Solved` (`3,640` vs `3,671`) and `Total Tok / Solved` (`6,357` vs `6,515`) than `arm3_fission_bo3`.
- Visible-only `delivered_tokens`: the 2026-12-22 N=100 run above was collected before separating hidden reasoning tokens from visible emitted tokens, so its `Eff. Delivered t/s` (`12.79` t/s, `+78.4%` vs `arm3_fission_bo3`) includes up to 512 hidden thinking tokens per winning completion on the 35 Phase 2/3 thinking-enabled wins. `llama-fission` and `scripts/bench-fission-objective2.py` now tokenize the stripped visible answer via `POST /tokenize` when reasoning is present so subsequent runs report visible-only `delivered_tokens` (leaving `Pred Tok / Solved` and `Total Tok / Solved` unchanged).
- Phase 1 (`--no-think` R1) solved `40/100` here vs `30/100` in `arm4_fission_1x1` (2026-12-20), reflecting the higher `--max-tokens 2048` ceiling (eliminating truncation on longer C++17 solutions) plus normal GPU FP16 sampling variance at `T=0.4`. Beyond Phase 1, bounded-thinking repair and adaptive escalation rescued `+35` additional tasks (`40 -> 75/100`, `58.3%` rescue rate on the `60` Phase 1 failures).

### Adaptive Phase Breakdown (`arm5_fission_adaptive`, N = 100)

| Outcome Phase | Tasks | Mean Wall (s) | Median Wall (s) | Mean Pred Tok |
| --- | ---: | ---: | ---: | ---: |
| Phase 1 solved (`--no-think` R1, no escalation) | 40 | 8.17 | 7.60 | 500 |
| Phase 2 solved (`repair#1`, `budget=512`, no escalation) | 12 | 23.75 | 24.40 | 1,415 |
| Phase 3 solved (escalated branch `#2`, `budget=512`) | 9 | 44.83 | 46.65 | 2,801 |
| Phase 3 solved (escalated branch `#3` or `repair#2`, `budget=512`) | 14 | 76.93 | 75.06 | 4,654 |
| Unsolved (all phases exhausted) | 25 | 97.30 | 88.48 | 5,826 |
| **All tasks** (`mean branches_run = 1.87`, `52%` early-exit) | **100** | **45.25** | **27.71** | **2,730** |

### Per-Category Pass Breakdown (10 tasks per category)

| Category | `arm1_v2_single` | `arm2_q4km_single` | `arm4_fission_1x1` | `arm3_fission_bo3` | `arm5_fission_adaptive` (R1 + rep1 + esc) |
| --- | --- | --- | --- | --- | --- |
| `bitwise_systems` | 3/10 | 2/10 | 3/10 | 4/10 | **5/10** (4 + 0 + 1) |
| `data_structures` | 1/10 | 1/10 | 1/10 | 2/10 | **5/10** (1 + 1 + 3) |
| `dp` | 2/10 | 6/10 | 4/10 | 7/10 | **10/10** (5 + 3 + 2) |
| `geometry_numerical` | 4/10 | 1/10 | 4/10 | 6/10 | **7/10** (5 + 1 + 1) |
| `graphs` | 4/10 | 4/10 | 8/10 | 7/10 | **10/10** (4 + 2 + 4) |
| `math_nt` | 3/10 | 4/10 | 2/10 | 6/10 | **10/10** (6 + 0 + 4) |
| `parsing_text` | 0/10 | 1/10 | 4/10 | 3/10 | **7/10** (2 + 3 + 2) |
| `protocols_fsm` | 5/10 | 7/10 | 3/10 | 9/10 | **10/10** (4 + 2 + 4) |
| `strings_compression` | 4/10 | 4/10 | 4/10 | 6/10 | **6/10** (5 + 0 + 1) |
| `systems_misc` | 1/10 | 2/10 | 5/10 | 6/10 | 5/10 (4 + 0 + 1) |
| **Total** | **27/100** | **32/100** | **38/100** | **56/100** | **75/100** (40 + 12 + 23) |

## 4. Recommended Operating Command

```bash
./build-sycl/bin/llama-fission \
  --url http://127.0.0.1:8080 \
  --mode coding --strategy code-verify \
  --samples 3 --concurrency 1 --rounds 1 --adaptive \
  --no-think --repair-reasoning-budget 512 --max-tokens 2048 \
  --verify-cmd "scripts/fission-verify.sh {file}" \
  --prompt-file task.txt
```
