# Ornith-1.5-35B-A3B Audit: Prefill Determinism Fix, `-b 1` KLD vs Q8_0, and Hidden-Assert Objective 2 Eval (2026-12-25)

## Summary

This campaign closes all three remaining audit items on `Raudbjorn/ggml-llama.cpp:master` (`ec7fb83465`, Intel Arc A770 16 GiB, `xe` kernel driver, oneAPI `icpx 2026.2.0`, sole tenancy verified via `scripts/perf/gpu_tenancy.py`, `0` kernel faults):

1. **Prefill nondeterminism root-caused and fixed (`GGML_SYCL_DNNL_DETERMINISTIC=1`, default ON):** Two independent GPU GEMM paths caused `-b 512` run-to-run divergence (`Mean KLD = 0.00645`, `Same top p = 97.75%`): (a) `DnnlGemmWrapper::gemm` lacked `primitive_attr.set_deterministic(true)`, permitting atomic split-K reductions on small-M BF16 GDN gates (`blk.*.ssm_{alpha,beta}.weight`); and (b) small F32 GEMMs (`< 256^3` FLOPs, e.g. MoE router `ffn_gate_inp` and shared-expert gate `ffn_gate_inp_shexp`) bypassed oneDNN to non-deterministic oneMKL GPU `gemm`. Setting `set_deterministic(true)` and routing small F32 GEMMs through deterministic oneDNN yields **0 differing lines out of 91,608** across 3x `llama-eval-callback` tensor dumps and **`Mean KLD = 0.000000`, `Same top p = 100.000%`** at `-b 512 -ub 256` (`OFF-vs-OFF` and `ON-vs-ON`), with **zero throughput cost** (`pp512`: `925.42` vs `923.96 t/s`; `tg128`: `76.05` vs `76.10 t/s`).
2. **8-chunk `-b 1 -ub 1` KLD of `v2 ON` and `v2 OFF` against `Q8_0` base (`wikitext-2-raw`, `8,184` scored tokens):** Against deterministic 8-chunk `Q8_0` (`PPL = 8.9270`), `v2 ON` (`Mean KLD = 0.09895 +/- 0.00287`, `RMS dp = 8.804%`, `Top-1 = 87.659%`, `Max KLD = 8.313`) slightly beats `v2 OFF` (`Mean KLD = 0.10065 +/- 0.00290`, `RMS dp = 8.975%`, `Top-1 = 87.634%`, `Max KLD = 8.555`) on KLD/RMS/Top-1/Max, while `v2 ON` vs `v2 OFF` directly shows `Mean KLD = 0.004435 +/- 0.000246`, `99.9% KLD = 0.2791`, `Max KLD = 1.1357`, `Top-1 = 97.630%`, `Mean ln(PPL) = +0.0060 +/- 0.0015`. On a chunk-1 control against a `-b 1` `Q8_0` base, `v2 ON` (`0.1185 +/- 0.0095`) and `v2 OFF` (`0.1155 +/- 0.0089`) are within `0.23 sigma` (`Q8_0 -b 512` vs `Q8_0 -b 1` itself has `Mean KLD = 0.01392` from FP16 vs FP32 dense matmuls).
3. **Visible/hidden assert split (`--split-mode hidden`) and matched same-session `N=100` Objective 2 eval (`--max-tokens 2048`):** Separating the 100 C++17 harnesses into 1-2 visible smoke checks (`162` visible asserts) for `llama-fission` and held-out edge/stress assertions (`434+` hidden asserts) for independent final grading (all 100/100 references validated in `bwrap`) confirms verifier leakage was real (`75/100 -> 56/100` held-out hidden pass, `86/100` visible pass), while proving a leak-free **`+29.0 pp` gain** over matched same-session single-shot (`56/100` vs `27/100`, 95% Wilson CIs `[46.2%, 65.3%]` vs `[19.3%, 36.4%]`, `29` adaptive-only wins vs `0` regressions, exact McNemar `p = 3.725e-09`).

## Provenance

- Base commit: `ec7fb83465` (`Raudbjorn/ggml-llama.cpp:master`)
- Hardware: Intel Arc A770 16 GiB (`0000:03:00.0`, DG2/Xe-HPG)
- Kernel driver: `xe`, Level Zero `1.18.24558`, oneAPI `icpx 2026.2.0`
- Sole tenancy: `scripts/perf/gpu_tenancy.py` exited `0` before and after every block; `0` `xe`/`i915` kernel faults
- Binary SHA-256 (`exp/next-three-audit`):
  - `libggml-sycl.so.1.3.0`: `85206541a467a76c0472c91b79dbc309565fb7562cb9c4db09d030a6c7068d47`
  - `llama-perplexity`: `45d4778356c9fc903fc613d93c3b248a52e4d1c944cc4a3d43324ce33480549a`
  - `llama-bench`: `81217b733022381196854a555bd70454e2f8899a916b351a304fc0c48a46aea6`
  - `llama-server`: `e2cfa7cc515e92fe82fb77a92aafed628befc89456aa9e75a1717151f2b27139`
  - `llama-fission`: `0883bb694225088d5f7db0f247594f719d1a9a9ca91aceb8a9dec0c779748280`

---

## 1. Prefill Nondeterminism Root-Cause & Fix (`-b 512 -ub 256`)

### Diagnosis

Per-op tensor dumps (`llama-eval-callback`, 11-token batched prefill, `GGML_SYCL_ENABLE_FUSION=0 GGML_SYCL_ENABLE_GRAPH=0`) isolated two exact first-divergence points:
1. `blk.0.ssm_alpha.weight` (`BF16 [2048, 32]` x `[2048, 11]`): `DnnlGemmWrapper::gemm` did not call `primitive_attr.set_deterministic(true)`, allowing split-K atomic reductions.
2. After setting `set_deterministic(true)`, divergence moved to `blk.0.ffn_gate_inp.weight` (`F32 [2048, 256]` x `[2048, 11]`): F32 GEMMs under `SYCL_F32_DNNL_MIN_GEMM_FLOPS` (`256^3`) bypassed oneDNN to oneMKL GPU `gemm` (and `blk.*.ffn_gate_inp_shexp.weight` `[2048, 1]` always falls under `256^3` even at `-b 512`).

Routing small F32 GEMMs through deterministic oneDNN (`ggml_sycl_f32_gemm_uses_mkl`, controlled by `GGML_SYCL_DNNL_DETERMINISTIC=1`) eliminated all divergence.

### Verification (`v2`, `c=2048`, `-b 512 -ub 256`, `wikitext-2-raw` chunk 1)

| Mode | `Mean KLD` | `99.9% KLD` | `Max KLD` | `RMS dp` | `Same top p` | `eval-callback` diffs (91,608 lines) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `det=0` ON-vs-ON (old behavior) | `0.006450 +/- 0.000608` | `0.285086` | `0.337732` | `2.312%` | `97.752%` | `35,260` / `35,589` (OFF) |
| `det=1` OFF-vs-OFF | **`0.000000 +/- 0.000000`** | `0.000046` | `0.000051` | `0.001%` | **`100.000%`** | **`0` / `0`** |
| `det=1` ON-vs-ON | **`0.000000 +/- 0.000000`** | `0.000047` | `0.000049` | `0.001%` | **`100.000%`** | **`0` / `0`** |

### Throughput Impact (`llama-bench`, `v2 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 256`, `r=3`)

| Metric | `GGML_SYCL_DNNL_DETERMINISTIC=0` | `GGML_SYCL_DNNL_DETERMINISTIC=1` | Delta |
| --- | ---: | ---: | ---: |
| `pp512 @ d0` | `923.96 +/- 5.16` | `925.42 +/- 5.74` | `+0.2%` |
| `tg128 @ d0` | `76.10 +/- 0.06` | `76.05 +/- 0.06` | `-0.1%` |
| `pp512 @ d16384` | `887.13 +/- 4.97` | `888.70 +/- 5.44` | `+0.2%` |
| `tg128 @ d16384` | `61.84 +/- 0.26` | `61.74 +/- 0.32` | `-0.2%` |

---

## 2. `-b 1 -ub 1` Full KLD Block: `v2 ON` and `v2 OFF` vs `Q8_0` Base (`wikitext-2-raw`, `c=2048`)

All `v2` runs used `-ncmoe 0 -b 1 -ub 1`, `GGML_SYCL_DNNL_DETERMINISTIC=1`. `OFF` sets `GGML_SYCL_ENABLE_FUSION=0 GGML_SYCL_ENABLE_GRAPH=0`.

| Comparison | Chunks | `PPL(base)` -> `PPL(Q)` | `Mean ln(PPL)` | `Mean KLD` | `Median KLD` | `99.9% KLD` | `Max KLD` | `RMS dp` | `Same top p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2 ON (-b 1)` vs `Q8_0 (-b 512)` | 8 | `8.9202 -> 9.0099` | `+0.0100 +/- 0.0064` | **`0.09895 +/- 0.00287`** | `0.03281` | `3.5098` | **`8.3130`** | **`8.804%`** | **`87.659%`** |
| `v2 OFF (-b 1)` vs `Q8_0 (-b 512)` | 8 | `8.9202 -> 8.9632` | `+0.0048 +/- 0.0065` | `0.10065 +/- 0.00290` | `0.03245` | **`3.3811`** | `8.5551` | `8.975%` | `87.634%` |
| `v2 ON (-b 1)` vs `v2 OFF (-b 1)` | 8 | `8.9560 -> 9.0099` | `+0.0060 +/- 0.0015` | `0.004435 +/- 0.000246` | `0.000677` | `0.2791` | `1.1357` | `2.092%` | `97.630%` |
| `Q8_0 (-b 512)` vs `Q8_0 (-b 1)` (ctrl) | 1 | `6.9937 -> 7.0868` | `+0.0132 +/- 0.0066` | `0.01392 +/- 0.00114` | `0.00393` | `0.3719` | `0.7264` | `3.220%` | `95.406%` |
| `v2 ON (-b 1)` vs `Q8_0 (-b 1)` (ctrl) | 1 | `6.9937 -> 7.3644` | `+0.0517 +/- 0.0199` | `0.11849 +/- 0.00950` | `0.03360` | `3.5148` | `5.3816` | `9.888%` | `87.683%` |
| `v2 OFF (-b 1)` vs `Q8_0 (-b 1)` (ctrl) | 1 | `6.9937 -> 7.3507` | `+0.0498 +/- 0.0189` | `0.11545 +/- 0.00891` | `0.03296` | `2.0804` | `5.1106` | `9.809%` | `87.879%` |

---

## 3. Visible/Hidden Assert Split & Matched `N=100` Objective 2 Eval

`scripts/fission_bench_tasks.py` (`split_visible_hidden_harness`) splits every task's `test_harness` into a 1-2 assertion visible smoke harness (`162` asserts total) and a held-out hidden harness (`434+` asserts total). `scripts/bench-fission-objective2.py` defaults to `--split-mode hidden`: `llama-fission` only ever sees visible smoke output, while final grading scores independently on both visible and hidden harnesses inside `bwrap`.

- Validation (`validate-tasks`): **100/100** reference solutions pass `full`, `visible`, and `hidden` harnesses with `-Wall -Wextra` inside `bwrap` (`scripts/fission-verify.sh`).
- Same-session server (`v2`, `-ncmoe 0 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 512 -ub 256 -np 1 --jinja`, `GGML_SYCL_DNNL_DETERMINISTIC=1`, `--max-tokens 2048` on both arms):

| Arm (`N=100`, `--max-tokens 2048`, `--split-mode hidden`) | Visible Pass | **Held-Out Hidden Pass** | 95% Wilson CI | Mean Wall (s) | p95 Wall (s) | Gen t/s | Pred Tok / Solved | Total Tok / Solved |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `arm1_v2_single` (`--no-think`) | `38/100` | **`27/100` (`27.0%`)** | `[19.3%, 36.4%]` | `8.73` | `16.73` | `67.37` | `2,178` | `2,951` |
| `arm5_fission_adaptive` (`--repair-reasoning-budget 512`) | `86/100` | **`56/100` (`56.0%`)** | `[46.2%, 65.3%]` | `33.66` | `103.18` | `68.06` | `4,090` | `7,021` |

- Paired contingency (`arm5` vs `arm1`): `both_pass = 27`, **`arm5_only = 29`**, **`arm1_only = 0`**, `both_fail = 44` (**`+29.0 pp`**, exact two-sided McNemar **`p = 3.725e-09`**).
- `arm5` hidden-pass sources: `27` from Round 1 early-exit (`38` passed visible -> `27` passed hidden, exact match with `arm1`'s `38` visible / `27` hidden), `14` from verifier-guided repair (using only smoke checks), and `15` from Bo3 escalation.
- Verifier-leakage measurement: hiding edge asserts reduced `arm5` from `75/100` (legacy single-harness) to `56/100` (`30` of `86` visible passes failed held-out hidden edge cases), confirming that legacy single-harness evaluation overstated repair gain by ~19 pp while the true leak-free uplift remains `+29.0 pp` with zero regressions.

### Regression Gates

- `test-sycl-decode-fusions`: **OK (0 failures)**
- `test-sycl-graph-update-guard`: **all cases PASS**
- `tests/test-fission-verify.sh`: **ALL FISSION-VERIFY SANDBOX TESTS PASSED**
- `0` `xe` kernel faults across all runs.
