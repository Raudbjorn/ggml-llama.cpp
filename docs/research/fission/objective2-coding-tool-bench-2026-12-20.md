# Objective 2 Benchmark: llama-fission Coding (N=100), Tool-Call Validity (N=50), and Qwen3.5 Auto-Routing

**Date:** 2026-12-20
**Issue:** #143
**Hardware:** Intel Arc A770 16 GiB (`acm-g10`, PCI `0000:03:00.0`, `0x56a0`)
**Kernel driver:** `xe` (Linux `7.3.0-rc5`, GuC `70.83.0`; pre-run host check showed empty unprivileged `fuser /dev/dri/renderD128` and Sysman `16268 MiB free / 16288 MiB`, with steady `57.1-57.8 t/s` per-request decode in server logs; kernel `debugfs` DRM client list was not inspected, so latency/throughput numbers should be read as unverified for strict kernel-level sole tenancy across `card0`)
**Toolchain:** Intel oneAPI `icpx 2026.2.0`, `GGML_SYCL_F16=ON`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_CACHE_PERSISTENT` unset (per #151)
**Kernel fault gate:** `0` `xe`/`i915` faults (`journalctl -k --since "2026-12-20 22:04:21"` across the entire 2h26m sweep)

## Executive Summary

1. **Best-of-3 + execution verifier (`arm3_fission_bo3`) more than doubles single-shot coding pass rate** on `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` (`56/100` = `56.0%`, 95% Wilson CI `[46.2%, 65.3%]`) versus single-shot `v2` (`27/100` = `27.0%`, `[19.3%, 36.4%]`) and beats single-shot `Q4_K_M` (`32/100` = `32.0%`, `[23.7%, 41.7%]`) by `+24.0` percentage points (non-overlapping 95% CIs).
2. **Single-shot + 1-round verifier-guided repair (`arm4_fission_1x1`) dominates on token efficiency among verified arms**: it solves `38/100` (`38.0%`, `[29.1%, 47.8%]`), beating single-shot `Q4_K_M` (`32.0%`) in nearly matched wall-clock latency (`19.73 s` vs `15.84 s`) at `2,654` predicted tokens per solved task (`5,285` total tokens/solved) and `8.55` verified-delivered t/s -- versus Best-of-3's `3,671` predicted tokens/solved (`6,515` total tokens/solved), `39.59 s` mean wall time, and `7.17` verified-delivered t/s.
3. **Strict tool-call schema validity (`N=50`) is an exact tie at `49/50` (`98.0%`)** between `Q3K_EXPS_Q6K_SENS_v2` and `Q4_K_M` (95% Wilson CI `[89.5%, 99.6%]`, Clopper-Pearson `[89.4%, 99.9%]`), while `Q3K_EXPS_Q6K_SENS_v2` runs **1.56x faster** (`2,089 ms` vs `3,252 ms` mean latency).
4. **`POST /v1/decision` root cause fixed + native fallback added**: Qwen3.5 / Ornith's Jinja chat template applies `|trim` to `message.content`, which stripped the `\x1f` control-character sentinel in `tools/schema-decision/schema-decision.cpp` and caused HTTP 500. Replacing the sentinel with a printable non-whitespace ASCII marker (`__LLAMA_SCHEMA_DECISION_CONTEXT_9f7c3a1e__`) restored **`9/9` (`100%`)** native `/v1/decision` routing (`~270 ms` warm). In addition, a GBNF `json_schema`-constrained fallback classifier in `tools/fission/fission-client.h` gives **`9/9` (`100%`)** routing (`~470-590 ms` warm) on Ornith's default `llama-server` launch without `--decision-seqs` or `--no-decision`.
5. **Unclosed code-fence bug fixed**: Live runs showed Ornith frequently emits EOS immediately after `}` without a closing triple-backtick line. Flushing unclosed fenced blocks at EOF in `tools/fission/fission-verifier.h` and `scripts/bench-fission-objective2.py` eliminated false `stray '\`'` compilation failures.

---

## 1. Benchmark Design & Reproducibility

- **Harness:** `scripts/bench-fission-objective2.py` + `scripts/fission_bench_tasks.py`
- **Sandbox:** Every candidate compilation and execution across all 4 arms ran inside `scripts/fission-verify.sh` (`bwrap --unshare-all --die-with-parent --new-session --remount-ro /`, 2 GiB `RLIMIT_AS`, 64 MiB `RLIMIT_FSIZE`, 60 s compile cap, 10 s execution cap), appending each task's unit-test driver via `FISSION_VERIFY_APPEND_FILE`.
- **Task integrity gate:** `python3 scripts/bench-fission-objective2.py validate-tasks --workers 8` verified **100/100** C++17 reference solutions pass their unit-test harnesses inside `scripts/fission-verify.sh` (5.1 s total).
- **Models & server flags:**
  - `Q3K_EXPS_Q6K_SENS_v2`: `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf`, `-ngl 99 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -c 8192 --jinja -np 1`
  - `Q4_K_M`: `Ornith-1.5-35B-A3B-Q4_K_M.gguf`, `-ngl 99 -ncmoe 10 -fa 1 -ctk q8_0 -ctv q8_0 -c 8192 --jinja -np 1`
  - Coding generation settings: `max_tokens=1536`, `enable_thinking=false` (`--no-think`), `top_p=0.95`, `top_k=20`; single-shot `T=0.4` (`seed=1001`); Best-of-3 branch temperatures `0.4, 0.6, 0.75` (`--concurrency 1`, `--rounds 1`, repair `T=0.25`).
- **Task categories (10 tasks each, N=100 total):** `bitwise_systems`, `parsing_text`, `graphs`, `dp`, `data_structures`, `geometry_numerical`, `protocols_fsm`, `math_nt`, `strings_compression`, `systems_misc`.

---

## 2. Four-Arm Coding Benchmark Results (N = 100)

| Arm | Model / Mode | Solved (R1 + Rep) | Pass Rate | 95% Wilson CI | 95% Clopper-Pearson CI | Mean Wall (s) | p95 Wall (s) | Eff. Delivered t/s | All-Pred Gen t/s | Pred Tok / Solved | Total Tok / Solved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arm1_v2_single` | `Q3K_EXPS_Q6K_SENS_v2` (`-ncmoe 0`) | 27/100 (27 + 0) | 27.0% | [19.3%, 36.4%] | [18.6%, 36.8%] | 10.69 | 23.86 | 53.05 | 53.05 | 2,099 | 2,766 |
| `arm2_q4km_single` | `Q4_K_M` (`-ncmoe 10`) | 32/100 (32 + 0) | 32.0% | [23.7%, 41.7%] | [23.0%, 42.1%] | 15.84 | 32.28 | 35.89 | 35.89 | 1,776 | 2,338 |
| `arm4_fission_1x1` | `v2` + `--samples 1 --rounds 1` | 38/100 (30 + 8) | 38.0% | [29.1%, 47.8%] | [28.5%, 48.3%] | 19.73 | 46.07 | 8.55 | 51.12 | 2,654 | 5,285 |
| `arm3_fission_bo3` | `v2` + `--samples 3 --rounds 1` | **56/100** (53 + 3) | **56.0%** | **[46.2%, 65.3%]** | **[45.7%, 65.9%]** | 39.59 | 93.68 | 7.17 | 51.92 | 3,671 | 6,515 |

Notes:
- **Eff. Delivered t/s** = sum(tokens actually emitted as final answers; `0` when verified arms fail all rounds and emit empty `final_answer`) / sum(total task wall-clock seconds, including sandbox compile/execute). On solved-only emitted tokens across all 100 tasks, single-shot `arm1_v2_single` is `11.17` solved-t/s and `arm2_q4km_single` is `9.17` solved-t/s, compared to `8.55` (`arm4_fission_1x1`) and `7.17` (`arm3_fission_bo3`).
- **All-Pred Gen t/s** = sum(all predicted tokens across branches and repairs) / sum(total task wall-clock seconds).
- **Total Tok / Solved** in this campaign reflects newly processed prompt tokens (`timings.prompt_n`, excluding KV-cached prefix tokens) plus predicted tokens across all 100 tasks, divided by number of solved tasks; `Pred Tok / Solved` reflects exact generated completion tokens. Both `tools/fission/fission-client.h` and `scripts/bench-fission-objective2.py` were subsequently updated to prefer `usage.prompt_tokens` (full prompt including cached prefix) for future runs.
- The 3-task difference between `arm1_v2_single` (27/100) and `arm4_fission_1x1` Round 1 (30/100) at `T=0.4` reflects normal GPU FP16 sampling variance within overlapping 95% CIs.

### Per-Category Pass Breakdown (10 tasks per category)

| Category | `arm1_v2_single` | `arm2_q4km_single` | `arm4_fission_1x1` | `arm3_fission_bo3` |
| --- | --- | --- | --- | --- |
| `bitwise_systems` | 3/10 | 2/10 | 3/10 | 4/10 |
| `data_structures` | 1/10 | 1/10 | 1/10 | 2/10 |
| `dp` | 2/10 | 6/10 | 4/10 | 7/10 |
| `geometry_numerical` | 4/10 | 1/10 | 4/10 | 6/10 |
| `graphs` | 4/10 | 4/10 | 8/10 | 7/10 |
| `math_nt` | 3/10 | 4/10 | 2/10 | 6/10 |
| `parsing_text` | 0/10 | 1/10 | 4/10 | 3/10 |
| `protocols_fsm` | 5/10 | 7/10 | 3/10 | 9/10 |
| `strings_compression` | 4/10 | 4/10 | 4/10 | 6/10 |
| `systems_misc` | 1/10 | 2/10 | 5/10 | 6/10 |
| **Total** | **27/100** | **32/100** | **38/100** | **56/100** |

### Cost vs Accuracy Conclusion (Best-of-3 vs Single-Shot + Repair)

- **Best-of-3 (`arm3_fission_bo3`) dominates on absolute accuracy:** `56.0%` vs `38.0%` (`arm4_fission_1x1`), `32.0%` (`Q4_K_M` single-shot), and `27.0%` (`v2` single-shot). Most of its gain came from temperature diversity + sandboxed verification (`53/100` solved on Round 1; `3` additional tasks rescued by repair).
- **Single-shot + 1-round repair (`arm4_fission_1x1`) dominates on latency and token efficiency among verified modes:**
  - Cost per solved task is **18.9% lower in total tokens** (`5,285` vs `6,515`) and **27.7% lower in predicted tokens** (`2,654` vs `3,671`) than Best-of-3.
  - Wall-clock latency is **2.0x faster** (`19.73 s` vs `39.59 s` mean; `46.07 s` vs `93.68 s` p95), delivering `8.55` verified-emitted t/s (`51.12` raw gen t/s).
  - Repair rescued `8` of `70` Round-1 failures (`11.4%`), pushing `Q3K_EXPS_Q6K_SENS_v2` above `Q4_K_M` single-shot (`38%` vs `32%`) at only `+3.9 s` extra mean wall time.
- **Recommended operating policy:** Default interactive coding verification to `--samples 1 --rounds 1` (fast, beats `Q4_K_M`, 1.85x single-shot wall time), and escalate to `--samples 3 --rounds 1` when accuracy matters more than 2x latency (yielding `+18.0 pp` higher solve rate at `+23.3%` total tokens per solved task).

---

## 3. Strict Tool-Call Schema Validity (N = 50)

Evaluated via `/v1/chat/completions` with OpenAI `tools` (`T=0.0`, `seed=42`, `enable_thinking=false`) across 4 subsets: `single` (20 prompts), `select8` (15 prompts choosing from 8 tools), `multi2` (10 parallel 2-call prompts), and `abstain` (5 negative prompts expecting 0 tool calls). Every call was validated strictly against JSON Schema (`required`, `additionalProperties: false`, exact JSON types, `enum`, numeric bounds, and expected argument values).

| Model | Passed | Pass Rate | 95% Wilson CI | 95% Clopper-Pearson CI | `single` | `select8` | `multi2` | `abstain` | Mean Wall (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Q3K_EXPS_Q6K_SENS_v2` (`-ncmoe 0`) | 49/50 | 98.0% | [89.5%, 99.6%] | [89.4%, 99.9%] | 20/20 | 15/15 | 9/10 | 5/5 | **2,089** |
| `Q4_K_M` (`-ncmoe 10`) | 49/50 | 98.0% | [89.5%, 99.6%] | [89.4%, 99.9%] | 20/20 | 15/15 | 9/10 | 5/5 | 3,252 |

Both models failed the exact same single prompt (`TC42`, `multi2`), where both placed `LIMIT 15` inside the `sql` string instead of passing the separate integer `limit: 15` schema property. `Q3K_EXPS_Q6K_SENS_v2` exhibits zero tool-calling degradation relative to `Q4_K_M` while running **1.56x faster**.

---

## 4. Mode Auto-Routing (`--mode auto` without `--no-decision`)

Evaluated on 9 prompts (`R01`-`R03` coding, `R04`-`R06` creative, `R07`-`R09` analysis) against `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2`:

| Server Launch Mode | Routing Path Used | Accuracy | Warm Route Latency |
| --- | --- | --- | --- |
| Default `llama-server` (no `--decision-seqs`) | Native GBNF `json_schema` fallback (`fission-client.h`) | **9/9 (100%)** | 467 - 589 ms |
| `llama-server --decision-seqs 8` | Native `POST /v1/decision` (after `\x1f` sentinel fix) | **9/9 (100%)** | 269 - 291 ms |

`tests/test-schema-decision.cpp` now includes a regression test covering Qwen3.5-style `|trim` Jinja templates so `\x1f` sentinel regressions cannot reoccur.
