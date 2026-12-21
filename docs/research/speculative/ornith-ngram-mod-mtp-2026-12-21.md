# Ornith-1.5-35B-A3B SYCL Speculative Decoding: `ngram-mod` with `GGML_SYCL_MOE_MMVQ_BATCH=1` and SYCL-vs-CPU `draft-mtp` Acceptance

Date: 2026-12-21
Issue: #139
Hardware: Intel Arc A770 16 GiB (`0000:03:00.0`, PCI ID `0x56a0`, DG2/Xe-HPG, Sysman 16,288 MiB total), AMD Ryzen 9 7900X3D (12 cores)
Kernel / Driver: `xe` (`7.3.0-rc5-273-linux73-tkg-bore-rc5-xe`), Level Zero driver `1.18.24558`, `oneAPI icpx 2026.2.0`
Runtime flags: `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_CACHE_PERSISTENT` unset (`rc=139` hazard per #151), `--moe-cache off`
Binary build: `master` commit `010629453` (`GGML_SYCL_F16=ON`, `GGML_SYCL_DNNL=ON`, `GGML_SYCL_GRAPH=ON`, `GGML_SYCL_SUPPORT_XMX=ON`)

## Conclusions

1. **Premise correction (`GGML_SYCL_MOE_MMVQ_BATCH` already defaults to `1` on `master`):** While issue #139 noted that `GGML_SYCL_MOE_MMVQ_BATCH` defaulted to `0` when introduced in `cc5176e3d`, commit `96dd19e17` (`sycl: promote proven acm-g10 optimizations to default`) flipped the default to `1` (`ggml/src/ggml-sycl/ggml-sycl.cpp:6035`, historical source location at commit `363788de8`).
2. **Paired `GGML_SYCL_MOE_MMVQ_BATCH=1` vs `0` A/B shows large net decode wins on edit/refactor workloads and eliminates the `v2` codegen regression (provisional timing):**
   - On `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` (`-ncmoe 0`), `ngram-mod` with `GGML_SYCL_MOE_MMVQ_BATCH=1` delivers **`+61.0%` (`T=0.0`, `92.29 t/s`)** and **`+63.1%` (`T=0.6`, `93.10 t/s`)** on `code_edit` (vs `+26.1% / +27.1%` with `MMVQ_BATCH=0`), **`+33.5%` / `+29.0%`** on `refactor` (vs `+6.8% / +8.6%`), and **`+1.1%` / `+0.4%`** on novel `codegen` (eliminating the `-3.2% / -6.2%` regression seen with `MMVQ_BATCH=0`).
   - On `Ornith-1.5-35B-A3B-Q4_K_M` (`-ncmoe 10`), `MMVQ_BATCH=1` delivers **`+34.4%` / `+33.9%`** on `code_edit` (`66.94 / 66.83 t/s` vs `49.81 / 49.90 t/s` baseline and `55.51 / 55.22 t/s` with `MMVQ_BATCH=0`), **`+27.2%` / `+17.4%`** on `refactor` (vs `+9.8% / 0.0%`), and `+0.7%` (`T=0.0`) / `-3.3%` (`T=0.6`) on `codegen`.
   - Timing comparisons are marked **provisional** pending privileged DRM sole-tenancy confirmation (see Tenancy Qualification below).
3. **Greedy output parity verified on deterministic `code_edit` (`6/6` `EXACT_MATCH`, `0` `xe` kernel faults); `codegen`/`refactor` remain inconclusive due to baseline nondeterminism:** On `code_edit` (where the non-speculative `nospec_b1` baseline is 100% deterministic across repeats), `ngram-mod` + `GGML_SYCL_MOE_MMVQ_BATCH=1` produced **`EXACT_MATCH`** across all 6 greedy `384`-token runs (`3/3` on `v2`, `3/3` on `Q4_K_M`, `1,326/1,326` bytes identical, `315-334` drafted tokens verified per run). On `codegen` and `refactor`, non-speculative `nospec_b1` itself is nondeterministic across repeats (`diff@74, 95, 200, 369`), and speculative runs also exhibit additional unexplained divergence offsets (`v2 refactor r2` preamble at `diff@0`; `codegen` offsets `305, 336, 340, 598`), leaving greedy parity on those two prompts inconclusive without logit-level KLD or a deterministic baseline. Zero `xe`/`i915` faults occurred in `journalctl -k`.
4. **SYCL vs CPU `draft-mtp` rules out a SYCL-only acceptance collapse (fine-tune drift remains an inference):** On `Q4_K_M` (`T=0.0`, `--spec-draft-n-max 3`, `n=160`), SYCL (`-ngl 99 -ncmoe 12`) and CPU (`-ngl 0 -t 12`) show matching low acceptance within `~1.4 pp`: `codegen` **`34.9%` (`81/232`) SYCL vs `33.5%` (`79/236`) CPU** (diverging at char `423`); `code_edit` **`39.4%` (`86/218`) SYCL vs `40.5%` (`87/215`) CPU** with **`100% EXACT_MATCH` (`530/530` bytes identical)**. Because both backends share the same model file and common `llama.cpp` MTP graph/speculation code, this rules out a SYCL-specific acceptance collapse relative to CPU on this build, while `blk.40` fine-tune drift vs a shared MTP/conversion issue remains an inference pending a pre-fine-tune base Qwen3.5-35B-A3B comparison or independent reference runtime.
5. **Provisional launch recommendation: ENABLE `--spec-type ngram-mod --spec-ngram-mod-n-max 7 --spec-ngram-mod-dead-off 3` with `GGML_SYCL_MOE_MMVQ_BATCH=1` for coding/editing workloads, and KEEP `draft-mtp` disabled on Ornith-1.5-35B-A3B.**

## Environment, Provenance, and Tenancy Qualification

### Binary Content Hashes

| Artifact | SHA-256 |
| --- | --- |
| `/mnt/mrgr/builds/sycl-bench/bin/llama-server` | `89d8783afcc883b36adcb16b65895ddfb9e3781add3fa38273b720e202394ab5` |
| `/mnt/mrgr/builds/sycl-bench/bin/libggml-sycl.so` | `712d4d03122b2199f92cc661f204aa42f7e129d1934a8bfcb92f94a8344b4150` |

### Tenancy and Kernel Fault Qualification

- Pre-run and post-run unprivileged checks: `fuser -v /dev/dri/renderD128 /dev/dri/card0` reported no competing compute clients, and Sysman (`llama-bench --list-devices`) reported `16288 MiB total, 16268 MiB free` before and after the campaign (`2026-12-21 01:54:24` to `02:10:28 UTC`). Because `/sys/kernel/debug/dri/*/clients` was not accessible without root, **strict sole tenancy per `AGENTS.md` was NOT verified**; all throughput timings below are therefore labeled **provisional** until confirmed under privileged DRM client enumeration or the fail-closed tenancy harness. Deterministic/functional findings (greedy parity on `code_edit`, `draft_n_accepted / draft_n` ratios, SYCL-vs-CPU `draft-mtp` equivalence, and `0` kernel `xe` faults) are unaffected by timing contention.
- Kernel `xe` fault gate (`journalctl -k --since "2026-12-21 01:54:24"`): **`0` `xe`/`i915` resets, hangs, timeouts, CAT errors, or page faults**.

## 1. Experiment A: Paired `GGML_SYCL_MOE_MMVQ_BATCH=1` vs `0` vs No-Spec Baseline (Provisional Timing)

### Setup

Server base command per model (`-ncmoe 0` for `v2`, `-ncmoe 10` for `Q4_K_M`):

```bash
llama-server -m <MODEL> -ngl 99 -ncmoe <N> --moe-cache off \
  -fa 1 -ctk q8_0 -ctv q8_0 -c 8192 -b 512 -ub 256 --jinja -np 1
```

Three arms per model:
- `nospec_b1`: no `--spec-type`, `GGML_SYCL_MOE_MMVQ_BATCH=1`
- `ngram_b0`: `--spec-type ngram-mod --spec-ngram-mod-n-max 7 --spec-ngram-mod-dead-off 3`, `GGML_SYCL_MOE_MMVQ_BATCH=0`
- `ngram_b1`: `--spec-type ngram-mod --spec-ngram-mod-n-max 7 --spec-ngram-mod-dead-off 3`, `GGML_SYCL_MOE_MMVQ_BATCH=1`

Three prompts (`max_tokens=384`, `cache_prompt=false`, `enable_thinking=false`, 3 reps each at `T=0.0` `seed=42` and `T=0.6` `top_p=0.95` `top_k=40` `seed=101..103`):
1. `codegen`: standalone C++17 lock-free `SpscRingBuffer<T, Capacity>` from scratch (novel tokens).
2. `code_edit`: edit a provided 115-line C++17 `FixedLRUCache` file in place (high n-gram overlap).
3. `refactor`: refactor a provided 85-line C++17 HTTP request parser to `std::string_view` and `std::optional` (moderate-high n-gram overlap).

**Rolling table note:** `ngram-mod` keeps a server-wide hash table across sequential requests in a single `llama-server` instance. Rep `r1` of each prompt reflects cold-table behavior (e.g., `codegen r1` has `0/0` drafts), whereas `r2`/`r3` include warm-table matches from prior reps. Both `r1..r3` mean `+/- SD` and cold `r1` are reported below.

### Results: `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` (`-ncmoe 0`)

| Prompt | Temp | Arm | `tg` Mean +/- SD (t/s) | Delta vs No-Spec | `pp` Mean +/- SD (t/s) | Total `accepted/draft` (%) | Cold `r1` `tg` (t/s) | Cold `r1` `accepted/draft` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `codegen` | `T=0.0` | `nospec_b1` | `57.79 +/- 0.35` | `0.0%` | `429.8 +/- 47.0` | `0/0` (`0.0%`) | `58.18` | `0/0` |
| `codegen` | `T=0.0` | `ngram_b0` | `55.92 +/- 1.91` | `-3.2%` | `402.8 +/- 35.2` | `153/196` (`78.1%`) | `58.11` | `0/0` |
| `codegen` | `T=0.0` | **`ngram_b1`** | **`58.42 +/- 1.15`** | **`+1.1%`** | `434.9 +/- 41.5` | `127/175` (`72.6%`) | `58.30` | `0/0` |
| `codegen` | `T=0.6` | `nospec_b1` | `57.24 +/- 0.03` | `0.0%` | `455.9 +/- 0.3` | `0/0` (`0.0%`) | `57.21` | `0/0` |
| `codegen` | `T=0.6` | `ngram_b0` | `53.69 +/- 3.11` | `-6.2%` | `423.4 +/- 1.1` | `98/147` (`66.7%`) | `50.20` | `53/84` |
| `codegen` | `T=0.6` | **`ngram_b1`** | **`57.46 +/- 0.46`** | **`+0.4%`** | `455.7 +/- 1.3` | `112/147` (`76.2%`) | `57.78` | `41/56` |
| `code_edit` | `T=0.0` | `nospec_b1` | `57.32 +/- 0.25` | `0.0%` | `844.4 +/- 95.7` | `0/0` (`0.0%`) | `57.04` | `0/0` |
| `code_edit` | `T=0.0` | `ngram_b0` | `72.28 +/- 0.12` | `+26.1%` | `826.7 +/- 85.5` | `983/987` (`99.6%`) | `72.42` | `315/315` |
| `code_edit` | `T=0.0` | **`ngram_b1`** | **`92.29 +/- 0.98`** | **`+61.0%`** | `842.3 +/- 94.0` | `983/987` (`99.6%`) | **`91.15`** | `315/315` |
| `code_edit` | `T=0.6` | `nospec_b1` | `57.08 +/- 0.06` | `0.0%` | `895.8 +/- 1.7` | `0/0` (`0.0%`) | `57.02` | `0/0` |
| `code_edit` | `T=0.6` | `ngram_b0` | `72.56 +/- 0.27` | `+27.1%` | `877.8 +/- 1.8` | `1002/1008` (`99.4%`) | `72.77` | `334/336` |
| `code_edit` | `T=0.6` | **`ngram_b1`** | **`93.10 +/- 0.23`** | **`+63.1%`** | `895.6 +/- 1.4` | `1002/1008` (`99.4%`) | **`93.36`** | `334/336` |
| `refactor` | `T=0.0` | `nospec_b1` | `57.10 +/- 0.08` | `0.0%` | `811.7 +/- 2.0` | `0/0` (`0.0%`) | `57.03` | `0/0` |
| `refactor` | `T=0.0` | `ngram_b0` | `61.01 +/- 1.89` | `+6.8%` | `792.0 +/- 1.2` | `587/651` (`90.2%`) | `59.05` | `150/168` |
| `refactor` | `T=0.0` | **`ngram_b1`** | **`76.21 +/- 10.31`** | **`+33.5%`** | `813.3 +/- 1.3` | `671/714` (`94.0%`) | **`64.35`** | `111/119` |
| `refactor` | `T=0.6` | `nospec_b1` | `57.20 +/- 0.07` | `0.0%` | `809.7 +/- 1.2` | `0/0` (`0.0%`) | `57.13` | `0/0` |
| `refactor` | `T=0.6` | `ngram_b0` | `62.10 +/- 1.40` | `+8.6%` | `790.2 +/- 1.3` | `757/840` (`90.1%`) | `61.06` | `207/231` |
| `refactor` | `T=0.6` | **`ngram_b1`** | **`73.78 +/- 2.74`** | **`+29.0%`** | `810.8 +/- 3.8` | `709/777` (`91.2%`) | **`70.92`** | `207/222` |

### Results: `Ornith-1.5-35B-A3B-Q4_K_M` (`-ncmoe 10`)

| Prompt | Temp | Arm | `tg` Mean +/- SD (t/s) | Delta vs No-Spec | `pp` Mean +/- SD (t/s) | Total `accepted/draft` (%) | Cold `r1` `tg` (t/s) | Cold `r1` `accepted/draft` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `codegen` | `T=0.0` | `nospec_b1` | `50.27 +/- 0.32` | `0.0%` | `234.7 +/- 37.6` | `0/0` (`0.0%`) | `50.39` | `0/0` |
| `codegen` | `T=0.0` | `ngram_b0` | `50.86 +/- 1.40` | `+1.2%` | `256.0 +/- 25.3` | `297/315` (`94.3%`) | `50.58` | `0/0` |
| `codegen` | `T=0.0` | **`ngram_b1`** | **`50.63 +/- 0.31`** | **`+0.7%`** | `261.6 +/- 30.6` | `145/161` (`90.1%`) | `50.49` | `0/0` |
| `codegen` | `T=0.6` | `nospec_b1` | `50.17 +/- 0.08` | `0.0%` | `258.1 +/- 11.4` | `0/0` (`0.0%`) | `50.26` | `0/0` |
| `codegen` | `T=0.6` | `ngram_b0` | `48.21 +/- 0.45` | `-3.9%` | `271.9 +/- 1.4` | `41/70` (`58.6%`) | `48.31` | `12/21` |
| `codegen` | `T=0.6` | **`ngram_b1`** | **`48.53 +/- 0.63`** | **`-3.3%`** | `285.6 +/- 2.3` | `62/91` (`68.1%`) | `47.80` | `15/21` |
| `code_edit` | `T=0.0` | `nospec_b1` | `49.81 +/- 0.12` | `0.0%` | `486.5 +/- 60.0` | `0/0` (`0.0%`) | `49.86` | `0/0` |
| `code_edit` | `T=0.0` | `ngram_b0` | `55.51 +/- 0.52` | `+11.5%` | `485.7 +/- 41.7` | `983/987` (`99.6%`) | `55.89` | `315/315` |
| `code_edit` | `T=0.0` | **`ngram_b1`** | **`66.94 +/- 0.19`** | **`+34.4%`** | `493.2 +/- 40.9` | `983/987` (`99.6%`) | **`66.77`** | `315/315` |
| `code_edit` | `T=0.6` | `nospec_b1` | `49.90 +/- 0.13` | `0.0%` | `520.1 +/- 2.2` | `0/0` (`0.0%`) | `49.97` | `0/0` |
| `code_edit` | `T=0.6` | `ngram_b0` | `55.22 +/- 0.11` | `+10.7%` | `515.4 +/- 3.0` | `1002/1008` (`99.4%`) | `55.10` | `334/336` |
| `code_edit` | `T=0.6` | **`ngram_b1`** | **`66.83 +/- 0.20`** | **`+33.9%`** | `515.7 +/- 0.9` | `1002/1008` (`99.4%`) | **`66.94`** | `334/336` |
| `refactor` | `T=0.0` | `nospec_b1` | `48.61 +/- 1.84` | `0.0%` | `436.6 +/- 14.4` | `0/0` (`0.0%`) | `50.23` | `0/0` |
| `refactor` | `T=0.0` | `ngram_b0` | `53.38 +/- 2.18` | `+9.8%` | `458.9 +/- 0.2` | `696/714` (`97.5%`) | `53.34` | `209/210` |
| `refactor` | `T=0.0` | **`ngram_b1`** | **`61.84 +/- 1.69`** | **`+27.2%`** | `462.8 +/- 1.9` | `751/756` (`99.3%`) | **`59.90`** | `209/210` |
| `refactor` | `T=0.6` | `nospec_b1` | `49.82 +/- 0.12` | `0.0%` | `463.3 +/- 1.0` | `0/0` (`0.0%`) | `49.73` | `0/0` |
| `refactor` | `T=0.6` | `ngram_b0` | `49.81 +/- 3.79` | `0.0%` | `459.6 +/- 1.3` | `659/703` (`93.7%`) | `53.88` | `273/276` |
| `refactor` | `T=0.6` | **`ngram_b1`** | **`58.47 +/- 5.55`** | **`+17.4%`** | `462.8 +/- 1.9` | `680/721` (`94.3%`) | **`63.04`** | `279/287` |

### Why `MMVQ_BATCH=1` Unlocks `ngram-mod`

With `GGML_SYCL_MOE_MMVQ_BATCH=0`, verifying `2..8` tokens (`1 + n_draft`, up to `8` when `--spec-ngram-mod-n-max 7`) forces routed MoE `MUL_MAT_ID` ops off the fused MMVQ/ESIMD kernel (`ggml/src/ggml-sycl/ggml-sycl.cpp:6035`, historical source location at commit `363788de8`). With `GGML_SYCL_MOE_MMVQ_BATCH=1`, all `1..8` tokens stay on the fused MMVQ path, cutting multi-token verification cost enough to add `+20 t/s` on `v2` `code_edit` (`72.3 -> 92.3 t/s`) and `+11.5 t/s` on `Q4_K_M` `code_edit` (`55.5 -> 66.9 t/s`), while keeping `pp t/s` unchanged (`v2` `842` vs `844 t/s`, avoiding the ~20-30 t/s prefill drop seen with `MMVQ_BATCH=0`).

## 2. Experiment B: Greedy Output Parity (`T=0.0`, `384` Tokens)

### Baseline `nospec_b1` Self-Parity (No Speculation)

Before comparing speculative arms against baseline, repeated identical `T=0.0` requests on `nospec_b1` were checked against each other to separate baseline SYCL floating-point near-tie variance from speculative divergence:

| Model | Prompt | `nospec_b1` `r1 == r2` | `nospec_b1` `r1 == r3` | `nospec_b1` `r2 == r3` |
| --- | --- | --- | --- | --- |
| `v2` | `code_edit` | **`True` (EXACT_MATCH)** | **`True` (EXACT_MATCH)** | **`True` (EXACT_MATCH)** |
| `Q4_K_M` | `code_edit` | **`True` (EXACT_MATCH)** | **`True` (EXACT_MATCH)** | **`True` (EXACT_MATCH)** |
| `v2` | `codegen` | `False` (`diff@74`) | `False` (`diff@74`) | `False` (`diff@99`) |
| `v2` | `refactor` | `False` (`diff@95`) | `False` (`diff@95`) | `False` (`diff@1010`) |
| `Q4_K_M` | `codegen` | `False` (`diff@200`) | `False` (`diff@244`) | `False` (`diff@200`) |
| `Q4_K_M` | `refactor` | `True` | `False` (`diff@369`) | `False` (`diff@369`) |

### Speculative (`ngram_b0`, `ngram_b1`) vs Baseline (`nospec_b1 r1`)

| Model | Prompt | `ngram_b0` Exact Matches (`r1..r3`) | `ngram_b1` Exact Matches (`r1..r3`) | Notes |
| --- | --- | --- | --- | --- |
| `v2` | `code_edit` | **`3/3` (`1,326/1,326` bytes)** | **`3/3` (`1,326/1,326` bytes)** | `315-334` drafted tokens verified/run; 100% `EXACT_MATCH` |
| `Q4_K_M` | `code_edit` | **`3/3` (`1,326/1,326` bytes)** | **`3/3` (`1,326/1,326` bytes)** | `315-334` drafted tokens verified/run; 100% `EXACT_MATCH` |
| `v2` | `refactor` | `1/3` (`r2` exact; `r1` `diff@95`) | `1/3` (`r3` exact; `r1` `diff@95`, `r2` preamble at `diff@0`) | Inconclusive: baseline has `diff@95`, but `r2` `diff@0` preamble is unexplained |
| `Q4_K_M` | `refactor` | `2/3` (`r2,r3` exact; `r1` `diff@369`) | `0/3` (all `diff@369`) | Inconclusive: baseline also diverges at char `369` |
| `v2` | `codegen` | `0/3` (`diff@74,305,305`) | `0/3` (`diff@598,340,74`) | Inconclusive: `r1` had `0/0` drafts, and offsets `305, 340, 598` do not appear in baseline self-repeats |
| `Q4_K_M` | `codegen` | `0/3` (all `diff@200`) | `0/3` (`diff@200,200,336`) | Inconclusive: `r1` had `0/0` drafts, and offset `336` does not appear in baseline self-repeats |

**Parity verdict:** Where the non-speculative SYCL baseline is deterministic (`code_edit`), `ngram-mod` + `GGML_SYCL_MOE_MMVQ_BATCH=1` is **`6/6` byte-for-byte `EXACT_MATCH`** across `384`-token generations while verifying `315-334` multi-token speculative drafts per run. On `codegen` and `refactor`, greedy text parity remains **inconclusive / unresolved**: baseline `nospec_b1` itself is nondeterministic across repeats (`diff@74, 95, 200, 369`), and speculative runs also show divergence offsets not seen in baseline self-repeats (`v2 refactor ngram_b1 r2` preamble at `diff@0`, plus `codegen` offsets `305, 336, 340, 598`). Ruling out small speculative logit shifts on non-deterministic prompts requires direct logit-level KLD comparison or a deterministic baseline.

## 3. Experiment C: SYCL vs CPU `draft-mtp` Acceptance Sanity Check (`Q4_K_M`)

Exact same prompts (`codegen` and `code_edit`, `T=0.0`, `seed=42`, `max_tokens=160`, `enable_thinking=false`) run with `--spec-type draft-mtp --spec-draft-n-max 3` on `Ornith-1.5-35B-A3B-Q4_K_M.gguf`:
- **SYCL**: `-ngl 99 -ncmoe 12 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -c 4096 -b 512 -ub 256 --jinja -np 1` (`-ncmoe 12` accommodates `~500 MiB` of loaded `blk.40` MTP tensors).
- **CPU**: `-ngl 0 -t 12 --moe-cache off -fa 1 -ctk q8_0 -ctv q8_0 -c 4096 -b 512 -ub 256 --jinja -np 1`.

| Prompt | Backend | `tg` (t/s) | `pp` (t/s) | `predicted_n` | `draft_accepted / draft_n` | Acceptance Rate | SYCL vs CPU Text Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `codegen` | SYCL (`-ngl 99 -ncmoe 12`) | `32.71` | `177.8` | `160` | `81 / 232` | **`34.9%`** | Match through char `423/659` (`first_diff=423`) |
| `codegen` | CPU (`-ngl 0 -t 12`) | `19.08` | `89.4` | `160` | `79 / 236` | **`33.5%`** | (reference) |
| `code_edit` | SYCL (`-ngl 99 -ncmoe 12`) | `33.20` | `397.8` | `160` | `86 / 218` | **`39.4%`** | **`EXACT_MATCH` (`530/530` bytes)** |
| `code_edit` | CPU (`-ngl 0 -t 12`) | `20.20` | `203.4` | `160` | `87 / 215` | **`40.5%`** | (reference) |

**MTP verdict:** CPU (`-ngl 0`) reproduces the same `33.5% - 40.5%` acceptance ceiling as SYCL (`34.9% - 39.4%`), with byte-for-byte identical output on `code_edit` (`530/530` bytes) and matching prefix through char `423/659` on `codegen`. This rules out a SYCL-only acceptance collapse relative to the CPU backend on this build. Because both runs share the same GGUF artifact and common `llama.cpp` MTP graph/speculation code (and `codegen` diverges at char `423`), attributing the low acceptance specifically to `blk.40` fine-tune drift rather than a shared MTP/conversion issue remains an **inference** until verified against a pre-fine-tune base Qwen3.5-35B-A3B model or an independent reference runtime. Practically, because `draft-mtp` drops decode throughput from `~50 t/s` to `~33 t/s` (`-34%`) while consuming extra VRAM for `blk.40`, keep `draft-mtp` disabled on Ornith.

## 4. Recommended Launch Configuration (Provisional Pending Privileged Sole-Tenancy Confirmation)

**Enable `ngram-mod` (`n_max=7`, `dead_off=3`) with `GGML_SYCL_MOE_MMVQ_BATCH=1`** for coding/editing/refactoring sessions on `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` (and `Q4_K_M` when editing/refactoring dominates; on `Q4_K_M`, pure `T=0.6` novel generation saw `-3.3%`, whereas `v2` was `+0.4%` to `+1.1%` with zero regression):

```bash
unset SYCL_CACHE_PERSISTENT
unset GGML_SYCL_MAX_WG_PER_CU
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export GGML_SYCL_ENABLE_GRAPH=1
export GGML_SYCL_MOE_MMVQ_BATCH=1   # already default=1 on master since 96dd19e17; explicit guards against shell override

llama-server \
  -m /mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf \
  -ngl 99 -ncmoe 0 --moe-cache off -fa 1 \
  -ctk q8_0 -ctv q8_0 -c 32768 -b 512 -ub 256 -np 1 --jinja \
  --spec-type ngram-mod --spec-ngram-mod-n-max 7 --spec-ngram-mod-dead-off 3
```
