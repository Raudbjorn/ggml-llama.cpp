# Raw-matrix reconciliation: attention, oneDNN, GRF and WG

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../hindsight-recovery-2026-10-10.md).

Reviewed 2026-10-07. This supersedes the **MKL-sign uncertainty** in `audit-openai.md`, not the historical contents of that audit. It evaluates recorded files; no inference, benchmark, service change, driver change or source-directory write was performed. No ancestor `AGENTS.md` was found at `/`, `/mnt`, `/mnt/nvme1`, `/mnt/nvme1/oneapi-ab` or the matrix directory.

**The raw files resolve the disagreement: MKL FA ON is faster for this Ornith/Qwen3.5 d = 256 workload; MKL FA OFF is faster for Llama-3.1-8B d = 128 at nonzero tested depths. Both OpenAI reports reversed the interpretation. Anthropic's relevant on/off table has the correct direction.** Turning MKL off for Ornith would discard an existing gain, not recover the predicted gain.

## Provenance: labels traced through the harness and runtime

The MKL harness (external source: `/mnt/nvme1/oneapi-ab/matrix2-run.sh:61`) names each arm `mkl$v` and passes `GGML_SYCL_ENABLE_MKL_FA=$v`; it tests q8_0 and f16 KV, pp512 at depths 0, 2048, 4096, 8192 and 16384, with two internal repetitions and one outer launch per arm. The [index](../../a770-matrix-2026-10-07/index.tsv) independently records the explicit 0/1 assignments, return codes and host observations.

The shared harness (external source: `/mnt/nvme1/oneapi-ab/matrix-lib.sh:33`) scrubs tuning environment variables, then enables graph and large-GRF mode. The Llama ON log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl1.r0.err:22`), Llama OFF log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl0.r0.err:22`), Ornith ON log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.err:22`) and Ornith OFF log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl0.r0.err:22`) confirm the effective values. The output identifies build `c4b9d6430 (12327)`.

These are effective-setting checks, not per-operation route traces for every timed tensor. The independent oracle section 4c (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/oracle/gate.mklfa1.log:151`) does exercise named MKL cases at d = 128, GQA 4:1, 64 query rows and KV lengths 1024/2048. We did not find per-call `[MKL-FA]` diagnostics in the representative timed `.err` files. That limits kernel-level attribution; it does **not** leave the controlled setting's performance direction ambiguous.

The initial model sweep is fixed ON-then-OFF order with only one outer launch; its precision must not be overstated. The independent environment sweeps and rotated two-launch 32k comparisons reproduce the opposing directions. The `mkl32kclean` directory name does not mean a perfectly idle host: retained [index rows](../../a770-matrix-2026-10-07/index.tsv) report foreign CPU around 6-10%. Older repeated same-tag rows are not additional independent surviving artifacts; final filenames may have been overwritten, and `.bad*` attempts are excluded from the recomputation.

## Recomputed prefill results

Throughput is tokens/s. **OFF effect = 100 x (OFF / ON - 1)**. A positive value favors disabling MKL; a negative value favors retaining it. Arithmetic means are taken across the surviving launch-level means, not across invented raw token timings; no new confidence intervals are claimed.

The first table uses q8_0 KV. Rows through 16k come from `mkl`, one launch per arm with two internal repetitions. The 32k rows use `mkl32kclean`, two launches per arm, each with two internal repetitions. Ornith at 64k uses `deep`, one launch per arm. These campaigns differ in reservation (`fitc`), so compare arms **within each row**, not absolute throughput between campaign rows as if placement were held fixed.

| Model | KV depth | MKL ON | MKL OFF | OFF effect | Source |
|---|---:|---:|---:|---:|---|
| Llama-3.1-8B, d = 128 | 2048 | 685.830 | 903.820 | +31.78% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl1.r0.md:4`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl0.r0.md:4`) |
| Llama-3.1-8B, d = 128 | 4096 | 480.020 | 574.070 | +19.59% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl1.r0.md:5`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl0.r0.md:5`) |
| Llama-3.1-8B, d = 128 | 8192 | 219.070 | 343.320 | +56.72% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl1.r0.md:6`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl0.r0.md:6`) |
| Llama-3.1-8B, d = 128 | 16384 | 122.590 | 193.870 | +58.15% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl1.r0.md:7`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.q8_0.mkl0.r0.md:7`) |
| Llama-3.1-8B, d = 128 | 32768 | 63.510 | 103.725 | +63.32% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl32kclean/llama31-8b.mkl1.r0.md:3`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl32kclean/llama31-8b.mkl0.r0.md:3`) |
| Ornith, d = 256 | 2048 | 356.700 | 319.140 | -10.53% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.md:4`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl0.r0.md:4`) |
| Ornith, d = 256 | 4096 | 348.830 | 285.600 | -18.13% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.md:5`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl0.r0.md:5`) |
| Ornith, d = 256 | 8192 | 311.960 | 236.820 | -24.09% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.md:6`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl0.r0.md:6`) |
| Ornith, d = 256 | 16384 | 270.830 | 179.520 | -33.71% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.md:7`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl0.r0.md:7`) |
| Ornith, d = 256 | 32768 | 207.850 | 117.975 | -43.24% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl32kclean/ornith35.mkl1.r0.md:3`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl32kclean/ornith35.mkl0.r0.md:3`) |
| Ornith, d = 256 | 65536 | 150.280 | 70.460 | -53.11% | ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/deep/base.r0.md:9`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/deep/MKLFA0.r0.md:9`) |

At depth zero, toggling MKL is effectively neutral in the initial sweep (Llama 1634.80 ON versus 1634.55 OFF; Ornith 375.38 versus 375.88). That is consistent with route thresholds and is not evidence against the large prefill-at-depth effect.

The exact repeated 8k figures quoted by Anthropic are also reproduced: `envs/base.r[012].md` averages **219.2767**, `envs/MKLFA0.r[012].md` **343.9767** for Llama; `ornenv/base.r[012].md` averages **307.8267**, `ornenv/MKLFA0.r[012].md` **235.0133** for Ornith. The relevant row is line 5 in each file; Llama baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/envs/base.r0.md:5`) and Ornith baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/base.r0.md:5`) provide starting anchors.

The f16 sweep has the same directions: Llama at 8k is **221.64 ON / 344.09 OFF**; Ornith is **310.02 ON / 237.44 OFF**. Llama f16 ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.f16.mkl1.r0.md:6`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/llama31-8b.f16.mkl0.r0.md:6`); Ornith f16 ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.f16.mkl1.r0.md:6`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.f16.mkl0.r0.md:6`).

The extra models caution against a head-dimension-only policy. Qwen2.5-Coder-7B q8_0 is **804.05 ON / 745.25 OFF** at 4096, but **331.93 ON / 431.01 OFF** at 8192; the sign changes with depth. Qwen3.5-9B q8_0 is **870.98 ON / 674.51 OFF** at 8192. Sources: Qwen2.5 ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/qwen25-7b.q8_0.mkl1.r0.md:5`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/qwen25-7b.q8_0.mkl0.r0.md:5`); Qwen3.5 ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/qwen35-9b.q8_0.mkl1.r0.md:6`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/qwen35-9b.q8_0.mkl0.r0.md:6`).

For Ornith at 64k, ON is **113.28% faster than OFF**, whereas switching ON->OFF loses **53.11%**. OpenAI correctly inverted an alleged penalty mathematically, but attached that inversion to the wrong arm. The proposed "+113% from MKL-off" would instead cause a large slowdown on these recorded cells. Single-token decode in the deep pair is nearly unchanged (21.86 ON / 21.84 OFF at 64k), so these are prefill findings.

## oneDNN: the matrix does not contain an isolated SDPA comparison

The representative matrix logs show **`GGML_SYCL_DNNL: no`** and **`GGML_SYCL_ENABLE_DNN: DNN disabled by compile flag`** even though `GGML_SYCL_FA_ONEDNN: 1` is printed. A runtime flag does not enable a backend omitted at compilation. Example (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/mkl/ornith35.q8_0.mkl1.r0.err:3`). This matrix cannot settle generic oneDNN versus independently enabled SDPA.

A narrowly relevant **adjacent, older** experiment exists outside `matrix-1006`: run-abcd.sh (external source: `/mnt/nvme1/oneapi-ab/run-abcd.sh:3`) labels C as oneAPI 2026.1 without DNN and D with DNN. The runtime logs independently confirm **C = DNN compiled out** (`GGML_SYCL_DNNL: no`, `DNN disabled by compile flag`) and **D = DNN compiled in and enabled** (`GGML_SYCL_DNNL: yes`, `GGML_SYCL_ENABLE_DNN: 1`): C-final (external source: `/mnt/nvme1/oneapi-ab/C-final/bench.err:2`), D-final (external source: `/mnt/nvme1/oneapi-ab/D-final/bench.err:2`), C-final2 (external source: `/mnt/nvme1/oneapi-ab/C-final2/bench.err:18`), D-final2 (external source: `/mnt/nvme1/oneapi-ab/D-final2/bench.err:18`). Original C/D build directories referenced by the harness no longer exist, so this compilation-state mapping is supported by archived runtime diagnostics rather than recovered CMake caches. Both tables identify build `bb6908513 (12275)`. The benchmark invocation (external source: `/mnt/nvme1/oneapi-ab/bench.sh:11`) uses q8_0 KV but does not perform the matrix harness's complete tuning-environment scrub, and does not isolate generic DNN from SDPA.

| Archived comparison | C pp512 | D pp512 | D/C - 1 | Limitation |
|---|---:|---:|---:|---|
| C-final (external source: `/mnt/nvme1/oneapi-ab/C-final/bench.md:3`) vs D-final (external source: `/mnt/nvme1/oneapi-ab/D-final/bench.md:3`) | 124.90 +/- 7.37 | 68.61 +/- 40.92 | -45.07% | Very large within-cell spread in D |
| C-final2 (external source: `/mnt/nvme1/oneapi-ab/C-final2/bench.md:3`) vs D-final2 (external source: `/mnt/nvme1/oneapi-ab/D-final2/bench.md:3`) | 123.46 +/- 5.86 | 43.64 +/- 30.06 | -64.65% | Again very large spread; older workload/configuration |

Thus the reported 45-65% pp512 penalty has traceable local numbers. It is not evidence that **isolated SDPA** is slower, nor a reliable universal DNN penalty. At 8k, the same comparisons are 100.57->105.11 and 105.90->104.48, further narrowing the claim to those short-prompt cells. Current-source SDPA eligibility remains a separate, revision-specific question.

## WG and GRF: gains corroborated, factorial still missing

The WG harness (external source: `/mnt/nvme1/oneapi-ab/matrix6-run.sh:7`) tests WG 16/24/32/64 in three rotated launches, q8_0 KV, with large-GRF enabled by the shared baseline. Each launch has two internal repetitions. Arithmetic means of the surviving `wgclean` files are:

| KV depth | WG 16 tg64 | WG 24 tg64 | WG 32 tg64 | WG 64 tg64 | WG 32 versus 16 |
|---:|---:|---:|---:|---:|---:|
| 0 | 49.520 | 49.360 | 49.330 | 49.290 | -0.38% |
| 16384 | 36.677 | 38.773 | 38.600 | 39.193 | +5.24% |
| 32768 | 29.870 | 32.227 | 32.953 | 30.847 | +10.32% |
| 65536 | 21.623 | 24.110 | 25.523 | 23.113 | +18.04% |

Sources: WG 16 r0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgclean/wg16.r0.md:3`), r1 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgclean/wg16.r1.md:3`), r2 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgclean/wg16.r2.md:3`), and corresponding `wg24`, `wg32`, `wg64` files. The extractor below enumerates all 12. Logged foreign CPU is roughly 9-12.5%, not zero; [index](../../a770-matrix-2026-10-07/index.tsv). WG 32 is the strongest tested deep-context compromise, not the winner at every depth. This supports keeping it for the recorded Ornith workload; it does not prove the proposed occupancy mechanism.

On Llama, the two-launch `wg8bclean` means for WG 16 versus 32 are 62.430->62.460 at zero depth, 45.340->46.095 at 8k (+1.67%), 36.255->36.395 at 16k and 26.165->26.070 at 32k. Calling it broadly neutral is reasonable; claiming exactly no effect at every depth is too strong. WG 16 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wg8bclean/wg16.r0.md:3`), WG 32 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wg8bclean/wg32.r0.md:3`).

Large-GRF's local benefit is also visible. Three-launch Llama pp512 means are **1634.20 enabled versus 1502.67 disabled**: disabling loses 8.05%, or enabling gains 8.75% relative to disabled. Ornith is **376.80 enabled versus 367.96 disabled**: enabling gains 2.40%. Sources: Llama GRF0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/envs/GRF0.r0.md:3`), baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/envs/base.r0.md:3`), Ornith GRF0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/GRF0.r0.md:3`), baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/ornenv/base.r0.md:3`). The 8k prefill cells barely change because a different route may dominate there. These results do not establish the interaction of each GRF mode with each WG value: the requested full factorial remains unperformed in this matrix.

## Correctness evidence is substantive but narrower than "all clean"

- **MKL CPU oracle:** the enabled-arm d = 128 MKL cases pass at the named shapes. Disabling MKL produces six errors because those tests explicitly **require MKL** and receive another route, including empty/mismatched test vectors; these are not evidence that the fallback numerically fails. Enabled (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/oracle/gate.mklfa1.log:151`), disabled (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/oracle/gate.mklfa0.log:151`). The d = 256 section is explicitly **SKIPPED** at line 179 despite the summary saying `0 SKIP`; do not claim complete d = 256 oracle coverage.
- **Llama PPL:** two baseline and two GRF0 outputs all show 12.7626; MKL0 shows 12.7695 in both runs. That is a small reproducible difference, not bit identity. Baseline (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct/base.r0.err:7`), GRF0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct/GRF0.r0.err:7`), MKL0 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct/MKLFA0.r0.err:7`).
- **Other models:** Qwen2.5-Coder-7B q8_0 PPL is 9.6814 ON versus 9.6122 OFF, repeated identically; f16 is 9.6618 versus 9.5895. Qwen3.5-9B q8_0 is 7.7870 versus 7.7790. These are model-output checks, not an operation-level error bound. PPL's printed corpus uncertainty is not the uncertainty of the paired backend difference. Qwen2.5 ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct2/qwen25-7b.q8_0.mkl1.r0.err:8`), OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct2/qwen25-7b.q8_0.mkl0.r0.err:8`).
- **Ornith PPL:** the first `correct2` attempts have no final PPL and report out-of-resources. `correct3` succeeds: q8_0 ON 6.8218/6.8195, OFF 6.8124/6.8122. But the corrected harness (external source: `/mnt/nvme1/oneapi-ab/matrix4-run.sh:94`) changes **both** fit reserve 1024->3072 and batch 2048->512 compared with the earlier harness (external source: `/mnt/nvme1/oneapi-ab/matrix3-run.sh:38`). It does not isolate reserve size as the sole fix. OOR (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct2/ornith35.q8_0.mkl1.r0.err:28`), successful ON (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct3/ornith35.q8_0.mkl1.r0.err:28`), successful OFF (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/correct3/ornith35.q8_0.mkl0.r0.err:28`).
- **WG PPL:** WG 16 and 32, two runs each, all give Llama PPL 12.7626. Harness (external source: `/mnt/nvme1/oneapi-ab/matrix7-run.sh:7`), WG 16 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/ppl8b.wg16.r0.err:7`), WG 32 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/ppl8b.wg32.r0.err:7`).
- **WG real prompts:** at actual prompt lengths 27515 and 60975, four launches produce 44-token answers. At 60975, all four text and token-string sequences match. At 27515, WG 16 `l3` uses double-newline tokens at five positions; the other three match. The six function names agree. This is variation **within WG 16**, not evidence of a WG 32-specific corruption. Raw WG 16 first (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/raw/wg16.l0.d28k.json:1`), WG 16 repeat (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/raw/wg16.l3.d28k.json:1`), WG 32 (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/raw/wg32.l1.d28k.json:1`). These records contain token strings/logprobs, not numeric token IDs. They cover a short extraction task, not general long-form quality.
- **Shutdown exception:** the WG 16 first server completes both responses, then logs a second interrupt, `UR_RESULT_ERROR_UNINITIALIZED`, and allocator corruption during teardown. Log (external source: `/mnt/nvme1/oneapi-ab/matrix-1006/wgcheck/wg16.l0.server.log:93`). Do not call the entire lifecycle error-free; do not misclassify this post-response error as a demonstrated WG 32 output failure either.

## Changes to source-family verdicts and priorities

| Claim or recommendation | New verdict from raw evidence |
|---|---|
| OpenAI O1/O2: disable MKL for Ornith/d = 256; keep it for Llama/d = 128 | **Reversed for the tested workloads.** Keep Ornith's ON incumbent; consider Llama OFF for depth-conditioned prefill. |
| Anthropic MKL table: Llama ON slower; Ornith ON faster | **Corroborated**, including the repeated 8k and 32k numbers. This does not validate unrelated Anthropic claims. |
| Our earlier audit: sign remains unresolved because reports conflict | **Superseded.** The harness/index/effective logs and outputs now resolve it. A new benchmark is not required merely to establish the historical sign. |
| Either report: all d = 128 or all d = 256 share one optimal policy | **Still overbroad.** Qwen2.5 changes sign with depth; exact shape, quantization, query size and revision matter. |
| Both: WG 32 and GRF enabled are good incumbents | **Substantially corroborated** for these workloads, with the correctness and load limitations above. Do not rerun broad sweeps without a new question. |
| O2: generic oneDNN slowdown excludes SDPA | **Still unsupported.** The older generic-DNN loss is real in archived cells; isolated SDPA was not tested here. |
| Strong correctness/stability claims | **Narrow them** to the actual oracle shapes, PPL runs and returned output checks; retain skipped sections, failed attempts and teardown exceptions. |

Corrected order: (1) prevent the harmful Ornith MKL-off change and record explicit per-model settings; (2) if Llama long-context prefill matters, validate deploying its already measured OFF candidate on the current binary; (3) preserve Ornith WG 32 and GRF incumbents; (4) fill actual correctness gaps, especially d = 256 operation-level coverage and deeper/current production shapes; (5) isolate SDPA if prefill remains material; (6) run a small GRF x WG factorial only if profiling identifies a real interaction worth tuning. No blanket shape rule or speedup guarantee follows.

## Reproduce the arithmetic without rerunning inference

Run `python matrix-attention-check.py` from this directory, or pass a different archived root as its only argument. The script validates the parser, explicit MKL environment/index labels and DNN compilation state, prints all q8/f16 model-depth comparisons, recomputes surviving 32k/deep/WG/GRF means, and asserts the corrected MKL signs. It writes nothing and launches no model.

Checks passed against the supplied archive. This is **independent recomputation from recorded outputs**, not a fresh reproduction of the hardware experiment. It cannot prove the archive was captured exactly as described, resolve every process-load confound, or guarantee behavior after software/model changes.
