# EngramHalo.cpp (Aristo94, branch strix-halo-qwen4exp) - evaluation for the A770 stack

Date: 2026-09-26. Method: same as `tcq-port-2026-09-26/spec.md` - every claim checked against
the two source trees (`/mnt/mrgr/EngramHalo.cpp` @ 17260d5f0, `/mnt/mrgr/ggml-llama.cpp` @
a3d5603d1 for committed anchors) with dry-run patch application, not against READMEs.

## 1. Verdict

**Be disappointed about the headline, not about the repo.** The preliminary review's central
claim - "Aristo94's gather is exactly the fix for the TODO in `src/models/qwen4exp.cpp`
(`v1 simplification: the block attends densely ... TODO: wire up QSA here`)" - is wrong:

- The TODO is in the **MTP draft block** (`graph_mtp`, fork L536-543).
- EngramHalo's gather commit (`df1f1f747`) rewrites the **trunk's** QSA *decode* path: the
  top-k selection was materialised as a dense KQ mask over all `n_kv` cells; now the selected
  rows are gathered and attention runs over `n_sel ~ 2.3K` rows. Numerically equivalent to the
  dense-mask path by construction (their A/B: PPL 4.4601 vs 4.4613, delta 0.03%).
- EngramHalo's **own draft block attends dense**, and says so three times
  (`qwen4exp.cpp` L299 "the draft attends dense, so the indexer weights are present but never
  read"; L372; L398 "dense attention for the draft: a QSA indexer would need a cache of its
  own"). Both forks sit at the same v1 simplification. Nothing in EngramHalo closes the TODO.

What the repo *is*: upstream `ggml-org/llama.cpp` master (b10659 + 552, through PR #29417,
slightly older than the fork's origin/master at #29468) plus **7 non-doc commits** and a
well-written `docs/strix-halo/` set. Scope is ROCm/HIP on gfx1151 by the author's own
statement; a third-party Vulkan/RADV report calls the branch a net loss there.

Value for this stack, ranked:

| # | Item | Verdict | Effort |
| --- | --- | --- | --- |
| 1 | `610214c8b` mmap: drop page cache behind uploaded tensors (`LLAMA_MMAP_DROP_BEHIND`) | **take** - generic, applies cleanly to the fork (4/4 hunks, offsets only); set default to `1` (unmap, keep cache warm) on a box that reloads models often | 0.5 d |
| 2 | `9b884c3db` mmap: batched `prefetch_rows()` for `TENSOR_READ_LAZY` tables | **take if Flash-Next is ever run here** - the loader half applies cleanly (7/7 hunks, fuzz); the CUDA half is irrelevant | 0.5 d |
| 3 | `df1f1f747` graph-level QSA gather | **conditional port, not a cherry-pick** - 3 of 6 hunks fail against the fork's `qwen4exp.cpp` (758 diverging lines); redundant on backends with kernel-level sparse FA, but on this box it fills two real holes (section 3) | 1-2 d |
| 4 | `317ae1130` MTP draft head + sidecar loading | **skip** - the fork already has its own (`--spec-type draft-mtp`, adaptive variant, chain heads) with the *identical* sidecar detection line; 6/12 hunks fail. Take only the tuning notes | 0 |
| 5 | `a2b9269f4` FA vec: skip fully-masked warp slices | **idea only** - CUDA/HIP code; the SYCL VEC kernel only trims the tail via `KV_max`. ~20 lines to add an all-`-inf` sub-group skip; matters only when the sparse path is not taken | 0.5 d |
| 6 | `49db2e01c` HIP chunked GATED_DELTA_NET prefill (838-line tensor-core kernel, opt-in, **"not active in any published number"**) | **skip the code, keep the problem**: the fork's SYCL GDN kernel is token-serial (`gated_delta_net.cpp` L67 `for (t < n_tokens)`, L193 `TODO: Add chunked kernel`). A chunked SYCL/XMX kernel is a separate 1-2 week project that would lift prefill on every hybrid model run here (Qwen3.5/3.8, Ornith); use upstream #26001/#20377 and the Metal Mamba-2 kernel as references, not this CUDA-mma-layout-bound one | - |
| 7 | HIP radix top-k ("one CPU core at 100%" fix) | **already present** upstream (#27466 `f8dbcd618` is in the fork; SYCL has `topk-radix.cpp`, Vulkan has radix fallback) | 0 |
| 8 | Benchmarks/docs | credible: pitfalls section, build attribution, corrections, n=1 disclosure, Vulkan-loss disclosure. Numbers are gfx1151 + MTP + SSD-engram specific; the gather's own gain is not isolated | - |

## 2. Provenance check

| Question | Answer |
| --- | --- |
| Shares history with the fork? | Both are upstream llama.cpp descendants (qwen4exp arrived via PR #27742); no fork-specific commits in common. EngramHalo's newest upstream PR is #29417, the fork's origin/master has #29468. |
| Same MTP lineage? | Yes, visibly: both loaders detect an MTP-only file with `hparams.n_layer_nextn > 0 && ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr` (EngramHalo L178, fork L166) - a shared template (LaurentZuijdwijk's branch / PR #27739 reference design). The fork's implementation is the more developed one. |
| Does upstream already have the gather? | Upstream has kernel-level sparse FA instead (`ggml_flash_attn_ext_set_n_kv_max`, op_params[4]; CUDA #27970/#28770, Metal #28098, SYCL #28796, Vulkan `fa_sparse_compact`). EngramHalo has those commits too but CUDA's implementation aborts on HIP (`fattn.cu:110` "sparse flash attention is only supported on NVIDIA CUDA") - the graph-level gather is their HIP workaround. The fork's `build_attn_qsa` already passes `top_k->ne[0]` as `n_kv_max` (fork L1038, `llama-graph.cpp` L2771). |
| Is Flash-Next on this box? | No. `/mnt/mrgr/models/Qwen3.8-27B-UD-IQ3_XXS.gguf` is `general.architecture = qwen35`. Flash-Next (qwen4exp, ~60 GiB IQ4_XS with a 26.8 GiB engram table) would need the SSD-engram path (upstream `TENSOR_READ_LAZY` is in the fork; #2 above adds the batched readahead) to fit 64 GB RAM + 16 GB VRAM at all. |

## 3. What the gather would actually buy on the A770 (the part the review got half right)

The fork's kernel-level sparse paths have gates that leave qwen4exp-shaped workloads on the
dense path in two cases - this is where a graph-level gather (backend-agnostic ggml ops:
`get_rows` on cache rows, `cast` to f16, `flash_attn_ext` batched over ne3, gathered mask) helps:

1. **Vulkan on Intel Xe1.** `ggml-vulkan.cpp` L8230-8242: `use_dequant_kv` is forced off for
   `INTEL_XE1` ("Intel Xe1 regresses, see PR 25494"), so with a quantized KV cache
   `k_type_eff` stays `q8_0`, and the sparse gate (L8280) requires f16-effective K/V -> the
   dense masked path runs. Workaround without any port: **f16 KV cache** on Vulkan
   (qwen4exp: 2 KV heads x 256 dims x 2 B x K,V = 2 KiB/token/attention-layer).
2. **SYCL.** `fattn-sparse.cpp`: opt-in (`GGML_SYCL_SPARSE_FA=1`, default 0), **single-token
   only** (`Q->ne[1] != 1 -> false`), so every MTP verify batch (2-8 queries) and every
   multi-token decode step runs dense. The gather allows `n_tokens <= 16`.

Port conditions if it is done: (a) hand-port the two new functions
(`qsa_gather_n_sel`, `build_attn_qsa_gather`) and the call site into the fork's
`build_attn_qsa` (the dry run shows the surrounding code moved by ~250 lines and two hunks
conflict); (b) add the `n_sel` padding to `build_qsa_top_k`; (c) **exclude turbo KV types**
(`ggml_type_is_turbo(k->type) -> n_sel = 0`): the gather calls `ggml_flash_attn_ext` directly on
gathered f16 rows, bypassing the fork's Q-rotation / output-inverse-rotation wiring, so turbo
K/V would be attended in the rotated domain against an unrotated Q; (d) bring
`tests/test-qsa-gather-ms.cpp` (357 lines, CPU-only, ctest) as the regression test;
(e) gate `LLAMA_QSA_GATHER` exactly as EngramHalo does and validate on Vulkan0 and SYCL0 with
`GGML_SYCL_SPARSE_FA=0/1` A/B at 32K.

Prerequisite that has nothing to do with EngramHalo: qwen4exp attention is head-dim 256, and
the fork's harness still marks D=256 FA as a known A770 SYCL hang
(`test-sycl-turbo-correctness.cpp` L1147, gated behind `LLAMA_TEST_FA256=1`; the skip ledgers
from 2026-08-13/15 leave it unverified). The 2026-09-26 Ornith runs (Qwen3.5 MoE, head-dim 256)
reported no hangs with FA on under the current driver, so the gate is probably stale - run
`LLAMA_TEST_FA256=1 test-sycl-turbo-correctness` once before planning any qwen4exp-on-SYCL work.

## 4. Cherry-pick plan (items 1 and 2)

```bash
cd /mnt/mrgr/ggml-llama.cpp            # on the merge-resolved commit, branch feat/engramhalo-mmap
git -C /mnt/mrgr/EngramHalo.cpp format-patch -1 610214c8b --stdout > /tmp/drop-behind.patch
git apply --3way /tmp/drop-behind.patch          # expect offsets only (dry run: 4/4 hunks)
# default: keep pages warm on a dev box - change the default branch of the env parse in
# src/llama-model-loader.cpp (LLAMA_MMAP_DROP_BEHIND unset -> mode 1 "unmap only") and say so
# in docs/KV-cache-quantization.md or docs/build.md
cmake --build $BUILD --target llama-cli && \
  /usr/bin/time -v $BUILD/bin/llama-cli -m /mnt/mrgr/models/Qwen3.8-27B-UD-IQ3_XXS.gguf -ngl 99 -n 8 -no-cnv -p hi 2>&1 | grep -E "Maximum resident|Elapsed"
# A/B against LLAMA_MMAP_DROP_BEHIND=0: page cache growth (free -m before/after), load time, first-token latency on a warm second run.
git -C /mnt/mrgr/EngramHalo.cpp format-patch -1 9b884c3db --stdout > /tmp/prefetch-rows.patch
git apply --3way --exclude='ggml/src/ggml-cuda/*' /tmp/prefetch-rows.patch   # loader half only (dry run: 7/7 hunks with fuzz)
```
Tests: `test-backend-ops` unaffected; add a loader unit check that a `TENSOR_READ_LAZY` tensor
is never fadvise'd (the commit's own invariant); run `llama-perplexity` 2 chunks before/after
to prove identical logits (drop-behind cannot change numerics; this is a smoke test that the
mapping was not released early).

## 5. Not claimed

- No EngramHalo binary was built or run here; all performance statements are the author's
  (gfx1151) or derived from reading code. The A770 gap analysis in section 3 is from source gates, not
  from measuring qwen4exp on this box (the model is not present).
- The "Ornith ran head-dim 256 without hangs" data point comes from session notes, not from the
  harness's D=256 probe; the probe itself was not re-run.
- Whether the Qwen team's MTP block was trained with sparse or dense attention (which decides if
  the draft TODO costs acceptance at long context) was not checked against the reference
  implementation; the dense draft's *compute* cost is small (one attention layer over `n_kv`).
- Chunked GDN on SYCL is asserted as an opportunity from the serial loop in the fork's kernel;
  the achievable prefill gain on the A770 was not estimated.
