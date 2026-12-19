# Scrutiny of the two fork-network audit reports, plus the Ornith benchmark - what to do next

Date: 2026-09-26. Inputs: report A ("Fork Triage: What's Actually Worth Taking", spoon-ranked
audit + round 2) and report B (TurboQuant-network audit + "Found 3 more" + the verify-before-trust
batch), pasted by svnbjrn; the Ornith-1.5-35B tuning write-up from the local-models experiments.
Method: every claim that would change a decision was re-checked against the fork's committed
tree (`/mnt/mrgr/ggml-llama.cpp`, anchors from a3d5603d1 and the working tree), the local clones
(`/mnt/mrgr/turbo3-cuda`, `/mnt/mrgr/EngramHalo.cpp`, `/mnt/mrgr/llama-cpp-spectralquant`), and
the GitHub API (`gh`, authenticated) for the rest. Compiler checks ran on this box (ocloc 26.35,
oneAPI 2026.0). Nothing was benchmarked; the Ornith numbers are the user's own.

## 1. How much to trust the reports

Both are useful maps and both are wrong exactly where they are most confident. Score on the
claims that matter for the fork (checked = read the code/diff; not "read the README"):

| Claim | Report | Verdict | Evidence |
| --- | --- | --- | --- |
| "Madreag TCQ claims +13-69% vs TheTom" | B | **wrong attribution** - that range is Madreag's CUDA kernel speedups; TCQ is quality-per-bit (spec in `tcq-port-2026-09-26/spec.md` section 1) | Madreag README L25/L151 |
| "EngramHalo's gather closes the TODO in your qwen4exp.cpp" | B (and A's "Fix in your tree") | **wrong** - the TODO is the MTP *draft* block; EngramHalo's draft block is dense too (its L299/L372/L398) | `engramhalo-eval-2026-09-26.md` |
| "common/speculative.cpp is_mem_shared skips catch-up/trim on a bare, un-arch-gated check -> misfires for qwen4exp" | A | **wrong** - the gate is in `llama_context` (ctx_other kept only for GEMMA4_ASSISTANT, or EAGLE3/DFLASH/QWEN4EXP drafts that lack their own tok_embd/output), and a linked draft cache *shares the target's cell table* (`v_cells_impl(other ? other->v_cells_impl : ...)`, TAG_KV_CACHE_SHARE_CELLS), so target rollbacks already trim it. Skipping the driver-level trim is correct by construction | `src/llama-context.cpp` L281-300, `src/llama-kv-cache.cpp` L260-261, `common/speculative.cpp` L1540 |
| "TheTom/llama-cpp-turboquant is a new lead" | A | wrong (B caught it): it is the fork's own upstream lineage | fork `git log --merges` |
| "hjotha/beellama is downstream of Anbeeld (shared author SubSir)" | B | wrong - parent is ggml-org; no shared history (compare API 404); A was right that it is unrelated, but wrong that there is nothing in it | `gh api repos/hjotha/beellama.cpp` |
| "crusaderky: cherry-pick 4 SYCL/Vulkan commits for free" | B | **moot** - the repo is now `ahead=0` of upstream; the fork syncs upstream past those PRs anyway | compare API |
| "LaurentZuijdwijk touches qwen4exp.cpp +525/-91 - reconcile with your shared-weights fix" | A | misread - those are Daniel Han's upstream qwen4exp PR commits carried pre-merge, not the fork author's; the branch's own work is Marshall's Vulkan/RADV + ROCmFPx + one adaptive-draft commit | compare API author list |
| "Torchit1 Xe2 DPAS INT2 path - portability to Alchemist unverified" | A | half right: `intel_sub_group_i8_i2_matrix_mad_k32(int, int2, int)` **compiles for `-device dg2`** (A770), but the surrounding loads are `__builtin_IB_subgroup_block_read_flat_*` 2D block messages, which are Xe2/PVC-only. The math runs on Alchemist; the kernels as written do not | ocloc: `Build succeeded` for dg2; `torchit1/xe2.hpp` L111-130 |
| "Torchit1: someone already did the Arc SYCL/Vulkan port you'd have to write" | B | only for PrismML's PTQ1_0/PQ2_0 (Bonsai) formats; upstream already ships Q1_0/Q2_0 with SYCL and Vulkan kernels (in the fork) | fork `ggml.h` ids 41/42; `mmvq.cpp` `vec_dot_q1_0_q8_1` |
| "Anbeeld KVarN / precision tail: CUDA-only" | A (correction) | confirmed: `ggml-cuda/fattn-tail.cuh` 45 KB, policy `common/fit-kvarn-tail.cpp` 1 KB, zero fork-authored SYCL/Vulkan commits | contents API, commit search |
| "FellypeMelo: sweep its SYCL correctness fixes" | B | partly stale, partly a **real find** (section 3) | patches read |
| "Ghimli --pin-hot-experts: safe, orthogonal knob" | A | true, but useless on this box (pins evictable expert pages with mlock; 64 GB RAM vs 20 GB model = nothing to evict) | `llama-hot-experts.h` |
| "Andrei-Dr: highest-impact MoE cache design" | A/B | plausible design source; note its `ov/*` branches are **not** OpenVINO (CUDA commits) | branch listing |
| "k0zi decoy", "Kmic-68 CUDA/self-reverting", "kainlan Battlemage rewrite, no CI" | A/B | consistent between reports; not re-verified beyond metadata | - |

Pattern: both reports are strong at provenance and weak at "is this already in the fork / already
upstream / actually reachable on Alchemist". Every "Fix in your tree" item they raised was wrong,
and the one real fork bug (section 3) they did not raise.

## 2. What the Ornith benchmark actually says (and what it changes)

Ornith-1.5-35B-Q4_K_M is `qwen35moe`: 41 layers, `full_attention_interval = 4` (~10 attention
layers, 31 gated-delta-net layers), 2 KV heads, head 256, 256 experts / 8 used, `ssm.state_size
128`. Measured on the A770 with the fork (single runs, temp 0):

| Signal | Number | Implication |
| --- | --- | --- |
| KV cache is tiny; q8_0 reaches 128K at full speed; turbo4 V gains nothing and costs prefill (-15% @8K, -40% @56K) | 126 vs 107 t/s; 82 vs 50 t/s | **KV codecs are the wrong lever for this model class.** The prefill loss is structural: turbo K/V is routed to the VEC kernel for prefill too (`fattn.cpp`: "Turbo KV uses the VEC kernel exclusively"), while q8_0 prefill takes the MKL GEMM path. TCQ would inherit this and add its encode cost. |
| MTP: 80% code / 30% prose acceptance, prose -41% | 17.7 / 10.1 t/s | tested with fixed-depth `draft-mtp`; the fork's `draft-mtp-adaptive` (hysteresis depth controller, `common/speculative-adaptive.h`) exists for exactly this and was not run |
| ngram-mod: +86% on code, but tg @8K on prose drops 16.3 -> 14.0 | -14% | contradicts "drafts nothing on plain prose"; something is proposed and rejected at depth (recurrent rollback + verify batches) - measure acceptance at depth before shipping it for chat |
| No GPU hang at head-dim 256 with FA on | - | the harness's `[7]` D=256 hang gate (`LLAMA_TEST_FA256`) is stale on the current driver; re-run and retire it |
| Prefill 115-126 t/s @8K is the weakest figure | - | hybrid = 31 GDN layers (SYCL kernel is token-serial, `gated_delta_net.cpp` L67, L193 TODO) + MoE experts partly on host (20 GB > 16 GB VRAM). Prefill levers: chunked GDN on XMX, MoE placement/cache, not attention. |
| PPL: q8/q8 +0.04%, q8/turbo4 +0.41% vs f16; needle 3/3 at 56K | - | quality of q8_0 KV is a non-issue here |
| `-b 2048` perplexity died with `UR_RESULT_ERROR_OUT_OF_HOST_MEMORY` | - | host-side allocation ceiling in the SYCL runtime at large batch; worth a look before any long-prefill work (it will bite `-ub 2048` too) |

Also stale after this: the July "qualified A770 default = q8_0 K, turbo3 V, FA off" note.

## 3. New findings the reports missed

1. **Latent correctness bug in the fork: context shift on a padded turbo K cache.**
   The fork pads turbo heads to a multiple of 128 (`llama-kv-cache.cpp` L729-748,
   `n_embd_k_gqa_eff`), but `build_graph_shift` (L2973+) builds its K views with
   `ggml_row_size(k->type, hparams.n_embd_k_gqa(il))`, and `get_can_shift()` (L1902) never
   refuses a padded cache. On any model whose head_dim is not a multiple of 128 (64, 96, 192),
   turbo K or V plus context shift walks the wrong strides and silently corrupts K. FellypeMelo's
   `7367adf` adds the 3-line guard (refuse shift when `layer.k->ne[0] != hparams.n_embd_k_gqa(il)`).
   Unreachable on the current fleet (head 128/256), so a hardening item, not an emergency.
2. **FellypeMelo's D=256 "four defects" (b5eeeac) are mostly already handled differently in the
   fork** - nthreads is a template parameter chosen per device (`ggml_sycl_fattn_vec_get_nthreads_device`),
   the D=512 cap is there, turbo stays off TILE. What the fork lacks is the chunked final combine:
   `ne_combine = nwarps*V_cols_per_iter*D` unchunked (L165). On the A770 (128 threads, warp 16,
   turbo V `nthreads_V = 2`) that is 16K elements at D=256 - fine as half2 with `GGML_SYCL_F16=ON`,
   at the 64 KB limit as float. The comment at L114 says "stay under 128KB SLM"; the A770 has 64 KB.
   Cheap hardening; possibly the historical D=256 hang if a non-F16 build was used.
3. **The DPAS int2 question is settled** (section 1): Alchemist has the s8xs2 DPAS builtin; Torchit1's
   kernels are blocked by 2D block loads, not by DPAS. Only matters for Bonsai-format models.
4. **Torchit1's chunked SYCL GDN is correct but slower than the serial kernel on the B580** by its
   own comment ("scalar SLM math, no XMX"). It is a reference for the UT/WY chunk math, not a win.
5. **FellypeMelo's tests** (softcap, sinks, ne[3]>1, head-dim 64 pair padding, `test-sycl-turbo-hd64.cpp`)
   cover paths the fork's harness may not; cheap to port as tests only.

## 4. Corrected priority queue for this fork (CPU / SYCL / Vulkan / OpenVINO, A770, Ornith-first)

Ordered by evidence x effort. "Steer" items come from the Ornith numbers; "fork" items from the audits.

| # | Action | Why | Effort | Source |
| --- | --- | --- | --- | --- |
| 1 | **Re-run Ornith prose with `--spec-type draft-mtp-adaptive --spec-draft-n-min-adaptive 1 --spec-draft-n-max 3`** (and a `--spec-draft-p-min 0.75` arm) | the -41% prose result used fixed depth; the adaptive controller exists in the fork | hours, no code | steer |
| 2 | **Measure ngram-mod acceptance at 8K depth on prose**; if drafts are proposed and mostly rejected, gate ngram per workload (code instances only) | tg -14% at depth contradicts the "drafts nothing on prose" reading | hours, no code | steer |
| 3 | **Retire the D=256 hang gate**: `LLAMA_TEST_FA256=1 test-sycl-turbo-correctness`; if green, flip the default sweep | Ornith ran head-dim 256 FA clean | hour | steer |
| 4 | **Route turbo K/V prefill through the MKL/GEMM path** (dequant turbo -> f16 in the rotated domain, as `to_fp16_sycl` already does for q8_0) instead of VEC | turbo4 V costs -15..40% prefill purely from kernel routing; also the precondition for any TCQ value | 2-3 d + A/B | steer + `fattn.cpp` |
| 5 | **Take the context-shift guard** (FellypeMelo 7367adf, 3 lines + test) | silent K corruption on padded caches | 0.5 d | section 3.1 |
| 6 | **Take EngramHalo `610214c8b` mmap drop-behind**, default mode 1 (unmap, keep page cache) | applies cleanly (4/4 hunks); lowers load-time RAM peak | 0.5 d | engramhalo-eval |
| 7 | **Chunked combine in the VEC kernel** (FellypeMelo b5eeeac defect 2) + fix the 128 KB comment | robustness at D=256/512 on a 64 KB device | 0.5-1 d | section 3.2 |
| 8 | **MoE expert placement for Ornith**: compare the fork's `ggml-backend-moe-cache.h` against Andrei-Dr's `moe-cache` branch (prompt-routing warm-up, cache-aware routing bias, prefill-mode suspend) - design only, then measure on Ornith | Ornith is MoE-bound with experts partly on host; decode 17 t/s and prefill 120 t/s both hinge on it | 2-3 d study + A/B | A/B reports |
| 9 | **Chunked GDN on XMX for SYCL** (new kernel; references: upstream CUDA chunked GDN, Torchit1's SYCL math, Metal Mamba-2) | 31 of 41 Ornith layers run a token-serial prefill kernel | 1-2 wk | steer |
| 10 | hjotha `--slot-save-auto` (fezzik, June) - automatic disk prompt/KV cache per slot | warm restarts for systemd-managed instances | 1 d, check upstream first | audit |
| 11 | Marshall's `--spec-draft-adaptive` (censored-EMA, all spec types) - only if draft-model/DFlash2 speculation is used; the fork's MTP controller comes first | - | 1 d | audit |
| 12 | TCQ port (`tcq-port-2026-09-26/plan.md`) - **defer** until #4 lands and a dense long-context workload (Llama-3.1-8B/Mistral at >=64K) is actually a target; also explain the "turbo2/turbo3 blow up on Qwen MoE" note first, since TCQ shares the same rotation/norm pipeline | doable, but no beneficiary on the deployed model | 3-4 wk | tcq spec |
| - | Skip: EngramHalo gather (Flash-Next only; kernel sparse FA covers SYCL, f16 KV covers Vulkan), Anbeeld KVarN/tail (CUDA; idea only), Torchit1/zacaj ternary (Bonsai only; Xe2 loads), Ghimli pin (no memory pressure), dbrain worker isolation (systemd instances already; stale base), crusaderky (empty), k0zi (decoy), Kmic-68/Fenix46-paged/atretador-HIP (CUDA/HIP), kainlan (Battlemage rewrite, reference), XZiar (IQK only), LucaCatone (research), ironblock/gelubodrug (covered by the fork's MTP) | | | |

## 4a. Review round 1 (benchmarker, 2026-09-26) - verified corrections and revised order

Each point re-checked against the fork before accepting.

**Corrections accepted (verified):**
- `draft-mtp-adaptive` *was* tested (run 03, prose 10.5 t/s). The controller's floor defaults to
  3 and is also the starting depth (`common/common.h` L330 `n_min_adaptive = 3`; `--spec-draft-n-min-adaptive`
  help text: "the depth starts here and never drops below it"), so run 03 could not adapt below 3.
  The floor-1 retest now running is the first real test of adaptation. My "untested" was wrong.
- Ornith layout: GGUF `nextn_predict_layers = 1`; `blk.40` is the MTP head (has attn tensors);
  trunk attention layers are 3,7,...,39 -> **40 trunk layers = 10 attention + 30 GDN**, not 41/31.
- Prefill metric: the 115-126 t/s figures are llama-benchy pp @d8192 (history included, ~8.7k
  tokens averaged); the comparable llama-bench number is **pp512@8k = 155.7 t/s**. Prefill is still
  the weakest area; quote the llama-bench figure.
- #4 (turbo prefill via MKL) is demoted. The fork's own gate on Llama-3.1-8B (D=128) measured
  turbo3 **335.46 t/s vs q8_0 318.75 t/s at `-c 4096`, ratio 1.052**
  (`docs/research/turbo3-quality-gate-llama31-8b-2026-09.md`), so VEC-only routing is *not* a
  blanket prefill loss; the Ornith loss is D=256 at 8K-56K. Whether D=128 dense models lose at
  depth is unmeasured: run `llama-bench -m Llama-3.1-8B ... -p 512 -d 0,8192,32768` for turbo3 vs
  q8_0 (~30 min) before spending days on routing. #4 stays only if that ratio falls with depth.
- #3 (D=256 gate): serving shapes do not cover what `test-backend-ops`/the harness sweep. Retire
  only after several idle `LLAMA_TEST_FA256=1` passes in a row; note the harness probe is f16-only.
- #9 (XMX chunked GDN) after profiling, not before. `-ncmoe 24` -> pp512@8k 126 vs 155.7 with
  `--fit` shows prefill is at least partly expert-placement bound; a `-ub` sweep (512->2048) was
  never run. Profiling reality check: `GGML_SYCL_GRAPH_PROFILE=1` reports graph-level totals only
  (prepare/record/submit/wait, `ggml-sycl.cpp` L6656-6700), not per-op time. Use (a) llama-bench
  `-ncmoe` x `-ub` sweep, then (b) `test-backend-ops perf -o GATED_DELTA_NET` and `-o MUL_MAT_ID`
  at Ornith shapes (S=128, H=?, n_tokens 512) to apportion GDN vs expert time.
- #5-#7 are hardening items with no Ornith link; ranked below the measured items.
- "Not claimed" gains: all acceptance figures are temp-0 (web UI serves at 0.6); benchy pp
  numbers include depth prefill.

**One pushback returned:** "context shift isn't supported for recurrent/hybrid models" does not
hold in this fork - `llama_memory_hybrid::get_can_shift()` delegates to the attention cache and
`llama_memory_recurrent::get_can_shift()` returns true (`llama-memory-hybrid.cpp` L136,
`llama-memory-recurrent.cpp` L781). On Ornith the padded-K guard protects nothing anyway (head 256
is not padded); it matters for head 64/96/192 + turbo + shift on other models. Ranking unchanged.

**Revised order (adopting the reviewer's, with one gate added):**
1. MTP-adaptive retest with floor 1 (running). If prose still loses, try `--spec-draft-n-max 2`
   and a `--spec-draft-p-min 0.75` arm.
2. ngram-mod acceptance at 8K depth via `/v1/chat/completions` (`timings.draft_n`,
   `draft_n_accepted`), at temp 0 **and 0.6**; decide per-workload gating.
3. `-ub` sweep (512/1024/2048) x expert placement (`--fit`, `-ncmoe` around fit's choice, `-ot`
   for GDN/attention pinned on GPU) with llama-bench pp512@8k; then test-backend-ops perf for
   GDN vs MUL_MAT_ID. Hours, no code.
4. D=256 gate, several idle runs; retire only if all pass.
5. Choose between MoE-cache work (#8) and XMX chunked GDN (#9) from step 3.
6. Llama-3.1-8B turbo3-vs-q8_0 prefill at depth (30 min); #4 only if the ratio falls with depth.
7. Hardening when idle: context-shift guard, EngramHalo drop-behind (mode 1), chunked VEC combine.
8. TCQ port: still deferred (needs #6 to show a beneficiary).

## 4b. Review round 2 (fork reviewer): MTP rollback is already bounded - verified, and what it implies

Verified in the fork: `0eadefebd` (Pascal, 2026-09-01, PR #28123 "qwen4exp: support recurrent state
rollback") carries the quoted numbers (183/144 t/s with the fix vs 123/83 before, 108 without a
draft, on Flash-Next); `llm_arch_supports_rs_rollback()` (`llama-arch.cpp` L1148) includes
`LLM_ARCH_QWEN35MOE`, so Ornith qualifies; `need_n_rs_seq()` (`common.h` L406) sizes `n_rs_seq`
to `draft.n_max` for draft-mtp / draft-mtp-adaptive / EAGLE3 / DFLASH / DSPARK;
`common_context_can_seq_rm()` returns `SEQ_RM_TYPE_RS` whenever `n_rs_seq > 0` before considering
FULL; `llama_memory_recurrent::seq_rm` reverts via `rs_idx` snapshots when `rollback <= n_rs_seq`
and nothing is pending. `--gdn-replay` is off by default. Conclusion stands: rollback is not the
cost on Ornith.

The reviewer still conflates the qwen4exp TODO (MTP draft block attends densely) with the trunk's
dense-mask QSA path; see `engramhalo-eval-2026-09-26.md` section 1. Not new.

**What the run logs say the cost actually is.** From `experiments/results.md` (runs 02/03,
`n_max = 3`, temp 0):

| run | tokens | drafted | accepted | rounds = drafted/3 | tokens/round | t/s | ms/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 02 code | 1500 | 1320 | 1061 (80%) | 440 | 3.41 | 17.66 | 193 |
| 02 prose | 512 | 798 | 243 (30%) | 266 | 1.92 | 10.11 | 190 |
| baseline (no draft) | - | - | - | - | 1 | 16.6 / 17.2 | 58-60 |

A round costs **~190 ms regardless of content**, i.e. **3.2x a single-token step**, for a 4-token
verify batch plus three 1-layer draft forwards. A batch of 4 that costs 3.2x a batch of 1 gets
almost no amortisation, which is the signature of cost that scales per token: **expert weight
traffic** (each token routes to 8 of 256 experts; 4 tokens touch up to 32 distinct experts per
layer, and part of the expert set lives on the host). Dense weights (attention, GDN) would
amortise. Break-even at `n_max = 3` is 3.2 tokens/round -> ~73% acceptance: code (80%) barely
wins, prose (30%) cannot, and no rollback fix changes that.

Prediction for the floor-1 adaptive retest: 1-token drafts make a round ~ a 2-token verify
(~1.7-1.9x a step), so prose breaks even only if first-token acceptance exceeds ~70-80%. Expect
prose to land between 12 and 16 t/s, still under the 17.2 baseline. If it beats 17.2, the
per-token-cost model above is wrong and worth revisiting.

Same mechanism explains ngram-mod's 16.3 -> 14.0 at 8K depth: rejected n-gram drafts pay the
verify-batch cost.

**Steer:** the decode lever for Ornith is the per-token expert cost (placement: `-ncmoe`, `-ot`,
the moe-cache; Andrei-Dr's prompt warm-up / routing-bias ideas), not speculation tuning. It is
the same lever as prefill (section 4a step 3), which is why that sweep is the single most valuable next
experiment. Speculation only pays where acceptance is very high (code with ngram-mod).

## 4c. Review round 3 (2026-09-26 18:00-18:20): runs 12/13, the deployed binary, control-iq2m.sh

**Prediction check (section 4b said floor-1 prose lands 12-16 t/s).** Run 12 (`draft-mtp-adaptive`, `--spec-draft-n-min-adaptive 1 --spec-draft-n-max 3`, ctx 131072, FA on, q8/q8): prose **7.99 t/s** (draft 532 / accepted 222), code **12.85 t/s** (1309 / 1056). Both are below runs 02/03 (fixed depth 3 and floor 3, ctx 32768). Derived per round (rounds = predicted - accepted): prose 233 ms at 2.06 drafts/round, code 263 ms at 2.94 drafts/round, versus ~190 ms at ~3 drafts/round in runs 02/03 - a flat ~ +70 ms per round that does not depend on depth. The 70-token prose prompt also ran at 9.2 t/s versus 40-45 t/s in every other run. Run 12 changed two variables at once (floor 3->1 and ctx 32768->131072), so it cannot attribute the +70 ms. Direction of the prediction held (under the 17.2 baseline); the magnitude was wrong, and the section 4b per-token cost model is incomplete: there is a per-round fixed cost F at least as large as the per-token verify cost. Run 13 (run 12 plus `--spec-draft-p-min 0.75`): prose 13.89 t/s (197 / 160), code 16.81 t/s (1108 / 1034) - gating drafts recovers most of the loss and still lands under no-spec. Disambiguation runs, in order: (a) run-02 config at ctx 131072; (b) floor 1 at ctx 32768; (c) fixed `draft-mtp` n_max 1 and 2 at ctx 32768, then fit T(n) = F + (p+d)*n + p across n = 1, 2, 3.

**Deployed binary.** `/usr/bin/llama-server` is package `llama.cpp-sycl-f16-git b10146.c83464b8d-2` (commit c83464b8d, 2026-09-14; built 2026-09-26 01:38; URL Raudbjorn/ggml-llama.cpp; recipe not found under ~/projects, ~/aur, ~/dev). All runs 01-13 used it. The fork worktree HEAD (a3d5603d1, mid-merge) is 2104 commits ahead. c83464b8d already lists QWEN35MOE in `llm_arch_supports_rs_rollback` and sizes `n_rs_seq` from `need_n_rs_seq()`, so section 4b holds for the deployed binary; 0eadefebd is qwen4exp-only. Of the 135 commits since c83464b8d touching common/speculative.cpp, llama-memory-recurrent.cpp, qwen35moe.cpp or server-context.cpp, three matter here: 5fdfa6282 (2026-09-06, GDN q/k normalization `max` -> `rsqrt`, i.e. eps inside the root, all 30 GDN layers; the PPL and needle numbers in experiments/ are pre-fix), 5d806aa25 (2026-09-08, server checkpoint eviction: short prompts re-prefilled hybrid models from an older checkpoint), 08618ff8e (2026-09-26, K/V and recurrent state cleanup after failed restores). Rebuild the package before drawing quality conclusions or comparing against the tree.

**MoE expert cache.** `--moe-cache` is in the deployed binary, but the provider API (`ggml/src/ggml-backend-moe-cache.h`) is implemented only by the Vulkan backend (`ggml-vulkan.h` / `ggml-vulkan.cpp`); `ggml-sycl.cpp` has no provider. The journal line "MoE cache fit: no cache provider is loaded" is therefore expected on SYCL, and the section 4a step-5 lever means a Vulkan build, not a flag. `/opt/llama.cpp-vulkan` exists (flat layout, `/opt/llama.cpp-vulkan/llama-server`, an upstream ggml 0.12 build from June used by the gpt-oss instance, not a fork build, so it has no MoE-cache provider); an earlier check probed a `bin/` subdirectory and wrongly reported it missing.

**Fit versus explicit placement.** With `--fit on` and `-ncmoe N`, `common/fit.cpp` throws "tensor_buft_overrides already set by user" and `common/common.cpp` restores the pre-fit parameters (a COM_ERR line, not fatal). So `-ncmoe` passes through the systemd template unchanged, which makes a within-quant placement A/B possible.

**control-iq2m.sh** (experiments/, 2026-09-26 17:56) was reviewed in chat. Skeleton sound. Required fixes: run only after run 13's benchy finishes; assert IQ2_M placement from the journal (absence of "tensor overrides to CPU are used with mmap enabled"); bench parity `-fitc 32768 -ctk q8_0 -ctv q8_0`; add a within-quant arm (IQ2_M + `-ncmoe`) and a fixed n_max 1 arm; trap-based production restore. The llama-bench pp1/pp2/pp4 proxy measures verify amortization only, not F.

## 4d. Control results (2026-09-26 18:30-19:30): the verify batch is dispatch-bound in ggml-sycl mul_mat_id

llama-bench (`-fitt 1024 -fitc 32768 -ctk q8_0 -ctv q8_0 -fa 1 -d 1024 -r 5 -t 12`, production stopped):

| model / placement | pp1 | pp2 | pp4 | marginal per extra token |
|---|---|---|---|---|
| Q4_K_M, fit (experts partly on host) | 59.5 ms (16.81 t/s) | 145 ms (13.78 +/- 3.26 t/s, noisy) | 191.7 ms (20.87 t/s) | 44 ms (pp1->pp4) |
| IQ2_M, all on GPU (journal: no CPU overrides) | 102.5 ms (9.76 t/s) | 175.7 ms (11.38 t/s) | 268.3 ms (14.91 t/s) | 55 ms (pp1->pp4), 46 ms (pp2->pp4) |

Served arms (IQ2_M, ctx 32768, FA on, q8/q8): c1 no-spec 9.68 t/s on both probes (103 ms/step = pp1); c2 `draft-mtp` n_max 3: code 6.96 t/s (787/2142 accepted = 37%), prose 5.26, ~300 ms/round = pp4 + 3 drafts x ~11 ms; c3 same + `-ncmoe 20` (journal shows the CPU override): code 9.19, prose 7.53, 230 ms/round; c4 n_max 1: code 10.52 (749/750 accepted), prose 8.04, 190 ms/round = pp2 + one draft.

**Reading.** The benchmarker attributed the near-linear batch cost to MoE weight traffic (four tokens touch ~30 distinct experts). The data contradict that attribution: IQ2_M reads 2.3x fewer expert bytes than Q4_K_M yet its marginal per-token cost is the same or higher (46-55 vs 44 ms), and moving 20 layers of IQ2_M experts to the CPU (c3) made rounds cheaper, not dearer. Mechanism, from `ggml/src/ggml-sycl/ggml-sycl.cpp` (same shape in the deployed c83464b8d): `ggml_sycl_mul_mat_id` takes the fused `ggml_sycl_mul_mat_id_mmvq_fused` route (upstream #21920, abotsis, 2026-04-22, "fused MoE mul_mat_vec_q for TG") only when `ne12 == 1`, i.e. a single token. Any larger batch copies `ids` to the host, drains the queue with `stream->wait()`, counting-sorts the routed rows on the host, gathers with `k_copy_src1_to_contiguous`, calls `ggml_sycl_mul_mat` once per expert that received rows, then scatters back. At batch 4 that is ~30 experts x 3 expert matrices x 41 layers ~ 3.7k GEMV launches plus 123 host syncs per verify step; each extra token adds ~7-8 new experts per layer ~ 1.9k launches ~ 46 ms, i.e. ~24 us per launch. The verify batch is dispatch-bound, not bandwidth-bound. The same loop serves prefill: pp512 routes to all 256 experts, ~31k launches per ubatch, which is the wall behind 155 t/s pp512@8k rather than host expert traffic. ngram-mod still wins on code because a ~17-token batch amortizes even this loop (run 04: 499 ms per round ~ 29 ms/token).

**Implications.** (1) MTP off in production for now: agreed. (2) The fix is a kernel, not placement or a KV codec: an ids-aware fused MMVQ for batches 2-8 (extend the #21920 path; CUDA has mmq/mmvq with ids) would make a batch-2 verify nearly free, and c4's 99.9% first-token acceptance on code would then pay. (3) The Vulkan backend already dispatches `ggml_vk_matmul_id` once per (layer, matrix) with the ids buffer for any batch size, and holds the only `--moe-cache` provider; a Vulkan build benchmarked on Ornith Q4_K_M (pp1/2/4, pp512@8k, tg) is the cheapest test of the whole thesis. (4) With fixed depth (c2) a round costs pp4 plus the drafts, so the +70 ms per round in run 12 was specific to adaptive floor 1 and/or ctx 131072; moot while MTP is off.

## 4e. Cross-check against FellypeMelo/llama-cpp-turboquant-SYCL (2026-09-26 21:30)

Full comparison in `fellype-turboquant-sycl-vs-fork-2026-09-26.md`. Two items change the hardening
list above. (1) **Context shift with any quantized K cache crashes** on the deployed build: reproduced
on the CPU backend with Qwen3-1.7B Q8_0, `-ctk q8_0 -c 256 --context-shift` (SIGSEGV in
`llama_kv_cache::build_rope_shift`; f16 K completes). The fork's quantized branch calls
`llama_mul_mat_hadamard(tmp, rot)` with `rot == nullptr` unless `LLAMA_ATTN_ROT_K_OVERRIDE=1`. Guard
the calls; refuse or implement shift for turbo K; take 7367adf for padded K. This supersedes the
"latent bug" wording in section 3: it is a reproducible crash behind an opt-in flag. (2) **Turbo-V prefill
routing**: his f16-shadow + TILE shim gives 10.6x pp2048 at D = 256 on Battlemage; in our tree the
chunked MKL path plus the existing turbo -> f16 converters is the natural implementation, and it targets
exactly the Ornith turbo4-V prefill loss measured in section 2. Item #4 of the queue ("turbo -> MKL prefill")
is therefore re-promoted, scoped to precise-K x turbo-V.

## 5. Not claimed

- No fork code was run here; the experiments are the user's to run. Effort figures are estimates.
- All acceptance figures quoted from the Ornith write-up are temp-0; the web UI serves at 0.6.
- The Ornith "prefill @8k" column is llama-benchy pp @d8192 (depth prefill included); llama-bench
  pp512@8k is 155.7 t/s.
- The `is_mem_shared` ruling rests on the shared-cells linkage; a qwen4exp draft *with* its own
  embeddings/head would run non-shared, which is also handled. Not exercised end-to-end (no
  Flash-Next model on disk).
- The DPAS int2 check is compile-only (ocloc for dg2); no kernel was executed.
- The Ornith "prefill is GDN+MoE bound" reading is inferred from the architecture and the SYCL
  kernel, not from a profile. `GGML_SYCL_DEBUG` / a per-op timing run would confirm it.
- FellypeMelo's remaining July commits (TILE routing for asymmetric turbo, mixed-width curation,
  CI gates) were not audited hunk by hunk against the fork.
