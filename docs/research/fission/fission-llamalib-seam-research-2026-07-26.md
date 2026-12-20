# Integrating the Raudbjorn llama.cpp fork into Fission: seam choice and kernel specialisation

> **Archived 2026-12-19, never implemented.** Recovered from local disk, where it was
> written on 2026-07-26 and never committed. File and line citations refer to the fork copy
> vendored in the Fission checkout of that date (`/mnt/mrgr/fission` at `0a40afa`), not to a
> commit of this repository; most match there, a few are off by some lines. Treat every
> claim as historical until re-verified against current source. Non-ASCII characters were
> transliterated.

**Date:** 2026-07-26
**Status:** research report, no code changed
**Method:** direct inspection of the local trees, then a 105-agent adversarial web-research pass (5.06M tokens, 5 angles, 3-vote refutation per claim)
**Supersedes in part:** `raudbjorn-fork-integration-report.md` (2026-07-10), whose central recommendation has been overtaken by events
**Extends:** `fission-ralph-sycl-binding-research.md` (in-tree, 645 lines)  -  this report reaches the same conclusion from external evidence

---

## 0. The question was posed as a decision; it is actually an audit

The framing was "confirm that extracting the fork as `llamalib` and building it straight in is ideal." Direct inspection shows both halves are already done:

- `/mnt/mrgr/fission` (branch `rsrch`) **already vendors the complete fork**  -  `ggml/`, `src/`, `common/`, `tools/`, `gguf-py/`, `convert_hf_to_gguf.py`, with `turbo-quants.hpp`, `turbo-wht.cpp`, `ggml-turbo-wht-signs.h` and `ggml-innerq.h` present  -  merged alongside `packages/`, `apps/`, `node_modules/`.
- `packages/provider-llamalib-native` **already exists and is compiled**: `binding.gyp`, `native/fission_llamalib_addon.cpp`, `build/Release/fission_llamalib_addon.node`.

So the live question is not *whether* to vendor. It is **whether the in-process native addon should be the primary serving seam**, given that the sidecar path also exists.

### Two in-tree documents disagree

| Document | Position | Standing |
|---|---|---|
| `raudbjorn-fork-integration-report.md` (2026-07-10) | The fork "must **not** enter the monorepo as C++ code"; use a `serve/` plane with a pinned external tag | **Overtaken**  -  the C++ is in the monorepo |
| `fission-ralph-sycl-binding-research.md` | "Choose the hybrid, with the sidecar/provider seam as the foundation. Do **not** make in-process native binding the primary architectural spine now." | **Upheld** by this report's external evidence |

The shipped addon nonetheless follows the binding research's conditional guidance precisely  -  Node-API rather than Bun FFI, opaque `NativeSessionHandle` typed as `object` rather than a raw pointer, and a typed `NativeInnerqSnapshot` instead of pointer-chasing. The disagreement is about *primacy*, not craftsmanship.

**The binding research named the evidence that would justify going native: a measured local benchmark showing the sidecar seam materially bottlenecks the target loop. No such benchmark exists in the corpus.** That gap is still open.

---

## 1. Recommendations, ranked

### R1  -  Keep the OpenAI-compatible sidecar as the primary seam. (high confidence)

`llama-server` already implements the concurrency scheduler an in-process binding would have to rewrite:

- `-np/--parallel N`  -  server slots, default `-1` (auto)
- `-cb/--cont-batching`  -  **enabled by default**; `common/common.h:545 bool cont_batching = true;`
- `tools/server/server-context.cpp:2813` folds all pending slots into one shared `llama_batch` per forward pass

Decisively: that scheduler  -  `WAIT_OTHER`/child-slot logic, `can_batch_with()` compatibility checks, shared-batch assembly  -  lives in `tools/server/server-context.cpp`, i.e. **application code, not `include/llama.h`**. `libllama` exposes only the raw multi-sequence `llama_batch`/`llama_decode` primitive. **An in-process binding inherits the primitive and none of the scheduler.**

The widely repeated "`--parallel` above 6 doesn't work" objection is a myth: issue #12013's repro was literally "open 8 browser windows," and it was closed with no server-side fix after a maintainer reproduced 8 concurrent streams from Node.js and the reporter independently reproduced from Python. It was Chrome's per-host connection cap.

Sources: [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [#12013](https://github.com/ggml-org/llama.cpp/issues/12013), [#5247](https://github.com/ggml-org/llama.cpp/issues/5247)

### R2  -  Do not reimplement KV/prefix reuse in the binding; it is a server feature. (high confidence)

All verified on master 2026-07-26 and in the vendored tree:

- `--cache-prompt` / `--no-cache-prompt`  -  prompt caching, **default enabled**
- `--cache-reuse N`  -  reuse partially-matching prefixes via KV shifting (opt-in, default 0)
- `-cram/--cache-ram N`  -  cross-slot/cross-request prompt cache, default 8192 MiB
- `-ctxcp/--ctx-checkpoints N`  -  default 32
- `--slot-save-path` + `POST /slots/{id}?action=save|restore`

None require `libllama` access.

**Mechanism correction worth carrying into design:** per originating PR #9866, `--cache-reuse` targets prompts where "the new prompt is the cached prompt with some intermediate tokens dropped"  -  reuse *after* the common prefix diverges. A strictly **growing** shared prefix, which is the naive MoA/debate append case, is already handled by plain prompt caching with no `--cache-reuse` at all.

**Warning: Determinism  -  corrected 2026-07-26 after external review.** An earlier draft said prompt-cache reuse "produces nondeterministic logits" and "collides on the same request path". Both halves were wrong.

*Mechanism.* This is **deterministic path-dependent numerics**, not run-to-run randomness: floating-point reduction order varies with batch composition and prefill chunking. Identical input + batch + cache state reproduces **bitwise-identical** logits. Disabling prompt caching with a single slot already gives bit-for-bit determinism. So an analysis mode is a **config flag, not a research problem**.

*"Same request path" is false as designed.* `cache_key` reuse is scoped to debate/moa chat rounds. TreeFinder necessity/sufficiency hits `/v1/completions` with `echo`, `logprobs`, `max_tokens: 0`, `temperature: 0`, building N+1 **divergent** contexts per traceback  -  the prefix cache has almost nothing to reuse. The native bridge clears KV per request.

*The real risks, neither previously written down:*

1. **If** traceback is repointed at a shared `llama-server` with default `cache_prompt: true` and multi-slot, logprob ratios inherit batch-path noise. Fix is one line per request (`cache_prompt: false`) or a dedicated single analysis slot. In-tree corroboration: `test_completion.py:369` FIXME  -  *"result is not deterministic when using other slot than slot 0"*.
2. **The larger unflagged threat is TurboQuant itself, not caching.** turbo4 shifts logits by +0.27-1.31 % PPL, and PPL *is* mean negative logprob. `treefinder.py:50-51` computes
   `suff = min(1.0, exp(lp_subset - lp_full))` and `nec = max(0.0, 1.0 - exp(lp_removed - lp_full))`
    -  `exp()` of logprob differences, **clamped to [0,1]**. Quantization drift therefore **saturates silently against the clamp instead of surfacing as an error**. If N/S scores are ever computed under turbo KV, quantization noise dominates the error budget, not cache reuse. **No magnitude measurement exists anywhere. This is the experiment to run first.**

   *Editorial correction (2026-12-20): perplexity is `exp` of the mean negative logprob (`tools/perplexity/perplexity.cpp` returns `std::exp(nll / count)`), so +0.27-1.31 % PPL is a shift of about 0.003-0.013 nats in the mean per-token negative logprob. It says nothing about how far an individual logit or logprob moves, and is not a measurement of logit drift.*

### R3  -  Consume logprobs over HTTP, not a custom native path. (high confidence)

Both probability views exist on both endpoints, selectable per request without forking the server:

- Pre-sampling: `logprobs` / `top_logprobs`  -  `server-context.cpp:1856-1900 populate_token_probs` -> `get_token_probabilities()` = plain softmax over `llama_get_logits_ith`
- Post-sampling: `"post_sampling_probs": true` -> `prob`/`top_probs`  -  reads `common_sampler_get_candidates()`
- `server-task.cpp:772` (`/completion`), `:791` (`/v1/completions`), `:847` (`/v1/chat/completions`)

Three taxes apply, all worth encoding in the provider layer:

1. Requesting pre-sampling logprobs **disables backend/in-graph sampling and speculative decoding**
2. The response shape is not strictly OpenAI-compatible
3. Logprobs are hard-rejected with `tools` + `stream`

### R4  -  Scope the native addon to intermediate-tensor observation for provenance. (high confidence; the one genuine in-process win)

`cb_eval` and `cb_eval_user_data` are **public** fields of `llama_context_params`, verified at three layers against **upstream** master, not just the fork:

- `include/llama.h`  -  `ggml_backend_sched_eval_callback cb_eval; void * cb_eval_user_data;` (matches `/mnt/mrgr/fission/include/llama.h:364-365` exactly, so not a fork-local addition)
- `ggml/include/ggml-backend.h:314`  -  public typedef; `ggml_backend_sched_set_eval_callback` exported `GGML_API` at `:352`
- `src/llama-context.cpp:89-90, :1331`  -  copied into cparams and installed; **no source modification required**

Upstream ships a working example (`examples/eval-callback`), maintained through Apr 2026.

This is the capability the HTTP seam genuinely cannot expose, and therefore the addon's correct and only justified scope.

**Constraint, correctly stated  -  these are NOT mutually exclusive.** An earlier draft of this report claimed attention-rollout attribution and TurboQuant capacity could never coexist, on the grounds that turbo KV is "FA-only". **That claim was wrong**, inherited uncritically from `raudbjorn-fork-integration-report.md` (2026-07-10), which called FA-only "a hard rule". The fork has since implemented the escape hatch that the same corpus flagged as the precondition ("unless a dequant-before-transpose path was implemented"). Verified in source:

- `src/llama-model.cpp:2008`  -  `const bool attn_v_trans = !cparams.flash_attn && !turbo_v;` The non-transposed-V configuration is **deliberately selected** for turbo without FA, with an explicit `LLAMA_LOG_WARN` describing it.
- `src/llama-graph.cpp:2189-2193`  -  dequantise **before** transpose: `if (ggml_is_quantized(v->type)) { v = ggml_cast(ctx0, v, GGML_TYPE_F32); } v = ggml_cont(ctx0, ggml_transpose(ctx0, v));`
- The in-source comment confirms turbo semantics survive end to end: *"for turbo the values stay in the WHT-rotated domain, which is exactly what the kqv contraction expects  -  the inverse WHT on kqv below undoes the rotation."*
- `src/llama-graph.cpp:2170`  -  `kq = ggml_soft_max_ext(...)` with `cb(kq, "kq_soft_max", il)`. **`softmax(QK^T)` is a named, materialised ggml tensor on this path**, so `cb_eval` can observe it directly.
- `tests/test-sycl-turbo-correctness.cpp` `[3b]` and `[3c]` (non-FA turbo attention, plus a GQA 4:1 / 8:1 sweep) are **GATE** tests, not XFAIL.

**The true trade is FA speed, not capacity.** Running `-fa off` with turbo KV costs: unfused `ggml_mul_mat` attention instead of `FLASH_ATTN_EXT`, plus a **transient** per-layer F32 V buffer in the attention graph. The KV cache itself stays block-quantised in storage, so the ~3.79x capacity is retained.

Practical consequence for Fission, and it is better than the earlier draft implied: the provenance pass can run **turbo KV + `-fa off`** and read `kq_soft_max` through `cb_eval`, while the throughput path runs **turbo KV + FA**. Same cache format, same capacity, two graph configurations. Budget the F32 V transient (`n_kv x head_dim x n_head_kv x 4 B` per layer) when sizing the provenance context, since it is the one real memory cost.

The FA statement that *does* hold: with FA **on**, `FLASH_ATTN_EXT` is fused and never materialises the score matrix, so attention-score attribution is unavailable in that configuration specifically  -  not in turbo generally.

#### Corroboration and one qualification, from `~/.docs/unsorted`

**Origin of the superseded rule.** `RALPH_TASKS.md` section P1.5: *"HARD RULE regardless of outcome: turbo KV is FA-only. Non-FA (`-fa off`) is architecturally broken for any block-quantized KV type ... `build_attn_mha` **unconditionally** transposes V, which corrupts un-dequantized block-quantized tensors."* Accurate when written; the word doing the work is *unconditionally*, and the transpose is no longer unconditional.

**Independent confirmation of the corrected position.** A prior fission-side analysis reached both halves of R4 separately: *"(~2139-2173) explicitly materializes `kq = ggml_mul_mat(ctx0, k, q)` -> `cb(kq,"kq")` -> `ggml_soft_max_ext` -> `cb(kq,"kq_soft_max")`, which is what cb_eval can observe with FA off. (2) ... `GGML_OP_FLASH_ATTN_EXT`'s result tensor has shape `{v->ne[0], q->ne[2], q->ne[1], q->ne[3]}`  -  the attention OUTPUT (head_dim x heads x tokens), **not** the `[n_kv x n_q]` score matrix."*

**The hook is already wired in-tree.** `common/debug.cpp:33-34`  -  `params.cb_eval = common_debug_cb_eval; params.cb_eval_user_data = this;`, implementation at `:143`. The provenance-observation path is scaffolded, not hypothetical.

**Warning: Qualification the corpus forces on the capacity claim above.** Turbo perplexity measured under `-fa off` was treated as a **methodology violation and retracted**  -  commit `01f4c91`: *"ppl(mistral-7b): mark turbo rows superseded (rule violation: PPL under -fa off); CPU-FA re-run in flight"*. And the GATE test is narrower than it looks: *"`[3c]` is the harness's own regression test for the dequant-before-transpose fix in `build_attn_mha`  -  **not a correctness endorsement of PPL under -fa off**."*

So the precise state is:

| Property on turbo + `-fa off` | Status |
|---|---|
| Layout correctness (no V corruption) | **Verified**  -  GATE `[3b]`/`[3c]`, incl. GQA 4:1 and 8:1 |
| `softmax(QK^T)` observable via `cb_eval` | **Verified** in source, twice, independently |
| KV cache storage size (hence capacity) | Unchanged by construction; **not separately measured** |
| Peak memory | **Higher**  -  transient F32 V per layer, which FA does not need |
| Perplexity / output quality | **Unvalidated.** The `-fa off` turbo PPL rows were explicitly retracted. |

The one reassuring datapoint is for f16, not turbo: CPU-FA 7.6328 +/- 0.048 versus GPU `-fa off` 7.6329 +/- 0.048, delta = -0.0001, described as bit-equivalent.

**Therefore:** the provenance path is architecturally available and the earlier "mutually exclusive" claim remains wrong  -  but before shipping a turbo + `-fa off` provenance configuration, run a PPL gate on it. That measurement does not exist, and the project's own rule was written specifically to stop people assuming it.

#### Second review pass (2026-07-26): the "FA-only" premise is refuted at source, and the conclusion was a non-sequitur

Independent review verified the exemption directly, and it is explicit, not incidental:

- `src/llama-context.cpp:402-407`  -  the "quantized V cache ... requires Flash Attention" **throw exempts TURBO2/3/4 by name**.
- `src/llama-context.cpp:3561-3572`  -  turbo + FA-disabled is a **warning**, not an error: *"falling back to MUL_MAT attention (V is dequantized to F32 at attention time)"*; the hard error below it exempts turbo again.
- `ggml/src/ggml-sycl/fattn.cpp:250-262`  -  the SYCL turbo-FA **veto is already removed**; turbo routes to `BEST_FATTN_KERNEL_VEC`.

Upstream's gate is **V-cache-only**  -  K-cache quantization works without FA. "KV quant needs FA" is a *wrapper packaging decision* (Ollama, KoboldCpp), not an engine constraint. A web pass refuted the generalisation "auto-enables FA for turbo" 0-3.

**On SYCL/A770 the polarity is inverted:** the FA turbo path was the numerically broken one and **non-FA was the working fallback** (fork README:62; trb HEAD *"remove broken turbo KV flash-attention; hard-error turbo on Arc"*). The "FA-only hard rule" in `raudbjorn-fork-integration-report.md:28,83` is **one fork's launch policy for a fused-TBQ4 CUDA path**, not architecture  -  and it is the opposite of the situation on the hardware this project actually runs.

**The conclusion was also a non-sequitur.** Nothing in these trees consumes `cb_eval` attention: zero attention-rollout code across all four `/mnt/mrgr` trees, and `cb_eval` is untouched upstream plumbing (`common/debug.cpp`, `examples/eval-callback`, `imatrix`, `clip`) with **no fission registrant**. Fission's actual provenance is text/NLI (`packages/provenance/`) plus an **HF sidecar in a separate process** that sets `attn_implementation="eager"` precisely to obtain `output_attentions`. And logprob-only attribution (leave-one-out, AttriBoT) needs **no attention tensors at all**  -  llama.cpp always exposes logits regardless of FA.

**Correct narrow statement:** on a single fused-FA pass, attention scores are unobservable. Turbo KV + non-FA + materialised `kq_soft_max` visible to `cb_eval` **is** supported here; you pay MUL_MAT-attention speed and transient dequant buffers, **not KV capacity**. A dual path  -  FA for serving, non-FA replay for attribution  -  is open, with the caveat that replayed scores read quantised K/V and therefore *approximate* what the fused kernel computed.

**On the 3.79x figure.** It is an **internal** capacity measurement (`docs/ppl-results/mistral-7b-q4km/capacity-RESULTS.md`, f16 82,304 -> turbo4 311,552), from an **init-only allocation oracle** on the port binary, with **PPL validated at ctx=512 only**. It is *not* paper-derived  -  the TurboQuant paper's 3.5 bits/channel implies ~4.57x. Fine as an internal number; do not cite it as paper-backed.

### R5  -  Per-feature model specialisation is supported, but out-of-process. (high confidence)

Router mode (landed 2025-12-11) exposes dynamic load/unload and routes by the request's `model` field (`POST` JSON `model`, `GET ?model=`), with `--models-preset`, `--models-dir`, `--models-max` (default 4), and `GET /models` status in `unloaded|loading|loaded|sleeping`.

**The decisive architectural fact for the seam question:** the official ggml-org blog states it "uses a multi-process architecture where each model runs in its own process." **Upstream's own answer to multi-model is itself a sidecar fleet.** The in-process binding gains nothing here and argues against itself.

On a 16 GB A770: pin residency by preset and budget VRAM by hand. `--models-max` accounting is demonstrably unreliable under concurrent fanout, and both relevant bugs were closed **NOT PLANNED** (#20137, #19627).

### R6  -  Treat crash isolation as first-order, but scope the claim honestly. (medium confidence)

ggml fails via `GGML_ASSERT` -> `abort()`, not error returns (#18090, ollama#16147, #7885). The same object code linked into a Node addon **aborts the Node process**, killing every in-flight fan-out branch. `worker_threads` do not help  -  shared address space. The only in-process mitigation is spawning N Node child processes, which is the sidecar topology under another name.

Two honest qualifications:

- It does **not** protect against a GPU hang on a single A770  -  a device-level reset cascades `DEVICE_LOST` across all processes on the card.
- Router mode's crash **recovery** is currently buggy: a dead child becomes an unreaped zombie the router keeps proxying to.

### R7  -  Do not build custom ggml/attention kernels for multi-model residency. (high confidence, negative)

The strongest external evidence for multi-model co-serving gains is Prism (arXiv:2505.04021, rev. Jun 2026): up to **3.3x TTFT SLO attainment, 2x TPOT, >2x cost reduction**. It attributes those gains to **allocator-level GPU memory ballooning on CUDA VMM APIs** plus a two-level control plane  -  **explicitly not** attention-kernel changes. That mechanism has no equivalent in the ggml/SYCL stack. The evaluation is 58 heterogeneous models on up to 32 H100-80G across NVLink nodes; it does not transfer to one 16 GB Arc A770.

Directionally suggestive, implementably useless here.

### R8  -  Confine fork divergence to `ggml/src`; track `tools/server` close to upstream. (medium confidence, structural inference)

Eight claims supporting an in-process-primary or custom-op-heavy strategy **failed** adversarial verification (0-3 or 1-2), including the most attractive bridge between TurboQuant capacity and the fanout argument  -  that `llama-server` statically partitions `--ctx-size` across slots  -  which did **not** survive.

Since the scheduler, router and cache logic all live in `tools/` rather than `include/llama.h`, the maintenance-cheap posture is to keep divergence in `ggml/src` (where TurboQuant actually lives) and consume `tools/server` as near-upstream as possible.

**This is inference from where the code lives, not measured evidence.** See section 2.

---

## 2. Where the evidence is thin  -  read before acting

Ordered by how much it should worry you.

1. **Angle 5 produced zero surviving claims.** Nothing here establishes llama.cpp's stability policy for `include/llama.h`, how ollama / LM Studio / koboldcpp sequence their upstream merges, or what a rebase of a `ggml/src`-diverged fork actually costs. R8 rests on structure, not measurement. **This is the largest gap and it bears directly on the cost of the vendoring decision already made.**
2. **Nothing in the round touches SYCL, Intel Arc or the A770 except negatively** (the Level Zero `DEVICE_LOST` cascade in R6). Every concurrency, cache and logprob finding was verified on unstated or CUDA/Metal backends. **TurboQuant's interaction with server-side prompt caching, `--cache-reuse` and router mode is entirely unmeasured.**
3. **Not one throughput or latency number exists for sidecar-vs-native.** The case for the sidecar is a **capability and risk** case, not a performance case. If in-process wins on latency it would be from avoiding HTTP/JSON serialisation per fan-out branch, and nobody measured it. Fusion round-trips are seconds of generation, so serialisation is almost certainly noise  -  but that is reasoning, not evidence.
4. **Teacher-forced scoring of pre-existing text**  -  per-token logprobs over *prompt* tokens rather than generated ones  -  was neither confirmed nor refuted. `n_probs` is explicitly scoped to generated tokens. **This is the most plausible legitimate justification for the native seam. Verify it before concluding the addon has no scoring role.**

---

## 3. Proposed disposition

| Component | Disposition |
|---|---|
| Vendored fork in monorepo | Keep. The decision is made and the evidence does not argue against vendoring per se  -  only against making the binding primary. |
| `llama-server` sidecar | **Primary serving seam.** Proposers, aggregator, embedder, judge  -  all over OpenAI-compat HTTP. |
| Router mode | Adopt for per-feature model specialisation, with hand-budgeted VRAM and a zombie-child health check working around the known recovery bug. |
| `provider-llamalib-native` | **Demote to a narrow, opt-in capability provider** scoped to `cb_eval` intermediate-tensor observation for provenance. Keep the opaque-handle / typed-snapshot discipline it already has. |
| TurboQuant KV | Aggregator long-context only, dense 7-8B only. Not a fleet-wide default  -  **broken on Qwen3-MoE** (turbo2/turbo3 PPL explodes to NaN). Compatible with attention-score attribution via `-fa off` (see R4); the cost is unfused attention plus a transient F32 V buffer, **not** capacity. |
| Custom ggml ops | Do not build for residency or multi-model. Revisit only if the teacher-forced-scoring gap (section 2.4) turns out to need one. |

### Next actions, in order

1. **Close the section 2.4 gap**  -  determine whether `llama-server` can score pre-existing text token-by-token. This single fact decides whether the native addon has a second justified role beyond provenance.
2. **Run the benchmark the binding research asked for**  -  measured per-fan-out-branch HTTP/JSON overhead at Fission's actual fanout width and payload size. Without it, both seams remain a matter of argument.
3. **Measure TurboQuant against server-side prompt caching**  -  gap section 2.2. The capacity story and the caching story have never been tested together.
4. **Decide the provenance/capacity split explicitly** (R4) rather than discovering the FA collision at integration time.

---

## 3b. Cross-check against the `~/.docs` corpus catalog

Compared against `~/.docs/.docs-fission-llama.cpp-catalog-and-research-corpus-20260726.md` (471 lines, catalogues ~19 retrospective docs + the `llama.cpp-sycl-turbo/` subfolder).

### Independent corroboration  -  corpus rules that confirm findings reached separately

| Corpus rule | Confirms |
|---|---|
| **R4**  -  "Stop `ovms`+`ollama` before any GPU bench (they hold a Level-Zero context on `renderD128`)" | The tenancy discipline the paired harness enforces. This session hit *four* distinct holder classes on `renderD128`  -  editor GPU processes, a user `llama-server`, KDE `kioworker` thumbnailers, and a systemd CPU server. The corpus already knew this class of problem; the harness's fail-closed behaviour is correct, not paranoid. |
| **R14**  -  "Spec-decode is net-negative on realistic prose on the A770. Best prose spec 37.7 vs 39.4 baseline, accept 1/21" | **Strongly corroborates the Phase 2a withdrawal.** Measured independently here: f16 `free_prose` = 1.08x with 0.615-0.680 acceptance and three distinct token hashes. The in-repo `FINDINGS.md` claim of 11.46x and target-exactness was the outlier; the corpus reached "net-negative on prose" by a different route. |
| **R1**  -  "`turbo3` KV is broken everywhere  -  never use it" | The integration report's turbo2/turbo3 NaN on Qwen3-MoE. Two independent observations of the same defect class. |
| **R15**  -  "Track upstream `ggml-org/master` ... the VERDICT line (net diff) is the signal, not the commit count" | R8 above: confine divergence to `ggml/src`, consume `tools/server` near-upstream. |
| **R8**  -  "Set a kernel cache in every backend (`SYCL_CACHE_PERSISTENT`)" | Directly relevant to a measurement error made this session: an 8-token single-repetition `llama-bench` run, dominated by first-use JIT, produced a spurious **-8.5%** for the fused FFN kernel that steady-state measurement later reversed to **+7.9%**. Cold JIT distorts short runs; the corpus already encoded that. |

### Corpus items that are stale

- **R17**  -  "For any new turbo-FA SYCL work, the first fix is the `fattn-tile.hpp:932` bare-`type_K` mis-gate (one line; restores standard f16 FA)". **Verified fixed.** No bare enum-truthiness gates on `type_K`/`type_V` remain anywhere in `ggml/src/ggml-sycl/`; line 932 is now unrelated `VKQ_combine` code. The R12 footgun it instantiates is worth keeping as a rule; this specific instance is closed.

### Warning: Unresolved contradiction  -  the one item that should be chased

**Corpus R1 states: "On the Arc, use mainline AUR `llama.cpp-sycl` (b9787) with `q8_0` KV. ~37.8 t/s live."**

This session's measured baseline on the fork, under verified sole tenancy with the paired harness, is **24.51 t/s** (Mistral-7B-Instruct v0.1 Q4_K_M, q8_0/q8_0 KV, depth 0), rising to 24.53 after the occupancy fix. Even the best post-fix deep-context figure is 16.58 t/s at 16k.

If both numbers are measuring comparable work, **the fork is roughly 35 % slower than the stock mainline build at shallow depth**  -  which would dwarf every optimisation in this session's campaign, including the +146 % deep-context win, because that win is measured *relative to the fork's own baseline*.

Confounds that could dissolve it, none yet checked:
- Different model (37.8 t/s may be a smaller or differently-quantised model  -  the corpus line does not name one)
- Different build (mainline AUR b9787 versus this SYCL-turbo fork)
- Different flags, context depth, or FA state

`/usr/bin/llama-bench` and `/usr/bin/llama-server` exist on this host (dated 2026-06-27) and are *not* owned by a `llama.cpp-sycl` pacman package, so a stock-versus-fork A/B on the identical model is directly runnable.

**Recommended next probe, and it should outrank further fork micro-optimisation:** paired `llama-bench` of `/usr/bin/llama-bench` against the fork's binary, same model, same KV type, same depths, under sole tenancy. If the fork really is materially slower than stock at shallow depth, that is the headline finding and the occupancy work is a correction to a self-inflicted deficit rather than a net gain over the platform.

### Where the two bodies of work are complementary rather than overlapping

- The corpus contains **no** treatment of the in-process-versus-sidecar seam question, and its section 7 gap list confirms there is **no Fission architecture overview, plan, runbook or API spec** anywhere. This report is the first document on the seam.
- The corpus contains **no** mention of the flash-attention occupancy defect (`max_wg_per_cu` dividing work-items by execution units). That finding is new and is upstream-relevant.
- Conversely, the corpus supplies an instrument this session **failed to use**: **R11  -  "the CPU-FA oracle is the decisive instrument for any SYCL port defect"** (`-ngl 0 -fa on` with a short prompt proves the algorithm on CPU; if CPU is correct, the bug is in the SYCL port). When the fused FFN kernel produced garbage, this session isolated it with a shape/pointer dump instead. The oracle is the house method and would likely have been faster.
- The corpus also supplies A770 SYCL build doctrine not used here (**R13**: `options=(!buildflags)`, `-DGGML_CPU=ON` mandatory, drop `-DGGML_BACKEND_DL=ON`, `cmake --fresh` because removing a `-D` does not reset a cached value).

### Scope note

The corpus's single Fission document targets `/home/svnbjrn/projects/fission/fission-2` (branch `implementation-2`, HEAD `7bc15eb`), a **different tree** from the `/mnt/mrgr/fission` (branch `rsrch`) this report inspects  -  and it is the latter that has llama.cpp vendored. The corpus's observation that no Fission architecture doc exists is consistent with this report's finding that **the vendoring decision itself is undocumented**: it appears in neither the corpus, the integration report (which advised against it), nor the binding research (which advised sidecar-first).

---

## 3c. Corrections owed to the corpus (from external review, verified in source)

Independent of the two claims above, the review surfaced stale or contradictory assertions elsewhere. Rule: **trust source over prose**  -  which the trees' own `AGENTS.md` already preaches.

| Location | Assertion | Reality |
|---|---|---|
| `README.md:62`, `fission-util/AGENTS.md:200`, `fission-util/CLAUDE.md:140` | a SYCL turbo-FA veto | **Already removed**  -  `ggml-sycl/fattn.cpp:250-262` routes turbo to VEC. Fix is code-reviewed, **not device-proven on A770**. |
| `raudbjorn-fork-integration-report.md:28` | "turbo KV is FA-only, hard rule" | Contradicted by the trees' explicit non-FA turbo fallback (`llama-context.cpp:402-407`, `:3561-3572`). |
| `research.md:413-800` | apparently distinct content | **Verbatim duplicate** of `research/provgap-phase*.md`  -  one source, not two. |
| `packages/core/src/types.ts:262` | "pre-softmax-ranked attention" | `rcstat.py:9-11` states post-softmax weights via `output_attentions=True`; **pre-softmax is explicitly unimplemented** ("a refinement that needs a forward hook"). Line number differs in the `/mnt/mrgr/fission` tree  -  verify per-tree. |

### Process failure in this document, recorded deliberately

section 2 of this report conceded that *"TurboQuant's interaction with server-side prompt caching ... is entirely unmeasured."* The conclusions in R2 and R4 then **dropped that hedge** and asserted a conflict and an exclusivity as settled fact. Both were wrong, and the hedge that would have prevented it was already written four sections away.

Two of the three failures traced to the same root: **quoting a prior document's conclusion without checking whether its stated precondition still held.** `raudbjorn-fork-integration-report.md` called FA-only "a hard rule"; the corpus that produced it recorded the escape hatch ("unless a dequant-before-transpose path was implemented"); the hatch was implemented, gated, and shipped. Prose outlived the code.

**Standing rule for this document and its successors:** any claim of the form "X is impossible / mutually exclusive / a hard rule" must cite a source line read *in the current tree*, not a prior report.

---

## 4. Provenance

Local inspection: `/mnt/mrgr/fission` (branch `rsrch`), `/mnt/mrgr/fission-GEPA`, `/mnt/mrgr/fission-research-1`, `/mnt/mrgr/fission-util` (all `Raudbjorn/fission`), `/home/svnbjrn/projects/fission/**`, `/home/svnbjrn/projects/fission-report`, `/home/svnbjrn/projects/fission-reviews`.

External round: 105 agents, 5 angles, 3-vote adversarial refutation, 992 tool calls, 19 min wall clock. Findings 1-5 and 7 rest on primary upstream docs, code and issues plus the repo's own vendored tree, several cross-checked at the C++ line level. Finding 6 is medium  -  the crash-isolation quote is a vendor blog claim. Finding 8 is an argument from absence of surviving evidence, which is weaker than a positive result and is labelled as such.
