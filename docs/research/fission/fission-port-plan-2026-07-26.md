# Fission inference sidecar - port plan into Raudbjorn/ggml-llama.cpp fork

> **Archived 2026-12-19, never implemented.** Recovered from local disk, where it was
> written on 2026-07-26 and never committed. File and line citations refer to the tree of
> that date (fork `a3a8f7b99`) and have drifted; treat every claim as historical until
> re-verified against current source. Non-ASCII characters were transliterated.

Date: 2026-07-26. Revision 2, incorporating the read-only adversarial research pass of the
same date (findings F1-F13 against revision 1; repo HEAD a3a8f7b99). Status: plan,
pre-implementation. Source read: full
`/mnt/mrgr/projects/fission/fission/inference/src/fission_inference/` (15 files), vendored
`tools/server/`, `tools/perplexity/perplexity.cpp`, `common/speculative.cpp`, live Fission
TS consumers, and the native addon checkout. Aligned with
`fission-llamalib-seam-research-2026-07-26.md` R1-R8 (sidecar primary, logprobs over HTTP,
native addon scoped to tensor observation, `tools/server` tracked near upstream).

Revision-2 headline changes, each re-verified in source before adoption:

- The "zero-build llama-perplexity" falsifier instrument is **refuted**: the tool requires
  `tokens.size() >= 2*n_ctx` (`tools/perplexity/perplexity.cpp:314,480`) and scores only
  the last half of each window (`:537,547` `first = n_ctx/2`), clearing memory per chunk.
  Short traceback cases cannot pass the minimum; padded ones score the wrong tokens. An
  exact answer-mask scorer is now a **prerequisite** of the falsifier, which reorders the
  plan: instrument first, falsifier second.
- The "MTP all-position-logits precedent" is **refuted**: the prefill comment says MTP
  wants logits at every prompt position, but the flag passed is `slot.need_embd()` and the
  MTP implementation overrides `need_embd()` to `false`
  (`common/speculative.cpp:1641-1643`; `need_embd_nextn()` is the true one). Comment is
  stale prose; valid precedents are the public `llama_batch.logits` contract
  (`llama.h:244-265,1023-1040`) and `perplexity.cpp` teacher forcing.
- Traceback and RCStat have **live opt-in product consumers** in the dirty Fission
  checkout: `packages/providers/src/whitebox.ts:53-80` (traceback), `:93-118` (rcstat);
  `packages/fusion/src/engine.ts:24` hard-codes
  `POST_RATIONALIZED_ATTENTION_FLOOR = 0.05` and `:307` rewrites authoritative provenance
  labels from RCStat share. Step 2's payoff is bigger than stated; RCStat's blast radius
  is user-visible causal labeling, not research-grade output.
- RCStat is **cut from the default product port** to a research track (F9): attention
  share is an observational statistic; the causal "post-rationalized" label outruns both
  camps of the attention-explanation literature (Jain & Wallace N19-1357; Wiegreffe &
  Pinter D19-1002), and the in-file "~93% to ~39%" accuracy note has no recoverable
  primary artifact - deleted from planning evidence.
- FACTUM's calibration corpus is **16 synthetic rows** (`inference/data/citations.jsonl`),
  eight paired trivia questions. A heldout split of 16 rows cannot estimate four
  thresholds; a representative labeled corpus + baseline comparison is now a
  pre-scheduling gate for the observer port.
- Native addon state resolved from "unverified" to **present but narrower than needed**:
  `/mnt/mrgr/fission` HEAD 097c147d6, dirty (6 unstaged / 4 untracked), compiled addon
  SHA-256 b1485ddb...6200. `packages/provider-llamalib-native/src/native.ts:11-44` exposes
  createSession / generate / destroySession / statusMessage / innerqSnapshot - **no
  prompt-span scoring, no tensor observation**. `fission_llama_bridge.cpp:154-162
  token_logprob` reads only the last output row, used for generated tokens (`:339-347`).
  "Extend the bridge" means new ABI surface, and the bridge already carries an ABI
  version/size handshake to evolve behind.

## Standing facts (source-verified 2026-07-26)

- llama-server rejects OpenAI `echo`: `tools/server/server-common.cpp:805-808` in this
  tree ("Only no echo is supported"). No `text_offset`, no `prompt_logprobs` anywhere in
  `tools/`, `common/`, `include/`. Prompt-token scoring: **capability absent, must be
  built.** `logprob.py` was written to the legacy OpenAI completions dialect that
  llama-cpp-python's server implements, not llama-server; it is broken against this server
  today (sends `echo: true`, gets a throw).
- `n_probs` fills generated tokens only (`server-context.cpp:3898-3900`); prefill flags
  output on the last prompt token only (`server-context.cpp:3636`).
- `n_predict=0` quirk: server samples exactly one token before the budget check
  (`server-context.cpp:1951-1956,3870-3900`); not a scoring contract.
- The row produced at prompt position i scores token i+1. Answer NLL is a sum over an
  explicit target-token mask. Any instrument must honor that alignment across ubatch
  seams (the score for a token at a ubatch boundary comes from the prior ubatch's last
  row).
- Turbo SYCL FA is device-proven at correctness-harness level (2026-07-09 A770 run:
  turbo3/turbo4 pass d=128/256 prefill/decode and GQA 4:1/8:1, turbo2 xfail;
  `Raudbjorn-fork-fa-occupancy/docs/research/2026-07-09-a770-benchmark-results-incremental.md:49-68`).
  Never PPL-gated on SYCL FA (turbo PPL gates ran on CPU FA), so logprob *quality* on the
  exact production path is unmeasured - the falsifier is the first such measurement.
- Capacity: 3.79x replicated across two 7-8B models, 3.66-4.27x at N=1-8 concurrency,
  turbo4 beats q4_0 on PPL gates (measured-report evidence; raw logs not fully
  reconstructed in the research pass - medium confidence, verification lead:
  `docs/ppl-results/*/RESULTS.md`). Binding caveats: OOM-detected allocation ceiling,
  ceilings past n_ctx_train, and exact-type claims require
  `TURBO_LAYER_ADAPTIVE=0 TURBO_AUTO_ASYMMETRIC=0` - **and the effective K/V types must be
  recorded from runtime output as evidence, not assumed from env vars** (high-GQA silently
  upgrades K to q8_0).
- Determinism: identical input + batch + cache state is bitwise reproducible;
  `cache_prompt:false` + single slot is the practical deterministic setup (in-tree FIXME
  `tools/server/tests/.../test_completion.py:369`). The
  `spec-f16-exactness-2026-07-26/summary-wg{2,16}.json` bitwise results cited in
  revision 1 were **not found in the corpus snapshot** by the research pass - locate and
  hash those files before using that paragraph as a planning fact. The split-K
  fixed-split-size constraint (UNEXHAUSTED-AVENUES-2026-07-25.md sec. 7) stands.
- Pre-sample logprobs disable backend sampling (`server-context.cpp:1848-1859`). The
  claim they also disable speculative decoding is unverified; verify or omit.
- Model identity is unpinned: `Qwen/Qwen2.5-0.5B-Instruct` and the NLI model are mutable
  Hub IDs with unknown revisions. Pin exact revisions before any cross-engine claim.

## The real prize

Today the sidecar attributes with Qwen-0.5B float32 regardless of what model produced the
answer: attribution engine != serving engine. Bucket A buys attribution **on the serving
model**, at turbo-KV context lengths the HF sidecar cannot hold - and it feeds
already-wired consumers: `whitebox.ts` traceback results are attached to returned turns by
`engine.ts:274-284` today (opt-in, dirty state). Capacity and fidelity, not speed.

## Bucket table

| Capability (module, endpoint) | Bucket | Justification | Evidence |
|---|---|---|---|
| Chat completions (`app.py:66-91`) | **A - already exists** | llama-server native endpoint; Python version is a lock-serialized reimplementation. Delete, do not port. | `server.cpp:250-291`; `app.py:70-83` |
| `/health`, `/v1/models` | **A - already exists** | llama-server has both. | `server.cpp:250-291` |
| Teacher-forced prompt logprobs (`logprob.py` contract) | **A - build** | Logits only; primitives public in `llama.h`; server never flags prompt rows. | `server-common.cpp:805`; `llama.h:1023-1035`; `perplexity.cpp:377` |
| Traceback N/S (`treefinder.py`, `/v1/traceback`) | **A** | Pure logprob arithmetic, zero runtime imports; live product consumer exists. | `treefinder.py:50-53`; `whitebox.ts:53-80` |
| Distillation provenance (`distillation.py`, no endpoint) | **B** | Logprobs-only Python library over three backends (incl. an HF teacher); stays a client of the new capability. | `distillation.py:18-28` |
| FACTUM (`scoring.py`+`hooks.py`+`factum.py`, `/v1/attribute`) | **A - deferred, evidence-gated** | Tensors observable via `cb_eval`; but empirical value unproven on a 16-row corpus - validity gate precedes port. | `hooks.py:36-40`; `scoring.py:22`; `citations.jsonl` (16 rows) |
| RCStat (`rcstat.py`, `/v1/rcstat`) | **C - research track (was A-deferred)** | Attention share is observational; live consumer converts it into authoritative causal labels via hard-coded 0.05 floor; intervention validation required before any product path. | `rcstat.py:110-113`; `engine.ts:24,307`; Jain & Wallace 2019; Wiegreffe & Pinter 2019 |
| NLI entailment (`nli.py`, `/v1/entail`) | **B** | Second HF encoder model; no llama.cpp equivalent; separable service. | `nli.py:15,50-55` |
| Claim split (`claim_split.py`, `/v1/split`) | **B** (regex) / **C** (mT5 opt-in) | Regex default pure Python; seq2seq path transformers-bound, opt-in. | `claim_split.py:19-27,41-50` |
| WASA watermark (`wasa.py`) | **B** | Pure zero-width-Unicode string ops; porting buys nothing. | `wasa.py:11-13` |
| Fingerprint (`fingerprint.py`, no endpoint) | **C** | Backprop into embeddings; no autograd in llama.cpp. | `fingerprint.py:34-46` |
| Calibration (`calibrate.py`, CLI) | **C now, superseded by FACTUM gate** | Same-set F1 selection over 16 rows; invalid protocol AND insufficient data. | `calibrate.py:50-61`; `citations.jsonl` |
| HF loader (`models.py`) | **B** | Sidecar's loader for bucket B. `attn_implementation="eager"` stays load-bearing there only. | `models.py:43` |

## Bucket A - dependency order (revised: instrument precedes falsifier)

Revision 1 had the falsifier at step 0 with a "zero-build" instrument; that instrument is
refuted (F1). The exact scorer is now built first, gated by a token oracle, and only then
is the falsifier run with it. Chat retirement is an independent lane, not a sequence step.

### Step 1 - exact prompt-span scorer (route b: bridge extension)

Ordering constraint (hard): the sidecar's `HFBackend` is the ONLY working traceback
backend today. Nothing sidecar-side shrinks until a native route is built AND gated green.

- **Mechanism:** extend `fission_llama_bridge.cpp` with a prompt-span scoring entry point:
  mark all prompt positions for output via `llama_batch.logits`, consume rows per ubatch
  (compute log-softmax of the actual next token immediately, discard the row), return
  per-token `{token_id, target_id, logprob}` plus a null-first-token marker. New ABI
  surface behind the existing version/size handshake - the current addon exports
  createSession/generate/destroySession/statusMessage/innerqSnapshot only, and
  `token_logprob` reads a single row; this is an extension, not a reuse.
  Determinism-clean by construction: per-request KV clear, no shared slots, no batch
  cohabitation.
- **Acceptance gates (the scoring contract - F5, all binding):**
  - exact i -> i+1 alignment against a direct oracle (tiny model, per-token teacher
    forcing);
  - every ubatch seam covered by a boundary fixture (pending target across seams);
  - first-token/BOS semantics explicit;
  - inputs are **token IDs**, not text: the client tokenizes `ctx+answer` jointly and
    supplies the answer-start index. A prefix-stability test
    (`tokenize(ctx+ans) == tokenize(ctx) + tokenize(ans)` over the production seam set)
    decides whether text-based convenience wrappers are ever safe - BPE seams are not
    prefix-stable in general, so "use /tokenize" alone is insufficient (F3);
  - bounded memory: cap on flagged-row count per request; backend peak allocation
    measured on A770 (host-side streaming does not prove device scratch is bounded);
  - non-finite logit handling defined;
  - no generated-token side effect.
- **Payoff:** the instrument the falsifier needs, and the production scoring seam.
- **Maintenance:** zero `tools/server` churn; ABI maintenance instead, behind the
  existing handshake (`FISSION_LLAMA_BRIDGE_ABI_VERSION`, currently 1, plus the runtime
  struct-size report from `fission_llama_bridge_abi_info`). Adding a scoring struct or
  changing `fission_llama_token` is an ABI bump - the consumer refuses to load on
  mismatch, so the bump is the safety mechanism, not a cost. Target worktree/branch in
  `Raudbjorn/fission` is unresolved - open question 3.

### Step 2 - falsifier: turbo-KV drift vs necessity/sufficiency (was step 0)

**Claim under test:** turbo-KV logprob drift does not corrupt N/S. `treefinder.py:50-53`
clamps `exp()` of logprob deltas to [0,1]; drift saturates silently. No measurement
exists anywhere; this is also the first logprob-quality measurement on SYCL-FA + turbo.

Two separate questions, not one three-arm matrix (F2):

1. **KV isolation (the binding gate):** identical llama.cpp binary, identical model,
   identical pre-tokenized token IDs, single slot, `cache_prompt:false`, adaptive
   policies zeroed, **effective K/V types recorded from runtime output** - f16 KV vs
   turbo4 KV. ~50 traceback cases (full / minus-one-source / single-source). Count
   verdict/rank flips against the per-sentence logprob margin distribution.
2. **End-to-end migration (optional, informative):** current HF sidecar vs serving stack.
   This measures model + weights + tokenizer + runtime as a bundle unless Hub revision,
   weight precision, and token IDs are pinned identical - do not attribute its
   disagreement to "the engine" (F2). Run it for migration expectations, not causal
   attribution.

**Pre-registered thresholds (record results here):** plan survives if, turbo4 vs f16,
(a) source ranking by combined score M flips in <10% of cases, (b) median |delta M| <
  0.05, (c) flips concentrate in the low-margin tail. Prediction, labeled estimate: pass -
  based on turbo4 PPL delta vs f16 of +0.27% (mistral-7b) and +1.58% (llama31-8b).
  Revision 2's "+0.27-1.31%" misread `docs/ppl-results/llama31-8b-heretic/RESULTS.md:47`,
  whose 1.31% is the *difference between those two deltas*, not a PPL delta. Op-level
  prior on the production backend: turbo4 FA d=128 cosine 0.991693 / nmse 1.691e-02
  against the CPU oracle (`docs/ppl-results/*/harness/harness_*_turbo_fa.log`, section
  [5]). The actual margin distribution of N/S gaps is unknown until measured
  (revision 1's ">=1-nat gaps" claim removed as unsupported, F12).
If FAIL: traceback under turbo KV is invalid; attribution requests pin q8_0/f16 KV and
the docs say so. Artifacts to save with the result: model revision, GGUF hash, token-ID
digests, effective KV types, binary commit.

### Step 3 - traceback client cutover

- Point `logprob.py` at the bridge scorer (via a thin sidecar adapter or the addon-hosting
  process exposing it over HTTP - decide by consumer inventory; `whitebox.ts` speaks HTTP
  to `FISSION_TRACEBACK_BASE_URL` today, `apps/server/src/app.ts:182-220`). Token-ID
  contract per step 1; kills the `logprob.py:38` text_offset bugs by construction.
- `HFBackend` stays as fallback until gates are green; retires last, if ever.
- **Gates:** steps 1-2 green. **Payoff:** `/v1/traceback` on the serving model, feeding
  the already-wired fusion consumer (`engine.ts:274-284`).

### Step 4 - server prompt-scoring parameter (route a) - optional, demand-driven

Deferred until an HTTP consumer other than the sidecar adapter materializes. Mechanism as
revision 1 (flag prompt rows in prefill, consume per ubatch, ~4 GB naive buffer avoided by
streaming reduction) minus the MTP-precedent claim (F4 - the precedent is
`llama_batch.logits` + `perplexity.cpp`, nothing in the server). Additional gates beyond
step 1's contract: cached-prefix policy (reused rows are not re-decoded - no logits
exist for them), mixed-slot row ownership under continuous batching, aggregate
vocab-output byte cap across concurrent scored slots. Highest upstream-churn cost in the
plan (R8 tension); build only against demonstrated demand. Whether it preserves legacy
`echo:true` shape or exposes a token-ID-native contract is a maintainer compatibility
decision (open question 7).

Route (c), llama-cpp-python, is demoted to an **API-contract stopgap only**: no evidence
it can load this fork's libllama with SYCL + turbo types, and its bundled upstream
llama.cpp proves nothing about the production path (F6). Never cite it as turbo evidence.

### Independent lane - retire the Python chat endpoint + sidecar lock hygiene

Not blocked by steps 1-2 (F11). `/v1/chat/completions` moves to llama-server once its
clients are migrated. Lock correction is NOT one line and the revision-1 inventory was
wrong: model-consuming routes are `/v1/attribute`, `/v1/rcstat`, `/v1/traceback` (HF
fallback path), `/v1/entail` (second model), optional mT5 split (third model). FastAPI
sync endpoints run in worker threads; serialization must cover lazy load and fallback
paths per shared model/device. Whether one global lock or per-model locks - decide by a
concurrency test on the XPU runtime, not by assertion.

### Step 5 - FACTUM observer via cb_eval - evidence-gated, deferred

- **Pre-scheduling gate (new, F8):** a representative grouped labeled corpus and a
  baseline comparison showing FACTUM adds discriminative value over NLI + traceback.
  The bundled corpus is 16 synthetic rows; a heldout split of it estimates nothing.
  Fold-instability probe (grouped leave-one-question-out over the 16 rows) is a cheap
  way to demonstrate the current thresholds are noise, if demonstration is needed.
- Mechanism if gated in: first `cb_eval` consumer, capture last-token per-layer
  attn/ffn/layer-out vectors; math ports trivially. `bas` needs `kq_soft_max` (non-FA
  only): replay pass or drop-and-recalibrate. Evidence thin, flagged: cb_eval SYCL
  overhead unmeasured; callback names re-verified per upstream merge.

### Research track (not product) - RCStat

Cut from the default port (F9). Blast radius today: `engine.ts:307` labels sources
"post-rationalized" below a hard-coded 0.05 attention-share floor - authoritative
user-visible provenance from an observational statistic. Promotion criteria, all required:
(1) intervention validation - source removal/substitution on the production model, RCStat
share predicting causal output change out of sample, with calibrated FP/FN rates for the
0.05 label; (2) production-model head-band recalibration (the "~93% to ~39%"
head-collapse figure exists only as prose at `rcstat.py:28` and
`inference/README.md:69`; no dataset, command, or result file backs either site
anywhere in the sidecar or the mined corpus, so it is deleted from planning evidence
and both sites want correcting in the sidecar repo); (3) acceptable cb_eval capture
cost. Until then the sidecar endpoint keeps serving opt-in traffic as-is, clearly labeled
a proxy, and the fusion consumer's causal wording is the maintainer's risk call (open
question 5).

## Open-question dispositions

1. **Prompt-token scoring support: RESOLVED - absent, buildable.** Step 1 builds it at
   the bridge; step 4 optionally at the server.
2. **Turbo logprob drift vs N/S: PARKED INTO STEP 2**, now correctly sequenced after its
   instrument. Thresholds pre-registered above.
3. **Turbo + `-fa off` PPL gate: PARKED.** Corpus holds an unsettled contradiction
   (skipped-cases ledger line 40 unit-oracle-passes vs line 54 never-cite-for-quality).
   Needed only if a replay reads production turbo cache with FA off; recommended designs
   never do. If that changes, the gate (retracted rows, commit `01f4c91`) is a hard
   precondition and the ledger pair gets settled.
4. **Attribution-under-quantized-KV semantics: DECIDED with sharper wording.**
   "Oracle-adjacent diagnostic" survives measured disagreement; "what caused this
   generation" does not. Endpoint docs use the former; the RCStat consumer's causal
   labels are exactly the place this distinction bites (see research track).

## Decisions needed from the maintainer

1. HF arm purpose: end-to-end migration fidelity (tolerates model/weight differences) or
   engine-only parity (requires pinning identical revision/weights/tokens)?
2. Must `/v1/traceback` stay HTTP-only, or do native addon consumers get it directly?
3. Which `Raudbjorn/fission` worktree and branch does the bridge scorer land on?
   `/mnt/mrgr/fission` (`rsrch`, dirty, built addon) or
   `/mnt/mrgr/fission-improvements-impl` (`improvements-impl`, clean, built addon,
   newest commit)? Three other checkouts carry the bridge with no built addon. The plan
   no longer assumes. This blocks step-1 scheduling, not step-1 design.
4. Are the dirty whitebox/engine/app.ts changes intended for the consuming branch?
5. Error budget for user-visible "post-rationalized" labels - product risk threshold,
   not "research-grade".
6. Does a citation corpus beyond the 16 bundled rows exist anywhere?
7. Route (a) compatibility policy: legacy `echo` shape or token-ID-native contract?

## Non-goals

- **Porting all eight endpoints natively.** Server gains at most one parameter (step 4,
  demand-driven); the bridge gains a scoring function and later maybe an observer. HTTP
  seam stays primary; sidecar survives as bucket-B home. No in-process-primary serving.
- **NLI, claim splitting, watermark, fingerprint in C++.** Second-model / regex /
  string-op / autograd workloads; native port adds maintenance, zero capability.
- **Extracting attention scores from the fused FA kernel.** Kernel mods; contradicts the
  closed turbo-FA chase. Non-FA replay is the only sanctioned route.
- **Fixing `calibrate.py` in place.** Superseded by the FACTUM evidence gate.
- **Productizing RCStat causal labels** without intervention validation (moved from
  "deferred" to research track - this is now an explicit non-goal of the default plan).
- **A generalized attention-rollout platform.**

## Assumptions, stated

- Production serving uses llama-server, FA on, turbo/q8_0 KV per policy layer;
  attribution requests may use different per-request settings.
- Sidecar remains deployable for bucket B indefinitely.
- The addon lives in `Raudbjorn/fission`, a different repo from this one
  (`Raudbjorn/ggml-llama.cpp`). Two live candidate worktrees carry a built addon:
  `/mnt/mrgr/fission` (branch `rsrch`, HEAD 097c147, 15 dirty paths) and
  `/mnt/mrgr/fission-improvements-impl` (branch `improvements-impl`, HEAD e8260a0,
  clean, newest commit). Three more carry the bridge with no built addon
  (`fission-research-1`, `fission-GEPA`, `fission-util`). The plan does not pick one -
  see open question 3. Whichever is picked, dirty state means content hashes, not HEAD,
  bind any citation of it.
- Model and NLI Hub revisions get pinned before any cross-engine measurement.
- Evidence still thin and flagged inline: cb_eval SYCL overhead (unmeasured), turbo
  logprob quality at model level on the SYCL FA path (unmeasured - that is step 2),
  RCStat head-band transfer (no artifact). The revision-1/2 gaps are CLOSED: the raw
  PPL and capacity logs are tracked in this repo at `docs/ppl-results/` and the
  spec-exactness summaries were located in a sibling worktree - both now cited by path
  in standing facts. No recommendation rests on an unflagged guess.
