# Agent ownership evidence - 2026-10-09

This update adds `sampling-engineer`, `runtime-memory-engineer` and `sdk-build-engineer` to
the existing fourteen roles. It refines neighboring roles instead of creating one per plan or
duplicating reviewers. Native Codex TOML wrappers and shared Claude Markdown runbooks remain
the configuration format; the create-subagent skill's generic Cursor layout is not used here.
See the [roster and shared contract](agents.md).

## Scope and evidence levels

Research started at `73dccfca0500` on `docs/kmic68-ears-plan-set`; agent work is on
`agents/evidence-based-roster`. Inputs were git history, current source, all twelve
[plans](../plans/README.md), and GitHub discussions fetched on 2026-10-09. Source/history
inspection verifies text/code, not historical build or GPU results.

Distinguish a reported fix, current-source corroboration and fresh test output. A merged PR,
resolved thread or maintainer reply alone proves no behavior. Some review-mentioned intermediate
commits are absent from local squash-merged history; their hashes below remain attributed to
the linked discussion, not claimed as locally inspected.

## Most-commented PRs and their lessons

Inventoried all 99 repository PRs, open and closed, through paginated GitHub GraphQL queries.
Rank by issue/conversation comments plus individual inline review comments, including resolved
and outdated threads. Review submissions are separate, not added to the score. All thread lists
and the six selected discussions fit their checked pagination bounds. These counts measure
discussion volume, not unique defects, and will change as comments arrive.

| Rank | PR | Issue comments | Inline comments | Total | Review submissions | Unresolved threads at fetch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | [93: adoption plans](https://github.com/Raudbjorn/ggml-llama.cpp/pull/93) | 7 | 151 | 158 | 52 | 24 |
| 2 | [90: Qwen4Exp MTP](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90) | 33 | 94 | 127 | 91 | 0 |
| 3 | [50: upstream sync](https://github.com/Raudbjorn/ggml-llama.cpp/pull/50) | 75 | 47 | 122 | 44 | 1 |
| 4 | [21: A770 P5](https://github.com/Raudbjorn/ggml-llama.cpp/pull/21) | 17 | 72 | 89 | 36 | 4 |
| 5 | [12: Turbo SYCL](https://github.com/Raudbjorn/ggml-llama.cpp/pull/12) | 9 | 70 | 79 | 11 | 8 |
| 6 | [97: agent roster](https://github.com/Raudbjorn/ggml-llama.cpp/pull/97) | 10 | 66 | 76 | 44 | 6 |

### PR 93: mathematical and representation contracts

[Block verification](https://github.com/Raudbjorn/ggml-llama.cpp/pull/93#discussion_r4188846110)
received contradictory proposed fixes. A later
[counterexample](https://github.com/Raudbjorn/ggml-llama.cpp/pull/93#discussion_r4188947807)
refutes a maintainer's claim that the clipped keep recurrence must decrease. Current P07,
revised in `27dd8ce74` and `73dccfca0`, evaluates every position and chooses the greatest passing
prefix; its expectation comes from independent survival draws, not a sum of keep. This corrects
the plan, not an implemented sampler.

[Top-k ties](https://github.com/Raudbjorn/ggml-llama.cpp/pull/93#discussion_r4188972002) led to
P05's explicit token-ID tie ordering for both paths.
[Noncontiguous KV layouts](https://github.com/Raudbjorn/ggml-llama.cpp/pull/93#discussion_r4188728890)
led to P12 eligibility/fallback rules for holes, wraparound, ALiBi and M-RoPE. These justify
separate probability/state and runtime representation owners. Do not choose a mathematical
claim merely because a reviewer or maintainer states it confidently.

### PR 90: preflight, fit and checkpoint ownership

[Hidden-state preflight](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90#discussion_r4176181079)
was reported fixed in `4a9092768`. Current `src/llama-context.cpp` rejects unsupported chaining
and missing embeddings before sampler reset or cache mutation.
[VRAM budget](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90#discussion_r4177817215),
[growth](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90#discussion_r4179826287), and
[device identity](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90#discussion_r4179903136)
reviews progressed from host fallback to growth-aware placement and device-matched margins.
Current `common_speculative_checkpoint_flags` and server checkpoint callers corroborate this;
the discussion attributes later fixes to `1fc3cba1f`.

[Missing verifier probabilities](https://github.com/Raudbjorn/ggml-llama.cpp/pull/90#discussion_r4179932501)
initially drew pushback because the server did not expose them. Later replies report fixing that
output before enforcing the harness assertion. Model owners provide observable protocol data;
runtime owners preserve checkpoint/restore lifetimes; benchmark owners prove the path ran.
The documented 8192-byte reservation residual remains outside this agent task.

### PR 50: preservation includes installed consumers

[Package version mismatch](https://github.com/Raudbjorn/ggml-llama.cpp/pull/50#discussion_r3917851070)
was reported fixed in `d484e0455`; root CMake and package config now use `LLAMA_VERSION`.
[Test option handling](https://github.com/Raudbjorn/ggml-llama.cpp/pull/50#discussion_r3918936968)
was fixed by preserving `LLAMA_BUILD_TESTS OR GGML_BUILD_TESTS`, rather than replacing the fork
switch with the standalone ggml one. That condition remains in SYCL CMake.
A [target-order warning](https://github.com/Raudbjorn/ggml-llama.cpp/pull/50#discussion_r3917999381)
was disputed with a reported successful llama-tts build; that build was not rerun here.
[Quadratic JSON iteration](https://github.com/Raudbjorn/ggml-llama.cpp/pull/50#discussion_r3909890627)
was deferred to retain the opaque library boundary without evidence of large callers.
The SDK owner checks configure/install/consumer behavior; the sync owner preserves the whole
fork; reviewers distinguish a demonstrated failure from a plausible CMake concern.

### PR 21: measurement inputs can invalidate the result

[Probe errors treated as idle](https://github.com/Raudbjorn/ggml-llama.cpp/pull/21#discussion_r3610410125)
and [ambient toggles](https://github.com/Raudbjorn/ggml-llama.cpp/pull/21#discussion_r3610613196)
led to fail-closed tenancy and controlled arm environments. Current
`scripts/bench-a770-fork-unique.py` accepts idle only for exit 1 with empty output and clears
relevant toggles. A [half-conversion suggestion](https://github.com/Raudbjorn/ggml-llama.cpp/pull/21#discussion_r3610635092)
was challenged by tracing SYCL's actual `block_q8_0::d` alias. Keep these lessons in the
benchmark/backend roles; another generic performance agent would duplicate ownership.

### PR 12: failure propagation crosses layers

[Sticky status](https://github.com/Raudbjorn/ggml-llama.cpp/pull/12#discussion_r3547725954) and
[invalid freeze state](https://github.com/Raudbjorn/ggml-llama.cpp/pull/12#discussion_r3547725987)
prompted backend status draining, context/cache hooks, InnerQ state fixes and tests. Local
`f9e4f23c1` contains those changes; current code consumes each backend's sticky status and
validates InnerQ output/dimensions before writing. The
[exception-boundary concern](https://github.com/Raudbjorn/ggml-llama.cpp/pull/12#discussion_r3548345083)
is not wholly addressed by nearby validation: buffer creation, submission and wait in the
inspected SYCL wrapper remain outside its device-selection catch. This is a lead for the SYCL
owner, not a reproduced failure or a fix claimed by the roster update.

### PR 97: agent instructions have consumers too

[Write-producing reviewer probes](https://github.com/Raudbjorn/ggml-llama.cpp/pull/97#discussion_r4189676059)
were routed to verification-runner.
[Untracked documentation](https://github.com/Raudbjorn/ggml-llama.cpp/pull/97#discussion_r4189478965)
required checking current contents and broken-link sets, not only a plain diff.
[Credential isolation](https://github.com/Raudbjorn/ggml-llama.cpp/pull/97#discussion_r4189473007)
was deferred: tool/runbook restrictions are instructions, not a credential sandbox.

The [SDK pruning regression](https://github.com/Raudbjorn/ggml-llama.cpp/pull/97#discussion_r4190076739)
remained at the research base despite prior fixed replies: the explanatory comment survived,
but four paths were missing from `PRUNE_PATHS`. This update restores `AGENTS.md`, `CLAUDE.md`,
`.claude/agents` and `.codex/agents` so the new roles do not leak into an artifact missing their
contract. The existing disposable-fixture test failed before this change. No old GitHub thread
is resolved by this document.

## Git history: what changed and why

These locally inspected commits explain additional boundaries. Commit messages record intent;
the named current source supplies present behavior.

| Commit | Change and reason | Resulting responsibility |
| --- | --- | --- |
| `c4b9d6430` | Fourteen-role roster, client parity and permission contract | Retain native formats and refine existing roles |
| `005bf5c01` | MoE budget/lifetime fixes, duplicate pending fills, single LRU promotion and allocation unwind | Runtime shared state versus backend providers |
| `9e8bab375`, `aa410ce4a` | Prefetch staging ownership, async cleanup, rebuild and device-change handling | Generic scheduler/event/tensor lifetimes |
| `cfee30775` | Relevant graph properties and scratch generation replace unsafe replay assumptions | SYCL capture invalidation after eager buffer growth |
| `4bb688b3d` | Source KV descriptors preserve quants-first layout during MKL FA conversion | Metadata propagation and proof of actual route coverage |
| `5e490fe86` | CR llama file-type IDs moved to 512-514 without renumbering ggml tensor IDs | Distinguish enum namespaces and C/Python round trips |
| `5beb6c3f3` | SDK/downloader/pruner and imported-target/install fixes | SDK implementation ownership alongside sync audits |
| `3316095ef` | Reject rowless benchmark cells | Fail-closed evidence pipelines |
| `80d52e708` | Retract unsupported speculative exactness claim | Explicit parity contracts and historical corrections |

## Current source boundaries

- Sampling: `common/sampling.cpp` materializes candidates, handles grammar/backend sampling and
  exact-match acceptance; `src/llama-sampler.cpp` owns transformations. These need one
  probability/state owner separate from architecture and draft generation.
- Runtime: `src/llama-context.cpp` controls memory application, graph reuse and reserve;
  `src/llama-kv-cache.*` maps positions to cells and restores metadata. Generic
  `ggml/src/ggml-backend.cpp` owns scheduler prefetch/events and borrowed storage;
  `ggml-moe-cache-common.h` and `ggml-backend-moe-cache.h` connect backend providers.
- SDK: root/common CMake, `cmake/llama-config.cmake.in`, `docs/SDK.md`, downloader/stub selection
  and `scripts/prune-to-lib.sh` form one installed-consumer contract.
- Existing backend, codec, server, stack, sync/port/merge, benchmark, verification, review/triage
  and documentation roles cover the other domains. Do not create competing ownership based
  solely on directory names.

## Future work: all twelve plans

The plans' distinctive new controls/helpers and future harnesses were searched in current
source. They are planned capabilities. The dispatcher assigns disjoint files/hunks after owners
agree on shared contracts.

| Plan | Primary owner | Supporting ownership and evidence |
| --- | --- | --- |
| P01 | a770-benchmarker | docs writer preserves evidence and separates calibration from baseline comparisons |
| P02 | server-engineer | runtime owns query status; SYCL owns provider provenance; benchmarker owns launch telemetry |
| P03 | sycl-backend-engineer | benchmarker owns proxy/manifest harness; verification checks validators; docs writer records limits |
| P04 | model-spec-engineer | sampling agrees on proposal/attempted/accepted semantics; benchmarker owns log reconciliation |
| P05 | sampling-engineer | verification checks tie/grammar/backend parity; benchmarker measures host cost |
| P06 | sampling-engineer | model-spec supplies draft distributions/identity; verification checks atomic state and distribution parity |
| P07 | sampling-engineer | verification checks exact expectations and statistical parity; benchmarker measures acceptance/throughput |
| P08 | runtime-memory-engineer | model-spec owns drafter chunking/architecture minima; verification checks fit/live dimensions |
| P09 | runtime-memory-engineer | model-spec/sampling preserve real-token mappings; backend owners implement scoped write skipping |
| P10 | model-spec-engineer | sampling checks probability domain; benchmarker calibrates using P01/P04 evidence |
| P11 | sycl-backend-engineer | benchmarker measures all affected F16 VEC variants; verification runs oracle; P03 proxy proves no impossibility |
| P12 | runtime-memory-engineer | SYCL/backend-parity implement supported kernels; model-spec propagates draft widths; verification checks transitions |

The SDK role comes from history and installed-source consumers, not an invented P13.
Service-stop commands in plans do not grant subagents permission to operate services. The
existing GPU lock, timeout, sole-tenancy and fault rules still apply.

## Validation and limits

Observed during this update:

- All 17 Codex TOML definitions match their Claude frontmatter names, descriptions and effort;
  each resolves its shared runbook and appears in the roster. Current changed/new contents are
  ASCII, local Markdown checks introduce no broken links, and `git diff --check` passes.
- `bash scripts/test-prune-to-lib.sh` failed before the four-entry fix and passed afterward,
  proving pruning and source preservation in its disposable fixture only. It skips configure;
  the project's lib branch was not generated.
- A fresh `codex-cli 0.160.0` session reported all 17 project roles from tool metadata. A second,
  persisted parent spawned each new role once with `fork_turns="none"`; all three completed
  contract/runbook and current-source reads. Sampling inspected
  `common_sampler_sample_and_accept_n`, runtime inspected `ggml_flash_attn_ext`, and SDK inspected
  `PRUNE_PATHS` and imported-target guards. These are read-only smoke tests, not implementation
  or sandbox-enforcement tests. An earlier ephemeral-parent attempt failed before execution
  with `no rollout found for thread id`; the persisted-parent run succeeded.
- Read-only roster review found acceptance still routed to model-spec in server guidance. Both
  client descriptions, the model runbook and the roster now distinguish drafting from acceptance.

Existing sessions cannot gain new role metadata by editing files. Start a fresh session to use
the additions. The corrected MTP runbook flags are `--q8-kv` and `--backend SYCL0`; old spellings
are silently ignored by the executable and could pass without entering the intended path.

This task does not implement P01-P12, rerun historical GPU/build campaigns, resolve all old PR
threads, or provide credential isolation. Discovery and configuration parity do not prove agent
quality under real engineering work; that still needs task-specific verification.
