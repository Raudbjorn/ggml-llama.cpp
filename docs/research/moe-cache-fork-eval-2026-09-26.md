# sarashin65/llama.cpp-moe-cache - evaluation for the A770 fork (2026-09-26)

**Verdict.** Real, careful engineering, but built for a different bottleneck than ours. It holds the only
SYCL MoE expert-cache provider in existence, plus routing-heatmap data and hard-won operational lessons.
Do not port it for Ornith on the A770 now: the expected gain is single-digit to low-double-digit percent
of decode, because host expert traffic is a minor term of a launch-bound step here. Keep it as the
reference implementation for the day a 100B-class MoE or a bigger-VRAM Arc is the target.

## Provenance

Local clone `/mnt/mrgr/llama.cpp-moe-cache`, origin sarashin65/llama.cpp-moe-cache, HEAD 93b84d383
(2026-09-02). Base: upstream bebc935 (2026-08-30) plus leloch/llama.cpp `moe-cache-pr` (their FETCH_HEAD
a01eb26) as the generic layer. Ten commits by sarashin (2026-08-31 to 09-02). README: "independent fork,
no PRs planned against ggml-org". Working docs (docs/missions/, 3363 lines, Japanese) were removed in
962cbebb; readable at `962cbebb^`. HANDOFF.md is the entry point.

## What it contains

- Generic layer (older leloch API): `ggml/src/ggml-backend-moe-cache.h` with `session_create/enter/leave`,
  `begin(tensor_name, expert_size, n_in, n_out, wtype, n_expert, n_tokens)`, `plan/dispatch/collect/end`;
  CPU hybrid hook in `ggml-cpu/ggml-cpu.c` (per-MUL_MAT_ID commit or fallback, MOE_CACHE_MAX_ROUTED_ROWS 64):
  experts stay CPU-resident, the provider computes the routed rows whose experts are resident in VRAM,
  the CPU computes the misses, results are merged.
- `common/moe-cache.cpp`: static hot-set loader from heatmap JSON (`--hot-set code|japanese|prose|union`,
  `--hot-set-file`, `--hot-set-fraction`, `--hot-set-dynamic-fraction`).
- SYCL provider: `ggml/src/ggml-sycl/moe-cache.cpp` (1253 lines), `moe-cache-plan.hpp` (138), per-device
  slab store, uploader thread, bandwidth probe, telemetry; tests (hook 339, plan 72, sycl 971; 21 CTest).
- `heatmaps/{code,english-prose,japanese}.json` (format `llama.cpp-moe-heatmap-v1`, per layer-expert
  selection counts) measured on Qwen3.8-Flash-Next. The collection script is referenced but not in the repo.
- Qwen4Exp MTP port (#28104) with `--spec-draft-device` for a second GPU.

## What they measured (their box, not ours)

Arc Pro B70 32 GB (Battlemage, bmg_g21 AOT) + RTX 3060 Ti, DDR4-2667 (42.7 GB/s), Qwen3.8-Flash-Next
UD-Q4_K_XL (176.9B, active 6B, 10-of-512 experts, 111 GB). Baseline steady tg 17.4 t/s; fitted model
`ms/token = 70.34 - 0.863 x GPU layers` (host-bandwidth bound). Routing skew Gini 0.62-0.68, top 30% of
experts cover 78-84% of selections; hot-set Jaccard 0.63 ENxJA vs 0.27-0.29 codexprose. Results: hot-set 5%
17.6-18.0; 20% (15.4 GB, hit 54%) 19.18; 30% (23.1 GB, hit 65.5%) **20.78 t/s (+19%)**; 40% OOM. Winning
layout was "all experts on CPU (`-ncmoe 48`) + VRAM as cache", not layer-static placement. Dynamic LFU/LRU
raised hit rate 65.6% -> 86.7% but H2D promotions competed with compute and lost; production is static only.
They also found a budget double-count bug (slab counted in live_free) and a fixed cost of up to
99 nodes/token (33 layers x gate/up/down, each H2D + quantize + MMVQ + D2H + collect wait); batching
gate/up/down was the planned next step, unimplemented. Independent confirmation, on Battlemage, that SYCL
MoE decode is submission-bound.

## Relation to the Raudbjorn fork

Different lineage of the same idea. Our master got leloch's newer API via the TheTom sync (b1e4170ec,
2026-09-05): `query_config/query_device/query_shape/query_fused`, `session_create(backends, n, config)`,
then `begin/plan/dispatch/collect/end`; giveen's Vulkan provider (f3042492d, 2026-08-10:
`ggml-vulkan-moe-cache.cpp` 1743 lines, `moe_cache_mv.comp` 903, `topk_moe.comp`); fit integration in
`common/fit.cpp`; CLI `--moe-cache auto|on|soft|off|N` only. No static hot-set loader, no heatmap tooling,
no SYCL provider (`ggml-sycl.cpp` has zero mentions). Header diff between the trees: 149/-44 lines.
A port is therefore not a cherry-pick: it is a SYCL twin of `ggml-vulkan-moe-cache.cpp`, reusing
sarashin's slab/uploader/MMVQ dispatch code and tests where the plan/dispatch/collect contracts match.
Rough size: 2-4 days for someone who knows both trees; A770 compatibility of their SYCL code unverified
(they built for bmg_g21).

## Value on Ornith / A770 (why not now)

Unit-file data points on this box: `-ncmoe 24` 16.39 t/s vs fit 17.89 t/s, i.e. roughly 0.7 ms per
host-resident expert layer per token including the CPU<->GPU split. Fit leaves about 17 layers' experts on
host (estimate from VRAM arithmetic), so host experts cost ~ 12 ms of the 59.5 ms step. A heat-based cache
at ~60% residency could reach 85-90% per-expert hits if Ornith's skew resembles Qwen3.8-Flash-Next's, but a
layer avoids the CPU split only when all 8 routed experts hit (0.9^8 ~ 43%), so realistic recovery is
5-8 ms: **+8-13% decode, nothing for prefill**. Their 1.2x came from DDR4 bandwidth; ours is DDR5 and the
step is launch-bound (section 4d of the scrutiny doc). Ranking unchanged: graphs on (PR #58 + compile flag) and
the fused small-batch MUL_MAT_ID come first.

## What to take now

1. The method: fit `ms/token` against host layers before touching placement; steady-state from the second
   run; determinism and fallback-without-exit as gate criteria.
2. A routing heatmap for Ornith (their v1 JSON is trivial to emit from the MUL_MAT_ID ids tensor via
   eval-callback). Its coverage curve bounds the cache upside and is worth having regardless.
3. The lesson list: static hot-set only; VRAM-as-cache with all experts on CPU beats layer-static when
   host bandwidth is the wall; watch the slab double-count in budget math.

## Not claimed

Nothing was built or run from this fork. The A770 gain estimate rests on two unit-file data points and an
assumed fit split of ~17 host layers. Ornith routing skew was not measured. The collection script for the
heatmaps is not in the repository. Their numbers are theirs (B70, DDR4, 176B model) and were not reproduced.
