# Starrzan/llama.cpp versus this fork (2026-09-27)

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../hindsight-recovery-2026-10-10.md).

Evaluation of three branches of https://github.com/Starrzan/llama.cpp for
changes worth adapting into Raudbjorn/ggml-llama.cpp. Work branch:
`Starrzan-featureset` (from `origin/master` 589bf18cb). Read-only remote
`starrzan` added to the fork for local diffs.

Verdict up front: nothing to adopt from any of the three branches.

| Branch | Tip | Own content | Verdict |
| --- | --- | --- | --- |
| `master` | edb788262 | 34 Starrzan commits (2026-05-22 to 2026-06-28) | 3 SYCL/scheduler "fixes" are environment-specific or no-ops here; the TurboQuant prototype is numerically wrong |
| `vulkan-local-commits` | 58b1cdb71 | 3 README banner commits over upstream 8f83d6c27 (2026-06-08) | No code |
| `feature/turboquant-kv-cache` | 52523fe48 | TheTom's lineage as of 2026-06-18 + 4 README commits + 1 self-merge | Every TheTom commit is already an ancestor of our `master`; later fork syncs dropped two TheTom server features deliberately |

## Provenance and scope

- Starrzan/llama.cpp is a fork of ggml-org/llama.cpp, default branch
  `master`, last push 2026-07-30. Its ~640 branches are almost all inherited
  upstream refs (`gg/*`, `sl/*`, `compilade/*`, `0cc4m/*`). Only the three
  branches the request named were evaluated; `opt_arc770_q4_0` (b9421898b,
  not on upstream today) was not.
- Target hardware per README: Intel Arc 140T (Arrow Lake-H iGPU, UMA),
  oneAPI 2026.0; the CMake comment names the compiler "dpclang-6". README
  states "Phase 1 = CPU fallback on SYCL" and cites `lobo-vault/...` documents
  that are not in the repository. It lists a CMake option `GGML_SYCL_STMT`
  that exists nowhere in the tree, and the tree carries
  `.opencode/goals/state.json`: the fork was agent-driven.
- Fork side: content base with upstream 15586e2d7 (2026-08-06); TheTom lineage
  integrated by PR 51 at pin 80007e715 (2026-09-04), see
  `docs/research/pr51-thetom-integration.md`. Type ids 43-50, COUNT 51
  (`tests/test-turbo-quant.c` asserts them).

## Method

- `gh api .../compare` for ahead/behind and file lists; then local
  `git diff`/`git show` after fetching the three branches.
- Per candidate: read the hunk, compare with the fork's current code, cite
  commit SHA and `path:line`.
- For the TheTom lineage: `git merge-base --is-ancestor` against
  `origin/master`, plus a tree-level presence check of every added line in
  `git diff 1fd6dfe9f 4595fff0b` against `origin/master` (script in the
  session scratch, reproduced below), then hunk-by-hunk classification of the
  low-presence files.

## Branch `master`: Starrzan's own work (34 commits)

`git log ce02093fd..starrzan/master`: 29 of the 34 commits land on
2026-06-01/02 and flip the same design back and forth (455eacd7d "revert to
F32 cache on SYCL due to scheduler partitioning issue", 864fcbb78 "force CPU
buffer for turbo KV cache, reject turbo ops on SYCL", e1ff9a8ac "CPU buffer
for turbo KV cache + permissive SYCL supports_op", 065b7a519 "remove turbo
get_rows from SYCL"). The end state is below.

| # | Commit | Change | Fork state | Verdict |
| --- | --- | --- | --- | --- |
| C1 | df03df3d6 | Drop `detect_and_find_package(IntelSYCL)`; `find_package(MKL QUIET)` with a hard-coded `.so` fallback (`libmkl_sycl_lapack`, `_vm`, `_rng`, `libmkl_sequential`) | `ggml/src/ggml-sycl/CMakeLists.txt:243` keeps `find_package(MKL REQUIRED)`; every SYCL build cache on this host resolves `MKL_DIR` to `/opt/intel/oneapi/mkl/2026.0/lib/cmake/mkl` (for example `/home/svnbjrn/build-pr51-sycl/CMakeCache.txt`) | Reject. Environment-specific (a distro DPC++ without MKLConfig). Links three unneeded MKL domains and pins sequential threading. |
| C2 | 3402bb750 | Comment out `-Xs -ze-intel-greater-than-4GB-buffer-required` | Kept at `ggml/src/ggml-sycl/CMakeLists.txt:234`; introduced upstream by 7d2add51d (Neo Zhang, 2025-11-29, "sycl : support to malloc memory on device more than 4GB"), AOT skip added by 4a4f819cb | Reject. The flag is what makes >4 GiB device buffers addressable. Their trigger was the CPU SYCL device JIT-compiling RMS_NORM; our unit pins `ONEAPI_DEVICE_SELECTOR=level_zero:0`, so that device never runs. Their comment ("only needed for GPUs with <4GB VRAM") inverts the flag's purpose. |
| C3 | 3402bb750 | `dpct::dev_mgr` enumerates all platforms flat, drops `get_preferred_gpu_platform_name()` | `ggml/src/ggml-sycl/dpct/helper.hpp:911-1046` keeps upstream's preferred-platform enumeration | Reject. Flat enumeration lists the same GPU under Level Zero and OpenCL. The crash they worked around ("No device of requested type available" without `OCL_ICD_FILENAMES`) is an ICD environment issue, solved by the selector pin. |
| C4 | 21bba5d83 | After `ggml_backend_sched_backend_from_buffer()` picks a backend for a view's buffer, re-check `ggml_backend_supports_op()` and fall back to -1 | `ggml/src/ggml-backend.cpp:1086-1097` (and Starrzan's own base ce02093fd, lines 845-856) already return a backend only if it supports both the buffer type and the op | Reject: dead code. The predicate it adds is the one that just passed. |
| C5 | 9c96de709, e888b11d8, 5f87a238d, 6dc17d27b, fea65681b, e1ff9a8ac | SYCL turbo path: reject turbo KV in `init_tensor` (CPU buffers), data-movement-only `supports_op` for turbo tensors, on-GPU turbo->F32 dequant in `cpy.cpp`, host round-trip F32->turbo | Native SYCL turbo: `ggml/src/ggml-sycl/cpy.cpp:1480-1747` (turbo->turbo and turbo->F32 kernels), VEC FA reading turbo K/V, XMX opt-in, `tests/test-sycl-turbo-correctness.cpp` | Reject: strict regression, and the kernel is wrong (below). |
| C6 | e10723c93, 93a168dac, 385bf95d9, e57fce2a4 | Turbo core (`ggml-turbo-quant.c`, `turbo-rotation-data*.h`), CPU WHT, graph-builder WHT domain matching; ids TURBO2_0..TQ4_1S = 42-46, COUNT 47 | Same lineage, later state (PR 51 pin), ids 43-50; `src/llama-turbo-innerq-runtime.*`, `ggml-turbo-wht-signs.h` | Reject: older copy with incompatible serialized ids. `git diff starrzan/master origin/master -- ggml/src/ggml-turbo-quant.c` (211 lines) removes only older variants the fork already replaced: the 64 KiB stack `float G[TURBO_D*TURBO_D]` (PR 51 removed it), inline `turbo_cpu_s1/s2` sign arrays, threshold-chain quantizers. |
| C7 | (various) | `common/arg.cpp` KV types, `include/llama.h` ftypes 43/44, gguf-py enums | Present (`common/arg.cpp:327-329`, `include/llama.h:161-162`) | n/a |
| C8 | 982732385, 041d5f454, abe9d830d, edb788262 | README, banner, CI toggles | | n/a |

### Why the turbo prototype cannot be a reference either

- `ggml/src/ggml-sycl/cpy.cpp` (starrzan/master, `ggml_sycl_cpy_turbo_to_f32`):
  the turbo3 kernel extracts 3-bit fields (`bit_offset = ii * 3`, bound
  `byte_idx + 1 < 48`) from `qs`, but their own `block_turbo3_0` packs 2-bit
  fields into a 32-byte `qs` with the third bit in `signs`; lanes 85-127 read
  `signs` bytes as index bits. The 16-entry table (-0.5642 ... +1.4641) is
  asymmetric and is not the Lloyd-Max codebook their CPU path uses
  (+-0.021460 ... +-0.190685); the turbo2 table (+-0.1689, +-0.5133) likewise
  differs from the CPU one (+-0.039994, +-0.133462). No inverse rotation.
- `ggml/src/ggml-cpu/ggml-cpu.c` (starrzan/master): `ggml_vec_dot_turbo{2,3,4}_0_f32`
  return `sum += xnorm * ynorm` ("just multiply norms as approximation") and
  are registered in `type_traits_cpu`, so any CPU dot product on turbo data
  returns garbage silently. `GGML_OP_TURBO_WHT` runs with `n_tasks = 1`.
- `src/llama-graph.cpp` `build_attn` (starrzan/master): `ggml_cpy` of the
  whole K and V views into fresh F32 tensors on every graph, so the working
  set per token is the full F32 cache it was meant to replace.
- `ggml/src/ggml-sycl/ggml-sycl.cpp:5039` (starrzan/master):
  `if (has_turbo && device > 0)` keys the op rejection on device index, not
  capability; device 0 (their GPU after the dev_mgr swap) never rejects.
- `ggml/src/ggml-sycl/getrows.hpp` declares `ggml_sycl_get_rows_turbo3/2`
  with no definitions left after 065b7a519.

## Branch `vulkan-local-commits`

`git log 8f83d6c27..starrzan/vulkan-local-commits`: 823bc569b "feat: add
ASCII banner to README", 75c0419fc "Evolved ASCII art banner", 58b1cdb71
"fix: wrap ASCII art in code fences". `git diff --stat`: `README.md | 38 +`.
`compare(upstream master...vulkan-local-commits).files == ["README.md"]`.
Base 8f83d6c27 (2026-06-08) predates our content base. Nothing to adopt.

## Branch `feature/turboquant-kv-cache`

### What it is

279 commits ahead of upstream master (base 1fd6dfe9f, 2026-06-14). 272 of
them are already objects in our repository; the 7 that are not:

| Commit | What | Disposition |
| --- | --- | --- |
| ab6e74cd3, 4e2f30ba7, 1096d5bcd, 711b92eef | README banner (Starrzan) | Ignore |
| e3ed33371 | Starrzan merging their own remote branch | Ignore |
| 70e44e5f5 | Cherry-pick of upstream #24581 (vulkan GDN S_v=16) | Present by content in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (6/8 sampled lines) |
| 52523fe48 | Cherry-pick of upstream #22930 (prefer host-visible on UMA) = upstream 32120c10e | Ancestor of `origin/master`; hunk now at `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp:200` after upstream's file split f172be756 |

Ancestry (`git merge-base --is-ancestor X origin/master`): 4595fff0b (TheTom's
last merge on the branch, 2026-06-18), d75ef87ae, 0b8bdb264, 8f3fbc0f0,
2f8661751, f94c3b840, 7d9715f1f, 8e12d35d0, 7985f6b90, ed81ed03e are all
ancestors of our `master`. They are not ancestors of the PR 51 pin 80007e715
(merge-base with 4595fff0b is upstream 1fd6dfe9f; TheTom's default branch is a
different lineage), which is irrelevant: our master already contains the June
history through the earlier `sync/thetom-*` integrations. The only question
was whether later fork changes dropped any of it by accident.

### Presence of TheTom's June payload in `origin/master`

Script (fork root, read-only):

```bash
python3 - <<'PY'
import subprocess
base, tip, ref = '1fd6dfe9f', '4595fff0b', 'origin/master'
excl = ('ggml/src/ggml-cuda','ggml/src/ggml-hip','ggml/src/ggml-metal','ggml/src/ggml-opencl',
        'ggml/src/ggml-musa','ggml/src/ggml-cann','ggml/src/ggml-hexagon','ggml/src/ggml-webgpu',
        'ggml/src/ggml-zendnn','ggml/src/ggml-rpc','.github/','docs/','README','bench-','.devops/')
for line in subprocess.run(['git','diff','--name-status',base,tip],capture_output=True,text=True).stdout.splitlines():
    st, path = line.split('\t')[0][0], line.split('\t')[-1]
    if st == 'D' or any(path.startswith(e) for e in excl): continue
    patch = subprocess.run(['git','diff',base,tip,'--',path],capture_output=True,text=True).stdout
    added = [l[1:] for l in patch.splitlines() if l.startswith('+') and not l.startswith('+++') and len(l.strip())>40]
    if not added: continue
    cur = subprocess.run(['git','show',f'{ref}:{path}'],capture_output=True,text=True)
    hits = sum(1 for l in added if l in cur.stdout) if cur.returncode==0 else 0
    print(f"{hits/len(added):4.0%} {len(added):4d} {path}{'' if cur.returncode==0 else ' NOFILE'}")
PY
```

Result: 67 files after the backend/doc exclusions (67 excluded); 34 files
with >= 90 % of added lines present. Below 90 %:

```
   0%    3  ggml/include/ggml-rpc.h NOFILE
   0%    3  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl
   0%    8  common/chat.cpp
   0%   15  tools/server/server-models.h
   0%   15  tools/server/server.cpp
   0%  ...  scripts/autoresearch/* (6 files), scripts/hip/gcn-cdna-vgpr-check.py  NOFILE
   2%   54  tools/server/server-context.cpp
   3%   37  tools/server/server-models.cpp
  12%   34  scripts/turbo-quality-gate.sh
  16%  106  src/llama-graph.cpp
  46%   13  ggml/include/ggml.h
  50%    4  src/llama-model-loader.cpp
  50%   24  src/llama-context.cpp
  57%   28  scripts/sync_vendor.py
  63%   35  tests/test-turbo-quant.c
  63%   19  tests/test-quantize-fns.cpp
  72%  268  src/llama-kv-cache.cpp
  77%   78  ggml/src/ggml-cpu/ggml-cpu.c
  80%   59  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl
  83%   12  ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs_cm2.glsl
  85%   66  ggml/src/ggml-common.h
  86%    7  src/llama-memory.h
  88%   16  ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo3_0.comp
  89%   56  ggml/src/ggml-cpu/ops.cpp
```

### Hunk dispositions

| File(s) | Missing hunks | Disposition | Evidence |
| --- | --- | --- | --- |
| `tools/server/server-context.cpp` | `cache_key_slots`, `get_slot_by_cache_key`, `bind_cache_key_to_slot`, `task.cache_key` from `cache_key`/`session_id` (TheTom #157, 8e12d35d0) | Dropped on sync: removed by 54d02625c "sync: upstream llama.cpp 2026-09-01 (cd3a214b7) (#50)" | `git log -S'cache_key_slots' origin/master -- tools/server/server-context.cpp` |
| `tools/server/server-context.cpp` | exact prompt-cache match with hybrid/recurrent models (0b8bdb264, a backport of upstream #23280/#24110) | Present | `tools/server/server-context.cpp:3679-3682` (`has_new_tokens`, `pos_min_thold`) |
| `tools/server/server-context.cpp` | draft-context mtmd chunk processing; "do not cap n_ctx_slot" warning text | Superseded by the fork's own MTP lineage (PR 51: adaptive/chained MTP) and by upstream's current warning | PR 51 doc, "Reconciliation decisions" |
| `tools/server/server.cpp`, `server-models.{h,cpp}`, `scripts/sync_vendor.py` | router child error propagation (`CMD_CHILD_TO_ROUTER_ERROR`, `last_error`, `exit_signal`), `stop_mutex` deadlock fix (#165, 7d9715f1f), WIFSIGNALED vendor patch | Dropped on sync 54d02625c; upstream's own router fixes are on master through 2026-09-26 (991991118 router eviction races, c069aa7f5 child state framing, bbf99b1b3, 982a3329a). We run single-model mode. `vendor/sheredom/subprocess.h` already has two `WIFSIGNALED` sites. | `git log -S'CMD_CHILD_TO_ROUTER_ERROR' origin/master -- tools/server/server-models.h` |
| `common/chat.cpp` | `p.space() + THINK_START` in the kimi_k2/lfm2/deepseek_v3_2 hand-written parsers (#183, 8f3fbc0f0) | Superseded: those parsers no longer exist in the fork (`grep THINK_START common/chat.cpp` is empty); the autoparser generator allows optional whitespace before the reasoning start tag. Ornith's template (qwen35moe, Unsloth-fixed) prefills `<think>\n` in the generation prompt, so the case does not arise for it. | `common/chat-auto-parser-generator.cpp:146-151` |
| `vulkan-shaders/flash_attn_base.glsl` | `#define FA_TYPE_TURBO2_0 42u` ... | Superseded by design: PR 51 replaced hard-coded ids 42/43/44 with `fa_types.glsl` | PR 51 doc, review corrections |
| `vulkan-shaders/flash_attn_dequant.glsl`, `dequant_funcs_cm2.glsl`, `dequant_turbo3_0.comp` | Lloyd-Max table literals and `case FA_TYPE_TURBO*` dispatch lines | Superseded: PR 51 moved the Turbo3 table to one place with a drift check; turbo K/V FA is fused into the standard f16 FA pipeline (`ggml-vulkan.cpp:15718-15720`), packed views at `flash_attn_dequant.glsl:43-48` | PR 51 doc; `ggml/src/ggml-vulkan/ggml-vulkan.cpp:3177-3179, 3210-3212, 3395-3397, 3415-3417, 3727-3728, 10804` |
| `ggml-vulkan.cpp` | f32 accumulation for quantized K/V (f94c3b840) | Present, fork-only: `ggml_is_quantized(k->type) \|\| ggml_is_quantized(v->type)` at `ggml/src/ggml-vulkan/ggml-vulkan.cpp:8231-8232` (re-applied by 2a716ac47). Upstream master line 8047 still lacks it. | `git log -S'ggml_is_quantized(k->type) \|\| ggml_is_quantized(v->type)'` |
| `src/llama-graph.cpp` | pre-rotate Q via `ggml_turbo_wht`, pad to 128, "Fix #78" reshape by `n_head` | Present by different code: `src/llama-graph.cpp:2660-2666, 2787, 2886, 3077, 3340` | grep |
| `src/llama-kv-cache.cpp` | auto-asymmetric K (GQA >= 6), `TURBO_LAYER_ADAPTIVE`/Boundary V, head padding, InnerQ CUDA extern stubs, rotation re-init in `clear()` | Present by different code: `src/llama-kv-cache.cpp:170-318, 194, 403-564, 572-586`; InnerQ via `src/llama-turbo-innerq-runtime.*` (`llama-kv-cache.cpp:124-129, 273-280, 350`) | grep |
| `src/llama-context.cpp` | head_dim % 128 checks, FA auto-enable | Present: `src/llama-context.cpp:4367-4376, 4406, 4425, 4440` (adds a Grok guard and a MUL_MAT fallback TheTom lacked) | grep |
| `src/llama-model-loader.cpp` | TQ ftype names | Present with `LLAMA_FTYPE_PREFIX`: lines 64-65 | grep |
| `ggml/src/ggml-cpu/ggml-cpu.c`, `ops.cpp` | malloc-based turbo `vec_dot` (b1a6f79b3), inline WHT sign arrays | Superseded: chunked `vec_dot` at `ggml-cpu.c:220, 4135` (`GGML_TQ_DOT_CHUNK`), signs in `ggml-turbo-wht-signs.h` | grep; `tests/test-turbo-quant.c` header |
| `ggml/include/ggml.h`, `ggml/src/ggml-common.h` | ids 42-46; block-32 comment text | Superseded: ids renumbered by 61eed0aac (2026-07-25); the missing `ggml-common.h` lines are stale block-32 comments in TheTom's tree, the fork's comments describe the block-128 layout correctly (`ggml-common.h:269-286`) | grep |
| `tests/test-turbo-quant.c`, `tests/test-quantize-fns.cpp` | TheTom's printf-style round-trip test; buffer sizing for `vec_dot_type == F32` | Superseded: the fork's test asserts serialized ids and the chunked dot invariant; `test-quantize-fns.cpp:56, 186-191` handles F32 `vec_dot_type` and skips turbo KV types by design | files |
| `scripts/turbo-quality-gate.sh` | TheTom's Qwen3.5 gate with `~/local_llms` paths | Retained: the fork's own gate (`docs/research/turbo3-quality-gate-llama31-8b-2026-09.md`) | file |
| `scripts/autoresearch/*`, `scripts/hip/gcn-cdna-vgpr-check.py`, `ggml/include/ggml-rpc.h` | TheTom's autoresearch loop, HIP VGPR checker, RPC header | Never imported (RPC and HIP excluded by PR 51 policy; autoresearch is agent tooling) | PR 51 doc |

Conclusion for this branch: zero missing fixes. The two dropped items are
TheTom features (`cache_key` slot pinning, router error plumbing) that the
2026-09-01 sync replaced with upstream's server on purpose.

## What to take now

Nothing. The branch `Starrzan-featureset` carries this document only. Two
follow-ups exist, both outside this evaluation and each needing its own
approval:

1. Upstream the Vulkan f32-accumulation guard for quantized K/V
   (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:8231-8232`); upstream master lacks
   it and TheTom's commit message documents 22 `FLASH_ATTN_EXT` failures with
   q8_0 K/V at `prec=def` on RDNA4. Needs a reproduction on upstream first.
2. Re-adopt `cache_key`/`session_id` slot pinning only if multi-client slot
   thrash is observed on the production server; prompt-similarity selection
   covers the common case.

The `starrzan` remote can be removed once this document is merged
(`git remote remove starrzan`).

## Not comparable

- Arc 140T iGPU with unified memory versus a discrete 16 GB A770: their
  device-enumeration and >4 GiB-flag decisions do not transfer.
- The README's PPL/compression table is TheTom's table, not a Starrzan
  measurement.

## Not claimed

- Nothing was built or run; all verdicts are from reading diffs and the
  fork's current sources.
- Line-presence ratios are a heuristic; every file below 90 % was read
  hunk by hunk, but "present by different code" rests on grep evidence, not
  on tests.
- The >4 GiB buffer claim for C2 is arithmetic (20.22 GiB Q4_K_M model,
  most layers offloaded), not a captured log line: the production unit was
  stopped at 17:47 today and its journal has no buffer-size lines.
- TheTom's repository (`TheTom/llama-cpp-turboquant` per fork docs) was not
  queried; all TheTom evidence comes from objects already in our repository.
- Starrzan's CPU turbo3 quantizer was not evaluated beyond structure; the
  numerical defects cited are in the SYCL dequant kernel and the CPU
  `vec_dot` stubs.
- No GPU-side verification: a benchmark campaign (`/mnt/nvme1/oneapi-ab/bench.sh
  A-2026.0-nodnn`, llama-bench on Ornith) was running on the A770 throughout.
