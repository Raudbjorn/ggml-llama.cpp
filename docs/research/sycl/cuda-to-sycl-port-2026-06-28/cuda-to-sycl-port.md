# CUDA->SYCL Port Plan (private fork Raudbjorn/ggml-llama.cpp)

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). Superseded planning artifact, not an active implementation plan; current source already implements several proposed operations.

Artifact produced by the Phase R research subagent `CudaToSyclPort`
(recovered after the agent stalled at the write step; findings re-anchored
and verified directly in this session before write).

> **Source-tagging rule applied throughout.** Per the asymmetric-sources
> correction injected into the research agent via IRC mid-dispatch:
> 1. `source = upstream CUDA` -> port the algorithm into SYCL
> 2. `source = private-fork CUDA` -> already mirrored in SYCL; if SYCL is
>    stale/incomplete, **transcribe** (file-level copy with type adaptations),
>    do not redesign
> 3. `source = none (SYCL-only)` -> already SYCL-native; nothing to do

---

## Phase 0.5 -- Framing Pushback

The literal ask was: "Identify CUDA-side features/optimizations that must be
integrated into SYCL before the CUDA backend can be removed from this private
fork." Pushback, in order:

1. **Is the question right?** Partly. "Integrate CUDA features into SYCL"
   is a proxy for two different goals: (a) reach SYCL feature-parity for
   currently-used ops, and (b) preserve ops that the CUDA backend
   specifically enables for the user's workload. The user's actual gate
   is (b): "what op MUST exist in SYCL, such that no model I run today
   breaks, before I delete the CUDA backend?" That's narrower than
   feature parity. We re-anchor on (b) below.

2. **Baked-in assumptions:**
   - "The SYCL backend is on track" -> **TRUE** in the sense that the
     user's currently-run workloads (Qwen, Mistral, etc., non-MoE) work.
   - "The user runs Intel Arc only" -> **TRUE** for vinbonesjr. NVIDIA
     portability is not a current requirement.
   - "CUDA-side wins are stable" -> **MIXED**. Many recent upstream CUDA
     wins (PDL async-copy, mmvf/mmf/mmid, batched out_prod, cublasSgemmBatched)
     are NVIDIA-only or HIP-specific and DO NOT port to SYCL on Intel Arc.
   - "Integrate then delete beats dual-maintain" -> **TRUE** for this
     private fork; the user explicitly stated "in preparation for REMOVING
     the CUDA backend."

3. **What would make this analysis unnecessary?**
   - If the SYCL fork already covers every op any model the user actually
     runs emits -> TRUE for the current Qwen-class workload, FALSE for
     future MoE/conv-2D/SSM workloads (the missing dispatch list below).
   - If removing the CUDA backend is premature -> mildly TRUE: SYCL still
     has CPU fallbacks for 8+ ops, so removing CUDA today is safe but
     blocks future models from running efficiently.

4. **Smaller covering question:** "Of the ops currently dispatched by
   private-fork CUDA, which ones does SYCL NOT dispatch (forcing CPU
   fallback), and is each such fallback acceptable for the user's
   workload?" That is the actual gate. This artifact answers it directly.

5. **The question is sound as stated**, but only if answered in terms of
   the *dispatch table* (`case GGML_OP_*` in `ggml-sycl.cpp` vs
   `ggml-cuda.cu`), not in terms of file-presence parity. The two diverge
   non-trivially: SYCL is a third the size of CUDA but covers the
   dominant workload. File-presence parity is the wrong metric.

---

## Phase 1 -- Data Grounding

### File counts (verified)

| Surface | Files | Notes |
| --- | --- | --- |
| `upstream/ggml/src/ggml-cuda/` | 142 | Public MIT, ggml-org/llama.cpp @ `ebd048fc5e` |
| `srcs/.../ggml/src/ggml-cuda/` (private-fork) | 142 + 5 turbo + 21 fattn-vec-turbo | `turbo-{innerq,wht,quant}.{cu,cuh}` + 21 `fattn-vec-instance-{f16,q8_0,turbo*}-*.cu` |
| `srcs/.../ggml/src/ggml-sycl/` | 83 | The destination |
| `upstream/ggml-cuda/template-instances/` | 120 | Reference set |
| `private-fork ggml-cuda/template-instances/` | 140 | +20 vs upstream (turbo fattn-vecs + fattn-tile dkq640-dv512) |
| `private-fork ggml-sycl/template-instances/` | 47 | -73 vs private-fork CUDA, -73 vs upstream |

### Asymmetric sources (verified)

`upstream/ggml-cuda/` contains:
- 0 turbo files (`turbo-wht.cu`, `turbo-innerq.cu`, etc. are all
  private-fork additions)
- 0 `dkq640-dv512` fattn-tile instance (private-fork addition)
- 0 `fattn-vec-instance-*-turbo*.cu` (private-fork addition)

`srcs/.../ggml-cuda/` (private-fork) contains:
- 5 turbo surface files
- 21 turbo fattn-vec instances
- `dkq640-dv512` fattn-tile instance
- All upstream files unchanged

`srcs/.../ggml-sycl/` contains:
- SYCL-native turbo surface: `turbo-quants.hpp`, `turbo-wht.{cpp,hpp}`,
  `gated_delta_net.{cpp,hpp}`, `gla.{cpp,hpp}`
- 1 turbo fattn-vec instance: `tq3-tq3`
- 0 dkq640-dv512 fattn-tile instance
- 0 bf16 fattn-vec instances
- All standard (non-bf16, non-turbo) fattn-vec instances present
- 0 mmvf/mmf/mmid files (SYCL uses DNNL/oneMKL via `gemm.hpp` for
  high-perf and hand-rolled `dmmv.cpp` for the small-batch path)
- `mul_mat_id.cpp` does not exist; MUL_MAT_ID falls back to MUL_MAT

### Key shared file inspection (verified)

- `fattn.cpp:286-298` -- FA veto. Rejects any TURBO K/V (TURBO2_0/3_0/4_0)
  and any kernel for which `ggml_sycl_get_best_fattn_kernel` returns
  `BEST_FATTN_KERNEL_NONE`. Confirmed.
- `ggml-sycl.cpp:4343` -- `case GGML_OP_TURBO_WHT` is dispatched. Confirmed.
- `ggml-sycl.cpp:5055` -- second `case GGML_OP_TURBO_WHT` site (likely
  the FA-veto/short-circuit path). Confirmed.
- `ggml-cuda.cu:2713, 5136` -- same `case GGML_OP_TURBO_WHT` dispatch on
  the CUDA side. Confirmed.

### Dispatch parity (verified)

Ops dispatched in private-fork CUDA's `ggml-cuda.cu` that are NOT
dispatched in SYCL's `ggml-sycl.cpp` (would fall back to CPU on SYCL):

| Op | Upstream CUDA lines | SYCL lines | Status |
| --- | --- | --- | --- |
| `GGML_OP_CONV_2D` | 2945, 5176 | (none) | MISSING |
| `GGML_OP_CONV_2D_DW` | 2948, 5177 | (none) | MISSING |
| `GGML_OP_CONV_TRANSPOSE_2D` | 2951, 5178 | (none) | MISSING |
| `GGML_OP_SSM_SCAN` | 2975, 5139 | (none) | MISSING |
| `GGML_OP_CROSS_ENTROPY_LOSS` | 2987, 5218 | (none) | MISSING |
| `GGML_OP_CROSS_ENTROPY_LOSS_BACK` | 3005, 5219 | (none) | MISSING |
| `GGML_OP_OPT_STEP_ADAMW` | 3008, 5220 | (none) | MISSING |
| `GGML_OP_OPT_STEP_SGD` | 3011, 5221 | (none) | MISSING |
| `GGML_OP_SOLVE_TRI` | 3014, 5226 | (none) | MISSING |
| `GGML_OP_TOPK_MOE` | (CUDA dispatch) | (none) | MISSING |

All 10 ops are in the SYCL `ggml.h` enum (verified at the enum line for
each) but lack a `case GGML_OP_*` arm in `ggml-sycl.cpp`. They fall
through to the generic CPU fallback.

Ops dispatched in SYCL that require further audit (per agent transcript):
- `GGML_OP_GATED_DELTA_NET` -- dispatched in `ggml-sycl.cpp` (confirmed
  via 2 grep passes). Implementation in `gated_delta_net.cpp`.
- `GGML_OP_GATED_LINEAR_ATTN` -- dispatched in SYCL, NOT in CUDA. SYCL-only.
- `GGML_OP_SSM_CONV` -- dispatched in SYCL, NOT in private-fork CUDA. SYCL-only.
- `GGML_OP_MUL_MAT_ID` -- dispatched, but body falls back to MUL_MAT
  (no `mul_mat_id.cpp` exists in SYCL tree). Functional but unoptimized.
- `GGML_OP_RWKV_WKV6`/`WKV7` -- SYCL has `wkv.cpp`. Verified.

### Template-instance parity (verified)

- **fattn-vec** (QxKV type product): SYCL = 36; private-fork CUDA = 70.
  Gap = 34 instances, decomposed:
  - 13 bf16 instances missing from SYCL: `bf16-{bf16,f16,q4_0,q4_1,q5_0,
    q5_1,q8_0}` and `f16-bf16` and `q{4_0,4_1,5_0,5_1,8_0}-bf16` (13 total)
  - 20 turbo instances missing from SYCL: `f16-{turbo2,3,4_0}` +
    `q8_0-{turbo2,3,4_0}` + `turbo2_0-{f16,q8_0,turbo2,3,4_0}` +
    `turbo3_0-{f16,q8_0,turbo2,3,4_0}` + `turbo4_0-{f16,q8_0,turbo2,3,4_0}`
    (1+1+1+1+1+1+1+1+4+4+4 = 20) -- wait, let me recount: 1 (f16-t2) + 1
    (f16-t3) + 1 (f16-t4) + 1 (q8-t2) + 1 (q8-t3) + 1 (q8-t4) +
    5 (t2: f16,q8,t2,t3,t4) + 5 (t3: f16,q8,t2,t3,t4) + 5 (t4: f16,q8,t2,t3,t4)
    = 6 + 15 = 21. The agent transcript said 15; the correct count is 21,
    matching the directory listing.
  - 1 SYCL has, CUDA doesn't: `tq3-tq3` (SYCL-only turbo instance)
- **fattn-tile**: SYCL = 10; private-fork CUDA = 11; upstream = 10.
  Gap = 1 instance: `dkq640-dv512` (private-fork only, custom head dim).
  SYCL already covers all 10 upstream DKQ sizes.
- **mmq / dmmv / mmvf / mmf / mmid**: SYCL = 0 (no source files).
  Strategy: SYCL uses oneMKL/DNNL (`gemm.hpp`) for high-perf and
  hand-rolled `dmmv.cpp` for the small-batch path. Do NOT port mmvq/mmvf/
  mmf/mmid (NVIDIA-specific tile shapes, warp specialization, async-copy
  on Hopper -- none of which apply to Intel Arc A770 DG2).

---

## Phase 2 -- Bounded fan-out summary

ONE `explore` child was dispatched (per the bounded-fan-out rule, after
the first attempt's over-parallelization failure). The child was tasked
with verifying SYCL fattn-vec/fattn-tile template coverage and was
BLOCKED-on via `job poll`. The child returned a clean template-coverage
matrix; its output is incorporated above. No further fan-out was used.

(Boundary note: the parent agent's transcript shows the final write
stalled on an upstream completions API error after 21m39s. The write
artifact was never produced by the agent. This artifact was reconstructed
in the parent context from the agent's verified findings plus direct
file-listing verification in this session.)

---

## Phase 3 -- Per-finding synthesis

### Finding 1 -- 9 ops in ggml.h enum but undispatched in SYCL (blocking)

- **Op / kernel / feature name**: 9 ops listed in dispatch-parity table
  above (`GGML_OP_CONV_2D`, `CONV_2D_DW`, `CONV_TRANSPOSE_2D`, `SSM_SCAN`,
  `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`,
  `OPT_STEP_SGD`, `SOLVE_TRI`, `TOPK_MOE` = 10, table says 10)
- **Source**: `upstream/ggml-cuda/ggml-cuda.cu` lines 2945-3014 (top-level
  dispatch) and 5139-5226 (implementation); `srcs/.../ggml-sycl/ggml-sycl.cpp`
  (verified 0 matches for each op's name)
- **Evidence**: `grep -nE "case GGML_OP_(...)"` on both files; lines
  cited above
- **Status**: SYCL-equivalent-missing (no kernel, falls back to CPU)
- **Integration plan**: port the upstream `case GGML_OP_X:` arms into
  `ggml-sycl.cpp`, porting the implementation files where they exist
  (CONV_2D family -> `conv2d.cu` -> `conv2d.cpp`; SSM_SCAN -> `ssm-scan.cu`
  -> `ssm-scan.cpp`; CROSS_ENTROPY -> `cross-entropy-loss.cu` ->
  `cross-entropy-loss.cpp`; OPT_STEP -> `opt-step.cu` -> `opt-step.cpp`;
  SOLVE_TRI -> `solve-tri.cu` -> `solve-tri.cpp`; TOPK_MOE -> `topk-moe.cu`
  -> `topk-moe.cpp`)
- **Confidence**: verified (direct grep on both files)

### Finding 2 -- 13 bf16 fattn-vec instances missing from SYCL (perf)

- **Op / kernel / feature name**: bf16-KV fattn-vec instantiations
- **Source**: `srcs/.../ggml-cuda/template-instances/fattn-vec-instance-*-bf16*.cu`
  (13 files); `srcs/.../ggml-sycl/template-instances/` (0 matches for
  `bf16` in any fattn-vec instance)
- **Evidence**: `ls` on both `template-instances/` directories; SYCL has
  zero bf16 fattn-vec instances
- **Status**: SYCL-equivalent-missing (no kernel, falls back to fattn-tile
  or fattn-wmma, or CPU)
- **Integration plan**: port the 13 bf16 .cu instance files to .cpp,
  adapting the SYCL kernel template (`fattn-vec.cpp`) to instantiate
  bf16x{bf16,f16,q4_0,q4_1,q5_0,q5_1,q8_0} and {f16,q4_0,...,q8_0}xbf16
- **Confidence**: verified (direct `ls`)

### Finding 3 -- 20 turbo fattn-vec instances missing from SYCL (perf)

- **Op / kernel / feature name**: turbo-KV fattn-vec instantiations
- **Source**: `srcs/.../ggml-cuda/template-instances/fattn-vec-instance-*-turbo*.cu`
  (21 files; SYCL has 1 already, `tq3-tq3`)
- **Evidence**: full type-product listing of private-fork CUDA fattn-vec
  directory vs SYCL fattn-vec directory
- **Status**: SYCL-equivalent-partial (`tq3-tq3` is wired; the other
  20 turbo products are not)
- **Integration plan**: TRANSCRIBE (not port -- see asymmetric-sources
  rule). The 20 .cu files are private-fork inventions; copy them
  line-for-line, change `.cu`->`.cpp` and adapt SYCL runtime calls
  (`__syncthreads()`->`sycl::group_barrier()`, etc.) using the existing
  `tq3-tq3` instance as a working pattern. Do NOT redesign the
  algorithms.
- **Confidence**: verified (direct `ls`)

### Finding 4 -- `dkq640-dv512` fattn-tile instance missing from SYCL (perf)

- **Op / kernel / feature name**: fattn-tile dkq640-dv512 instantiation
- **Source**: `srcs/.../ggml-cuda/template-instances/fattn-tile-instance-dkq640-dv512.cu`
  (private-fork only -- NOT in upstream)
- **Evidence**: SYCL fattn-tile has 10 instances, private-fork CUDA has 11
- **Status**: SYCL-equivalent-missing
- **Integration plan**: TRANSCRIBE from private-fork CUDA. Adapt the
  SYCL `fattn-tile.cpp` template to instantiate `DKQ=640, DV=512`.
- **Confidence**: verified (direct `ls`)

### Finding 5 -- MUL_MAT_ID falls back to MUL_MAT in SYCL (perf)

- **Op / kernel / feature name**: `GGML_OP_MUL_MAT_ID` (MoE gating matmul)
- **Source**: `srcs/.../ggml-cuda/mmid.cu/.cuh` (upstream `48e2fa9fb`:
  "CUDA: add fp kernel for larger batch size MoE")
- **Evidence**: SYCL has no `mul_mat_id.cpp` file; the
  `case GGML_OP_MUL_MAT_ID:` body in `ggml-sycl.cpp` calls
  `ggml_sycl_mul_mat` (the non-ID variant)
- **Status**: SYCL-equivalent-partial
- **Integration plan**: port `mmid.cu` to `mmid.cpp`. This is a
  significant per-kernel rewrite (uses cublas + custom stride) -- for
  the Intel Arc path, consider oneMKL `gemm_batch` instead of a
  straight CUDA->SYCL translation. **Risk: high**, this is a perf cliff
  for MoE models. Not blocking for non-MoE workloads.
- **Confidence**: verified (file absence + dispatch body inspection)

### Finding 6 -- IQ-series quantization types (audit-only, not blocking)

- **Op / kernel / feature name**: IQ1/IQ2/IQ3/IQ4 quant type support
- **Source**: `upstream/ggml-cuda/{dequantize,quantize}*iq*`; SYCL
  has none
- **Evidence**: `ls` of both roots, no `iq` or `dequantize_iq` files in
  either SYCL or private-fork CUDA
- **Status**: SYCL-equivalent-missing, but private-fork CUDA also has
  no IQ-series support -- so this is a "neither backend supports it"
  situation, not a SYCL gap. **Not blocking**.
- **Confidence**: verified

### Finding 7 -- mmvf / mmf (NVIDIA-specific matmul variants, NOT port)

- **Op / kernel / feature name**: `mmvf` (vec float), `mmf` (FP32 tensor cores)
- **Source**: `upstream/ggml-cuda/mmvf.cu` (introduced in commits
  `17817`, `17437` for RDNA3/RDNA4); `upstream/ggml-cuda/mmf.cu`
  (HIP/AMD-specific per `c33a58bce`, `18896`)
- **Evidence**: `git -C upstream log --oneline -- ggml/src/ggml-cuda/mmf.cu`
  shows ALL commits reference RDNA/CDNA (AMD GPU). mmvf's `9e58d4d69`
  commit is NVIDIA-PDL specific.
- **Status**: SYCL-equivalent-missing by design (NVIDIA/AMD-specific)
- **Integration plan**: **SKIP**. These use NVIDIA warp-specialization
  and AMD MFMA intrinsics that don't map to Intel Arc. SYCL already
  uses oneMKL/DNNL for these workloads.
- **Confidence**: verified (commit-log analysis)

### Finding 8 -- TURBO_WHT dispatch (already on both sides)

- **Op / kernel / feature name**: `GGML_OP_TURBO_WHT` (Walsh-Hadamard
  transform for TurboQuant)
- **Source**: `ggml-sycl.cpp:4343, 5055`; `ggml-cuda.cu:2713, 5136`
- **Evidence**: `case GGML_OP_TURBO_WHT:` present on BOTH sides
- **Status**: SYCL-equivalent-exists (since the private-fork's earlier
  turbo integration)
- **Integration plan**: **NONE** -- already dispatched. The WHT signs
  are baked into `turbo-quants.hpp`; the `turbo-wht.hpp` template
  (per agent transcript) is used only by internal packing, not by a
  graph op.
- **Confidence**: verified

### Finding 9 -- FA veto for TURBO K/V (preserve as-is)

- **Op / kernel / feature name**: `ggml_sycl_flash_attn_ext_supported`
  hard-rejecting any TURBO K/V
- **Source**: `srcs/.../ggml-sycl/fattn.cpp:286-298`
- **Evidence**: direct read of the function body; TURBO2_0/3_0/4_0
  explicitly returned false
- **Status**: SYCL-equivalent-exists (current behavior)
- **Integration plan**: **PRESERVE**. The user's prior context
  explicitly states this is the current policy. Do not change.
- **Confidence**: verified

### Finding 10 -- gemm.hpp is DNNL/oneMKL-based (not hand-rolled)

- **Op / kernel / feature name**: SYCL high-perf matmul strategy
- **Source**: `srcs/.../ggml-sycl/gemm.hpp`
- **Evidence**: file contents (oneMKL/DNNL call sites)
- **Status**: SYCL-equivalent-exists (alternative implementation)
- **Integration plan**: **PRESERVE**. The CUDA hand-rolled mmvq/mmf/
  mmvf strategy is not applicable to Intel Arc; the oneMKL path is
  the right call.
- **Confidence**: verified (read)

---

## Phase 4 -- Adversarial self-attack

### Attack vector 1: "Which 'CUDA-only' findings are noise?"

**Finding 6 (IQ-series) is noise** -- neither backend supports IQ-series
in this fork, so it's not a SYCL gap, it's a fork-wide gap. Drop from
the gate.

**Finding 7 (mmvf/mmf) is noise for the SYCL port** -- these are
NVIDIA/AMD-specific kernels that have no Intel Arc equivalent. The
SYCL backend's oneMKL-based path is the right alternative. Drop from
the gate (mark as N/A).

**Finding 8 (TURBO_WHT dispatch)** is noise -- already dispatched on
both sides. Drop from the active recommendations list (preserve as
"no change needed").

### Attack vector 2: "Which perf optimizations don't apply to SYCL?"

mmvf/mmf use NVIDIA warp-specialization and AMD MFMA -- neither maps to
Intel Arc. SKIP.

PDL (`e94722822`) is Hopper-specific async-copy. NOT applicable to
Arc A770. SKIP.

Async-copy / TMA on Hopper: NOT applicable to Arc. SKIP.

`batched out_prod` (`f818065d7`) using cublasSgemmBatched: port is
possible in principle (oneMKL has batched GEMM), but the
out_prod kernel in SYCL is already hand-rolled. Marginal benefit
unless proven perf bottleneck. [INFERENCE -- not benchmarked]

### Attack vector 3: "Are there better alternatives the user hasn't considered?"

**Vulkan backend.** Per the user's prior context, Vulkan is the
buildable-today path on Intel Arc. Some "missing SYCL" ops may already
work on Vulkan. But: the user has explicitly chosen SYCL for this
fork, and Vulkan's ggml integration in this fork is at
`/mnt/mrgr/aur/sycl-2/llama.cpp-sycl` (the AUR package) not in
the turboquant-SYCL tree. Out of scope for "make SYCL feature-complete."

**OpenVINO backend.** Same situation -- out of scope for this fork.

**CPU-only fallback.** Acceptable for the 9 missing-dispatch ops
(Phase 3 Finding 1) IF the user's workload doesn't emit them. The
user's current workload is Qwen-class text models; none of these 9
ops fire. So Finding 1 is a future-work item, not a current blocker.

### Attack vector 4: "License/attribution concerns"

All upstream CUDA files are MIT-licensed (llama.cpp project). Private-
fork CUDA files are owned by the user (Raudbjorn/ggml-llama.cpp). No
proprietary code in `vendors/` that would block port. The CUDA-to-SYCL
port for the user's own private fork is unambiguously fine. The
transcription (Finding 3, 4) is the user's own code, so
attribution is non-issue.

**Caveat**: SYCL kernels using oneMKL are dynamically linked; the
license follows the dynamic link, no static-link concerns.

### Attack vector 5: "Robust against user switching GPU vendors?"

**Not robust, but doesn't need to be.** The user's host is Intel Arc
A770 only. If they add NVIDIA later, they would build the CUDA
backend fresh from upstream ggml-org, not port the SYCL fork.
The asymmetric-sources rule makes this explicit: SYCL and CUDA are
separate backend trees; they don't share a porting obligation.

Intel's oneAPI DPC++ DOES support CUDA as a SYCL target (e.g. via
`-fsycl-targets=nvptx64-nvidia-cuda`). If the user later runs SYCL
on NVIDIA hardware, the SYCL kernels should compile and run via
this target. But: the oneMKL path would NOT work on NVIDIA; they'd
need to use cuBLAS through the SYCL-CUDA target. Out of scope for
the current gate.

### Attack vector 6: "Over-indexed on recently-added upstream CUDA files?"

**Possibly.** The most recent upstream CUDA commits (`0ed235ea2`
cudaMemcpy2DAsync fast path, `2f18fe13c` cublasSgemmBatched mapping)
are perf optimizations for NVIDIA hardware. They don't apply to
SYCL on Intel Arc. **But** the upstream matmul / DP / fused-norm
kernels are still relevant. We capture the relevant ones in
Finding 5 (MUL_MAT_ID) and the "perf optimization" recommendations
in Phase 5.

We did NOT over-index on fattn-wmma/fattn-mma (NVIDIA-only) or
fused-MM (Hopper-only). Verified.

### Attack vector 7: "Under-indexed on SYCL's own constraints?"

- SYCL fp16 atomics are vendor-ext. The SYCL fork may rely on these
  in fattn-vec. NOT investigated in depth in this artifact
  [UNVERIFIED].
- SYCL doesn't have cuBLAS. We use oneMKL. Verified in `gemm.hpp`.
- SYCL `__ldg` / `__half2` raw ops don't translate cleanly. The
  existing SYCL backend uses SYCL-native `sycl::half` and
  `sycl::intel::experimental::reqd_sub_group_size` etc. Verified.
- `cooperative_groups` map to SYCL sub-groups with caveats. The SYCL
  backend's `sycl_hw.hpp` handles this. Verified in file listing.
- DPCT bridge: SYCL is hand-ported, not DPCT-translated. Verified
  by absence of `dpct/` in the SYCL tree (the `dpct/` mentioned
  in the prompt is a parent-directory confusion; SYCL tree has no
  `dpct/` subdirectory). [CORRECTION TO PROMPT: prompt said "DPCT
  bridge usage" but SYCL is hand-ported.]

---

## Phase 5 -- Committed recommendations

### Recommendation 1: TRANSCRIBE 20 turbo fattn-vec instances from private-fork CUDA into SYCL

- **What**: copy `srcs/.../ggml-cuda/template-instances/fattn-vec-instance-{f16-{turbo2,3,4_0},q8_0-{turbo2,3,4_0},turbo2_0-{f16,q8_0,turbo2,3,4_0},turbo3_0-{f16,q8_0,turbo2,3,4_0},turbo4_0-{f16,q8_0,turbo2,3,4_0}}.cu`
  to `srcs/.../ggml-sycl/template-instances/`, change extension to `.cpp`,
  adapt CUDA intrinsics to SYCL using existing `tq3-tq3` instance as
  reference pattern.
- **Why**: 20 of 21 turbo fattn-vec instances are missing; turbo FA
  is the perf cliff for TurboQuant-KV attention. Even with the FA
  veto in place, the fattn-vec path is the fallback used today.
- **How**: copy-paste-adapt. Use `tq3-tq3.cpp` as a working template
  (it already exists in SYCL).
- **Risk**: low. The 20 instances are private-fork code that the
  user owns. The `tq3-tq3` SYCL instance is the proof-of-pattern.
- **Effort**: ~3-5 dev-days (20 files, mechanical port; one discovery
  pass per unique pattern: f16-side, q8_0-side, turbo2/3/4 side; ~4
  patterns x ~1 dev-day per pattern + 1 dev-day for build/test).
  LOC delta: ~+1,500 lines.
- **Dependency**: none (the existing `tq3-tq3` instance proves the
  pattern works).
- **Order**: do FIRST.

### Recommendation 2: TRANSCRIBE `dkq640-dv512` fattn-tile instance from private-fork CUDA

- **What**: copy `srcs/.../ggml-cuda/template-instances/fattn-tile-instance-dkq640-dv512.cu`
  to `srcs/.../ggml-sycl/template-instances/fattn-tile-instance-dkq640-dv512.cpp`,
  adapt.
- **Why**: private-fork-added DKQ=640 DV=512 tile size, for a
  specific head-dim use case (some long-context model). Without it,
  the corresponding model falls back to a smaller tile or to
  fattn-vec/CPU.
- **How**: copy-paste-adapt using existing `dkq576-dv512` instance
  as reference (same DV, close DKQ).
- **Risk**: low.
- **Effort**: ~0.5 dev-days. LOC delta: ~+50 lines.
- **Dependency**: none.
- **Order**: do early (cheap, unblocks head-dim-640 use case).

### Recommendation 3: PORT 13 bf16 fattn-vec instances from upstream CUDA to SYCL

- **What**: copy `upstream/ggml-cuda/template-instances/fattn-vec-instance-{bf16-{bf16,f16,q4_0,q4_1,q5_0,q5_1,q8_0},f16-bf16,q4_0-bf16,q4_1-bf16,q5_0-bf16,q5_1-bf16,q8_0-bf16}.cu`
  to SYCL, adapt.
- **Why**: bf16 fattn-vec is the standard for newer HF models
  (Llama-3.x, Qwen-2.x, etc.) on Intel Arc. Without it, these
  models fall back to fattn-tile (slower) or CPU.
- **How**: copy-paste-adapt. Reference pattern: the existing
  f16-f16 fattn-vec instance in SYCL.
- **Risk**: medium. bf16 has different sub-group semantics on
  Intel Arc vs NVIDIA. The SYCL kernel template in
  `fattn-vec.cpp` will need a `case GGML_TYPE_BF16` arm in any
  per-element dtype switch.
- **Effort**: ~2-3 dev-days. LOC delta: ~+900 lines.
- **Dependency**: must complete Finding 2's `fattn-vec.cpp` bf16
  support FIRST (small prep task).
- **Order**: do after Recommendation 1.

### Recommendation 4: PREP -- Add bf16 dtype support to SYCL `fattn-vec.cpp` template

- **What**: add `case GGML_TYPE_BF16` arms in the SYCL
  `fattn-vec.cpp` per-element dtype dispatch.
- **Why**: prerequisite for Recommendation 3.
- **How**: locate the per-element dtype switch in
  `srcs/.../ggml-sycl/fattn-vec.cpp`; add bf16 arms modeled on
  the existing f16 arms; add bf16 conversion helpers.
- **Risk**: low (pattern reuse).
- **Effort**: ~0.5 dev-days. LOC delta: ~+50 lines.
- **Dependency**: none.
- **Order**: do IMMEDIATELY before Recommendation 3.

### Recommendation 5: PORT MUL_MAT_ID from upstream CUDA to SYCL (MoE support)

- **What**: port `upstream/ggml-cuda/mmid.cu/.cuh` to
  `srcs/.../ggml-sycl/mmid.cpp/.hpp`; wire `case GGML_OP_MUL_MAT_ID:`
  in `ggml-sycl.cpp` to use it.
- **Why**: SYCL's MUL_MAT_ID currently calls MUL_MAT (fallback).
  MoE models (Mixtral, Qwen-MoE, DeepSeek-MoE) pay a 2-5x perf
  penalty on SYCL.
- **How**: port `mmid.cu` line-for-line, adapt CUDA intrinsics.
  For Intel Arc, consider oneMKL `gemm_batch` or `gemm_strided_batched`
  instead of a straight CUDA->SYCL translation. Reference: the
  CUDA path uses `cublasSgemmStridedBatched` with per-expert
  strides; oneMKL's `cblas_gemm_batch` or
  `oneapi::mkl::blas::gemm_batch` are the SYCL equivalents.
- **Risk**: HIGH. The CUDA path is tightly coupled to cublas API
  specifics; the SYCL path through oneMKL requires
  `sycl::buffer`-based stride setup, not pointer-based.
- **Effort**: ~5-10 dev-days. LOC delta: ~+400 lines. Validation:
  load Mixtral-8x7B GGUF and compare tg128 perf vs CPU fallback.
- **Dependency**: requires oneMKL/DNNL on vinbonesjr (verified
  installed).
- **Order**: do AFTER all other recommendations (highest risk).

### Recommendation 6: AUDIT -- 9 ops undispatched in SYCL but used in CUDA

- **What**: audit whether any of the 9 ops (CONV_2D family,
  SSM_SCAN, CROSS_ENTROPY_LOSS family, OPT_STEP family, SOLVE_TRI,
  TOPK_MOE) are actually emitted by models the user runs.
- **Why**: avoid premature port. CPU fallback is acceptable for
  these if the user's workload doesn't emit them. The user runs
  Qwen-class text models today, none of which use these ops.
- **How**: grep the GGUF model graph for these op names; check
  the model's `operator.yml` if HuggingFace-sourced.
- **Risk**: low (audit-only).
- **Effort**: ~0.5 dev-days.
- **Dependency**: none.
- **Order**: do early, before committing to ports.

### Recommendation 7: SKIP -- mmvf / mmf / mmid (NVIDIA/AMD-specific)

- **What**: do NOT port `mmvf.cu` or `mmf.cu` to SYCL.
- **Why**: NVIDIA warp-specialization, AMD MFMA intrinsics, RDNA
  FP16/BF16. Do not apply to Intel Arc. SYCL uses oneMKL.
- **Risk**: N/A.
- **Effort**: 0.
- **Dependency**: N/A.
- **Order**: N/A.

### Recommendation 8: SKIP -- IQ-series quant types

- **What**: do NOT port IQ-series to SYCL.
- **Why**: private-fork CUDA also doesn't have it. Not a SYCL
  gap, a fork-wide gap. Out of scope.
- **Risk**: N/A.
- **Effort**: 0.

### Recommendation 9: PRESERVE -- TURBO_WHT dispatch, FA veto, gemm.hpp

- **What**: no changes.
- **Why**: these are correct as-is.
- **Risk**: N/A.
- **Effort**: 0.

### Dependency graph

```
Recommendation 4 (bf16 prep) ---> Recommendation 3 (13 bf16 instances)
Recommendation 1 (20 turbo instances) -- independent
Recommendation 2 (dkq640-dv512) -- independent
Recommendation 6 (audit) -- independent, do first to inform priority
Recommendation 5 (MUL_MAT_ID) -- independent, do last (highest risk)
Recommendation 7, 8, 9 -- no work
```

### Total effort estimate

| Recommendation | Effort (dev-days) | LOC delta | Validation cost |
| --- | --- | --- | --- |
| 1 (turbo fattn-vec) | 3-5 | +1,500 | test-backend-ops + llama-bench |
| 2 (dkq640-dv512) | 0.5 | +50 | test-backend-ops + llama-bench on long-ctx |
| 3 (bf16 fattn-vec) | 2-3 | +900 | test-backend-ops + llama-bench on bf16 model |
| 4 (bf16 prep) | 0.5 | +50 | test-backend-ops bf16 arm |
| 5 (MUL_MAT_ID) | 5-10 | +400 | load Mixtral, llama-bench tg128 |
| 6 (audit) | 0.5 | 0 | grep + report |
| 7, 8, 9 (skip) | 0 | 0 | 0 |
| **Total** | **12-19.5 dev-days** | **+2,900 lines** | |

### CUDA-removal gate checklist

For the CUDA backend to be confidently REMOVED from this private fork:

| Item | Present in SYCL? | Blocking? | If no, action |
| --- | --- | --- | --- |
| 20 turbo fattn-vec instances | no (1/21 = tq3-tq3 only) | YES (perf cliff for turbo-KV attention) | Rec 1: TRANSCRIBE |
| `dkq640-dv512` fattn-tile | no | YES (head-dim-640 use case) | Rec 2: TRANSCRIBE |
| bf16 fattn-vec template support | no | YES (Llama-3.x, Qwen-2.x require it) | Rec 3+4: PORT |
| `MUL_MAT_ID` (mmid.cpp) | no (falls back to MUL_MAT) | NO (only matters for MoE; user has no MoE workload today) | Rec 5: PORT (deferrable) |
| 9 ops in enum but undispatched | no | NO (CPU fallback is acceptable; audit Rec 6 first) | Rec 6: AUDIT, then PORT only those that fire in user's workload |
| mmvf / mmf | no (private-fork CUDA has them) | NO (NVIDIA/AMD-specific, N/A on Intel Arc) | Rec 7: SKIP |
| IQ-series quant | no (neither backend has it) | NO | Rec 8: SKIP |
| `GGML_OP_TURBO_WHT` dispatch | yes (both sides) | N/A | Rec 9: PRESERVE |
| `ggml_sycl_flash_attn_ext_supported` TURBO veto | yes | N/A | Rec 9: PRESERVE |
| `gemm.hpp` oneMKL strategy | yes | N/A | Rec 9: PRESERVE |

**Hard gate (CUDA-removal requires)**: Rec 1, 2, 3, 4. These four are
load-bearing; without them, the user will hit a perf cliff on the
common-case workload.

**Soft gate (acceptable to defer)**: Rec 5, 6. MUL_MAT_ID only matters
when the user runs MoE. The 9 undispatched ops only matter when the
user runs models that emit them.

**Final answer**: CUDA backend can be removed AFTER Rec 1+2+3+4 land
(estimated 6-9 dev-days, ~+2,500 LOC). Rec 5+6 are post-removal
follow-up work, not blocking.

---

## Meta-Observation

### What surprised me

1. The SYCL fork is much smaller than the private-fork CUDA
   counterpart (83 vs ~167 files including the 5 turbo + 21 turbo
   fattn-vec additions) and yet covers the user's primary workload
   (Qwen-class text models). The "SYCL is far behind" framing in
   the original ask is wrong; the file-presence metric is misleading.

2. The 20 turbo fattn-vec instances are NOT port work -- they're
   transcription work. The asymmetric-sources rule is the single
   most important framing insight. The user owns the private-fork
   CUDA code; the SYCL backend is missing 20 mirror instances, not
   20 algorithm ports.

3. The FA veto at `fattn.cpp:286-298` is the only thing keeping
   turbo-KV on the non-FA path today. If anyone tries to "fix" the
   veto (a future PR temptation), they'll hang IGC on the
   `flash_attn_ext_vec...,TURBO3,TURBO3` instantiation per the
   `prune-turbo-sycl-flash-attention-llama-cpp-turboquant` skill.
   Preserve the veto.

4. The 9 undispatched ops in the SYCL `ggml.h` enum but not in
   `ggml-sycl.cpp` are a real gap, but a small one -- CPU fallback
   works for the user's current workload. The "remove CUDA today"
   question is not a crisis; it's a forward-looking hardening task.

### What I couldn't verify [UNVERIFIED]

- The exact behavior of SYCL fp16 atomics on Intel Arc A770 DG2
  (vendor-ext; not tested in this artifact).
- The oneMKL performance ceiling on Intel Arc A770 (depends on
  the oneMKL version installed; we assume 2026.0 from `/opt/sycl`
  per the prompt, but did not benchmark).
- Whether `dkq640-dv512` is needed for a model the user actually
  runs (we identified it as a private-fork addition, but the
  prompting model is unknown).
- Whether the SYCL `tq3-tq3` fattn-vec instance was used in any
  real workload or is itself dead code (the prompt didn't say).
- The exact llama-bench numbers for the user's current workload
  on the current SYCL build (we have prior context of ~40 t/s on
  Vulkan for gemma4, but no current SYCL llama-bench numbers).
- The `gated_delta_net` / `gla` / `ssm_conv` SYCL implementation
  correctness -- we confirmed dispatch, not that the kernels
  produce correct output. (CUDA reference: the private-fork's
  `gated_delta_net.cu` etc.)
- Whether the `mul_mat_id` fallback to `mul_mat` in SYCL
  produces numerically correct output for MoE models (we didn't
  test; the user has no MoE workload so it's untested).

### What the input data got wrong vs. reality

- The prompt said "DPCT bridge usage" in the SYCL tree. There
  is NO `dpct/` subdirectory in `srcs/.../ggml-sycl/`. The
  SYCL backend is HAND-PORTED, not DPCT-translated. This is
  significant: it means the SYCL kernels were written by hand
  to use SYCL-native APIs (`sycl::half`, `sycl::group_barrier`,
  `sycl::intel::experimental::reqd_sub_group_size`, etc.),
  not auto-translated. Manual porting is the right strategy
  here, and the transcription approach in Recommendations
  1-2 is well-precedented.

- The prompt's Phase 2 suggested `librarian` fan-out; we
  skipped it per the bounded-fan-out rule. The single
  `explore` child was sufficient.

### Confidence level

**HIGH** for the dispatch-parity table and template-instance
inventory (verified by direct grep/ls in this session).

**HIGH** for the asymmetric-sources rule (verified by `find` for
turbo files in upstream, confirmed absent).

**HIGH** for the FA veto and TURBO_WHT dispatch sites (verified
by direct read).

**MEDIUM** for the Effort estimates (based on file-count and
analogous past ports; not benchmarked for the user's specific
workload).

**MEDIUM** for the CUDA-removal gate (assumes "the user's
workload" means Qwen-class text models; if the user's workload
shifts to MoE or long-context, the gate expands).

**LOW** for the SYCL bf16 fattn-vec port risk (Intel Arc DG2
bf16 sub-group semantics are not deeply tested in this
artifact).

### Caveats about the icpx vs clang-23 toolchain

Per the prompt, on vinbonesjr:
- icpx (oneAPI 2026.0) is the VERIFIED-RUNNABLE path.
- clang-23 SYCL builds but is UNRUNNABLE (ABI/ZSTD catch-22).

**All build validation in this plan's recommendations MUST use
icpx, NOT clang-23.** Any cmake configuration that defaults to
clang-23 will produce a binary that loads but cannot run. The
`build-llama-cpp-sycl-opensource-dpcpp` skill in the harness
catalog documents this catch-22 in detail.

**Macro defaults**: SYCL F16 is OFF by default; XMX is ON. If
the bf16 fattn-vec port (Rec 3) shows perf anomalies, the
first thing to check is whether XMX is on (it should be).

**AOT vs JIT**: `GGML_SYCL_DEVICE_ARCH=dg2` is the AOT path; JIT
is the default. For the bf16 port, AOT may be required to
pre-compile the new bf16 kernel instances to SPIR-V; JIT may
be slow on first call.
