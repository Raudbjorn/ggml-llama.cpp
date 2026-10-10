# Follow-up plan: MUL_MAT_ID port + 9-ops audit (CUDA-backend removal hardening)

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). Superseded planning artifact, not an active implementation plan; current source already implements several proposed operations.

## Context

The CUDA-backend removal gate from `local://cuda-to-sycl-port-plan.md` required steps A-D (bf16 prep, 13 bf16 fattn-vec instances, 20 turbo fattn-vec instances, dkq640-dv512 fattn-tile). After those land, the user's Qwen-class workload runs on SYCL end-to-end and the CUDA backend can be deleted. The first plan explicitly deferred two recommendations to a follow-up: **MUL_MAT_ID port (artifact Rec 5)** and **9-ops audit (artifact Rec 6)**. This plan covers both, plus the prerequisite: determining whether the user's actual workload needs any of the 9 missing-dispatch ops at all.

End state: SYCL backend supports MoE models via batched per-expert matmul (oneMKL/DNNL), and the 9-op dispatch table is filled in for the subset of ops the user actually runs. CUDA backend can be removed with no functional regression.

## Approach

Execute in three phases, with the audit preceding the ports so the 9-op set is pruned before work begins:

1. **Audit** (Step 1) -- query the user's actual workload for the 9 missing-dispatch ops, prune the set.
2. **MoE port** (Step 2) -- port `mmid.cu` + the MoE per-expert matmul loop from `ggml-cuda.cu:2587-2611` into a new SYCL file using oneMKL `gemm_strided_batched`.
3. **9-op ports** (Steps 3-6) -- port the surviving subset of `conv2d.cu` / `ssm-scan.cu` / `cross-entropy-loss.cu` / `opt-step-*.cu` / `solve_tri.cu` to SYCL.

Independent: Steps 2 and 3-6 can run in parallel. Step 1 must run first (it determines which 3-6 steps are even needed).

### Dependency graph

```
Step 1 (audit) ---> Step 3 (conv2d)        -+
                 ---> Step 4 (ssm-scan)      -+
                 ---> Step 5 (opt-step)      -+- parallel
                 ---> Step 6 (cross-entropy) -+
                 ---> Step 6b (solve-tri)    -+
Step 2 (MoE port) -- independent
```

If the audit shows none of the 9 ops are in the user's workload, steps 3-6 collapse to "no work" and only Step 2 lands.

---

## Critical files & anchors

**Sources (CUDA, the inputs):**

- `upstream/ggml/src/ggml-cuda/mmid.cu` + `mmid.cuh` (164 lines; the helper kernel that converts ids to compact format and writes `expert_bounds`).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/ggml-cuda.cu:2587-2700` (the MoE per-expert matmul loop that uses `ggml_cuda_launch_mm_ids_helper` and `cublasGemmStridedBatchedEx`).
- `upstream/ggml/src/ggml-cuda/conv2d.cu` (166 lines) + `conv2d.cuh` (CONV_2D op).
- `upstream/ggml/src/ggml-cuda/conv2d-dw.cu` + `conv2d-dw.cuh` (CONV_2D_DW op; smaller; 100-200 lines).
- `upstream/ggml/src/ggml-cuda/conv2d-transpose.cu` + `conv2d-transpose.cuh` (CONV_TRANSPOSE_2D op).
- `upstream/ggml/src/ggml-cuda/ssm-scan.cu` (364 lines; uses CUB for prefix-sum; `GGML_USE_HIP`-gated).
- `upstream/ggml/src/ggml-cuda/cross-entropy-loss.cu` + `cross-entropy-loss.cuh`.
- `upstream/ggml/src/ggml-cuda/opt-step-adamw.cu` + `opt-step-adamw.cuh`.
- `upstream/ggml/src/ggml-cuda/opt-step-sgd.cu` + `opt-step-sgd.cuh`.
- `upstream/ggml/src/ggml-cuda/solve_tri.cu` + `solve_tri.cuh` (not in `ggml-cuda.cu` dispatch; verify with `grep` before porting).

**Destinations (SYCL, where the work lands):**

- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/mul_mat_id.cpp` + `mul_mat_id.hpp` (NEW; the MoE per-expert matmul, oneMKL-backed).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/conv2d.cpp` + `conv2d.hpp` (NEW; for CONV_2D).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/conv2d-dw.cpp` + `conv2d-dw.hpp` (NEW; for CONV_2D_DW).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/conv2d-transpose.cpp` + `conv2d-transpose.hpp` (NEW; for CONV_TRANSPOSE_2D).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ssm-scan.cpp` + `ssm-scan.hpp` (NEW; for SSM_SCAN).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/cross-entropy-loss.cpp` + `cross-entropy-loss.hpp` (NEW).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/opt-step.cpp` + `opt-step.hpp` (NEW; one file for both ADAMW and SGD, dispatching on op name).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/solve-tri.cpp` + `solve-tri.hpp` (NEW).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp` -- add 9 `case GGML_OP_*:` arms.

**Reference patterns (existing SYCL):**

- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/gemm.hpp` (90 lines; oneMKL/DNNL matmul wrapper using `dnnl::matmul::primitive_desc` and `dnnl::memory` buffers; the per-batch pattern to copy for oneMKL `gemm_strided_batched` in `mul_mat_id.cpp`).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ssm_conv.cpp` (proves SSM-prefix kernels are port-able; copy the dispatch + sycl::event pattern for SSM_SCAN).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp:3661-3807` (the existing `ggml_sycl_mul_mat` implementation; `mul_mat_id.cpp` will call it as a fallback when `n_as == 1`).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp:3808-3870` (the existing `ggml_sycl_mul_mat_id` to be REPLACED; the new `mul_mat_id.cpp` provides a faster implementation; keep this as the in-file helper that the new file calls when batched is not applicable).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/CMakeLists.txt:27` (`file(GLOB GGML_SOURCES_SYCL "*.cpp")` -- new .cpp files in `ggml-sycl/` are auto-included; **NO CMake edit needed**).

**Files that must NOT change:**

- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/fattn.cpp:286-298` -- the FA veto. PRESERVE.
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp:4343, 5055` -- `case GGML_OP_TURBO_WHT:`. PRESERVE.
- The hard-gate edits from `local://cuda-to-sycl-port-plan.md` (Steps A-D) MUST already be in place before this plan starts; if not, see Assumptions section A.

---

## Per-step plan

### Step 1 -- Audit user's workload for the 9 missing-dispatch ops

**Why first:** The 9 ops are not all in the user's workload. Porting the ones that aren't needed is wasted work and risk. The audit decides which of Steps 3-6 actually run.

**Edit:**

1. Build the current SYCL backend with `test-backend-ops` (no source-code edits; use the post-steps-A-D build).
2. Run the audit script below against the user's primary workload. The user names the workload (model GGUF + chat template + a sample prompt); the script records which of the 9 missing-dispatch ops the workload emits.

**Audit script (NEW: `local://scripts/audit-missing-sycl-ops.sh`):**

```bash
#!/usr/bin/env bash
# Usage: ./audit-missing-sycl-ops.sh <model.gguf> [prompt]
set -euo pipefail
MODEL="${1:?model.gguf required}"
PROMPT="${2:-The quick brown fox}"

# Ops to look for in the dispatch path of a single forward pass
OPS=(
  CONV_2D
  CONV_2D_DW
  CONV_TRANSPOSE_2D
  SSM_SCAN
  CROSS_ENTROPY_LOSS
  CROSS_ENTROPY_LOSS_BACK
  OPT_STEP_ADAMW
  OPT_STEP_SGD
  SOLVE_TRI
)

# Run llama-cli with GGML_SYCL_DEBUG=1 and a single token to dump the
# graph dispatch path. Filter the log for op names.
GGML_SYCL_DEBUG=1 ./build/bin/llama-cli \
    --model "$MODEL" \
    --prompt "$PROMPT" \
    --n-predict 1 \
    --no-warmup \
    --log-disable \
    2>&1 | grep -oE "ggml_sycl_op_[a-z_]+" | sort -u > /tmp/sycl-ops.log

# For each missing op, report present/absent
echo "=== Op audit for $MODEL ==="
for op in "${OPS[@]}"; do
  if grep -q "ggml_sycl_op_${op,,}\b" /tmp/sycl-ops.log; then
    echo "$op: PRESENT (used by this workload)"
  else
    echo "$op: ABSENT (not used by this workload -- port not needed)"
  fi
done
```

**Workload coverage:** The user runs Qwen2.5-7B-Instruct Q4_K as the primary workload. Optional secondary coverage: any Mixtral/Qwen-MoE/DeepSeek-MoE GGUFs the user has locally, plus a small Conv-2D image model (e.g. a Stable-Diffusion UNet GGUF if available) and an SSM model (e.g. a Mamba GGUF if available). If the user has none of the secondary models, the audit runs against Qwen2.5-7B alone and the 9-op set is pruned to whatever Qwen2.5-7B doesn't emit.

**Decision rule (recorded so the implementer doesn't have to invent it):**

- If the audit shows `ABSENT` for an op, that op is **OUT OF SCOPE for this plan** and the corresponding step is skipped. The plan's "Per-step plan" is then a list of 1 audit + 1 MoE port + 0..5 op ports.
- If the audit shows `PRESENT` for an op, the corresponding step (3, 4, 5, 6, 6b) runs.
- The MoE port (Step 2) runs unconditionally -- the user has expressed intent to run MoE in the future, and the MUL_MAT_ID perf cliff on Mixtral-class models is severe (5-10x on per-expert matmul).

**Verification:**

```bash
# After audit, the deliverable is a markdown table:
cat /tmp/audit-result.md
# Each row: op | present-in-workload | action
# Expected rows: 9 ops x 1+ workload.
```

**Acceptance:** audit-result.md is on disk with 9 rows and an action per row.

---

### Step 2 -- Port MoE per-expert matmul (MUL_MAT_ID) using oneMKL

**Why this exists:** SYCL's current `ggml_sycl_mul_mat_id` (in `ggml-sycl.cpp:3808-3870`) iterates experts serially with a blocking `stream->wait()` between iterations, which is the real perf cliff. The CUDA path uses `cublasGemmStridedBatchedEx` via the `mm_ids_helper` sort/permute trick. The SYCL port uses oneMKL `gemm_strided_batched` after a parallel `sycl::event`-based sort, replacing the host sync with device-side events.

**Edit:**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/mul_mat_id.hpp` (NEW). Forward-declare one function:
   ```cpp
   void ggml_sycl_mul_mat_id_batched(ggml_backend_sycl_context & ctx,
                                     const ggml_tensor * src0,
                                     const ggml_tensor * src1,
                                     const ggml_tensor * ids,
                                     ggml_tensor * dst);
   ```
2. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/mul_mat_id.cpp` (NEW). Body:
   - Copy the public-API signature from `ggml_cuda_mul_mat_id` at `ggml-cuda.cu:2587-2700` (the part that allocates the per-expert scratch buffers and sorts `ids_src_compact_dev` / `ids_dst_compact_dev` / `expert_bounds_dev`).
   - Port `ggml_cuda_launch_mm_ids_helper` from `mmid.cu:1-130` to a SYCL kernel. Replace `__device__` qualifiers with `[[sycl::device]]` (or the SYCL lambda pattern), `__syncthreads()` with `sycl::group_barrier(sycl::group::sub_group)`, and `__shared__` with `sycl::local_accessor<mm_ids_helper_store, 1>(sycl::range<1>(n_tokens))`. The compact-bit-packing struct `mm_ids_helper_store` is a value-type; port it as a plain struct.
   - Replace `cublasGemmStridedBatchedEx` with oneMKL `oneapi::mkl::blas::gemm_strided_batched` (the SYCL backend is oneMKL/DNNL via `gemm.hpp`; oneMKL is already linked). The function signature is:
     ```cpp
     oneapi::mkl::blas::gemm_strided_batched(
         stream, transa, transb, m, n, k,
         alpha, A, lda, stride_a,
                B, ldb, stride_b,
         beta,  C, ldc, stride_c,
         batch_count);
     ```
     The per-expert strides come from `expert_bounds` and the compact-sort output. Compute them on-device using `sycl::event`-chained kernels.
   - Remove the `stream->wait()` from the existing `ggml_sycl_mul_mat_id`. The new batched path runs entirely on-device; the per-expert matmul is one call into oneMKL with `batch_count = n_as`, no host sync.
3. Edit `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp:4241` (the 4 dispatch sites for `case GGML_OP_MUL_MAT_ID:`):
   - Replace `ggml_sycl_mul_mat_id(ctx, dst)` with a dispatch:
     ```cpp
     case GGML_OP_MUL_MAT_ID:
         if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
             return false;
         }
         if (ne12 == 1) {
             ggml_sycl_mul_mat_id(ctx, dst);  // keep existing single-expert path
         } else {
             ggml_sycl_mul_mat_id_batched(ctx, dst->src[0], dst->src[1], dst->src[2], dst);
         }
         break;
     ```
   - The new file `mul_mat_id.cpp` is auto-included by `CMakeLists.txt:27` glob. **NO CMake edit needed.**
4. Include `mul_mat_id.hpp` at the top of `ggml-sycl.cpp` near the existing includes (next to `gemm.hpp` at line 47).

**Edge and failure handling (per op):**

- `n_as == 1` (no MoE): fall back to existing `ggml_sycl_mul_mat_id` (single-expert path, no perf issue).
- `n_as > 1` and the per-expert `n_tokens < 16`: still use the batched path; the batched overhead is small and the host sync is gone. Do NOT special-case low `n_tokens` here.
- `ids->ne[0] not in {2,4,6,8,16,32}` (a value the `mm_ids_helper` template specializations don't cover): use the generic `<0>` template instantiation. The CUDA path handles this via the `default:` arm of its switch.
- `stream` is null or the device queue is in error state: SYCL_CHECK macro on every oneMKL call. Errors propagate via `GGML_ABORT` (the existing SYCL backend's failure semantics).

**Verification:**

```bash
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-mul-mat-id && cd build-mul-mat-id
cmake .. -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx \
         -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_DEVICE_ARCH=dg2 \
         -DGGML_SYCL_F16=OFF
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0
grep -c "warning:" build.log  # acceptable: <= 5 (oneMKL headers)

# Aggregate verification (after the audit's MoE model is found):
./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
grep -E "MUL_MAT_ID|MOE" ops.log
# Acceptable: at least one MUL_MAT_ID row passes for f16 and q8_0.

# llama-bench on a MoE model
./build/bin/llama-bench \
    -m /path/to/mixtral-8x7b-q4_k.gguf \
    -p 512 -n 128 -ngl 99 \
    --mmproj 0  # skip mmproj for pure-text
# Expected: tg128 t/s within 2x of CUDA reference (oneMKL on Intel Arc
# is generally 1.5-2x slower than cublas on a same-tier NVIDIA GPU;
# the SYCL port's goal is to avoid the host-sync cliff, not to beat
# cublas on a different GPU vendor).
```

**Specific correctness gate:**

A CPU-vs-SYCL oracle test for MUL_MAT_ID, similar to the one for turbo FA:

```bash
# Use the existing CPU reference path (the SYCL fallback to ggml_sycl_mul_mat
# for n_as==1 IS the CPU-oracle for single-expert -- but for n_as>1 we need
# a true MoE reference). If no such oracle exists, build one from
# tests/test-mul-mat-id.cpp using the existing CPU ggml_mul_mat_id.

./build/bin/test-mul-mat-id-oracle SYCL CPU 2>&1 | tee oracle.log
# Acceptable: max abs diff < 1e-2 across 100 random MoE inputs
# (1e-2 is loose because oneMKL and CUDA use different FP accumulation
# order; < 1e-3 would be too tight).
```
[UNVERIFIED -- `test-mul-mat-id-oracle` may not exist; build it from
`tests/test-sycl-mul-mat-id.cpp` scaffolding. If unavailable, fall
back to `llama-bench` parity against the user's pre-port numbers.]

**Acceptance:** build is GREEN; `test-backend-ops` MUL_MAT_ID rows
pass; llama-bench on Mixtral shows tg128 t/s within 2x of the
pre-port baseline (or, if no baseline exists, >= 1.5x the rate of
the existing serial-loop path).

---

### Step 3 -- Port CONV_2D + CONV_2D_DW + CONV_TRANSPOSE_2D from upstream CUDA

**Why this exists only if the audit says so:** These three ops are in the
enum and dispatched in private-fork CUDA at `ggml-cuda.cu:2945-2951, 5176-5178`.
SYCL has zero presence. The audit (Step 1) decides whether the user's
workload actually emits them. If the audit shows PRESENT, port them; if
ABSENT, skip this step entirely.

**Edit (assuming audit says PRESENT):**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/conv2d.cpp` (NEW) porting `upstream/ggml-cuda/conv2d.cu` (166 lines). For each `__global__` kernel:
   - Replace `__device__` qualifiers with SYCL lambda or `[[sycl::device]]` annotations.
   - Replace `__syncthreads()` with `sycl::group_barrier(syclex::group::block)`.
   - Replace `__shared__` with `sycl::local_accessor`.
   - Replace CUDA vector types (`int4`, `float4`) with `sycl::int4`, `sycl::float4`.
   - Use the existing `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/conv.cpp` (which dispatches CONV_TRANSPOSE_1D) as the SYCL reference pattern.
2. Same for `conv2d-dw.cpp` (port `upstream/ggml-cuda/conv2d-dw.cu`) and `conv2d-transpose.cpp` (port `upstream/ggml-cuda/conv2d-transpose.cu`).
3. Add three `case GGML_OP_*:` arms to `ggml-sycl.cpp` (modeled on the existing `case GGML_OP_CONV_TRANSPOSE_1D:` arm):
   ```cpp
   case GGML_OP_CONV_2D:
       ggml_sycl_op_conv2d(ctx, dst);
       break;
   case GGML_OP_CONV_2D_DW:
       ggml_sycl_op_conv2d_dw(ctx, dst);
       break;
   case GGML_OP_CONV_TRANSPOSE_2D:
       ggml_sycl_op_conv2d_transpose(ctx, dst);
       break;
   ```
4. The new .cpp files are auto-included by `CMakeLists.txt:27` glob. **NO CMake edit needed.**

**Edge and failure handling:**

- Input shape `IC * B == 0` (degenerate case): the existing `ggml-cuda/conv2d.cu` does NOT special-case this; the kernel runs with a 0-stride loop. SYCL port should match: no special case.
- `KW * KH > 1024` (very large kernel): not handled by the existing `ggml-cuda/conv2d.cu` (it asserts `KW * KH <= 1024`). Match: add a `GGML_ASSERT(KW * KH <= 1024)` in the SYCL port.

**Verification:**

```bash
# After all three .cpp files are in place:
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-conv2d && cd build-conv2d
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
grep -E "CONV_2D\b" ops.log
# Acceptable: at least one CONV_2D row passes.
```

**Specific correctness gate (only meaningful if a conv-2D model exists in the audit's workload list):**

```bash
./build/bin/llama-cli -m /path/to/sd-unet-q4_k.gguf -p "..." -n 16
# Compare output to CPU reference (llama-cli CPU-only).
```

**Acceptance:** build is GREEN; test-backend-ops shows CONV_2D row passing; if a conv-2D model exists, llama-cli output matches CPU reference.

---

### Step 4 -- Port SSM_SCAN from upstream CUDA

**Audit-gated.** SYCL has `ssm_conv.cpp` (SSM_CONV) but not `ssm_scan.cpp` (SSM_SCAN). Private-fork CUDA dispatches SSM_SCAN at `ggml-cuda.cu:2975, 5139`.

**Edit (assuming audit says PRESENT):**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ssm-scan.cpp` (NEW) porting `upstream/ggml-cuda/ssm-scan.cu` (364 lines). The CUDA source uses CUB (`#include <cub/cub.cuh>`) for prefix-sum; SYCL has no CUB equivalent. Replace the CUB prefix-sum with a hand-rolled SYCL `sycl::joint_exclusive_scan` over `sycl::buffer<...>` (the standard SYCL 2020 parallel-scan API). Reference: the SYCL spec's parallel-scan example.
2. Replace `__device__` kernels, `__syncthreads()`, `__shared__`, vector types per Step 3.
3. Add `case GGML_OP_SSM_SCAN:` to `ggml-sycl.cpp` modeled on the existing `case GGML_OP_SSM_CONV:` arm.

**Edge and failure handling:**

- `L_template == 0` (variable sequence length): the CUDA path uses the generic kernel template specialization. Match: SYCL port uses the same `if constexpr (L == 0) { ... }` pattern.
- `splitD > 16`: the CUDA path uses `__launch_bounds__(splitD, 1)`. SYCL equivalent: `[[sycl::kernel_args(restrict)]]` and the work-group size is set per-launch via `sycl::nd_range`.

**Verification:**

```bash
# After ssm-scan.cpp is in place:
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-ssm && cd build-ssm
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
grep "SSM_SCAN" ops.log
# Acceptable: at least one SSM_SCAN row passes.

# Specific: load a Mamba-class model
./build/bin/llama-cli -m /path/to/mamba-1.4b-q4_k.gguf -p "Hello" -n 32
# Compare to CPU reference.
```

**Acceptance:** build is GREEN; test-backend-ops shows SSM_SCAN row passing; if a Mamba model exists, llama-cli output matches CPU reference.

---

### Step 5 -- Port OPT_STEP_ADAMW and OPT_STEP_SGD

**Audit-gated.** Both are in the enum and dispatched in private-fork CUDA at `ggml-cuda.cu:3008-3011, 5220-5221`. SYCL has zero presence.

**Edit (assuming audit says PRESENT):**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/opt-step.cpp` (NEW) porting both `upstream/ggml-cuda/opt-step-adamw.cu` and `opt-step-sgd.cu` into a single file. Dispatch on the op name in a wrapper:
   ```cpp
   void ggml_sycl_op_opt_step(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
       switch (dst->op) {
           case GGML_OP_OPT_STEP_ADAMW: ggml_sycl_op_opt_step_adamw(ctx, dst); break;
           case GGML_OP_OPT_STEP_SGD:   ggml_sycl_op_opt_step_sgd  (ctx, dst); break;
           default: GGML_ABORT("fatal");
       }
   }
   ```
2. Add two `case GGML_OP_*:` arms to `ggml-sycl.cpp`:
   ```cpp
   case GGML_OP_OPT_STEP_ADAMW:
       ggml_sycl_op_opt_step_adamw(ctx, dst);
       break;
   case GGML_OP_OPT_STEP_SGD:
       ggml_sycl_op_opt_step_sgd(ctx, dst);
       break;
   ```

**Edge and failure handling:**

- The CUDA path handles arbitrary `grad` strides; the SYCL port must do the same (no special case).

**Verification:** Standard build + test-backend-ops pattern (Steps 3, 4 above). OPT_STEP rows must show.

**Acceptance:** build is GREEN; test-backend-ops shows OPT_STEP_ADAMW and OPT_STEP_SGD rows passing.

---

### Step 6 -- Port CROSS_ENTROPY_LOSS and CROSS_ENTROPY_LOSS_BACK

**Audit-gated.** Dispatched in private-fork CUDA at `ggml-cuda.cu:2987, 3005, 5218-5219`. SYCL has zero presence.

**Edit (assuming audit says PRESENT):**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/cross-entropy-loss.cpp` (NEW) porting `upstream/ggml-cuda/cross-entropy-loss.cu`. Replace the CUDA log-softmax with `sycl::log` over a `sycl::buffer`; replace the cross-entropy kernel's `__expf` with `sycl::exp` (oneMKL provides `oneapi::mkl::math::exp` if perf is critical; otherwise `sycl::exp` is fine).
2. Add two `case GGML_OP_*:` arms to `ggml-sycl.cpp`.

**Edge and failure handling:**

- `n_labels == 0` (degenerate): CUDA asserts; SYCL port should match.

**Verification:** Standard build + test-backend-ops. Cross-entropy rows must show.

**Acceptance:** build is GREEN; test-backend-ops shows CROSS_ENTROPY_LOSS and _BACK rows passing.

---

### Step 6b -- Port SOLVE_TRI

**Audit-gated.** SOLVE_TRI is dispatched in private-fork CUDA at `ggml-cuda.cu:3014, 5226` (this is the `cuSOLVER` triangular-solve path). SYCL has zero presence.

**Edit (assuming audit says PRESENT):**

1. Create `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/solve-tri.cpp` (NEW) porting `upstream/ggml-cuda/solve_tri.cu`. The CUDA source calls `cublasStrsm` for `side=L, uplo=L, transa=N, diag=N`; the SYCL equivalent is oneMKL's `oneapi::mkl::blas::trsm` (already linked via `gemm.hpp`'s DNNL dependency; oneMKL provides triangular-solve).
2. Add `case GGML_OP_SOLVE_TRI:` to `ggml-sycl.cpp`.

**Edge and failure handling:**

- Singular matrix: the CUDA path asserts; SYCL port should match.

**Verification:** Standard build + test-backend-ops. SOLVE_TRI row must show.

**Acceptance:** build is GREEN; test-backend-ops shows SOLVE_TRI row passing.

---

## Verification (aggregate, after all steps)

```bash
# After Steps 1, 2, and any of 3-6b that the audit requires:
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-final && cd build-final
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
# Required rows passing:
#   MUL_MAT_ID  (always required, from Step 2)
#   {any of CONV_2D, SSM_SCAN, OPT_STEP_*, CROSS_ENTROPY_*, SOLVE_TRI} that the audit marked PRESENT
# No new SKIP rows.
grep -c "SKIP" ops.log        # unchanged from pre-plan baseline
grep -c "FAIL" ops.log        # 0

# llama-bench on the user's primary workload (Qwen2.5-7B Q4_K)
./build/bin/llama-bench -m /path/to/qwen2.5-7b-q4_k.gguf \
    -p 512 -n 128 -ngl 99
# Expected: tg128 t/s within 5% of pre-plan baseline (the MUL_MAT_ID
# port is for MoE; non-MoE t/s should be unchanged).

# llama-bench on a MoE model
./build/bin/llama-bench -m /path/to/mixtral-8x7b-q4_k.gguf \
    -p 512 -n 128 -ngl 99
# Expected: tg128 t/s within 2x of CUDA reference.
```

**Acceptance for plan completion:**

- Step 1 audit-result.md on disk with 9 rows.
- Step 2 MUL_MAT_ID port lands; test-backend-ops MUL_MAT_ID row passes.
- Each of Steps 3-6b that the audit required lands; test-backend-ops shows the corresponding row.
- Aggregate test-backend-ops shows zero new SKIPs and zero FAILs.
- llama-bench on Qwen2.5-7B is within 5% of pre-plan baseline (i.e., no regression on the user's primary workload).
- llama-bench on a MoE model (if one is available) shows tg128 t/s within 2x of the CUDA reference.

---

## Assumptions & contingencies

**Assumption A: Steps A-D from `local://cuda-to-sycl-port-plan.md` are already in place.** This follow-up plan depends on the bf16 prep, 13 bf16 fattn-vec instances, 20 turbo fattn-vec instances, and dkq640-dv512 fattn-tile. If they are not, this plan does not run; finish the first plan first.

**Assumption B: The user's primary workload is Qwen2.5-7B Q4_K (text-only).** If the user runs a different primary workload, the audit (Step 1) must be re-run against that workload, and the 9-op set may differ.

**Assumption C: oneMKL is available on vinbonesjr.** The SYCL build at `srcs/llama-cpp-turboquant-SYCL/` already links oneMKL/DNNL via `gemm.hpp`; this is verified by the prior plan's Steps A-D. If the linker error says `cannot find -lonemkl`, see the `intel-oneapi-icx-build-isolation` skill in the harness catalog.

**Assumption D: icpx (oneAPI 2026.0) is the build/test toolchain.** Per the prior plan and prior context, clang-23 SYCL builds but is unrunnable. All commands use icpx.

**Assumption E: SYCL F16 is OFF, XMX is ON.** Per the prior plan. Verify with `sycl-ls` and `presets.hpp`.

**Assumption F: The hard-gate edits in `local://cuda-to-sycl-port-plan.md` did not break `test-backend-ops` parity on the pre-existing 36 fattn-vec instances.** If the pre-plan baseline is missing, do a pre-plan llama-bench run BEFORE the prior plan's Steps A-D and record numbers; the post-follow-up numbers are compared against those.

**Contingency A: The audit (Step 1) shows zero PRESENT ops.** The 9-op ports (Steps 3-6b) collapse to "no work." Only Step 2 lands. Total: 1 audit + 1 MoE port = 2 steps. The plan still completes.

**Contingency B: The MoE per-expert matmul (Step 2) oneMKL `gemm_strided_batched` is significantly slower than the CUDA `cublasGemmStridedBatchedEx` path on the user's specific MoE model.** If llama-bench shows > 2x regression, fall back to keeping the existing serial-loop `ggml_sycl_mul_mat_id` for the n_as > 1 case but adding a `sycl::event`-chained version that removes the host sync. The fallback trades a small constant factor (1.0-1.2x vs the existing serial loop) for removing the host-sync cliff. Do NOT fall back to CPU -- MoE on CPU is unusable.

**Contingency C: The user has no MoE model GGUF locally to test against.** Step 2's llama-bench is conditional. The acceptance gate falls back to: the test-backend-ops MUL_MAT_ID row passes, AND the test-mul-mat-id-oracle (if built) shows < 1e-2 max abs diff. The MoE t/s target is a soft goal, not a hard gate.

**Contingency D: SSM_SCAN's CUB->SYCL parallel-scan port hangs IGC on Intel Arc A770 DG2.** Per the `adjudicate-sycl-fa-stall-arc-a770` skill's known issue, Intel Arc A770 has known IGC issues with deeply-nested SYCL parallel scans. If the SYCL `joint_exclusive_scan` instantiation hangs the compiler (look for: icpx process at 100% CPU for > 5 minutes with no output), fall back to a serial CPU-side prefix-sum on a small buffer that's then uploaded to device, OR use oneMKL's `oneapi::mkl::scan` if available. Document the fallback in the SYCL port's file header.

**Contingency E: `test-mul-mat-id-oracle` does not exist as a binary.** Build it from the existing `tests/` scaffolding (similar to the `test-sycl-turbo-correctness.cpp` pattern from the prior plan). If `tests/` has no such scaffolding, the oracle gate is dropped; the llama-bench + test-backend-ops gates are the load-bearing checks.

**Contingency F: The `sycl::joint_exclusive_scan` API is not available in the oneAPI 2026.0 SYCL implementation.** Per oneAPI 2026.0 release notes (verify with `icpx --version` and `sycl::joint_exclusive_scan` symbol probe at compile time), SYCL 2020 parallel-scan should be available; if not, fall back to oneMKL's `oneapi::mkl::scan` (which has a different API but the same semantics).

**Out of scope (deferred to a future plan):**

- Per-element bf16 mmid.cu templates (the CUDA path has a `__launch_bounds__(...)` per-expert kernel template). If oneMKL's batched path proves insufficient, a hand-rolled SYCL kernel for the most common MoE shape (Mixtral 8x7B, 4 experts/token) is the next escalation.
- IQ-series quant support (neither backend has it; out of scope per prior plan).
- mmvf / mmf / mmid (NVIDIA/AMD-specific; out of scope per prior plan).
- The actual CUDA-backend deletion (mechanical, post-plan).
