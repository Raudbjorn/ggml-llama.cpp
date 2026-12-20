# Implementation plan: CUDA->SYCL port for CUDA-backend removal

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). Superseded planning artifact, not an active implementation plan; current source already implements several proposed operations.

## Context

The user (Raudbjorn/ggml-llama.cpp fork, branch `llama-cpp-turboquant-SYCL`,
on vinbonesjr / Intel Arc A770 DG2) wants to **remove the CUDA backend**
from this private fork. The literal ask: identify which CUDA-side features
must be brought into SYCL first, so that the deletion doesn't break the
user's current workload.

**The committed answer is in `local://cuda-to-sycl-port.md` (Phase 5
recommendations 1-9).** This plan operationalizes those recommendations
as concrete edits with per-step verification.

**End state:** SYCL backend covers the user's current Qwen-class text
workload end-to-end (no CUDA fallback, no CPU fallback for hot-path ops).
CUDA backend can then be deleted from the fork tree (and the
`ggml-cuda/` build target removed from CMakeLists).

**Source-tagging rule (from artifact, applied throughout):**
- `source = upstream CUDA` -> port the algorithm into SYCL
- `source = private-fork CUDA` -> TRANSCRIBE (file-level copy with
  SYCL adaptations), do NOT redesign
- `source = none (SYCL-only)` -> already SYCL-native; nothing to do

## Approach

The 4 hard-gate recommendations from the artifact (Rec 1, 2, 3, 4) are
executed in this order:

| Step | Recommendation | Type | Effort | Blocking? |
| --- | --- | --- | --- | --- |
| A | Rec 4: bf16 dtype arms in `fattn-vec.cpp` | Prep | 0.5 dev-day | prereq for B |
| B | Rec 3: 13 bf16 fattn-vec instances | Port (upstream CUDA) | 2-3 dev-days | YES |
| C | Rec 1: 20 turbo fattn-vec instances | Transcribe (private-fork CUDA) | 3-5 dev-days | YES |
| D | Rec 2: `dkq640-dv512` fattn-tile | Transcribe (private-fork CUDA) | 0.5 dev-day | YES |

After steps A-D land: the SYCL backend covers the user's current
workload. CUDA backend can be removed.

Soft-gate follow-ups (Rec 5: MUL_MAT_ID, Rec 6: 9-ops audit) are
**deferred to a follow-up plan** -- they are not blocking for the
user's current Qwen-class workload. They are listed in
"Assumptions & contingencies" below for completeness.

### Dependency graph

```
Step A (Rec 4) ---> Step B (Rec 3)
Step C (Rec 1) -- independent
Step D (Rec 2) -- independent
```

Steps C and D can run in parallel with A->B. Total wall-clock for
A-D: ~6-9 dev-days (if A, B, C, D run sequentially) or ~3-5 dev-days
(if C, D, A->B are parallelized across two engineers).

---

## Critical files & anchors

**Sources (CUDA, the inputs):**
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-vec-instance-{bf16-{bf16,f16,q4_0,q4_1,q5_0,q5_1,q8_0},f16-bf16,q4_0-bf16,q4_1-bf16,q5_0-bf16,q5_1-bf16,q8_0-bf16}.cu` (13 files, upstream-CUDA, Rec 3)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-vec-instance-{f16-{turbo2_0,turbo3_0,turbo4_0},q8_0-{turbo2_0,turbo3_0,turbo4_0},turbo2_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0},turbo3_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0},turbo4_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0}}.cu` (20 files, private-fork CUDA, Rec 1)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq640-dv512.cu` (1 file, private-fork CUDA, Rec 2)

**Destinations (SYCL, where the work lands):**
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/fattn-vec.cpp` -- template, gets `case GGML_TYPE_BF16` arms (Rec 4)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/fattn-tile.cpp` -- template, gets `DKQ=640, DV=512` instantiation (Rec 2)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/` -- 33 new instance files go here

**Reference patterns (existing SYCL, do not modify):**
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-vec-instance-tq3-tq3.cpp` -- proof-of-pattern for turbo transcription (Rec 1)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-vec-instance-f16-f16.cpp` -- proof-of-pattern for type-product porting (Rec 3)
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-tile-instance-dkq576-dv512.cpp` -- closest existing DKQ neighbor for Rec 2

**Files that must NOT change:**
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/fattn.cpp:286-298` -- the FA veto. **PRESERVE** (artifact Rec 9, finding 9).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/gemm.hpp` -- oneMKL strategy. **PRESERVE** (artifact Rec 9, finding 10).
- `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/ggml-sycl.cpp:4343, 5055` -- `case GGML_OP_TURBO_WHT:` dispatch (the TURBO_WHT graph op is dispatched on both sides; do not remove or refactor). **PRESERVE** (artifact Rec 9, finding 8).
---

## Per-step plan

### Step A -- Add bf16 dtype arms to SYCL `fattn-vec.cpp` template (artifact Rec 4)

**Why first:** Prerequisite for Step B. The 13 bf16 instance files
include the bf16 dtype in their type-product (e.g. `bf16-bf16`,
`f16-bf16`). If `fattn-vec.cpp` doesn't have a `case GGML_TYPE_BF16`
arm in the per-element dtype dispatch, the instance won't compile
or will fall back to FP32 (perf collapse).

**Edit:**

1. Open `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/fattn-vec.cpp`
2. Locate the per-element dtype `switch` statement (the one that
   dispatches `vec_dot`, `to_fp32`, and `from_fp32` based on
   `GGML_TYPE_*`).
3. Add `case GGML_TYPE_BF16` arms modeled on the existing
   `case GGML_TYPE_F16` arms. Conversion helpers
   (`ggml_bf16_to_fp32`, `ggml_fp32_to_bf16`) are already
   in `ggml-cpu.h` and accessible to SYCL.
4. Compile only: don't add new instances yet. The new arms are
   unused until Step B's instances are added.

**Verification (specific, not "build clean"):**
```bash
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-step-a && cd build-step-a
cmake .. -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx \
         -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_DEVICE_ARCH=dg2 \
         -DGGML_SYCL_F16=OFF
make -j$(nproc) 2>&1 | tee build.log
# Acceptable: zero errors, zero new warnings vs. pre-step-A build
grep -c "warning:" build.log    # should match pre-step-A count
grep -c "error:" build.log      # MUST be 0
```
Additionally verify the bf16 arm is in the symbol table:
```bash
nm build/bin/libggml.so | grep -i "fattn.*bf16" | head -3
# Acceptable: at least one symbol referencing the new bf16 dispatch
```

**Acceptance:** build is GREEN with the new arms. No new warnings.

---

### Step B -- Port 13 bf16 fattn-vec instances from upstream CUDA to SYCL (artifact Rec 3)

**Why after A:** the instances need the bf16 dtype arms in the template.

**Edit (per instance, 13 files):**

For each file in the source list
(`srcs/.../ggml-cuda/template-instances/fattn-vec-instance-{bf16-{bf16,f16,q4_0,q4_1,q5_0,q5_1,q8_0},f16-bf16,q4_0-bf16,q4_1-bf16,q5_0-bf16,q5_1-bf16,q8_0-bf16}.cu`):

1. Copy the file:
   ```bash
   cp srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-vec-instance-X-Y.cu \
      srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-vec-instance-X-Y.cpp
   ```
2. Adapt the file:
   - Change `.cu` extension to `.cpp` (already done in step 1).
   - Replace `__device__` qualifiers with SYCL kernel attributes
     (or use the existing `sycl::kernel` lambda pattern from
     `fattn-vec-instance-f16-f16.cpp`).
   - Replace `__syncthreads()` with `sycl::group_barrier()`.
   - Replace `__shared__` with SYCL `sycl::local_accessor`.
   - Replace CUDA vector types (`float4`, `__half2`) with
     `sycl::float4`, `sycl::half2`.
   - Use the existing `fattn-vec-instance-f16-f16.cpp` as the
     reference pattern for the f16->bf16 transition (same structure,
     different dtype).
3. The `template-instances/` directory is auto-included by the
   SYCL build (verify in `CMakeLists.txt` -- if not, add a glob).
   No CMake edit should be required.

**Verification (per-instance, then aggregate):**
```bash
# After each instance is added:
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-step-b && cd build-step-b
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0 after each instance

# After all 13 instances:
./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
# Look for the new bf16 tests passing
grep "FLASH_ATTN" ops.log | grep -E "bf16|BF16"
# Acceptable: each of the 13 (Q-type, K-type) products shows
# a passing test row.
```

**Specific correctness gate:**
Load a bf16 model (e.g. Qwen2.5-7B-Instruct bf16 GGUF) with
`llama-bench` and verify zero numerical drift vs. CPU reference:
```bash
./build/bin/llama-cli -m /path/to/qwen2.5-7b-bf16.gguf -p "Hello" -n 32 --no-warmup
# Compare output to expected token IDs (seeded deterministic run)
```
[UNVERIFIED -- the test-backend-ops path is the primary check;
llama-cli comparison is supplementary.]

**Acceptance:** build is GREEN; test-backend-ops shows 13 new
bf16 rows in the FLASH_ATTN output section; no numerical regression
on existing tests.

---

### Step C -- Transcribe 20 turbo fattn-vec instances from private-fork CUDA to SYCL (artifact Rec 1)

**Why here:** independent of A and B. Mechanical transcription using
the existing `tq3-tq3` SYCL instance as proof-of-pattern.

**Edit (per instance, 20 files):**

For each file in the source list
(`srcs/.../ggml-cuda/template-instances/fattn-vec-instance-{f16-{turbo2_0,turbo3_0,turbo4_0},q8_0-{turbo2_0,turbo3_0,turbo4_0},turbo2_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0},turbo3_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0},turbo4_0-{f16,q8_0,turbo2_0,turbo3_0,turbo4_0}}.cu`):

1. Copy the file:
   ```bash
   cp srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-vec-instance-X-Y.cu \
      srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-vec-instance-X-Y.cpp
   ```
2. Adapt the file **using `tq3-tq3.cpp` as the reference pattern**:
   - The CUDA source has `__device__` kernels using TURBO-specific
     intrinsics (`dequantize_turbo`, `dot_product_turbo`).
   - The SYCL side already has equivalent SYCL kernels in
     `turbo-quants.hpp` and `turbo-wht.hpp`.
   - Replace the CUDA turbo intrinsics with calls to the SYCL
     equivalents (the WHT signs are baked-in as static arrays).
   - Apply the same `__syncthreads`->`sycl::group_barrier` and
     `__shared__`->`sycl::local_accessor` substitutions as in Step B.
3. The 20 instances come in 4 patterns:
   - Pattern 1: `f16-{turbo2,3,4_0}` (3 files, 1 day)
   - Pattern 2: `q8_0-{turbo2,3,4_0}` (3 files, 1 day)
   - Pattern 3: `turbo2_0-{f16,q8_0,turbo2,3,4_0}` (5 files, 1 day)
   - Pattern 4: `turbo3_0-{f16,q8_0,turbo2,3,4_0}` (5 files, 1 day)
   - Pattern 5: `turbo4_0-{f16,q8_0,turbo2,3,4_0}` (4 files, 1 day)
   Each pattern: do one file, get it to compile, then duplicate.

**Verification (per pattern, then aggregate):**
```bash
# After each pattern's first file is added:
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-step-c && cd build-step-c
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

# After all 20 instances:
./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
grep "FLASH_ATTN" ops.log | grep -E "TURBO|turbo|tq"
# Acceptable: 20 new turbo rows in the FLASH_ATTN output
```

**Specific correctness gate (per the
`harden-sycl-cpu-oracle-into-ci-gate` skill -- apply turbo FA
veto during this test):**
```bash
# CPU-vs-SYCL oracle test for turbo-KV attention
./build/bin/test-turbo-fa-oracle SYCL CPU 2>&1 | tee oracle.log
# Acceptable: max abs diff < 1e-3 across 100 random inputs
```
[UNVERIFIED -- this oracle binary may not exist; build it from
the existing CPU-oracle scaffolding in `tests/test-sycl-turbo-correctness.cpp`
per the skill. If the oracle binary does not exist, fall back to
`test-backend-ops` parity check.]

**Acceptance:** build is GREEN; test-backend-ops shows 20 new
turbo rows in the FLASH_ATTN output; CPU-vs-SYCL oracle reports
< 1e-3 max abs diff.

---

### Step D -- Transcribe `dkq640-dv512` fattn-tile instance from private-fork CUDA (artifact Rec 2)

**Why here:** independent of A, B, C. Smallest single edit.

**Edit:**

1. Copy the file:
   ```bash
   cp srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq640-dv512.cu \
      srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-sycl/template-instances/fattn-tile-instance-dkq640-dv512.cpp
   ```
2. Adapt the file **using `dkq576-dv512.cpp` as the reference pattern**
   (closest existing DKQ neighbor -- same DV, DKQ is close):
   - Apply the same `__device__`->SYCL kernel attribute,
     `__syncthreads`->`sycl::group_barrier`, and
     `__shared__`->`sycl::local_accessor` substitutions.
3. If the SYCL `fattn-tile.cpp` template does not already have a
   `DKQ=640` case, add it (pattern: copy the `DKQ=576` case and
   change the constant). The `DV=512` case is already present.

**Verification:**
```bash
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-step-d && cd build-step-d
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
grep "FLASH_ATTN" ops.log | grep "dkq640\|DKQ640"
# Acceptable: at least one FLASH_ATTN test row for head-dim=640
```

**Specific correctness gate:**
```bash
# Run a long-context test (e.g. 8K context, head-dim=640 model)
./build/bin/llama-cli -m /path/to/head-dim-640-model.gguf \
    -c 8192 -p "Long context prompt..." -n 128 --no-warmup
# Compare output to expected token IDs
```
[UNVERIFIED -- the user has not specified which model uses
head-dim 640; this verification is conditional on finding one.]

**Acceptance:** build is GREEN; test-backend-ops reports a
dkq640-dv512 row in the FLASH_ATTN section.

---

## CUDA-removal gate (final)

After all 4 steps land, the SYCL backend covers the user's
current Qwen-class workload end-to-end. To remove the CUDA backend:

1. Delete `srcs/llama-cpp-turboquant-SYCL/ggml/src/ggml-cuda/`
   entirely.
2. Edit `srcs/llama-cpp-turboquant-SYCL/ggml/CMakeLists.txt` to
   remove the `GGML_CUDA` option block and the `ggml-cuda/`
   subdirectory include.
3. Edit `srcs/llama-cpp-turboquant-SYCL/CMakeLists.txt` to
   remove the CUDA backend selection from any backend-selection
   UI.
4. Update `srcs/llama-cpp-turboquant-SYCL/AUR/PKGBUILD` (if the
   AUR package builds both backends, drop the CUDA build path).
5. Re-build, re-run test-backend-ops, re-run llama-bench to
   verify no regression.

**This last step is OUT OF SCOPE for this plan** -- it is a
single mechanical deletion once the 4 above steps are green.
The user can do it themselves, or it goes in a follow-up plan.

---

## Verification (per-step, concrete)

The plan's Phase P verification gate requires per-step
verification that proves NEW behavior, not just compile-clean.

| Step | Verify command | Expected output |
| --- | --- | --- |
| A | `nm build/bin/libggml.so \| grep -i fattn.*bf16` | >= 1 symbol referencing new bf16 dispatch |
| A | `grep -c "error:" build.log` | 0 |
| B | `test-backend-ops SYCL \| grep FLASH_ATTN \| grep -i bf16` | 13 new rows |
| B | `llama-cli -m qwen2.5-7b-bf16.gguf -p "Hello" -n 32` | matches seeded expected tokens |
| C | `test-backend-ops SYCL \| grep FLASH_ATTN \| grep -i turbo` | 20 new rows |
| C | `test-turbo-fa-oracle SYCL CPU` (if built) | max abs diff < 1e-3 |
| D | `test-backend-ops SYCL \| grep FLASH_ATTN \| grep -i dkq640` | >= 1 row |
| D | `llama-cli -m head-dim-640-model.gguf -c 8192 -n 128` | matches seeded expected tokens |

**Aggregate verification (after all 4 steps):**
```bash
cd /mnt/mrgr/aur/sycl-2/srcs/llama-cpp-turboquant-SYCL
mkdir -p build-final && cd build-final
cmake .. -DGGML_SYCL=ON -DCMAKE_CXX_COMPILER=icpx \
         -DGGML_SYCL_DEVICE_ARCH=dg2
make -j$(nproc) 2>&1 | tee build.log
grep -c "error:" build.log   # MUST be 0

./build/bin/test-backend-ops SYCL 2>&1 | tee ops.log
# All FLASH_ATTN rows pass, no SKIP rows for bf16/turbo/dkq640
grep -c "SKIP" ops.log        # unchanged from pre-plan baseline
grep -c "FAIL" ops.log        # 0

# llama-bench on the user's primary workload (Qwen2.5-7B Q4_K)
./build/bin/llama-bench -m /path/to/qwen2.5-7b-q4_k.gguf \
    -p 512 -n 128 -ngl 99
# Expected: t/s within 5% of pre-plan baseline
```

**Acceptance for plan completion:**
- All 4 steps GREEN.
- test-backend-ops shows 33 new instance rows (13 bf16 + 20 turbo)
  + 1 new fattn-tile row (dkq640-dv512) = **34 new rows**.
- llama-bench t/s is within 5% of pre-plan baseline on the user's
  primary workload.

---

## Assumptions & contingencies

**Assumption 1: User's primary workload is Qwen-class text models.**
The CUDA-removal gate (Rec 1, 2, 3, 4) covers this. The 9
undispatched ops (Rec 6) and the MUL_MAT_ID port (Rec 5) are
non-blocking for this workload. If the user later adds MoE or
conv-2D models, those are follow-up work.

**Assumption 2: icpx (oneAPI 2026.0) is the verification toolchain.**
Per the artifact and prior context, clang-23 SYCL builds but is
unrunnable. All build/test commands in this plan use icpx.

**Assumption 3: SYCL F16 is OFF, XMX is ON.**
Per the artifact. If XMX is OFF, the bf16 fattn-vec port
(Step B) may show perf anomalies. Verify with
`sycl-ls` or by checking `presets.hpp`.

**Assumption 4: The user's prior FA veto policy
(`ggml_sycl_flash_attn_ext_supported` returning false for any
TURBO K/V) is preserved.**
Per artifact Rec 9 and the `prune-turbo-sycl-flash-attention-llama-cpp-turboquant`
skill, this veto must not be lifted. None of the 4 steps touch
the FA veto file (`fattn.cpp:286-298`).

**Contingency A: If Step B's bf16 instances show compile errors
that Step A's prep did not catch.**
Likely root cause: `fattn-vec.cpp` has additional dtype-specific
code paths beyond the per-element `switch` (e.g. a sub-group
reduce path that needs its own `case GGML_TYPE_BF16` arm). Fix
Step A to add the missing arms, re-run Step B.

**Contingency B: If Step C's turbo transcriptions show numerical
drift on the oracle test.**
Likely root cause: a SYCL-vs-CUDA difference in the WHT sign
array ordering (the WHT transform has a sign convention that
must be preserved exactly). Compare the `turbo-wht.hpp` static
signs against the CUDA `turbo-wht.cu` static signs. Re-verify.

**Contingency C: If the user reports the CUDA-removal commit
breaking on a model we didn't test.**
The follow-up plan (Rec 5: MUL_MAT_ID, Rec 6: 9-ops audit) is
the right escalation. Re-open this plan as a follow-up; do not
attempt to pre-emptively port those ops.

**Contingency D: If `test-turbo-fa-oracle` does not exist as
a binary in this tree.**
Build it per the `harden-sycl-cpu-oracle-into-ci-gate` skill
from the existing `tests/test-sycl-turbo-correctness.cpp`
scaffolding. If that file does not exist either, fall back to
the `test-backend-ops` parity check and document the gap.

**Out of scope (deferred to follow-up plan):**
- Rec 5: MUL_MAT_ID port (5-10 dev-days, high risk, only matters
  for MoE workloads).
- Rec 6: 9-op audit (0.5 dev-days) followed by selective ports
  based on which ops the user's workload actually emits.
- The actual CUDA-backend deletion (mechanical, after this plan
  is green).
