# TCQ KV cache (turbo3_tcq / turbo2_tcq) CPU + SYCL + Vulkan port - Implementation Plan

> [!WARNING]
> This is a corrected research plan. The [September snapshot](https://github.com/Raudbjorn/ggml-llama.cpp/tree/555f53b171945736e21da5052e77c4716f9bc8e9/docs/research/tcq-port-2026-09-26)
> proposed TCQ3 = 51, TCQ2 = 52 and COUNT = 53. **Do not use these IDs on master.**
> At `51c97cfa4`, TURBO5_0 and TURBO6_0 occupy 51 and 52, TQ3_4S and F8_E4M3
> occupy 53 and 54, and COUNT is 55. Preserve all existing assignments. Recheck
> the target revision before using any snippet. The port has yet to be implemented.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `GGML_TYPE_TURBO3_TCQ` (3.25 bpv) and `GGML_TYPE_TURBO2_TCQ` (2.25 bpv) trellis-coded KV cache types to Raudbjorn/ggml-llama.cpp with a CPU reference codec, SYCL kernels for the Intel Arc A770 (SET_ROWS Viterbi encoder, dequant, flash-attention VEC), Vulkan shaders (same set, ANV), tests at every layer, and an A770 quality/speed gate.

**Architecture:** The codec is Madreag/turbo3-cuda's TCQ (origin spiritbuun): per 128-element group, L2-normalize, fixed FWHT, Viterbi over a 512-state (256-state) bitshift trellis with GLA-trained codebooks, recon-norm correction, 6-bit prefix + 128 k-bit symbols. Decode is a 9-bit (8-bit) sliding-window lookup, so every dequant/FA kernel is a small mirror of the existing turbo3 kernel with a different element decoder. The encoder uses the reduced 64-entry backtrace (spec section 2.3) so it fits in SLM/shared memory with no global scratch. The graph-side WHT-on-Q / inverse-WHT-on-output machinery is reused unchanged by making TCQ types members of `ggml_type_is_turbo()`.

**Tech Stack:** C (ggml-base), C++17 SYCL / DPC++ (oneAPI 2026.0, Level Zero driver 26.35, A770 = DG2, sub-group 16 = `WARP_SIZE`), GLSL 4.50 compute (Vulkan, ANV, subgroup 32 for set_rows pipelines), llama.cpp test-backend-ops, the fork's CPU-vs-SYCL harness and quality gate.

**Spec:** `docs/research/tcq-port-2026-09-26/spec.md` (read it first; section 5 is the gap table this plan executes). Validated reference code: `docs/research/tcq-port-2026-09-26/spikes/`.

## Global Constraints

- Allocate two fresh IDs at the end of the target's `ggml_type` enum before Task 1.
  Replace `TCQ3_ID` and `TCQ2_ID` below with those numeric literals in `ggml.h`,
  `vulkan-shaders/fa_types.glsl`, the independent `_Static_assert` in
  `tests/test-turbo-quant.c` and the docs. Set `GGML_TYPE_COUNT` one past the new
  maximum and audit runtime/KV state and GGUF mappings separately.
- Follow [GPU Discipline](../../../AGENTS.md#gpu-discipline-mandatory-before-timing-runs)
  for all measurements, record the bound kernel driver and use a timeout for every
  GPU command. Run pipelines with `set -o pipefail` and check the exit status.
- Block layouts are frozen to Madreag's: `block_turbo3_tcq` = 52 bytes (`ggml_half norm; uint8_t qs[49]; uint8_t pad`), `block_turbo2_tcq` = 36 bytes (`norm; qs[33]; pad`). `pad` is written as 0 everywhere.
- Trellis: `next = (prev >> k) | (out << 6)`, predecessors of `s` are `((s & 63) << k) | p`; initial state free (all costs 0); argmin tie-break = lowest state index; bitstream = 6-bit prefix `(init >> k) & 63` then symbol `t` at bit `6 + k*t`, LSB-first within bytes.
- Encode-time alpha only: `norm = fp16(gnorm / recon_norm * alpha)`, `alpha = TURBO_TCQ_ALPHA` (K) / `TURBO_TCQ_ALPHA_V` (V), default **1.0 / 1.0** (deliberately not Madreag's 1.04 V default: alpha is per-model, Task 9 sweeps it). Invalid or out-of-range (must satisfy 0 < a < 10) values are ignored with one stderr warning.
- K/V side is carried in SET_ROWS `op_params[1]` (0 = K, 1 = V), written by `llama_kv_cache::cpy_k/cpy_v` next to the existing `op_params[0] = wht_group`. No tensor-name sniffing.
- TCQ requires head_dim % 128 == 0 (block = rotation group). No 64-element variant. Supported FA head dims: 128, 256, 512.
- FA type mixing: TCQ K/V may pair with the same TCQ type, the other TCQ type, `f16`, or `q8_0`. TCQ never pairs with scalar turbo2/3/4 (kernel selection returns NONE; llama then routes FA to the CPU backend, which is slow but correct).
- Cross-backend contract: bitstreams byte-identical to the CPU reference for identical inputs; `norm` within 1 fp16 ulp (GPU tree reductions vs CPU sequential sums).
- Keep the line "If you copy these codebooks, credit spiritbuun!" in the codebook header.
- Build recipe: `docs/research/sycl-build-runtime-pins.md` (JIT, `-DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`). `GGML_SYCL_TURBO_QUANT` is ON by default (`ggml/src/ggml-sycl/CMakeLists.txt:226`).
- Commit style: conventional prefixes as in the fork (`feat:`, `tests:`, `sycl:`, `vulkan:`, `docs:`); every PR body ends with a "Not claimed" section (user rule).

## Review Focus

Input classes the spec implies but no existing test covers; each is pinned to a task below.

1. **All-zero group** (norm 0, e.g. zero-padded head tail or masked token): must encode to norm 0 and decode to exact zeros with no NaN/Inf, on every backend. Pinned: Task 1 step 7 (`check_tcq_zero_group`), Task 4 step 5 (harness zero-row case).
2. **Bad alpha env values** (`TURBO_TCQ_ALPHA=abc`, `=0`, `=-1`, `=1e9`): ignored with a warning, never applied. Pinned: Task 1 step 7 (`check_tcq_alpha_parse`).
3. **Multi-group heads** (D = 256 and 512, two/four blocks per row, `ib` and `j0` arithmetic): pinned: Task 2 step 4 registrations (ne0 = 256, 512), Task 6 step 6 (harness d = 256).
4. **Forbidden K/V pairing** (`turbo3_tcq` K with `turbo3` V). Require a PASS for rejection without dispatch in Task 6. Unexpected support must fail the probe.
5. **Non-identity and out-of-range row IDs**. Task 2 shuffles valid IDs. Tasks 4 and 8 must also test invalid IDs directly on the device and verify that all destination bytes stay unchanged.

---

## File structure

| Area | Create | Modify |
| --- | --- | --- |
| core | `ggml/src/ggml-turbo-tcq-codebooks.h` | `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`, `ggml/src/ggml.cpp`, `ggml/src/ggml-quants.h`, `ggml/src/ggml-turbo-quant.c` |
| CPU | - | `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.cpp` |
| llama/tools | - | `src/llama-kv-cache.cpp`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`, `docs/KV-cache-quantization.md` |
| SYCL | `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-{turbo3_tcq-turbo3_tcq,turbo2_tcq-turbo2_tcq,turbo3_tcq-turbo2_tcq,turbo2_tcq-turbo3_tcq,turbo3_tcq-f16,f16-turbo3_tcq,q8_0-turbo3_tcq,turbo3_tcq-q8_0,turbo2_tcq-f16,f16-turbo2_tcq,q8_0-turbo2_tcq,turbo2_tcq-q8_0}.cpp` | `turbo-quants.hpp` (element decoders), `set_rows.cpp`, `getrows.cpp`, `convert.cpp`, `cpy.cpp`, `fattn-common.hpp`, `fattn-vec.hpp`, `fattn.cpp`, `fattn-xmx.cpp` (optional), `ggml-sycl.cpp` |
| Vulkan | `vulkan-shaders/dequant_turbo3_tcq.comp`, `vulkan-shaders/dequant_turbo2_tcq.comp`, `vulkan-shaders/tcq_codebooks.glsl` | `vulkan-shaders/types.glsl`, `fa_types.glsl`, `dequant_funcs.glsl`, `copy_to_quant.comp`, `flash_attn_dequant.glsl`, `vulkan-shaders-gen.cpp`, `ggml-vulkan.cpp` |
| tests | - | `tests/test-turbo-quant.c`, `tests/test-quantize-fns.cpp`, `tests/test-backend-ops.cpp`, `tests/test-sycl-turbo-correctness.cpp`, `scripts/turbo-quality-gate.sh` |

Effort (one engineer, A770 on the desk): Task 0 0.5 d, Task 1 1.5 d, Task 2 0.5 d, Task 3 1 d, Task 4 2 d, Task 5 0.5 d, Task 6 3 d, Task 7 1 d (optional), Task 8 4-5 d, Task 9 2 d, Task 10 2-3 d (optional). ~ 15-17 working days without the optional tasks.

---

### Task 0: Base commit and green baseline

**Files:** none modified.

**Interfaces:**
- Produces: branch `feat/tcq-kv` on the merge-resolved commit; a JIT build directory `$BUILD` with `llama-cli`, `llama-perplexity`, `llama-bench`, `test-turbo-quant`, `test-backend-ops`, `test-sycl-turbo-correctness`; baseline numbers in `docs/research/tcq-port-2026-09-26/baseline.md`.

- [ ] **Step 1: Confirm the working tree is no longer mid-merge**

Run: `cd /mnt/mrgr/ggml-llama.cpp && git status --short | awk '$1=="UU"||$1=="AA"' | wc -l && grep -rl '^<<<<<<< ' ggml/src/ggml-sycl ggml/src/ggml-vulkan src tests | wc -l`
Expected: `0` and `0`. If not, stop: the merge of `origin/master` into `feature/turboquant-kv-cache` must land first (spec section 5). Do not start on either parent.

- [ ] **Step 2: Branch**

```bash
git checkout -b feat/tcq-kv
git log --oneline -1 > /tmp/tcq-base.txt   # record the base sha in baseline.md later
```

- [ ] **Step 3: Build (JIT recipe from docs/research/sycl-build-runtime-pins.md)**

```bash
set +u; source /opt/intel/oneapi/setvars.sh; set -u; unset CFLAGS CXXFLAGS
SRC=/mnt/mrgr/ggml-llama.cpp
BUILD=/home/svnbjrn/build-tcq-$(git -C "$SRC" rev-parse --short=12 HEAD)
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER= \
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON -DGGML_SYCL_SUPPORT_LEVEL_ZERO=ON \
  -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build "$BUILD" -j12 --target llama-cli llama-perplexity llama-bench test-turbo-quant test-backend-ops test-sycl-turbo-correctness
```
Expected: builds clean. (If `-DGGML_VULKAN=ON` together with SYCL is not a configuration the fork supports, build a second directory `$BUILD_VK` with `-DGGML_VULKAN=ON` only; Task 8 uses it.)

- [ ] **Step 4: Baseline tests**

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
$BUILD/bin/test-turbo-quant
timeout 600 $BUILD/bin/test-backend-ops test -b SYCL0 -o SET_ROWS 2>&1 | tail -3
LLAMA_TEST_TURBO_FA=1 timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | tail -5
```
Expected: all green (0 GATE-FAIL). Record the exact summary lines.

- [ ] **Step 5: Baseline quality and speed (turbo3 vs q8_0)**

```bash
MODEL=/path/to/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf   # the A770 workhorse in docs/research
WIKI=/path/to/wikitext-2-raw/wiki.test.raw
for kv in q8_0 turbo3; do
  timeout 600 $BUILD/bin/llama-perplexity -m $MODEL -f $WIKI -c 512 --chunks 8 -ngl 99 -fa on -ctk $kv -ctv $kv 2>&1 | grep -E "Final estimate"
  timeout 600 $BUILD/bin/llama-bench -m $MODEL -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 512 -n 128 -d 0,8192
done
```
Write the four PPL lines and the bench tables into `docs/research/tcq-port-2026-09-26/baseline.md` together with the base sha.

- [ ] **Step 6: Ignore the execution workspace and commit**

```bash
grep -qx '.superpowers/' .gitignore || echo '.superpowers/' >> .gitignore   # SDD ledger/briefs live there
git add .gitignore docs/research/tcq-port-2026-09-26/baseline.md
git commit -m "docs: TCQ port baseline (turbo3/q8_0 PPL + bench on A770, base sha); ignore .superpowers/"
```

---

### Task 1: Core codec - types, codebooks, CPU reference, unit tests

**Files:**
- Create: `ggml/src/ggml-turbo-tcq-codebooks.h`
- Modify: `ggml/src/ggml-common.h` (after the `block_turbo2_0` static_assert, ~L334), `ggml/include/ggml.h` (enum ~L446 and the `ggml_type_is_turbo` declaration), `ggml/src/ggml.cpp` (alpha cache), `ggml/src/ggml.c` (type_traits after `[GGML_TYPE_TURBO4_0]`, `ggml_type_is_turbo`, `ggml_quantize_chunk` switch ~L8095), `ggml/src/ggml-quants.h` (after the turbo2 declarations ~L122), `ggml/src/ggml-turbo-quant.c` (append)
- Test: `tests/test-turbo-quant.c`, `tests/test-quantize-fns.cpp`

**Interfaces:**
- Produces:
  - `GGML_TYPE_TURBO3_TCQ`, `GGML_TYPE_TURBO2_TCQ`, `QK_TURBO3_TCQ`, `QK_TURBO2_TCQ`, `block_turbo3_tcq`, `block_turbo2_tcq`
  - `bool ggml_type_is_turbo_tcq(enum ggml_type)`; `ggml_type_is_turbo()` now true for TCQ
  - `void quantize_row_turbo3_tcq_ref(const float * x, block_turbo3_tcq * y, int64_t k)`, `void dequantize_row_turbo3_tcq(const block_turbo3_tcq * x, float * y, int64_t k)`, `size_t quantize_turbo3_tcq(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix)` (+ `turbo2_tcq` triple)
  - `float ggml_turbo_tcq_alpha(int is_v)`, `float ggml_turbo_tcq_parse_alpha(const char * text)`, `quantize_row_turbo{3,2}_tcq_alpha(..., float alpha)`
  - `static const float TURBO3_TCQ_CODEBOOK[512]`, `TURBO2_TCQ_CODEBOOK[256]` (header, usable from device code like `TURBO_CENTROIDS_3BIT`)

- [ ] **Step 1: Generate the codebook header from the source of truth**

```bash
SRC=/mnt/mrgr/turbo3-cuda/ggml/src/ggml-cuda/turbo-tcq.cuh   # Madreag/turbo3-cuda @ 369a73549
OUT=ggml/src/ggml-turbo-tcq-codebooks.h
{
cat <<'H'
// TCQ (trellis-coded quantization) codebooks for the TURBO3_TCQ / TURBO2_TCQ KV cache types.
// Extracted verbatim from Madreag/turbo3-cuda ggml/src/ggml-cuda/turbo-tcq.cuh @ 369a73549.
// Origin: spiritbuun (github.com/spiritbuun/buun-llama-cpp), product_mono GLA training,
// 100 iterations on Qwen3.5-27B FWHT-rotated KV activations (iter080 for 3-bit, iter090 for 2-bit).
// If you copy these codebooks, credit spiritbuun!
//
// Both tables are indexed by the full trellis state: value = CODEBOOK[state] * block norm.
// Referenced directly from CPU and SYCL device code (same mechanism as TURBO_CENTROIDS_3BIT).
#ifndef GGML_TURBO_TCQ_CODEBOOKS_H
#define GGML_TURBO_TCQ_CODEBOOKS_H

// 3-bit: 512-state right-shift bitshift trellis (k = 3, L = 9)
static const float TURBO3_TCQ_CODEBOOK[512] = {
H
awk '/d_turbo3_tcq_codebook\[512\] = \{/{f=1;next} f&&/^\};/{f=0} f' "$SRC"
echo "};"
echo
echo "// 2-bit: 256-state right-shift bitshift trellis (k = 2, L = 8)"
echo "static const float TURBO2_TCQ_CODEBOOK[256] = {"
awk '/d_turbo2_tcq_codebook\[256\] = \{/{f=1;next} f&&/^\};/{f=0} f' "$SRC"
echo "};"
echo
echo "#endif // GGML_TURBO_TCQ_CODEBOOKS_H"
} > "$OUT"
grep -o '[+-]\?[0-9]\+\.[0-9e+-]\+f' "$OUT" | wc -l
```
Expected: `768`. Cross-check: `diff <(grep -o '[+-]\?[0-9]\+\.[0-9e+-]\+f' "$OUT") <(grep -o '[+-]\?[0-9]\+\.[0-9e+-]\+f' docs/research/tcq-port-2026-09-26/spikes/tcq_codebooks.h)` prints nothing.

- [ ] **Step 2: Block structs in `ggml/src/ggml-common.h`** (insert after `static_assert(sizeof(block_turbo2_0) == ...)`)

```c
// TurboQuant 3-bit TCQ: trellis-coded quantization (right-shift bitshift trellis, k=3, L=9, 512 states).
// One block = one 128-element rotation group. Bitstream: 6-bit initial-state prefix + 128 x 3-bit
// symbols = 390 bits in 49 bytes (2 padding bits). Decode: state_t = bits[3t, 3t+9),
// value_t = TURBO3_TCQ_CODEBOOK[state_t] * norm (rotated domain, like turbo3).
#define QK_TURBO3_TCQ 128
typedef struct {
    ggml_half  norm;                    //  2 bytes: corrected group L2 norm, alpha baked in at encode time
    uint8_t    qs[49];                  // 49 bytes: 390-bit trellis bitstream
    uint8_t    pad;                     //  1 byte:  reserved, always 0
} block_turbo3_tcq;                     // 52 bytes per 128 values = 3.25 bpv
static_assert(sizeof(block_turbo3_tcq) == sizeof(ggml_half) + 50, "wrong turbo3_tcq block size/padding");

// TurboQuant 2-bit TCQ: k=2, L=8, 256 states. 6-bit prefix + 128 x 2-bit = 262 bits in 33 bytes.
#define QK_TURBO2_TCQ 128
typedef struct {
    ggml_half  norm;                    //  2 bytes
    uint8_t    qs[33];                  // 33 bytes: 262-bit trellis bitstream
    uint8_t    pad;                     //  1 byte:  reserved, always 0
} block_turbo2_tcq;                     // 36 bytes per 128 values = 2.25 bpv
static_assert(sizeof(block_turbo2_tcq) == sizeof(ggml_half) + 34, "wrong turbo2_tcq block size/padding");
```

- [ ] **Step 3: Enum and predicate declaration in `ggml/include/ggml.h`**

```c
        // Append after the last occupied slot on the target branch.
        GGML_TYPE_TURBO3_TCQ = TCQ3_ID, // TurboQuant 3-bit TCQ KV cache: WHT + 512-state trellis (Viterbi), 3.25 bpv
        GGML_TYPE_TURBO2_TCQ = TCQ2_ID, // TurboQuant 2-bit TCQ KV cache: WHT + 256-state trellis (Viterbi), 2.25 bpv
        GGML_TYPE_COUNT,
```
and next to `GGML_API bool ggml_type_is_turbo(enum ggml_type type);`:
```c
    GGML_API bool    ggml_type_is_turbo_tcq(enum ggml_type type); // TURBO3_TCQ / TURBO2_TCQ (subset of ggml_type_is_turbo)
```

- [ ] **Step 4: Declarations in `ggml/src/ggml-quants.h`** (after the `quantize_turbo2_0` line)

```c
GGML_API void   quantize_row_turbo3_tcq_ref(const float * GGML_RESTRICT x, block_turbo3_tcq * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_turbo3_tcq(const block_turbo3_tcq * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_turbo3_tcq(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API void   quantize_row_turbo2_tcq_ref(const float * GGML_RESTRICT x, block_turbo2_tcq * GGML_RESTRICT y, int64_t k);
GGML_API void   dequantize_row_turbo2_tcq(const block_turbo2_tcq * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_turbo2_tcq(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

GGML_API void quantize_row_turbo3_tcq_alpha(const float * x, block_turbo3_tcq * y, int64_t k, float alpha);
GGML_API void quantize_row_turbo2_tcq_alpha(const float * x, block_turbo2_tcq * y, int64_t k, float alpha);

// TCQ encode-time norm scale. Parsed once from TURBO_TCQ_ALPHA (K) / TURBO_TCQ_ALPHA_V (V); default 1.0.
GGML_API float ggml_turbo_tcq_alpha(int is_v);
// Missing or empty values default to 1.0f. Invalid nonempty values also warn.
GGML_API float ggml_turbo_tcq_parse_alpha(const char * text);
// Exported for tests: the forward rotation the encoders apply after normalisation (signs1, butterfly, signs2/sqrt(128)).
GGML_API void  turbo_cpu_fwht_forward(float * x, int group_size);
```

Define the C-linkage accessor in `ggml/src/ggml.cpp` (ggml-base). C++ local
static initialization synchronizes first use and publishes both values together.
Set the environment before calling the codec and keep it fixed during the run.

```cpp
#include "ggml-quants.h"

extern "C" float ggml_turbo_tcq_alpha(int is_v) {
    static const float alpha[] = {
        ggml_turbo_tcq_parse_alpha(std::getenv("TURBO_TCQ_ALPHA")),
        ggml_turbo_tcq_parse_alpha(std::getenv("TURBO_TCQ_ALPHA_V")),
    };
    return alpha[is_v != 0];
}
```

- [ ] **Step 5: Codec in `ggml/src/ggml-turbo-quant.c`** (append; `turbo_cpu_fwht(float*, int)` already exists in this file)

```c
/* ---------- TURBO3_TCQ / TURBO2_TCQ: trellis-coded quantization, CPU reference ----------
 * Validated against Madreag's CUDA semantics and spiritbuun's numpy Viterbi (docs/research/tcq-port-2026-09-26).
 * Trellis: next = (prev >> k) | (out << 6); predecessors of s are ((s & 63) << k) | p.
 * The backtrace keeps one entry per predecessor block (64 per step), which is exact because the
 * best predecessor of s depends only on s & 63. */
#include "ggml-turbo-tcq-codebooks.h"
#include <errno.h>

float ggml_turbo_tcq_parse_alpha(const char * text) {
    if (text == NULL || *text == '\0') return 1.0f;
    char * end = NULL;
    errno = 0;
    const float a = strtof(text, &end);
    if (end == text || *end != '\0' || errno != 0 || !(a > 0.0f) || !(a < 10.0f)) {
        fprintf(stderr, "TCQ: ignoring invalid alpha '%s' (want 0 < alpha < 10)\n", text);
        return 1.0f;
    }
    return a;
}

#define TCQ_GS 128

/* Viterbi with reduced backtrace. x: 128 rotated unit-norm values. out[t]: k-bit symbol. Returns the
 * initial state. Tie-break: lowest state index (strict '<'). NLOW == 64 for both shipped trellises. */
static int tcq_viterbi(int k, int L, const float * cb, const float * x, uint8_t * out) {
    const int NS = 1 << L, NOUT = 1 << k, LOW = L - k, LOWMASK = (1 << LOW) - 1, NLOW = LOWMASK + 1;
    assert(NS <= 512 && NLOW == 64);
    float cost_a[512], cost_b[512], mins[64];
    uint8_t bt[TCQ_GS * 64];
    float * cost = cost_a;
    float * next = cost_b;
    for (int s = 0; s < NS; s++) cost[s] = 0.0f;
    for (int t = 0; t < TCQ_GS; t++) {
        const float xt = x[t];
        for (int j = 0; j < NLOW; j++) {
            const int base = j << k;
            float best = 1e30f; int bp = 0;
            for (int p = 0; p < NOUT; p++) { const float v = cost[base | p]; if (v < best) { best = v; bp = p; } }
            mins[j] = best;
            bt[t * NLOW + j] = (uint8_t) bp;
        }
        for (int s = 0; s < NS; s++) { const float d = xt - cb[s]; next[s] = mins[s & LOWMASK] + d * d; }
        float * tmp = cost; cost = next; next = tmp;
    }
    int best_s = 0; float best = cost[0];
    for (int s = 1; s < NS; s++) if (cost[s] < best) { best = cost[s]; best_s = s; }
    int state = best_s;
    for (int t = TCQ_GS - 1; t >= 0; t--) {
        out[t] = (uint8_t) (state >> LOW);
        state = ((state & LOWMASK) << k) | bt[t * NLOW + (state & LOWMASK)];
    }
    return state;
}

static void tcq_encode_group(int k, int L, const float * cb, const float * src, float alpha,
                             uint8_t * qs, int nbytes, ggml_half * norm_out) {
    float x[TCQ_GS]; float ns = 0.0f;
    for (int i = 0; i < TCQ_GS; i++) { x[i] = src[i]; ns += x[i] * x[i]; }
    const float gnorm = sqrtf(ns);
    const float inv   = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
    for (int i = 0; i < TCQ_GS; i++) x[i] *= inv;
    turbo_cpu_fwht(x, TCQ_GS);
    uint8_t out[TCQ_GS];
    const int init = tcq_viterbi(k, L, cb, x, out);
    const int LOW = L - k;
    int st = init; float rs = 0.0f;
    for (int t = 0; t < TCQ_GS; t++) { st = (st >> k) | (out[t] << LOW); rs += cb[st] * cb[st]; }
    const float rn = sqrtf(rs);
    float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
    corrected *= alpha;
    memset(qs, 0, (size_t) nbytes);
    qs[0] = (uint8_t) ((init >> k) & ((1 << LOW) - 1));
    for (int t = 0; t < TCQ_GS; t++) {
        const int bit_pos = LOW + t * k, byte_idx = bit_pos / 8, bit_off = bit_pos % 8;
        const int o = out[t] & ((1 << k) - 1);
        qs[byte_idx] |= (uint8_t) (o << bit_off);
        if (bit_off + k > 8) qs[byte_idx + 1] |= (uint8_t) (o >> (8 - bit_off));
    }
    *norm_out = GGML_FP32_TO_FP16(corrected);
}

static inline int tcq_state_at(int k, int L, const uint8_t * qs, int t) {
    const int bit_pos = t * k, byte_idx = bit_pos / 8, bit_off = bit_pos % 8;
    const uint16_t raw = (uint16_t) qs[byte_idx] | ((uint16_t) qs[byte_idx + 1] << 8);
    return (raw >> bit_off) & ((1 << L) - 1);
}

void quantize_row_turbo3_tcq_alpha(const float * x, block_turbo3_tcq * y, int64_t k, float alpha) {
    assert(k % QK_TURBO3_TCQ == 0);
    for (int64_t b = 0; b < k / QK_TURBO3_TCQ; b++) {
        y[b].pad = 0;
        tcq_encode_group(3, 9, TURBO3_TCQ_CODEBOOK, x + b * QK_TURBO3_TCQ, alpha, y[b].qs, 49, &y[b].norm);
    }
}

void quantize_row_turbo3_tcq_ref(const float * GGML_RESTRICT x, block_turbo3_tcq * GGML_RESTRICT y, int64_t k) {
    quantize_row_turbo3_tcq_alpha(x, y, k, ggml_turbo_tcq_alpha(0));
}

void dequantize_row_turbo3_tcq(const block_turbo3_tcq * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO3_TCQ == 0);
    for (int64_t b = 0; b < k / QK_TURBO3_TCQ; b++) {
        const float norm = GGML_FP16_TO_FP32(x[b].norm);
        for (int t = 0; t < QK_TURBO3_TCQ; t++) {
            y[b * QK_TURBO3_TCQ + t] = TURBO3_TCQ_CODEBOOK[tcq_state_at(3, 9, x[b].qs, t)] * norm;
        }
    }
}

size_t quantize_turbo3_tcq(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_TURBO3_TCQ == 0);
    const size_t row_size = (size_t) (n_per_row / QK_TURBO3_TCQ) * sizeof(block_turbo3_tcq);
    for (int64_t row = 0; row < nrows; row++) {
        quantize_row_turbo3_tcq_ref(src + row * n_per_row, (block_turbo3_tcq *) ((char *) dst + row * row_size), n_per_row);
    }
    return (size_t) nrows * row_size;
}

void quantize_row_turbo2_tcq_alpha(const float * x, block_turbo2_tcq * y, int64_t k, float alpha) {
    assert(k % QK_TURBO2_TCQ == 0);
    for (int64_t b = 0; b < k / QK_TURBO2_TCQ; b++) {
        y[b].pad = 0;
        tcq_encode_group(2, 8, TURBO2_TCQ_CODEBOOK, x + b * QK_TURBO2_TCQ, alpha, y[b].qs, 33, &y[b].norm);
    }
}

void quantize_row_turbo2_tcq_ref(const float * GGML_RESTRICT x, block_turbo2_tcq * GGML_RESTRICT y, int64_t k) {
    quantize_row_turbo2_tcq_alpha(x, y, k, ggml_turbo_tcq_alpha(0));
}

void dequantize_row_turbo2_tcq(const block_turbo2_tcq * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TURBO2_TCQ == 0);
    for (int64_t b = 0; b < k / QK_TURBO2_TCQ; b++) {
        const float norm = GGML_FP16_TO_FP32(x[b].norm);
        for (int t = 0; t < QK_TURBO2_TCQ; t++) {
            y[b * QK_TURBO2_TCQ + t] = TURBO2_TCQ_CODEBOOK[tcq_state_at(2, 8, x[b].qs, t)] * norm;
        }
    }
}

size_t quantize_turbo2_tcq(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_TURBO2_TCQ == 0);
    const size_t row_size = (size_t) (n_per_row / QK_TURBO2_TCQ) * sizeof(block_turbo2_tcq);
    for (int64_t row = 0; row < nrows; row++) {
        quantize_row_turbo2_tcq_ref(src + row * n_per_row, (block_turbo2_tcq *) ((char *) dst + row * row_size), n_per_row);
    }
    return (size_t) nrows * row_size;
}

/* Test hook: the forward rotation, so tests can build the rotated-domain reference without
 * reaching into the static turbo_cpu_fwht. */
void turbo_cpu_fwht_forward(float * x, int group_size) {
    turbo_cpu_fwht(x, group_size);
}
```

- [ ] **Step 6: Traits and predicates in `ggml/src/ggml.c`**

After the `[GGML_TYPE_TURBO4_0] = {...},` entry:
```c
    [GGML_TYPE_TURBO3_TCQ] = {
        .type_name                = "turbo3_tcq",
        .blck_size                = QK_TURBO3_TCQ,
        .type_size                = sizeof(block_turbo3_tcq),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_turbo3_tcq,
        .from_float_ref           = (ggml_from_float_t) quantize_row_turbo3_tcq_ref,
    },
    [GGML_TYPE_TURBO2_TCQ] = {
        .type_name                = "turbo2_tcq",
        .blck_size                = QK_TURBO2_TCQ,
        .type_size                = sizeof(block_turbo2_tcq),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_turbo2_tcq,
        .from_float_ref           = (ggml_from_float_t) quantize_row_turbo2_tcq_ref,
    },
```
Add the TCQ predicate and extend the target branch's `ggml_type_is_turbo` with `|| ggml_type_is_turbo_tcq(type)`. Preserve all existing cases, including TURBO5_0 and TURBO6_0 where present.
```c
bool ggml_type_is_turbo_tcq(enum ggml_type type) {
    return type == GGML_TYPE_TURBO3_TCQ || type == GGML_TYPE_TURBO2_TCQ;
}
```
In `ggml_quantize_chunk`, after the `GGML_TYPE_TURBO2_0` case:
```c
        case GGML_TYPE_TURBO3_TCQ: result = quantize_turbo3_tcq(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TURBO2_TCQ: result = quantize_turbo2_tcq(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
```
In `tests/test-quantize-fns.cpp` extend the rotated-domain skip (`~L157`) to `|| ggml_type_is_turbo_tcq(type)`.

- [ ] **Step 7: Unit tests in `tests/test-turbo-quant.c`**

Keep all existing ID assertions. Pin the selected IDs independently.
```c
_Static_assert(GGML_TYPE_TURBO3_TCQ == TCQ3_ID && GGML_TYPE_TURBO2_TCQ == TCQ2_ID,
               "stable TCQ type IDs");
```
Add declarations and three checks:
```c
extern void  quantize_row_turbo3_tcq_ref(const float * x, void * y, int64_t k);
extern void  dequantize_row_turbo3_tcq(const void * x, float * y, int64_t k);
extern void  quantize_row_turbo2_tcq_ref(const float * x, void * y, int64_t k);
extern void  dequantize_row_turbo2_tcq(const void * x, float * y, int64_t k);
extern float ggml_turbo_tcq_parse_alpha(const char * text);
extern void  turbo_cpu_fwht_forward(float * x, int group_size);

/* deterministic N(0,1)-ish generator shared by the checks below */
static uint64_t tcq_rng = 0x9E3779B97F4A7C15ull;
static float tcq_nrand(void) {
    float s = 0.0f;
    for (int i = 0; i < 12; i++) { tcq_rng ^= tcq_rng << 13; tcq_rng ^= tcq_rng >> 7; tcq_rng ^= tcq_rng << 17; s += (float)(tcq_rng >> 11) * (1.0f / 9007199254740992.0f); }
    return s - 6.0f;
}

/* Round trip in the rotated domain: dequant(quant(x)) must be within the TCQ distortion bound of
 * FWHT(x/||x||)*||x||. Bounds are 1.6x the measured rel-MSE (0.0217 3-bit, 0.0802 2-bit) on N(0,1). */
static int check_tcq_roundtrip(enum ggml_type type, const char * name, double max_rel_mse) {
    const int64_t n = 4 * 128;
    float src[512], out[512], ref[512];
    for (int i = 0; i < n; i++) src[i] = tcq_nrand();
    const struct ggml_type_traits * tr = ggml_get_type_traits(type);
    void * q = malloc(ggml_row_size(type, n));
    tr->from_float_ref(src, q, n);
    tr->to_float(q, out, n);
    double num = 0, den = 0;
    for (int g = 0; g < 4; g++) {
        float x[128]; float ns = 0;
        for (int i = 0; i < 128; i++) { x[i] = src[g*128 + i]; ns += x[i] * x[i]; }
        for (int i = 0; i < 128; i++) x[i] /= sqrtf(ns);
        turbo_cpu_fwht_forward(x, 128);   /* the encoder's rotation; decode output is in this domain */
        for (int i = 0; i < 128; i++) ref[g*128 + i] = x[i] * sqrtf(ns);
    }
    for (int i = 0; i < n; i++) { const double d = out[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i]; }
    const double rel = num / den;
    printf("  %-10s rel-MSE %.5f (bound %.4f) %s\n", name, rel, max_rel_mse, rel <= max_rel_mse ? "OK" : "FAIL");
    free(q);
    return rel <= max_rel_mse ? 0 : 1;
}
```
The reference is the rotated-domain input `FWHT(x/||x||) * ||x||`, which is what `dequantize_row_*` returns modulo quantization; `turbo_cpu_fwht_forward` is the Task 1 export of the encoder's own rotation. As a second, cheaper invariant add `rel-MSE(turbo3_tcq) < rel-MSE(turbo3)` on the same data (measured 0.0217 vs 0.0337 in the spike) using `quantize_row_turbo3_0_ref` / `dequantize_row_turbo3_0`.
```c
static int check_tcq_zero_group(enum ggml_type type, const char * name) {
    float src[128] = {0}, out[128];
    const struct ggml_type_traits * tr = ggml_get_type_traits(type);
    void * q = calloc(1, ggml_row_size(type, 128));
    tr->from_float_ref(src, q, 128);
    tr->to_float(q, out, 128);
    int bad = 0;
    for (int i = 0; i < 128; i++) if (!(out[i] == 0.0f)) bad++;   /* catches NaN too */
    printf("  %-10s zero group -> %d nonzero/NaN outputs %s\n", name, bad, bad == 0 ? "OK" : "FAIL");
    free(q);
    return bad ? 1 : 0;
}

static int check_tcq_alpha_parse(void) {
    int fails = 0;
    const struct { const char * in; float want; } cases[] = {
        {NULL, 1.0f}, {"", 1.0f}, {"abc", 1.0f}, {"0", 1.0f}, {"-1", 1.0f}, {"1e9", 1.0f}, {"1.04x", 1.0f},
        {"1.04", 1.04f}, {"0.96", 0.96f},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); i++) {
        const float got = ggml_turbo_tcq_parse_alpha(cases[i].in);
        if (fabsf(got - cases[i].want) > 1e-6f) { printf("  alpha parse '%s' -> %g want %g FAIL\n", cases[i].in ? cases[i].in : "(null)", got, cases[i].want); fails++; }
    }
    printf("  alpha parse: %s\n", fails ? "FAIL" : "OK");
    return fails;
}
```
In `main()`: `failures += check_tcq_roundtrip(GGML_TYPE_TURBO3_TCQ, "turbo3_tcq", 0.035); failures += check_tcq_roundtrip(GGML_TYPE_TURBO2_TCQ, "turbo2_tcq", 0.13); failures += check_tcq_zero_group(GGML_TYPE_TURBO3_TCQ, "turbo3_tcq"); failures += check_tcq_zero_group(GGML_TYPE_TURBO2_TCQ, "turbo2_tcq"); failures += check_tcq_alpha_parse();` and include `check_chunked_dequant(GGML_TYPE_TURBO3_TCQ, "turbo3_tcq", 1024)` in the existing chunked-dequant loop.

- [ ] **Step 8: Run**

Run: `cmake --build $BUILD --target test-turbo-quant && $BUILD/bin/test-turbo-quant`
Expected: the five new lines print `OK`; exit 0. Also `$BUILD/bin/test-quantize-fns` still passes (TCQ skipped as rotated-domain).

- [ ] **Step 9: Commit**

```bash
git add ggml/src/ggml-turbo-tcq-codebooks.h ggml/src/ggml-common.h ggml/include/ggml.h ggml/src/ggml.c ggml/src/ggml.cpp ggml/src/ggml-quants.h ggml/src/ggml-turbo-quant.c tests/test-turbo-quant.c tests/test-quantize-fns.cpp
git commit -m "feat(ggml): add TURBO3_TCQ/TURBO2_TCQ KV types with CPU reference Viterbi codec"
```

---

### Task 2: CPU backend traits, SET_ROWS K/V side, backend-ops tests

**Files:**
- Modify: `ggml/src/ggml-cpu/ggml-cpu.c` (forward decls ~L220, `type_traits_cpu` after `[GGML_TYPE_TURBO4_0]` ~L479, wrappers after `ggml_vec_dot_turbo4_0_f32` ~L4160), `ggml/src/ggml-cpu/ops.cpp` (~L26 declaration, SET_ROWS ~L5324)
- Test: `tests/test-backend-ops.cpp` (new structs after `test_set_rows_turbo4` ~L2760 and after `test_flash_attn_ext_turbo4_vec` ~L7715; registrations at ~L9014 and ~L10650)

**Interfaces:**
- Consumes: Task 1 symbols.
- Produces: `ggml_vec_dot_turbo3_tcq_f32`, `ggml_vec_dot_turbo2_tcq_f32` (registered, `vec_dot_type = GGML_TYPE_F32`); CPU SET_ROWS honours `op_params[1]`; tests `test_set_rows_turbo3_tcq`, `test_set_rows_turbo2_tcq`, `test_flash_attn_ext_tcq_vec` usable by every backend.

- [ ] **Step 1: Write the failing backend-ops tests** (after `test_set_rows_turbo4`)

```cpp
// SET_ROWS into a TCQ KV cache, then dequantize and compare across backends.
// Every backend must produce the SAME bitstream (bit-exact Viterbi), so the
// cross-backend NMSE is ~0 (1 fp16 ulp of norm at most): the bound is tight on purpose.
struct test_set_rows_tcq : public test_case {
    const ggml_type type;     // GGML_TYPE_TURBO3_TCQ or GGML_TYPE_TURBO2_TCQ
    const ggml_type type_idx;
    const int64_t ne0;        // head dim, multiple of 128
    const int64_t ne1;        // rows in dst
    const int r;              // rows written
    const int is_v;           // op_params[1]

    std::string vars() override { return VARS_TO_STR6(type, type_idx, ne0, ne1, r, is_v); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return std::string("SET_ROWS_") + ggml_type_name(type); }

    test_set_rows_tcq(ggml_type type = GGML_TYPE_TURBO3_TCQ, ggml_type type_idx = GGML_TYPE_I32,
                      int64_t ne0 = 128, int64_t ne1 = 8, int r = 4, int is_v = 0)
        : type(type), type_idx(type_idx), ne0(ne0), ne1(ne1), r(r), is_v(is_v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, type, ne0, ne1);
        ggml_set_name(dst, "dst");
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, r);
        ggml_set_name(src, "src");
        ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, type_idx, r);
        ggml_set_name(row_idxs, "row_idxs");
        ggml_tensor * written = ggml_set_rows(ctx, dst, src, row_idxs);
        const int32_t params[2] = { 128, is_v };   // wht_group, is_v (mirrors llama_kv_cache::cpy_k/cpy_v)
        memcpy(written->op_params, params, sizeof(params));
        ggml_tensor * out = ggml_cpy(ctx, written, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) continue;
                init_set_rows_row_ids(t, ne1);
            } else if (t->type == type) {
                std::vector<uint8_t> zeros(ggml_nbytes(t), 0);   // unwritten rows must not hold fp16 NaN norms
                ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override { return 1e-4; }
};

// Flash attention with TCQ K and V (VEC path on GPUs). K/V blocks are filled with a
// deterministic byte pattern: every 9-bit (8-bit) window is a valid state, norm = 1.0.
struct test_flash_attn_ext_tcq_vec : public test_flash_attn_ext {
    const ggml_type type_kv;
    const int64_t head_dim;

    test_flash_attn_ext_tcq_vec(ggml_type type_kv, int64_t head_dim, int64_t nq = 1)
        : test_flash_attn_ext(head_dim, head_dim, 1, {1, 1}, 256, nq, false, false, 0.0f, 0.0f,
                              GGML_PREC_F32, type_kv, type_kv),
          type_kv(type_kv), head_dim(head_dim) {
        GGML_ASSERT(head_dim % ggml_blck_size(type_kv) == 0);
    }

    std::string vars() override {
        return std::string("tcq_vec_") + ggml_type_name(type_kv) + "_d" + std::to_string(head_dim) + "_kv256_nq" + std::to_string(nb);
    }

    void initialize_tensors(ggml_context * ctx) override {
        const int64_t block_size = ggml_blck_size(type_kv);
        const size_t  block_bytes = ggml_type_size(type_kv);
        const size_t  row_size = ggml_row_size(type_kv, head_dim);
        const float norm_f32 = 1.0f;
        ggml_fp16_t norm_f16;
        ggml_fp32_to_fp16_row(&norm_f32, &norm_f16, 1);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != type_kv) { init_tensor_uniform(t); continue; }
            std::vector<uint8_t> data(ggml_nbytes(t), 0);
            GGML_ASSERT(t->ne[0] == head_dim);
            uint32_t seed = 0x1234567u;
            for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                uint8_t * row_data = data.data() + row * row_size;
                for (int64_t ib = 0; ib < head_dim / block_size; ++ib) {
                    uint8_t * block = row_data + ib * block_bytes;
                    memcpy(block, &norm_f16, sizeof(norm_f16));
                    for (size_t b = sizeof(norm_f16); b + 1 < block_bytes; ++b) {   // qs bytes, pad stays 0
                        seed = seed * 1664525u + 1013904223u;
                        block[b] = (uint8_t) (seed >> 24);
                    }
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
    }
};
```
Registrations, next to the turbo3 ones (~L9014) and the turbo4_vec ones (~L10650):
```cpp
    for (ggml_type tcq : {GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ}) {
        for (ggml_type idx_type : {GGML_TYPE_I32, GGML_TYPE_I64}) {
            for (int64_t ne0 : {128, 256, 512}) {
                for (int r : {1, 4}) {
                    test_cases.emplace_back(new test_set_rows_tcq(tcq, idx_type, ne0, 16, r, 0));
                }
            }
        }
        test_cases.emplace_back(new test_set_rows_tcq(tcq, GGML_TYPE_I32, 128, 4096, 1024, 1));
    }
    ...
    for (ggml_type tcq : {GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ}) {
        test_cases.emplace_back(new test_flash_attn_ext_tcq_vec(tcq, 128));
        test_cases.emplace_back(new test_flash_attn_ext_tcq_vec(tcq, 256));
        test_cases.emplace_back(new test_flash_attn_ext_tcq_vec(tcq, 128, 8));   // prefill-shaped
        test_cases.emplace_back(new test_flash_attn_ext_tcq_vec(tcq, 256, 8));
    }
```

- [ ] **Step 2: Run the tests to see them fail/skip**

The uppercase filter `SET_ROWS` matches only the exact op name. In Tasks 2, 4
and 8 require results for **both** `SET_ROWS_turbo2_tcq` and `SET_ROWS_turbo3_tcq`
with the regex below. Missing results fail the check. After implementation each
must report OK, including the I32 and I64 index cases.

Run: `cmake --build $BUILD --target test-backend-ops && $BUILD/bin/test-backend-ops test -b CPU -o 'SET_ROWS_turbo[23]_tcq' 2>&1 | grep -i tcq`
Expected: the CPU backend reports the new cases as not supported (no `from_float` in `type_traits_cpu` yet) or fails.

- [ ] **Step 3: CPU traits and dot products in `ggml/src/ggml-cpu/ggml-cpu.c`**

Forward declarations next to `ggml_vec_dot_turbo4_0_f32`:
```c
static void ggml_vec_dot_turbo3_tcq_f32(int n, float * GGML_RESTRICT s, size_t bs,
                                        const void * GGML_RESTRICT vx, size_t bx,
                                        const void * GGML_RESTRICT vy, size_t by, int nrc);
static void ggml_vec_dot_turbo2_tcq_f32(int n, float * GGML_RESTRICT s, size_t bs,
                                        const void * GGML_RESTRICT vx, size_t bx,
                                        const void * GGML_RESTRICT vy, size_t by, int nrc);
```
Traits after `[GGML_TYPE_TURBO4_0]`:
```c
    [GGML_TYPE_TURBO3_TCQ] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo3_tcq_ref,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_turbo3_tcq_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO2_TCQ] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo2_tcq_ref,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_turbo2_tcq_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
```
Definitions after `ggml_vec_dot_turbo4_0_f32` (the chunked generic impl dequantizes through `to_float`; block 128 <= `GGML_TQ_DOT_CHUNK` 256):
```c
static void ggml_vec_dot_turbo3_tcq_f32(int n, float * GGML_RESTRICT s, size_t bs,
                                        const void * GGML_RESTRICT vx, size_t bx,
                                        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    ggml_vec_dot_turbo_f32_impl(GGML_TYPE_TURBO3_TCQ, n, s, vx, vy);
}

static void ggml_vec_dot_turbo2_tcq_f32(int n, float * GGML_RESTRICT s, size_t bs,
                                        const void * GGML_RESTRICT vx, size_t bx,
                                        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    ggml_vec_dot_turbo_f32_impl(GGML_TYPE_TURBO2_TCQ, n, s, vx, vy);
}
```

- [ ] **Step 4: K/V side in `ggml/src/ggml-cpu/ops.cpp`**

Include `ggml-quants.h`. In `ggml_compute_forward_set_rows_impl` keep the
existing `from_float` pointer. Exclude TCQ from the scalar turbo group-size
global with `ggml_type_is_turbo(dst->type) && !is_tcq`. Resolve the side
locally before the row loops and use `encode_row` for all calls to
`from_float` there, including the F16 and BF16 conversion paths when present.

```cpp
    const bool is_tcq = ggml_type_is_turbo_tcq(dst->type);
    int32_t is_v = 0;
    if (is_tcq) {
        memcpy(&is_v, (const char *) dst->op_params + sizeof(int32_t), sizeof(is_v));
    }
    const float alpha = is_tcq ? ggml_turbo_tcq_alpha(is_v) : 1.0f;
    const auto encode_row = [=](const float * x, void * y, int64_t k) {
        switch (dst->type) {
            case GGML_TYPE_TURBO3_TCQ: quantize_row_turbo3_tcq_alpha(x, (block_turbo3_tcq *) y, k, alpha); break;
            case GGML_TYPE_TURBO2_TCQ: quantize_row_turbo2_tcq_alpha(x, (block_turbo2_tcq *) y, k, alpha); break;
            default: from_float(x, y, k); break;
        }
    };
```

In a fresh process set K/V alpha to 1.00/1.04. For both types, start parallel
K and V writes to separate tensors with the same nonzero input. Compare each
norm with its explicit-alpha reference. Repeat a standalone quantization after
a V write and require the same bytes as the K reference. This catches both
first-use races and a leaked side across calls.

- [ ] **Step 5: Run**

Run: `cmake --build $BUILD --target test-backend-ops test-turbo-quant && $BUILD/bin/test-backend-ops test -b CPU -o 'SET_ROWS_turbo[23]_tcq' 2>&1 | grep -E "tcq|Backend CPU" && $BUILD/bin/test-backend-ops test -b CPU -o FLASH_ATTN_EXT 2>&1 | grep -E "tcq_vec|Backend CPU"`
Expected: all TCQ cases `OK` on CPU (CPU vs CPU is the trivial pass; the value of these tests starts in Tasks 4/6/8).

- [ ] **Step 6: Commit**

```bash
git add ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-cpu/ops.cpp tests/test-backend-ops.cpp
git commit -m "cpu: TCQ KV types in type_traits_cpu, SET_ROWS K/V side from op_params[1]; backend-ops SET_ROWS/FA tests"
```

---

### Task 3: llama layer, CLI names, docs

**Files:**
- Modify: `src/llama-kv-cache.cpp` (all literal `TURBO3_0 || TURBO4_0 || TURBO2_0` triples: ~L109, 141, 158-159, 573, 584, 598, 629, 1926, 1960, 2000, 2053; `cpy_k` ~L2033, `cpy_v` ~L2084), `src/llama-graph.cpp` (~L2634-2635, 2712-2713, 2908, 2925, 3041, 3057, 3243, 3258), `src/llama-context.cpp` (~L4506-4508, 4526, 4544), `common/arg.cpp` (~L323), `tools/llama-bench/llama-bench.cpp` (~L602 and ~L628, both parsers), `docs/KV-cache-quantization.md`

**Interfaces:**
- Consumes: `ggml_type_is_turbo()` now including TCQ (Task 1).
- Produces: `-ctk turbo3_tcq -ctv turbo3_tcq` (and `turbo2_tcq`) accepted by all tools; SET_ROWS ops carry `op_params[1] = is_v`.

- [ ] **Step 1: Replace every literal triple with the predicate**

For each listed line, the mechanical rewrite is (example from `llama-kv-cache.cpp` L109):
```cpp
    const bool k_is_turbo = ggml_type_is_turbo(type_k);
```
and in `llama-graph.cpp` (L2634):
```cpp
        if (ggml_type_is_turbo(v->type)) {
            const bool k_is_turbo = ggml_type_is_turbo(k->type);
```
Verify nothing is left: `grep -n "GGML_TYPE_TURBO3_0 || \|GGML_TYPE_TURBO2_0 || \|GGML_TYPE_TURBO4_0 || " src/*.cpp` prints nothing.

- [ ] **Step 2: K/V side in `cpy_k` / `cpy_v`**

`cpy_k` (~L2033):
```cpp
    if (k_is_turbo) {
        const int32_t params[2] = { 128 /* wht_group: always 128 with zero-padding */, 0 /* is_v */ };
        memcpy(result->op_params, params, sizeof(params));
    }
```
`cpy_v` (~L2084):
```cpp
        if (v_is_turbo) {
            const int32_t params[2] = { 128, 1 /* is_v */ };
            memcpy(result->op_params, params, sizeof(params));
        }
```

- [ ] **Step 3: CLI names**

`common/arg.cpp` `kv_cache_types`: append `GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ,` after `GGML_TYPE_TURBO4_0,` (the name comes from `ggml_type_name`, so `turbo3_tcq` works without further changes).
`tools/llama-bench/llama-bench.cpp`, in both `ggml_type_from_name`-style parsers (L602 and L628 region):
```cpp
    if (s == "turbo3_tcq") { return GGML_TYPE_TURBO3_TCQ; }
    if (s == "turbo2_tcq") { return GGML_TYPE_TURBO2_TCQ; }
```

- [ ] **Step 4: Docs**

`docs/KV-cache-quantization.md` table rows:
```
| `turbo3_tcq` | `GGML_TYPE_TURBO3_TCQ` | TCQ3_ID | 52 | 3.25 | 4.92x |
| `turbo2_tcq` | `GGML_TYPE_TURBO2_TCQ` | TCQ2_ID | 36 | 2.25 | 7.11x |
```
plus a paragraph: TCQ = trellis-coded variant (Viterbi encode in SET_ROWS, window decode), env `TURBO_TCQ_ALPHA` / `TURBO_TCQ_ALPHA_V` (default 1.0), head_dim % 128 required, cannot be mixed with scalar turbo types in flash attention, credit spiritbuun.

- [ ] **Step 5: CPU smoke test (KV on CPU, small model)**

```bash
cmake --build $BUILD --target llama-completion llama-perplexity
$BUILD/bin/llama-completion -m /path/to/Qwen3-1.7B-Q8_0.gguf -ngl 0 -fa on -ctk turbo3_tcq -ctv turbo3_tcq -n 32 -no-cnv -p "The capital of Iceland is"
for kv in turbo3 turbo3_tcq; do $BUILD/bin/llama-perplexity -m /path/to/Qwen3-1.7B-Q8_0.gguf -f $WIKI -c 512 --chunks 2 -ngl 0 -fa on -ctk $kv -ctv $kv 2>&1 | grep "Final estimate"; done
```
Expected: coherent completion; `turbo3_tcq` PPL <= `turbo3` PPL on the two chunks (first quality signal; CPU-only so it is slow: budget ~10 min).

- [ ] **Step 6: Commit**

```bash
git add src/llama-kv-cache.cpp src/llama-graph.cpp src/llama-context.cpp common/arg.cpp tools/llama-bench/llama-bench.cpp docs/KV-cache-quantization.md
git commit -m "llama: route TCQ KV types through the turbo graph path; -ctk/-ctv turbo3_tcq/turbo2_tcq; op_params[1]=is_v"
```

---

### Task 4: SYCL SET_ROWS Viterbi encoder (kernel C)

**Files:**
- Modify: `ggml/src/ggml-sycl/turbo-quants.hpp` (device helpers, next to `dequantize_turbo3_0` ~L147), `ggml/src/ggml-sycl/set_rows.cpp` (new kernel after `set_rows_sycl_turbo2`, dispatch cases in `set_rows_sycl` switch ~L586), `ggml/src/ggml-sycl/ggml-sycl.cpp` (SET_ROWS supports_op ~L5809-5820)
- Test: `tests/test-sycl-turbo-correctness.cpp` (`probe_set_rows_turbo` gains a byte-exact mode; the `[2]` loop gains the TCQ types), `tests/test-backend-ops.cpp` (already has the cases)

**Interfaces:**
- Consumes: `TURBO3_TCQ_CODEBOOK`, `TURBO2_TCQ_CODEBOOK`, `TURBO_WHT_SIGNS1/2`, `ggml_turbo_tcq_alpha`, `WARP_SIZE` (16), `block_turbo{3,2}_tcq`.
- Produces: device helpers in `turbo-quants.hpp` used by Tasks 5-7: `template <int K_BITS> float tcq_codebook(int state)` and `template <int K_BITS, int L_BITS> int tcq_state_at(const uint8_t * qs, int t)`; `template <typename TIdx, typename block_t, int K_BITS, int L_BITS> void set_rows_sycl_tcq(...)`; SYCL SET_ROWS accepts TCQ dst types.

- [ ] **Step 1: Write the failing harness probe** (in `tests/test-sycl-turbo-correctness.cpp`)

Inside `probe_set_rows_turbo`, after both byte buffers exist and before the float compare, add a byte-exact gate for TCQ (the float compare stays as a second line):
```cpp
    if (ggml_type_is_turbo_tcq(type)) {
        // Cross-backend contract (spec): bitstream byte-identical, norm within 1 fp16 ulp.
        const size_t bsz = ggml_type_size(type);
        const size_t nblk = cpu_bytes.size() / bsz;
        size_t bad_qs = 0, bad_norm = 0;
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t * c = (const uint8_t *) cpu_bytes.data() + b * bsz;
            const uint8_t * s = (const uint8_t *) sycl_bytes.data() + b * bsz;
            if (memcmp(c + 2, s + 2, bsz - 2) != 0) bad_qs++;
            uint16_t cn, sn; memcpy(&cn, c, 2); memcpy(&sn, s, 2);
            if (cn >= 0x7c00 || sn >= 0x7c00 || cn > sn + 1 || sn > cn + 1) bad_norm++;
        }
        char lab2[96];
        snprintf(lab2, sizeof(lab2), "set_rows %s (bitstream exact)", name);
        printf("  %s: %zu blocks, %zu bitstream mismatches, %zu norm mismatches (>1 ulp)\n", lab2, nblk, bad_qs, bad_norm);
        printf("  [%s] %s\n", (bad_qs || bad_norm) ? "FAIL" : "PASS", lab2);
        if (bad_qs || bad_norm) ++g_failures;
    }
```
Also make the probe's `build` lambda write `op_params[1] = 0` (add `int32_t params[2] = {128, 0}; memcpy(result->op_params, params, sizeof(params));` in place of the single int copy). In `main()` section `[2]` add `probe_set_rows_turbo(cpu, sycl, GGML_TYPE_TURBO3_TCQ, "turbo3_tcq", K, 16); probe_set_rows_turbo(cpu, sycl, GGML_TYPE_TURBO2_TCQ, "turbo2_tcq", K, 16);` for each K in the existing loop, plus one case with `rows = 1` and one whose first row is all zeros (extend `gen_normal` call site: zero the first `K` floats when `type` is TCQ).

- [ ] **Step 2: Run it (expect SKIP)**

Run: `cmake --build $BUILD --target test-sycl-turbo-correctness && timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -i tcq`
Expected: `set_rows turbo3_tcq (quantize) ... SKIP (SYCL backend reports op unsupported)`.

- [ ] **Step 3a: Device helpers in `ggml/src/ggml-sycl/turbo-quants.hpp`** (next to `dequantize_turbo3_0`; shared by set_rows, convert, cpy, fattn-common, fattn-xmx)

```cpp
#include "../ggml-turbo-tcq-codebooks.h"

// TCQ: codebook by full trellis state, and the sliding-window state read (bits [k*t, k*t + L)).
// Both tables are `static const` arrays referenced from device code exactly like TURBO_CENTROIDS_3BIT.
template <int K_BITS>
static __dpct_inline__ float tcq_codebook(int state) {
    if constexpr (K_BITS == 3) { return TURBO3_TCQ_CODEBOOK[state]; } else { return TURBO2_TCQ_CODEBOOK[state]; }
}

template <int K_BITS, int L_BITS>
static __dpct_inline__ int tcq_state_at(const uint8_t * __restrict__ qs, int t) {
    const int bit_pos = t * K_BITS, byte_idx = bit_pos >> 3, bit_off = bit_pos & 7;
    const int raw = (int) qs[byte_idx] | ((int) qs[byte_idx + 1] << 8);
    return (raw >> bit_off) & ((1 << L_BITS) - 1);
}
```

- [ ] **Step 3b: Kernel in `ggml/src/ggml-sycl/set_rows.cpp`** (after `set_rows_sycl_turbo2`; validated core = `spikes/tcq_sycl_spike.cpp` kernel C; `set_rows.cpp` already includes `turbo-quants.hpp`)

```cpp
extern "C" float ggml_turbo_tcq_alpha(int is_v);   // libggml-base

// TCQ (trellis-coded) SET_ROWS: Viterbi encoder, 64 work-items per 128-element group.
// Work-item j owns predecessor block j (= state & 63) and its NOUT successor states j | (o << 6).
// Per step: one min over the NOUT contiguous predecessor costs, NOUT successor costs, one barrier.
// Backtrace: 64 bytes per step in SLM (exact, see spec section 2.3). Bit-exact vs the CPU reference on the
// A770 (spikes/tcq_sycl_spike.cpp, kernel C: 0.44 us/group throughput, ~90 us per launch latency).
template <typename TIdx, typename block_t, int K_BITS, int L_BITS>
static void set_rows_sycl_tcq(ggml_backend_sycl_context & ctx,
                              const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                              const float alpha) {
    GGML_TENSOR_BINARY_OP_LOCALS

    constexpr int NS = 1 << L_BITS, NOUT = 1 << K_BITS, LOW = L_BITS - K_BITS, NLOW = 1 << LOW;
    constexpr int NB = (LOW + 128 * K_BITS + 7) / 8;   // 49 (3-bit) or 33 (2-bit)
    static_assert(NLOW == 64, "kernel layout assumes 64 predecessor blocks (L - k == 6)");
    static_assert(sizeof(block_t) == 2 + NB + 1, "block layout: norm + qs + pad");

    const float * src0_d = (const float *) src0->data;
    const TIdx  * src1_d = (const TIdx *)  src1->data;
    block_t     * dst_d  = (block_t *)     dst->data;

    const int64_t s01 = nb01 / sizeof(float), s02 = nb02 / sizeof(float), s03 = nb03 / sizeof(float);
    const int64_t s10 = nb10 / sizeof(TIdx),  s11 = nb11 / sizeof(TIdx),  s12 = nb12 / sizeof(TIdx);

    GGML_ASSERT(ne00 % 128 == 0);
    const int64_t n_groups_per_row = ne00 / 128;
    const int64_t n_groups = n_groups_per_row * ne01 * ne02 * ne03;
    if (n_groups == 0) return;

    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1>   x(128, cgh);
        sycl::local_accessor<float, 1>   cost(NS, cgh);
        sycl::local_accessor<float, 1>   cost_b(NS, cgh);
        sycl::local_accessor<uint8_t, 1> bt(128 * NLOW, cgh);
        sycl::local_accessor<uint8_t, 1> outs(128, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(n_groups * NLOW, NLOW),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int     j  = item.get_local_id(0);
                const int64_t g  = item.get_group(0);
                auto          wg = item.get_group();

                // ---- index prologue: identical to set_rows_sycl_turbo3 ----
                const int64_t i_grp = g % n_groups_per_row;
                int64_t tmp = g / n_groups_per_row;
                const int64_t i01l = tmp % ne01;
                tmp = tmp / ne01;
                const int64_t i02l = tmp % ne02;
                const int64_t i03l = tmp / ne02;
                const int64_t i11l = i02l % ne11;
                const int64_t i12l = i03l % ne12;
                const int64_t dst_row = *(src1_d + i01l * s10 + i11l * s11 + i12l * s12);
                // dst_row is work-group-uniform: early return keeps barrier participation uniform
                if (dst_row < 0 || dst_row >= ne1) return;
                const float * src_row = src0_d + i01l * s01 + i02l * s02 + i03l * s03 + i_grp * 128;
                block_t * blk = (block_t *) ((char *) dst_d + dst_row * nb1 + i02l * nb2 + i03l * nb3) + i_grp;

                // ---- norm, normalize, signs1 (2 elements per work-item) ----
                float sq = 0.0f;
                for (int e = 0; e < 2; e++) { const float v = src_row[2 * j + e]; x[2 * j + e] = v; sq += v * v; }
                const float gnorm = sycl::sqrt(sycl::reduce_over_group(wg, sq, sycl::plus<float>()));
                const float inv   = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
                for (int e = 0; e < 2; e++) { const int i = 2 * j + e; x[i] = x[i] * inv * TURBO_WHT_SIGNS1[i]; }
                item.barrier(sycl::access::fence_space::local_space);

                // ---- FWHT: 64 butterflies per stage, exactly one per work-item ----
                for (int h = 1; h < 128; h *= 2) {
                    const int jj = (j / h) * (2 * h) + (j % h);
                    const float a = x[jj], b = x[jj + h];
                    x[jj] = a + b; x[jj + h] = a - b;
                    item.barrier(sycl::access::fence_space::local_space);
                }
                constexpr float inv_sqrt_128 = 0.08838834764831845f;
                for (int e = 0; e < 2; e++) { const int i = 2 * j + e; x[i] *= inv_sqrt_128 * TURBO_WHT_SIGNS2[i]; }

                // ---- Viterbi init: free initial state ----
                for (int o = 0; o < NOUT; o++) cost[j | (o << LOW)] = 0.0f;
                float cbl[NOUT];
                for (int o = 0; o < NOUT; o++) cbl[o] = tcq_codebook<K_BITS>(j | (o << LOW));
                item.barrier(sycl::access::fence_space::local_space);

                // ---- forward pass, double-buffered costs ----
                for (int t = 0; t < 128; t++) {
                    const float * rd = (t & 1) ? &cost_b[0] : &cost[0];
                    float       * wr = (t & 1) ? &cost[0]   : &cost_b[0];
                    const float xt = x[t];
                    const int base = j << K_BITS;
                    float best = 1e30f; int bp = 0;
                    for (int p = 0; p < NOUT; p++) { const float c = rd[base | p]; if (c < best) { best = c; bp = p; } }
                    bt[t * NLOW + j] = (uint8_t) bp;
                    for (int o = 0; o < NOUT; o++) { const float d = xt - cbl[o]; wr[j | (o << LOW)] = best + d * d; }
                    item.barrier(sycl::access::fence_space::local_space);
                }
                // 128 steps (even) -> final costs are in cost[]

                // ---- argmin, lowest index on ties (matches the CPU reference) ----
                float bc = 1e30f; int bs = 0;
                for (int o = 0; o < NOUT; o++) { const int s = j | (o << LOW); if (cost[s] < bc) { bc = cost[s]; bs = s; } }
                const float gmin = sycl::reduce_over_group(wg, bc, sycl::minimum<float>());
                const int best_state = sycl::reduce_over_group(wg, (bc == gmin) ? bs : NS, sycl::minimum<int>());

                // ---- backtrack (all work-items redundantly; uniform control flow) ----
                int state = best_state;
                for (int t = 127; t >= 0; t--) {
                    if (j == 0) outs[t] = (uint8_t) (state >> LOW);
                    const int p = bt[t * NLOW + (state & (NLOW - 1))];
                    state = ((state & (NLOW - 1)) << K_BITS) | p;
                }
                const int init = state;
                item.barrier(sycl::access::fence_space::local_space);

                // ---- reconstruction norm: replay the state recurrence up to this work-item's 2 elements ----
                int st = init; float rs = 0.0f;
                for (int u = 0; u <= 2 * j + 1; u++) {
                    st = (st >> K_BITS) | (((int) outs[u]) << LOW);
                    if (u >= 2 * j) { const float c = tcq_codebook<K_BITS>(st); rs += c * c; }
                }
                const float rn = sycl::sqrt(sycl::reduce_over_group(wg, rs, sycl::plus<float>()));

                // ---- pack: 6-bit prefix + 128 k-bit symbols, LSB-first ----
                if (j == 0) {
                    float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
                    corrected *= alpha;
                    for (int b = 0; b < NB; b++) blk->qs[b] = 0;
                    blk->qs[0] = (uint8_t) ((init >> K_BITS) & (NLOW - 1));
                    for (int t = 0; t < 128; t++) {
                        const int bp = LOW + t * K_BITS, bi = bp / 8, bo = bp % 8;
                        const int o = outs[t] & (NOUT - 1);
                        blk->qs[bi] |= (uint8_t) (o << bo);
                        if (bo + K_BITS > 8) blk->qs[bi + 1] |= (uint8_t) (o >> (8 - bo));
                    }
                    blk->pad  = 0;
                    blk->norm = sycl::half(corrected);
                }
            });
    });

    GGML_UNUSED(ne10); GGML_UNUSED(ne13); GGML_UNUSED(nb00); GGML_UNUSED(nb13);
}
```
Dispatch cases in `set_rows_sycl` (after `case GGML_TYPE_TURBO4_0:`):
```cpp
        case GGML_TYPE_TURBO3_TCQ: {
            int32_t is_v = 0;
            memcpy(&is_v, (const char *) dst->op_params + sizeof(int32_t), sizeof(int32_t));
            set_rows_sycl_tcq<TIdx, block_turbo3_tcq, 3, 9>(ctx, src0, src1, dst, ggml_turbo_tcq_alpha(is_v));
        } break;
        case GGML_TYPE_TURBO2_TCQ: {
            int32_t is_v = 0;
            memcpy(&is_v, (const char *) dst->op_params + sizeof(int32_t), sizeof(int32_t));
            set_rows_sycl_tcq<TIdx, block_turbo2_tcq, 2, 8>(ctx, src0, src1, dst, ggml_turbo_tcq_alpha(is_v));
        } break;
```

- [ ] **Step 4: supports_op in `ggml/src/ggml-sycl/ggml-sycl.cpp`** (SET_ROWS, ~L5809 and ~L5818)

```cpp
                if ((ggml_type_is_turbo(op->type)) && op->src[0]->ne[0] % 128 != 0) {
                    return false;
                }
```
and add `op->type == GGML_TYPE_TURBO3_TCQ || op->type == GGML_TYPE_TURBO2_TCQ ||` to the accepted-type list.

- [ ] **Step 5: Run harness + backend-ops on SYCL**

```bash
cmake --build $BUILD --target test-sycl-turbo-correctness test-backend-ops
timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -E "tcq|GATE-FAIL"
timeout 600 $BUILD/bin/test-backend-ops test -b SYCL0 -o 'SET_ROWS_turbo[23]_tcq' 2>&1 | grep -E "TCQ|tcq|Backend SYCL0"
```
Expected: `set_rows turbo3_tcq (bitstream exact): N blocks, 0 bitstream mismatches, 0 norm mismatches`; same for turbo2_tcq; zero-row case decodes to zeros; after Task 5 adds CPY, backend-ops `SET_ROWS_turbo3_tcq` and `SET_ROWS_turbo2_tcq` cases `OK` for ne0 128/256/512, both index types, random ids.

Add a device-only scatter check for each type and both index widths. Use a
two-slice destination filled with a known byte pattern. In the first slice
try `-1`, the destination row count, and (I64 only) `(1LL << 32) + 1`. Check
the entire buffer including the next slice against the original after each
invalid write. A separate valid index must change the selected row. Do not
run invalid IDs through the CPU reference, which asserts on them.

- [ ] **Step 6: Commit**

```bash
git add ggml/src/ggml-sycl/turbo-quants.hpp ggml/src/ggml-sycl/set_rows.cpp ggml/src/ggml-sycl/ggml-sycl.cpp tests/test-sycl-turbo-correctness.cpp
git commit -m "sycl: TCQ SET_ROWS Viterbi encoder (64 work-items per group, SLM backtrace), bit-exact vs CPU"
```

---

### Task 5: SYCL dequant paths (GET_ROWS, CPY, to_fp16/to_fp32)

**Files:**
- Modify: `ggml/src/ggml-sycl/turbo-quants.hpp` (next to `dequantize_turbo3_0` ~L147), `ggml/src/ggml-sycl/convert.cpp` (kernels ~L660-700, `dequantize_turbo_nc_sycl` ~L720, three switches ~L816/909/964), `ggml/src/ggml-sycl/cpy.cpp` (~L188 `cpy_blck_turbo3_0_f32`, `ggml_cpy_turbo3_0_f32_sycl` ~L280, dispatch ~L1371), `ggml/src/ggml-sycl/getrows.cpp` (gather decoders and dispatch), `ggml/src/ggml-sycl/ggml-sycl.cpp` (GET_ROWS / CPY supports_op lists), `tests/test-backend-ops.cpp` (gather and copy cases)

**Interfaces:**
- Consumes: `tcq_codebook<K_BITS>`, `tcq_state_at<K_BITS, L_BITS>` from `turbo-quants.hpp` (Task 4 step 3a).
- Produces: `turbo3_tcq_dequant_element(const block_turbo3_tcq*, int j, float norm)`, `turbo2_tcq_dequant_element(...)` (device-inline), `dequantize_row_turbo{3,2}_tcq_sycl`, `ggml_cpy_turbo{3,2}_tcq_f32_sycl`.

- [ ] **Step 1: Failing probes**

Register both types explicitly in `tests/test-backend-ops.cpp`. The 256-column
case reads two blocks per row. Keep the I32 indices and F32 output of `test_get_rows`.

```cpp
    for (ggml_type tcq : {GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ}) {
        test_cases.emplace_back(new test_get_rows(tcq, 256, 8, 4));
        test_cases.emplace_back(new test_cpy(tcq, GGML_TYPE_F32, {256, 8, 1, 1}));
    }
```

In the harness `[1]` loop add `probe_dequant(cpu, sycl, GGML_TYPE_TURBO3_TCQ, "turbo3_tcq", K);` (+ turbo2_tcq). Run: expect SKIP/unsupported.

- [ ] **Step 2: Element decoders in `turbo-quants.hpp`** (below the Task 4 helpers)

```cpp
inline float turbo3_tcq_dequant_element(const block_turbo3_tcq * __restrict__ x, int j, float norm) {
    return tcq_codebook<3>(tcq_state_at<3, 9>(x->qs, j)) * norm;
}
inline float turbo2_tcq_dequant_element(const block_turbo2_tcq * __restrict__ x, int j, float norm) {
    return tcq_codebook<2>(tcq_state_at<2, 8>(x->qs, j)) * norm;
}
```

- [ ] **Step 3: `convert.cpp`**

Kernels (copy of `dequantize_block_turbo3_0_kernel` / `dequantize_row_turbo3_0_sycl` with the TCQ block, `QK_TURBO3_TCQ`, and `turbo3_tcq_dequant_element`):
```cpp
template <typename dst_t>
static void dequantize_block_turbo3_tcq_kernel(const void * __restrict__ vx, dst_t * __restrict__ y,
                                               const int64_t k, const sycl::nd_item<3> & item) {
    const int64_t ib = item.get_group(2);
    const int j = item.get_local_id(2);
    const auto * x = static_cast<const block_turbo3_tcq *>(vx) + ib;
    const int64_t y_offset = ib * QK_TURBO3_TCQ;
    if (y_offset + j >= k) return;
    const float norm = static_cast<float>(x->norm);
    y[y_offset + j] = static_cast<dst_t>(turbo3_tcq_dequant_element(x, j, norm));
}
template <typename dst_t>
static void dequantize_row_turbo3_tcq_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k > 0 && k % QK_TURBO3_TCQ == 0);
    const int64_t nb = k / QK_TURBO3_TCQ;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, QK_TURBO3_TCQ), sycl::range<3>(1, 1, QK_TURBO3_TCQ)),
        [=](sycl::nd_item<3> item) { dequantize_block_turbo3_tcq_kernel(vx, y, k, item); });
}
```
(same pair for `turbo2_tcq`). In `dequantize_turbo_nc_sycl` extend the `if constexpr` chain:
```cpp
        } else if constexpr (std::is_same_v<Block, block_turbo3_tcq>) {
            value = turbo3_tcq_dequant_element(block, j, norm);
        } else if constexpr (std::is_same_v<Block, block_turbo2_tcq>) {
            value = turbo2_tcq_dequant_element(block, j, norm);
```
Switch cases in `ggml_get_to_fp16_sycl`, `ggml_get_to_fp32_sycl`, `ggml_get_to_fp16_nc_sycl`:
```cpp
        case GGML_TYPE_TURBO3_TCQ: return dequantize_row_turbo3_tcq_sycl;              // fp16 / fp32 tables
        case GGML_TYPE_TURBO2_TCQ: return dequantize_row_turbo2_tcq_sycl;
        case GGML_TYPE_TURBO3_TCQ: return dequantize_turbo_nc_sycl<block_turbo3_tcq, QK_TURBO3_TCQ>;   // nc table
        case GGML_TYPE_TURBO2_TCQ: return dequantize_turbo_nc_sycl<block_turbo2_tcq, QK_TURBO2_TCQ>;
```

- [ ] **Step 4: `cpy.cpp`**

Block copy helper next to `cpy_blck_turbo3_0_f32` (~L180):
```cpp
static __dpct_inline__ void cpy_blck_turbo3_tcq_f32(const char * cxi, char * cdsti) {
    const block_turbo3_tcq * xi = (const block_turbo3_tcq *) cxi;
    float * cdstf = (float *) cdsti;
    const float norm = static_cast<float>(xi->norm);
    for (int j = 0; j < QK_TURBO3_TCQ; j++) cdstf[j] = turbo3_tcq_dequant_element(xi, j, norm);
}
```
Launcher `ggml_cpy_turbo3_tcq_f32_sycl` = copy of `ggml_cpy_turbo3_0_f32_sycl` with `cpy_q_f32<cpy_blck_turbo3_tcq_f32, QK_TURBO3_TCQ>`; dispatch branch after the turbo4 one:
```cpp
    } else if (src0->type == GGML_TYPE_TURBO3_TCQ && src1->type == GGML_TYPE_F32) {
        ggml_cpy_turbo3_tcq_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
```
(same for turbo2_tcq). Same-type TCQ->TCQ copies go through the existing raw-bytes path if the fork has one for turbo; otherwise add `src0->type == src1->type && ggml_type_is_turbo_tcq(src0->type)` to that branch.

- [ ] **Step 5: GET_ROWS gather and support checks**

Include `turbo-quants.hpp` in `getrows.cpp`. GET_ROWS has its own gather
dispatch. The `convert.cpp` registration covers a different path. Use the
`get_rows_sycl_f32` contract with `qr = 1` to return adjacent elements.

```cpp
static inline void dequantize_turbo3_tcq_f32(const void * src, int64_t ib, int j, float & a, float & b) {
    const auto * block = static_cast<const block_turbo3_tcq *>(src) + ib;
    const float norm = static_cast<float>(block->norm);
    a = turbo3_tcq_dequant_element(block, j, norm);
    b = turbo3_tcq_dequant_element(block, j + 1, norm);
}

static inline void dequantize_turbo2_tcq_f32(const void * src, int64_t ib, int j, float & a, float & b) {
    const auto * block = static_cast<const block_turbo2_tcq *>(src) + ib;
    const float norm = static_cast<float>(block->norm);
    a = turbo2_tcq_dequant_element(block, j, norm);
    b = turbo2_tcq_dequant_element(block, j + 1, norm);
}
```

Add both cases to `ggml_sycl_op_get_rows` alongside `GGML_TYPE_Q2_K`.

```cpp
        case GGML_TYPE_TURBO3_TCQ:
            get_rows_sycl_f32<QK_TURBO3_TCQ, 1, dequantize_turbo3_tcq_f32>(
                ctx, dst->src[0], dst->src[1], dst, (const float *) dst->src[0]->data,
                src1_i32, (float *) dst->data, ctx.stream());
            break;
        case GGML_TYPE_TURBO2_TCQ:
            get_rows_sycl_f32<QK_TURBO2_TCQ, 1, dequantize_turbo2_tcq_f32>(
                ctx, dst->src[0], dst->src[1], dst, (const float *) dst->src[0]->data,
                src1_i32, (float *) dst->data, ctx.stream());
            break;
```

In `ggml_backend_sycl_device_supports_op` add the two source types to the
`GGML_OP_GET_ROWS` switch for I32 indices and F32 output. Extend CPY only
for the conversions implemented in Step 4.

- [ ] **Step 6: Run**

```bash
cmake --build $BUILD --target test-sycl-turbo-correctness test-backend-ops
timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -E "dequant.*tcq|GATE-FAIL"
timeout 600 $BUILD/bin/test-backend-ops test -b SYCL0 -o CPY 2>&1 | grep -E "tcq|Backend"
timeout 600 $BUILD/bin/test-backend-ops test -b SYCL0 -o GET_ROWS 2>&1 | grep -E "tcq|Backend"
```
Expected: dequant probes PASS (STD tolerance: identical decode math), require a SYCL0 OK result for each of CPY and GET_ROWS with each TCQ type. Fail on missing or unsupported cases. Rerun the Task 4 backend tests now that their final F32 copy is available.

- [ ] **Step 7: Commit**

```bash
git add ggml/src/ggml-sycl/turbo-quants.hpp ggml/src/ggml-sycl/convert.cpp ggml/src/ggml-sycl/getrows.cpp ggml/src/ggml-sycl/cpy.cpp tests/test-backend-ops.cpp ggml/src/ggml-sycl/ggml-sycl.cpp tests/test-sycl-turbo-correctness.cpp
git commit -m "sycl: TCQ dequant for get_rows/cpy/to_fp16 (window decode + codebook)"
```

---

### Task 6: SYCL flash-attention VEC path

**Files:**
- Create: 12 instance files under `ggml/src/ggml-sycl/template-instances/` (listed in File structure)
- Modify: `ggml/src/ggml-sycl/fattn-common.hpp` (new K-dot/V-dequant before `get_vec_dot_KQ` ~L895; dispatch cases ~L908/L934), `ggml/src/ggml-sycl/fattn-vec.hpp` (predicates ~L94-96; extern decls after ~L767), `ggml/src/ggml-sycl/fattn.cpp` (`FATTN_VEC_CASE` list under `GGML_SYCL_TURBO_QUANT` ~L95+; `ggml_sycl_get_best_fattn_kernel` ~L294-340 and the XMX gate)
- Test: `tests/test-sycl-turbo-correctness.cpp` section `[5]`; `tests/test-backend-ops.cpp` FA cases from Task 2

**Interfaces:**
- Consumes: `tcq_state_at<K_BITS, L_BITS>` and `tcq_codebook<K_BITS>` from `turbo-quants.hpp` (Task 4 step 3a; `fattn-common.hpp` already includes `turbo-quants.hpp`), `ggml_sycl_mad`, `make_half2`, `make_float2`, `ggml_sycl_get_max_cpy_bytes`.
- Produces: `vec_dot_fattn_vec_KQ_turbo3_tcq<D, nthreads>`, `vec_dot_fattn_vec_KQ_turbo2_tcq<D, nthreads>`, `dequantize_V_turbo3_tcq<T, ne>`, `dequantize_V_turbo2_tcq<T, ne>`, instantiated `ggml_sycl_flash_attn_ext_vec_case<D, K, V>` for the 12 pairs x D in {128,256,512}.

- [ ] **Step 1: Failing harness probes** (section `[5]`, under `LLAMA_TEST_TURBO_FA=1`)

```cpp
            for (ggml_type tcq : { GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ }) {
                const char * nm = (tcq == GGML_TYPE_TURBO3_TCQ) ? "turbo3_tcq" : "turbo2_tcq";
                probe_flash_attn(cpu, sycl, tcq, nm, 128, n_q, path, Exp::GATE, /*force=*/false);
                probe_flash_attn(cpu, sycl, tcq, nm, 128, n_q, path, Exp::GATE, /*force=*/false, /*nh_q=*/4, /*nh_kv=*/1);
                probe_flash_attn(cpu, sycl, tcq, nm, 256, n_q, path, Exp::GATE, /*force=*/false);
            }
```
Add a probe that takes separate K and V types. Run the 12 ordered pairs in
Step 4 against the CPU using supported shapes, including canonical Q8_0 K
with TCQ2 V after auto-asymmetry. Keep the existing layout checks.

For Review Focus 4 build a valid D=128, 256-key, one-query FA node with
K = `GGML_TYPE_TURBO3_TCQ` and V = `GGML_TYPE_TURBO3_0`. Check the FA node
itself before the graph walk. Never dispatch it. Require the same shape with
TCQ3 on both sides to be supported so unrelated shape failures cannot pass.

```cpp
    const bool rejected = ggml_backend_supports_op(sycl, allowed_fa) &&
                         !ggml_backend_supports_op(sycl, forbidden_fa);
    printf("  [%s] TCQ3 K / scalar turbo3 V rejected\n", rejected ? "PASS" : "FAIL");
    if (!rejected) ++g_failures;
```

Record expected rejection as PASS. Calling `skip()` increments `g_skips` and
fails the Task 9 strict gate.

- [ ] **Step 2: Run before implementation** - `LLAMA_TEST_TURBO_FA=1 timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -i tcq`. Expect the positive control to fail until TCQ support lands.

- [ ] **Step 3: `fattn-common.hpp`** (insert before `get_vec_dot_KQ`)

```cpp
// ---- TCQ K dot products: sliding-window state -> codebook lookup, same thread mapping as turbo3 ----
template <int D, int nthreads, int K_BITS, int L_BITS, typename block_t>
static __dpct_inline__ float vec_dot_fattn_vec_KQ_tcq(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {
    const block_t * K_tcq = (const block_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2) % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / 128;
            const int j0    = elem0 % 128;

            const float norm = static_cast<float>(K_tcq[ib].norm);

            sycl::float2 kv;
            kv.x() = tcq_codebook<K_BITS>(tcq_state_at<K_BITS, L_BITS>(K_tcq[ib].qs, j0    )) * norm;
            kv.y() = tcq_codebook<K_BITS>(tcq_state_at<K_BITS, L_BITS>(K_tcq[ib].qs, j0 + 1)) * norm;

#ifdef GGML_SYCL_F16
            const sycl::half2 qv = ((const sycl::half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_sycl_mad(sum, kv, qv.template convert<float, sycl::rounding_mode::automatic>());
#else
            const sycl::float2 qv = ((const sycl::float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            sum += kv.x() * qv.x() + kv.y() * qv.y();
#endif // GGML_SYCL_F16
        }
    }

    return sum;
}

template <int D, int nthreads>
static __dpct_inline__ float vec_dot_fattn_vec_KQ_turbo3_tcq(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {
    return vec_dot_fattn_vec_KQ_tcq<D, nthreads, 3, 9, block_turbo3_tcq>(K_c, Q_v, Q_q8, Q_ds_v);
}
template <int D, int nthreads>
static __dpct_inline__ float vec_dot_fattn_vec_KQ_turbo2_tcq(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {
    return vec_dot_fattn_vec_KQ_tcq<D, nthreads, 2, 8, block_turbo2_tcq>(K_c, Q_v, Q_q8, Q_ds_v);
}

// ---- TCQ V dequantize: ne consecutive elements starting at i0 ----
template <typename T, int ne, int K_BITS, int L_BITS, typename block_t>
static __dpct_inline__ void dequantize_V_tcq(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_t * x = (const block_t *) vx;

    const int64_t ib   = i0 / 128;
    const int     j0   = i0 % 128;
    const float   norm = static_cast<float>(x[ib].norm);

    static_assert(ne == 2 || ne == 4, "bad ne");
    float v[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        v[l] = tcq_codebook<K_BITS>(tcq_state_at<K_BITS, L_BITS>(x[ib].qs, j0 + l)) * norm;
    }

#ifdef GGML_SYCL_F16
    if constexpr (std::is_same_v<T, sycl::half>) {
#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((sycl::half2 *) dst)[l0 / 2] = make_half2(sycl::half(v[l0]), sycl::half(v[l0 + 1]));
        }
    } else
#endif // GGML_SYCL_F16
    if constexpr (std::is_same_v<T, float>) {
#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((sycl::float2 *) dst)[l0 / 2] = make_float2(v[l0], v[l0 + 1]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __dpct_inline__ void dequantize_V_turbo3_tcq(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    dequantize_V_tcq<T, ne, 3, 9, block_turbo3_tcq>(vx, dst, i0);
}
template <typename T, int ne>
static __dpct_inline__ void dequantize_V_turbo2_tcq(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    dequantize_V_tcq<T, ne, 2, 8, block_turbo2_tcq>(vx, dst, i0);
}
```
Dispatch cases:
```cpp
    } else if constexpr (type_K == GGML_TYPE_TURBO3_TCQ) {
        return vec_dot_fattn_vec_KQ_turbo3_tcq<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO2_TCQ) {
        return vec_dot_fattn_vec_KQ_turbo2_tcq<D, nthreads>;
    ...
    } else if constexpr (type_V == GGML_TYPE_TURBO3_TCQ) {
        return dequantize_V_turbo3_tcq<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO2_TCQ) {
        return dequantize_V_turbo2_tcq<T, ne>;
```

- [ ] **Step 4: `fattn-vec.hpp`**

Predicates (~L94-96):
```cpp
    constexpr bool K_is_tcq   = (type_K == GGML_TYPE_TURBO3_TCQ || type_K == GGML_TYPE_TURBO2_TCQ);
    constexpr bool V_is_tcq   = (type_V == GGML_TYPE_TURBO3_TCQ || type_V == GGML_TYPE_TURBO2_TCQ);
    constexpr bool K_is_turbo = (type_K == GGML_TYPE_TURBO2_0 || type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO4_0 || K_is_tcq);
    constexpr bool V_is_turbo = (type_V == GGML_TYPE_TURBO2_0 || type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_TURBO4_0 || V_is_tcq);
```
Keep `n_centroids_lut = 0`. For TCQ K use the existing quantized-K mapping
`nthreads_KQ = min(D/4, warp_size)`. On the A770 this gives 16 lanes at
D=128/256/512, with 4/8/16 Q pairs per lane in `Q_reg`. Keep `Q_q8_1 = false`
for TCQ K and `V_rows_per_thread = 4` for TCQ V. Preserve the existing F16
and Q8_0 rules on the other side of a mixed pair.

Add the extern declarations after the turbo4 block.

```cpp
// TCQ: D in {128, 256, 512} only (block = 128 elements)
#define EXTERN_DECL_FATTN_VEC_TCQ(type_K, type_V) \
    extern DECL_FATTN_VEC_CASE(128, type_K, type_V); \
    extern DECL_FATTN_VEC_CASE(256, type_K, type_V); \
    extern DECL_FATTN_VEC_CASE(512, type_K, type_V);
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO3_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_TURBO2_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_TURBO3_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_F16,        GGML_TYPE_TURBO3_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_Q8_0,       GGML_TYPE_TURBO3_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_F16,        GGML_TYPE_TURBO2_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_Q8_0,       GGML_TYPE_TURBO2_TCQ)
EXTERN_DECL_FATTN_VEC_TCQ(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_Q8_0)
#undef EXTERN_DECL_FATTN_VEC_TCQ
```

- [ ] **Step 5: Instance files and dispatch**

Each of the 12 files, e.g. `template-instances/fattn-vec-instance-turbo3_tcq-turbo3_tcq.cpp` (CMake GLOBs `fattn-vec*.cpp`, so a new file is picked up on reconfigure):
```cpp
// TCQ flash-attention VEC instances. D=64 is impossible (block = 128 elements).

#include "../fattn-vec.hpp"

DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO3_TCQ);
DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO3_TCQ);
DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO3_TCQ);
```
In `ggml_sycl_flash_attn_ext_vec` add a block shared by both builds of
`GGML_SYCL_FA_ALL_QUANTS` before the unmatched-pair abort. The existing
`FATTN_VEC_CASES_TURBO_D` macro expands each pair to D=128/256/512.

```cpp
#ifdef GGML_SYCL_TURBO_QUANT
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO3_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_TURBO2_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_TURBO2_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_TURBO3_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_F16)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_F16,        GGML_TYPE_TURBO3_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_Q8_0,       GGML_TYPE_TURBO3_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_TCQ, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_F16)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_F16,        GGML_TYPE_TURBO2_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_Q8_0,       GGML_TYPE_TURBO2_TCQ)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_TCQ, GGML_TYPE_Q8_0)
#endif
```

Keep the selector and compiled matrix identical. On the September branch
extend `K_is_turbo`, `V_is_turbo` and the K switch to cover both TCQ types.
On `51c97cfa4` extend the turbo branch's `supported` allowlist instead.
Before selecting VEC, reject all uncompiled pairs and dimensions. Keep
the existing mask, head size, KV tail and quants-first exclusions.

```cpp
    const auto tcq_partner = [](ggml_type type) {
        return ggml_type_is_turbo_tcq(type) || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
    };
    if (ggml_type_is_turbo_tcq(K->type) || ggml_type_is_turbo_tcq(V->type)) {
        const int64_t d = Q->ne[0];
        if (!tcq_partner(K->type) || !tcq_partner(V->type) || d != K->ne[0] || d != V->ne[0] ||
            (d != 128 && d != 256 && d != 512)) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
```

Keep the `GGML_SYCL_TURBO_QUANT` build guard. Exclude TCQ from the same-type
XMX opt-in with `&& !ggml_type_is_turbo_tcq(K->type)` until Task 7 lands.

- [ ] **Step 6: Run**

```bash
cmake -S $SRC -B $BUILD   # reconfigure: new instance files
cmake --build $BUILD --target test-sycl-turbo-correctness test-backend-ops llama-cli
LLAMA_TEST_TURBO_FA=1 timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -iE "tcq|GATE-FAIL|XPASS"
timeout 600 $BUILD/bin/test-backend-ops test -b SYCL0 -o FLASH_ATTN_EXT 2>&1 | grep -E "tcq_vec|Backend SYCL0"
timeout 600 $BUILD/bin/llama-cli -m $MODEL -ngl 99 -fa on -ctk turbo3_tcq -ctv turbo3_tcq -n 64 -no-cnv -p "Write one sentence about Reykjavik."
```
Expected: TCQ FA probes PASS at d=128 (incl. GQA 4:1) and d=256; forbidden tcq3/turbo3 rejection PASS, no skip or dispatch; backend-ops FA cases OK for both TCQ types, d=128/256, nq=1 and nq=8; coherent llama-cli output on the A770.

- [ ] **Step 7: Commit**

```bash
git add ggml/src/ggml-sycl/fattn-common.hpp ggml/src/ggml-sycl/fattn-vec.hpp ggml/src/ggml-sycl/fattn.cpp ggml/src/ggml-sycl/template-instances/fattn-vec-instance-*tcq*.cpp tests/test-sycl-turbo-correctness.cpp
git commit -m "sycl: TCQ flash-attention VEC path (window-decode K-dot and V-dequant, 12 K/V pairings, D=128/256/512)"
```

---

### Task 7 (optional): SYCL XMX tile-loader kinds

**Files:** `ggml/src/ggml-sycl/fattn-xmx.cpp` (enum ~L22, `xmx_load_kv` ~L24-42, `kv_kind` lambda ~L229, `submit_xmx` switch ~L215), `ggml/src/ggml-sycl/fattn.cpp` (remove the `!ggml_type_is_turbo_tcq` XMX exclusion from Task 6).

- [ ] Add `XMX_TCQ3 = 5, XMX_TCQ2 = 6` to `xmx_kv_kind`; two `else if constexpr` branches in `xmx_load_kv` returning `sycl::half(turbo3_tcq_dequant_element(b, d % 128, (float) b->norm))` / `turbo2_tcq_dequant_element`; two `case` lines in `kv_kind`; two `submit_xmx<D, Br, Bc, XMX_TCQ3, XMX_TCQ3>` / `XMX_TCQ2` cases.
- [ ] Run: `GGML_SYCL_FA_XMX=1 LLAMA_TEST_TURBO_FA=1 timeout 600 $BUILD/bin/test-sycl-turbo-correctness 2>&1 | grep -E "tcq|XMX"` -> PASS on the XMX route; `llama-bench` A/B XMX vs VEC for `turbo3_tcq` at `-d 8192` (record; VEC is expected to remain faster as it does for scalar turbo).
- [ ] Commit: `git commit -am "sycl: TCQ kinds for the opt-in XMX flash-attention tile loader"`.

---

### Task 8: Vulkan (ANV on A770)

**Files:**
- Create: `ggml/src/ggml-vulkan/vulkan-shaders/tcq_codebooks.glsl`, `dequant_turbo3_tcq.comp`, `dequant_turbo2_tcq.comp`
- Modify: `vulkan-shaders/types.glsl` (after the turbo2 block ~L1897), `fa_types.glsl` (ids L8-12, `fa_block_elems`), `dequant_funcs.glsl` (after the turbo3 section ~L775), `copy_to_quant.comp` (new TCQ `#elif` after the turbo4 main), `flash_attn_dequant.glsl` (views, macros, switch cases), `vulkan-shaders-gen.cpp` (~L841-897 and the `dst` list ~L902), `ggml-vulkan.cpp` (pipeline registrations ~L5466-5636, `ggml_vk_get_cpy_pipeline` ~L9125, SET_ROWS dispatch sizing ~L12383, supports_op ~L18392-18530)
- Test: `tests/test-backend-ops.cpp` cases from Tasks 2 and 5 run with `-b Vulkan0` and the device-only scatter check from Task 4.

**Interfaces:**
- Produces: GLSL `block_turbo3_tcq`, `block_turbo2_tcq`, `QUANT_K_TURBO3_TCQ`, `TCQ3_CB[512]`, `TCQ2_CB[256]`, `tcq3_state(qs, t)`, pipelines `dequant_turbo3_tcq`, `get_rows_turbo3_tcq{,_f32}`, `set_rows_<src>_turbo3_tcq<itype>`, `cpy_turbo3_tcq_f32` (and turbo2_tcq set).

- [ ] **Step 1: Failing tests** - `timeout 600 $BUILD_VK/bin/test-backend-ops test -b Vulkan0 -o 'SET_ROWS_turbo[23]_tcq' 2>&1 | grep -i tcq` -> not supported.

- [ ] **Step 2: Codebooks as GLSL** (generated; do not hand-edit)

```bash
H=ggml/src/ggml-turbo-tcq-codebooks.h; O=ggml/src/ggml-vulkan/vulkan-shaders/tcq_codebooks.glsl
{ echo "// Generated from ggml/src/ggml-turbo-tcq-codebooks.h (spiritbuun's TCQ codebooks). Do not edit."
  echo "#ifndef TCQ_CODEBOOKS_GLSL"; echo "#define TCQ_CODEBOOKS_GLSL"
  echo "const float TCQ3_CB[512] = float[512]("; awk '/TURBO3_TCQ_CODEBOOK\[512\]/{f=1;next} f&&/^\};/{f=0} f' $H | sed 's/f\b//g; s/f,/,/g' | sed '$ s/,\s*$//'; echo ");"
  echo "const float TCQ2_CB[256] = float[256]("; awk '/TURBO2_TCQ_CODEBOOK\[256\]/{f=1;next} f&&/^\};/{f=0} f' $H | sed 's/f\b//g; s/f,/,/g' | sed '$ s/,\s*$//'; echo ");"
  echo "#endif"; } > $O
grep -o '[+-]\?[0-9]\+\.[0-9e+-]\+' $O | wc -l   # 768
```

- [ ] **Step 3: `types.glsl`** (after the turbo2 `#endif`)

```glsl
#define QUANT_K_TURBO3_TCQ 128
#define QUANT_R_TURBO3_TCQ 1
struct block_turbo3_tcq
{
    float16_t norm;
    uint8_t qs[49];    // 6-bit prefix + 128 x 3-bit trellis symbols, LSB-first
    uint8_t pad;
};
#if defined(DATA_A_TURBO3_TCQ)
#define QUANT_K QUANT_K_TURBO3_TCQ
#define QUANT_R QUANT_R_TURBO3_TCQ
#define QUANT_AUXF 1
#define A_TYPE block_turbo3_tcq
#endif

#define QUANT_K_TURBO2_TCQ 128
#define QUANT_R_TURBO2_TCQ 1
struct block_turbo2_tcq
{
    float16_t norm;
    uint8_t qs[33];
    uint8_t pad;
};
#if defined(DATA_A_TURBO2_TCQ)
#define QUANT_K QUANT_K_TURBO2_TCQ
#define QUANT_R QUANT_R_TURBO2_TCQ
#define QUANT_AUXF 1
#define A_TYPE block_turbo2_tcq
#endif
```
`fa_types.glsl`: define `GGML_TYPE_TURBO3_TCQ` and `GGML_TYPE_TURBO2_TCQ` with the fresh Task 1 IDs as unsigned literals; in `fa_block_elems`: `case GGML_TYPE_TURBO3_TCQ: return uint(QUANT_K_TURBO3_TCQ); case GGML_TYPE_TURBO2_TCQ: return uint(QUANT_K_TURBO2_TCQ);`.

- [ ] **Step 4: `dequant_funcs.glsl`** (after the turbo3 section)

```glsl
#if defined(DATA_A_TURBO3_TCQ) || defined(DATA_A_TURBO2_TCQ)
#include "tcq_codebooks.glsl"
#endif

#if defined(DATA_A_TURBO3_TCQ)
uint tcq3_state(uint ib, uint t, uint a_offset) {
    const uint bit_pos = 3u * t;
    const uint b0 = uint(data_a[a_offset + ib].qs[bit_pos / 8u]);
    const uint b1 = uint(data_a[a_offset + ib].qs[bit_pos / 8u + 1u]);
    return ((b0 | (b1 << 8u)) >> (bit_pos & 7u)) & 0x1FFu;
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(TCQ3_CB[tcq3_state(ib, iqs, a_offset)], TCQ3_CB[tcq3_state(ib, iqs + 1u, a_offset)]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    // iqs % 4 == 0: 3*iqs is a multiple of 12, so the 4 states span 18 bits starting at bit (3*iqs)&7 in {0,4}
    const uint bit_pos = 3u * iqs;
    const uint by = bit_pos / 8u;
    const uint w = uint(data_a[a_offset + ib].qs[by]) | (uint(data_a[a_offset + ib].qs[by + 1u]) << 8u) | (uint(data_a[a_offset + ib].qs[by + 2u]) << 16u);
    const uint off = bit_pos & 7u;
    return vec4(TCQ3_CB[(w >> off) & 0x1FFu], TCQ3_CB[(w >> (off + 3u)) & 0x1FFu],
                TCQ3_CB[(w >> (off + 6u)) & 0x1FFu], TCQ3_CB[(w >> (off + 9u)) & 0x1FFu]);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].norm), 0);
}
#endif

#if defined(DATA_A_TURBO2_TCQ)
uint tcq2_state(uint ib, uint t, uint a_offset) {
    const uint bit_pos = 2u * t;
    const uint b0 = uint(data_a[a_offset + ib].qs[bit_pos / 8u]);
    const uint b1 = uint(data_a[a_offset + ib].qs[bit_pos / 8u + 1u]);
    return ((b0 | (b1 << 8u)) >> (bit_pos & 7u)) & 0xFFu;
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(TCQ2_CB[tcq2_state(ib, iqs, a_offset)], TCQ2_CB[tcq2_state(ib, iqs + 1u, a_offset)]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint by = (2u * iqs) / 8u;   // iqs % 4 == 0 -> byte aligned
    const uint w = uint(data_a[a_offset + ib].qs[by]) | (uint(data_a[a_offset + ib].qs[by + 1u]) << 8u);
    return vec4(TCQ2_CB[w & 0xFFu], TCQ2_CB[(w >> 2u) & 0xFFu], TCQ2_CB[(w >> 4u) & 0xFFu], TCQ2_CB[(w >> 6u) & 0xFFu]);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].norm), 0);
}
#endif
```
`dequant_turbo3_tcq.comp` (copy of `dequant_turbo3_0.comp`):
```glsl
#version 450
#include "dequant_head.glsl"
#include "tcq_codebooks.glsl"
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout (binding = 0) readonly buffer A {block_turbo3_tcq data_a[];};
layout (binding = 1) writeonly buffer D {D_TYPE data_b[];};
void main() {
    const uint ib = gl_WorkGroupID.x;
    const uint j  = gl_LocalInvocationID.x;
    if (ib >= p.nel / 128) return;
    const float norm = float(data_a[ib].norm);
    const uint bit_pos = 3u * j;
    const uint w = uint(data_a[ib].qs[bit_pos / 8u]) | (uint(data_a[ib].qs[bit_pos / 8u + 1u]) << 8u);
    data_b[ib * 128 + j] = D_TYPE(TCQ3_CB[(w >> (bit_pos & 7u)) & 0x1FFu] * norm);
}
```
(2-bit twin with `2u * j`, `0xFFu`, `TCQ2_CB`, `block_turbo2_tcq`.)

- [ ] **Step 5: SET_ROWS Viterbi shader in `copy_to_quant.comp`**

Change the local-size selector at the top so TCQ gets 64 threads:
```glsl
#if defined(SET_ROWS) && (defined(DATA_A_TURBO3_TCQ) || defined(DATA_A_TURBO2_TCQ))
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint BLOCK_SIZE = 64;
#elif defined(SET_ROWS) && (defined(DATA_A_TURBO2_0) || defined(DATA_A_TURBO3_0) || defined(DATA_A_TURBO4_0))
```
Move `TS1`, `TS2` and `TINV` out of the `DATA_A_TURBO3_0` block into
a guard shared by `DATA_A_TURBO3_0`, `DATA_A_TURBO3_TCQ` and
`DATA_A_TURBO2_TCQ`. Insert this branch between the turbo4 and TQ4_1S
SET_ROWS branches, keeping the existing final `#endif`.

```glsl
#elif defined(SET_ROWS) && (defined(DATA_A_TURBO3_TCQ) || defined(DATA_A_TURBO2_TCQ))
#include "tcq_codebooks.glsl"
#if defined(DATA_A_TURBO3_TCQ)
#define TCQ_K 3u
#define TCQ_NOUT 8u
#define TCQ_NS 512u
#define TCQ_NB 49u
#define TCQ_CB TCQ3_CB
#else
#define TCQ_K 2u
#define TCQ_NOUT 4u
#define TCQ_NS 256u
#define TCQ_NB 33u
#define TCQ_CB TCQ2_CB
#endif
#define TCQ_LOW 6u

shared float wht[128];
shared float sg_acc[4];
shared uint  sg_idx[4];
shared float gnrm;
shared float cost_a[TCQ_NS];
shared float cost_b[TCQ_NS];
shared uint  bt[128 * 64];     // best predecessor per (step, block); 32 KB, pack to 3 bits in a later version
shared uint  outs[128];

// Work-group reductions across the 2 subgroups (required subgroup size 32 at pipeline creation).
float wg_sum(float v) {
    v = subgroupAdd(v);
    if (gl_SubgroupInvocationID == 0u) sg_acc[gl_SubgroupID] = v;
    barrier();
    float total = 0.0;
    for (uint w = 0u; w < gl_NumSubgroups; w++) total += sg_acc[w];
    barrier();
    return total;
}

void main() {
    const uint j   = gl_LocalInvocationID.x;   // 0..63 = predecessor block id
    const uint g   = gl_WorkGroupID.z * 262144 + gl_WorkGroupID.y * 512 + gl_WorkGroupID.x;
    const uint gpr = p.ne00 / 128;
    if (gpr == 0) return;
    if (g >= gpr * p.ne01 * p.ne02 * p.ne03) return;
    uint tmp = g;
    const uint ig  = tmp % gpr; tmp /= gpr;
    const uint i01 = tmp % p.ne01; tmp /= p.ne01;
    const uint i02 = tmp % p.ne02;
    const uint i03 = tmp / p.ne02;
    if (i02 >= p.ne22 || i03 >= p.ne23) return;
    const uint sb = src0_idx(ig * 128, i01, i02, i03) + get_aoffset();
    const uint idx = src1_idx(i01, fastmod(i02, p.ne11), fastmod(i03, p.ne12), 0) + get_boffset();
#if B_SIZE == 64
    const uvec2 row = data_i[idx];
    if (row.y != 0u) return;
    const uint i1 = row.x;
#else
    const uint i1 = data_i[idx];
#endif
    if (i1 >= p.ne21) return;
    const uint db = dst_idx(ig, i1, i02, i03) + get_doffset();

    // norm, normalize, signs1 (2 elements per invocation)
    wht[2u*j]      = float(data_s[sb + 2u*j]);
    wht[2u*j + 1u] = float(data_s[sb + 2u*j + 1u]);
    barrier();
    const float total = wg_sum(wht[2u*j]*wht[2u*j] + wht[2u*j+1u]*wht[2u*j+1u]);
    if (j == 0u) gnrm = sqrt(total);
    barrier();
    const float inv = (gnrm > 1e-10) ? (1.0 / gnrm) : 0.0;
    wht[2u*j]      *= inv * TS1[2u*j];
    wht[2u*j + 1u] *= inv * TS1[2u*j + 1u];
    barrier();
    // FWHT: 64 butterflies per stage, one per invocation
    [[unroll]] for (uint h = 1u; h < 128u; h *= 2u) {
        const uint jj = (j / h) * (2u*h) + (j % h);
        const float a = wht[jj], b = wht[jj + h];
        wht[jj] = a + b; wht[jj + h] = a - b;
        barrier();
    }
    wht[2u*j]      *= TINV * TS2[2u*j];
    wht[2u*j + 1u] *= TINV * TS2[2u*j + 1u];
    [[unroll]] for (uint o = 0u; o < TCQ_NOUT; o++) cost_a[j | (o << TCQ_LOW)] = 0.0;
    float cbl[TCQ_NOUT];
    [[unroll]] for (uint o = 0u; o < TCQ_NOUT; o++) cbl[o] = TCQ_CB[j | (o << TCQ_LOW)];
    barrier();

    // Viterbi forward pass, double-buffered costs
    for (uint t = 0u; t < 128u; t++) {
        const float xt = wht[t];
        const uint base = j << TCQ_K;
        float best = 1e30; uint bp = 0u;
        if ((t & 1u) == 0u) {
            [[unroll]] for (uint pp = 0u; pp < TCQ_NOUT; pp++) { const float c = cost_a[base | pp]; if (c < best) { best = c; bp = pp; } }
            [[unroll]] for (uint o = 0u; o < TCQ_NOUT; o++) { const float d = xt - cbl[o]; cost_b[j | (o << TCQ_LOW)] = best + d*d; }
        } else {
            [[unroll]] for (uint pp = 0u; pp < TCQ_NOUT; pp++) { const float c = cost_b[base | pp]; if (c < best) { best = c; bp = pp; } }
            [[unroll]] for (uint o = 0u; o < TCQ_NOUT; o++) { const float d = xt - cbl[o]; cost_a[j | (o << TCQ_LOW)] = best + d*d; }
        }
        bt[t * 64u + j] = bp;
        barrier();
    }
    // 128 steps (even) -> final costs in cost_a

    // argmin, lowest index on ties
    float bc = 1e30; uint bs = 0u;
    [[unroll]] for (uint o = 0u; o < TCQ_NOUT; o++) { const uint s = j | (o << TCQ_LOW); if (cost_a[s] < bc) { bc = cost_a[s]; bs = s; } }
    float gmin = subgroupMin(bc);
    if (gl_SubgroupInvocationID == 0u) sg_acc[gl_SubgroupID] = gmin;
    barrier();
    gmin = min(sg_acc[0], sg_acc[1]);
    uint cand = subgroupMin((bc == gmin) ? bs : TCQ_NS);
    if (gl_SubgroupInvocationID == 0u) sg_idx[gl_SubgroupID] = cand;
    barrier();
    const uint best_state = min(sg_idx[0], sg_idx[1]);

    // backtrack (uniform, all invocations)
    uint state = best_state;
    for (int t = 127; t >= 0; t--) {
        if (j == 0u) outs[t] = state >> TCQ_LOW;
        const uint pp = bt[uint(t) * 64u + (state & 63u)];
        state = ((state & 63u) << TCQ_K) | pp;
    }
    const uint init = state;
    barrier();

    // reconstruction norm: replay the state recurrence up to this invocation's two elements
    uint st = init; float rs = 0.0;
    for (uint u = 0u; u <= 2u*j + 1u; u++) {
        st = (st >> TCQ_K) | (outs[u] << TCQ_LOW);
        if (u >= 2u*j) { const float c = TCQ_CB[st]; rs += c * c; }
    }
    const float rn = sqrt(wg_sum(rs));

    if (j == 0u) {
        const float corrected = ((rn > 1e-10) ? (gnrm / rn) : gnrm) * p.param1;   // param1 = alpha (host)
        [[unroll]] for (uint b = 0u; b < TCQ_NB; b++) data_q[db].qs[b] = uint8_t(0);
        data_q[db].qs[0] = uint8_t((init >> TCQ_K) & 63u);
        for (uint t = 0u; t < 128u; t++) {
            const uint bp = TCQ_LOW + t * TCQ_K, bi = bp / 8u, bo = bp % 8u;
            const uint o = outs[t] & (TCQ_NOUT - 1u);
            data_q[db].qs[bi] |= uint8_t(o << bo);
            if (bo + TCQ_K > 8u) data_q[db].qs[bi + 1u] |= uint8_t(o >> (8u - bo));
        }
        data_q[db].pad  = uint8_t(0);
        data_q[db].norm = float16_t(corrected);
    }
}
```
`p.param1` is the float in `vk_op_binary_push_constants`; the host SET_ROWS dispatch fills it with `ggml_turbo_tcq_alpha(is_v)` (read `is_v` from `dst->op_params[1]`) when `ggml_type_is_turbo_tcq(dst->type)`. If the push-constant struct in the fork has no spare float, add one at the end (both GLSL `generic_binary_head.glsl` and the C++ struct).

- [ ] **Step 6: `flash_attn_dequant.glsl`**

Views (next to the turbo views):
```glsl
layout (binding = 1, std430) restrict readonly buffer K_PACKED_TURBO3_TCQ { block_turbo3_tcq data[]; } k_packed_turbo3_tcq;
layout (binding = 2, std430) restrict readonly buffer V_PACKED_TURBO3_TCQ { block_turbo3_tcq data[]; } v_packed_turbo3_tcq;
layout (binding = 1, std430) restrict readonly buffer K_PACKED_TURBO2_TCQ { block_turbo2_tcq data[]; } k_packed_turbo2_tcq;
layout (binding = 2, std430) restrict readonly buffer V_PACKED_TURBO2_TCQ { block_turbo2_tcq data[]; } v_packed_turbo2_tcq;
#include "tcq_codebooks.glsl"
```
Macros:
```glsl
#define FA_DEQUANT4_TURBO3_TCQ(BUF) {                                                             \
    const float norm = float(BUF.data[a_offset + ib].norm);                                       \
    const uint bit_pos = 3u * iqs;                                                                \
    const uint by = bit_pos / 8u;                                                                 \
    const uint w = uint(BUF.data[a_offset + ib].qs[by]) | (uint(BUF.data[a_offset + ib].qs[by + 1u]) << 8u) | (uint(BUF.data[a_offset + ib].qs[by + 2u]) << 16u); \
    const uint off = bit_pos & 7u;                                                                \
    return FLOAT_TYPE(norm) * FLOAT_TYPEV4(TCQ3_CB[(w >> off) & 0x1FFu], TCQ3_CB[(w >> (off + 3u)) & 0x1FFu], \
                                           TCQ3_CB[(w >> (off + 6u)) & 0x1FFu], TCQ3_CB[(w >> (off + 9u)) & 0x1FFu]); \
}
#define FA_DEQUANT4_TURBO2_TCQ(BUF) {                                                             \
    const float norm = float(BUF.data[a_offset + ib].norm);                                       \
    const uint by = (2u * iqs) / 8u;                                                              \
    const uint w = uint(BUF.data[a_offset + ib].qs[by]) | (uint(BUF.data[a_offset + ib].qs[by + 1u]) << 8u); \
    return FLOAT_TYPE(norm) * FLOAT_TYPEV4(TCQ2_CB[w & 0xFFu], TCQ2_CB[(w >> 2u) & 0xFFu],        \
                                           TCQ2_CB[(w >> 4u) & 0xFFu], TCQ2_CB[(w >> 6u) & 0xFFu]); \
}
```
Switch cases in `dequantize4()` for both K and V: `case GGML_TYPE_TURBO3_TCQ: FA_DEQUANT4_TURBO3_TCQ(k_packed_turbo3_tcq)` etc.

- [ ] **Step 7: Shader generator and host**

`vulkan-shaders-gen.cpp`, after the turbo4 entries:
```cpp
    string_to_spv("dequant_turbo3_tcq", "dequant_turbo3_tcq.comp", merge_maps(base_dict, {{"DATA_A_TURBO3_TCQ", "1"}, {"D_TYPE", "float16_t"}}));
    string_to_spv("get_rows_turbo3_tcq", "get_rows_quant.comp", merge_maps(base_dict, {{"TEMP_TYPE", "FLOAT_TYPE"}, {"DATA_A_TURBO3_TCQ", "1"}, {"B_TYPE", "int"}, {"D_TYPE", "float16_t"}}));
    string_to_spv("get_rows_turbo3_tcq_f32", "get_rows_quant.comp", merge_maps(base_dict, {{"TEMP_TYPE", "FLOAT_TYPE"}, {"DATA_A_TURBO3_TCQ", "1"}, {"B_TYPE", "int"}, {"D_TYPE", "float"}}));
    string_to_spv("cpy_turbo3_tcq_f32", "copy_from_quant.comp", {{"DATA_A_TURBO3_TCQ", "1"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});
```
(+ turbo2_tcq set), and `"turbo3_tcq", "turbo2_tcq"` appended to the `dst` list at ~L902 (generates `set_rows_<src>_turbo3_tcq<itype>`). `ggml-vulkan.cpp`: one `ggml_vk_create_pipeline` line per array mirroring the `TURBO3_0` line (`pipeline_dequant` with `{128,1,1}`, `pipeline_get_rows`/`_f32` with `{1024,1,1}`, `pipeline_set_rows*` only after the Step 8 capability check, inside the macro with `{1, 1, 1}, {1}, 1, true, true, 32u`, `pipeline_cpy_quant_f32` with `{(uint32_t)ggml_blck_size(GGML_TYPE_TURBO3_TCQ), 1, 1}`); `ggml_vk_get_cpy_pipeline` `case GGML_TYPE_TURBO3_TCQ: case GGML_TYPE_TURBO2_TCQ:`; SET_ROWS dispatch sizing: extend the `dst->type == GGML_TYPE_TURBO2_0 || ...` condition (~L12383) with the two TCQ types (`ne = ne / 128`, one work-group of 64 threads per block) and set `param1 = ggml_turbo_tcq_alpha(is_v)` for TCQ; supports_op: FA `fa_kv_ok` cases, GET_ROWS cases, SET_ROWS `% 128` rule (`ggml_type_is_turbo(op->type)`) and type list, CPY cases (src TCQ -> f32).

- [ ] **Step 8: Run**

```bash
cmake --build $BUILD_VK --target test-backend-ops llama-cli
timeout 600 $BUILD_VK/bin/test-backend-ops test -b Vulkan0 -o 'SET_ROWS_turbo[23]_tcq' 2>&1 | grep -E "tcq|Backend"
timeout 600 $BUILD_VK/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT 2>&1 | grep -E "tcq_vec|Backend"
timeout 600 $BUILD_VK/bin/test-backend-ops test -b Vulkan0 -o CPY 2>&1 | grep -E "tcq|Backend"
timeout 600 $BUILD_VK/bin/test-backend-ops test -b Vulkan0 -o GET_ROWS 2>&1 | grep -E "tcq|Backend"
GGML_VK_VISIBLE_DEVICES=0 timeout 600 $BUILD_VK/bin/llama-cli -m $MODEL -ngl 99 -fa on -ctk turbo3_tcq -ctv turbo3_tcq -n 64 -no-cnv -p "Write one sentence about Reykjavik."
```
Require both TCQ SET_ROWS cases to pass (NMSE <= 1e-4), plus FA, CPY and
GET_ROWS. Repeat the Task 4 device-only sentinel test on Vulkan for negative
IDs, `p.ne21` and an I64 ID with a nonzero high word and valid low word.
The index and all returns before the first barrier are workgroup-uniform.
`init_set_rows_row_ids` alone only shuffles valid indices.

Both `wg_sum` and the final argmin assume two 32-lane subgroups. Enable
these SET_ROWS pipelines only with guaranteed subgroup size 32, 64 threads
per workgroup and enough shared memory for the compiled shader. Otherwise
leave the pipeline disabled and return false from `supports_op` for that
TCQ SET_ROWS case. Check rejection on a device limited to subgroup size 16.

- [ ] **Step 9: Commit**

```bash
git add ggml/src/ggml-vulkan/vulkan-shaders/tcq_codebooks.glsl ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo*_tcq.comp ggml/src/ggml-vulkan/vulkan-shaders/types.glsl ggml/src/ggml-vulkan/vulkan-shaders/fa_types.glsl ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl ggml/src/ggml-vulkan/vulkan-shaders/copy_to_quant.comp ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp ggml/src/ggml-vulkan/ggml-vulkan.cpp
git commit -m "vulkan: TCQ KV types (Viterbi set_rows, dequant/get_rows/cpy, fused FA dequant)"
```

---

### Task 9: A770 quality and speed gate, docs, PR

**Files:** `scripts/turbo-quality-gate.sh` (stage 1 gains a `turbo3_tcq` arm), `docs/research/tcq-port-2026-09-26/results.md` (new), `docs/KV-cache-quantization.md`

- [ ] **Step 1: Correctness gates green** - `TURBO_QUALITY_STRICT=1 LLAMA_TEST_TURBO_FA=1 LLAMA=$BUILD/bin CORRECTNESS_BIN=$BUILD/bin/test-sycl-turbo-correctness MODEL=$MODEL WIKI=$WIKI bash scripts/turbo-quality-gate.sh` -> all PASS.

- [ ] **Step 2: PPL + KLD (mean and tail) on the A770**

Run Steps 2-4 in the same Bash session from a fresh results directory with
room for the logits. Set `MODEL_DIR`, `BUILD` and `WIKI` to absolute paths.
Use the same corpus, context and chunk count for both passes. In KL mode
the candidate perplexity is `Mean PPL(Q)`. The filter normalizes whitespace
and requires one numeric value per metric. Test it by dropping each label
in turn from a saved log and requiring a nonzero exit.

```bash
set -euo pipefail
export ONEAPI_DEVICE_SELECTOR=level_zero:0
unset TURBO_TCQ_ALPHA TURBO_TCQ_ALPHA_V
llama=Meta-Llama-3.1-8B-Instruct-Q4_K_M
models=("$llama" mistral-7b-instruct-v0.1.Q4_K_M Qwen3-1.7B-Q8_0)
caches=(q8_0 turbo3 turbo3_tcq turbo2 turbo2_tcq)

tcq_metrics() {
  awk -F: '
    BEGIN {
      required["Mean PPL(Q)"] = required["Mean KLD"] = required["99.0% KLD"] = 1
      required["Maximum KLD"] = required["Same top p"] = 1
    }
    {
      label = $1
      gsub(/[[:space:]]+/, " ", label)
      gsub(/^ | $/, "", label)
      if (label in required) {
        split($2, fields, " ")
        if (++seen[label] != 1 || fields[1] !~ /^-?[0-9]+[.][0-9]+$/) exit 1
        print label, fields[1]
      }
    }
    END { for (label in required) if (!seen[label]) exit 1 }
  '
}

tcq_perplexity() {
  local model=$1 ctx=$2 chunks=$3 kv=$4
  shift 4
  timeout 600 "$BUILD/bin/llama-perplexity" -m "$MODEL_DIR/$model.gguf" -f "$WIKI" \
    -c "$ctx" --chunks "$chunks" -ngl 99 -fa on -ctk "$kv" -ctv "$kv" \
    --no-log-prefix --no-log-timestamps --log-colors off \
    --kl-divergence-base "kld-$model-$ctx-$chunks.bin" "$@"
}

for M in "${models[@]}"; do
  for ctx in 2048 512; do
    chunks=16
    if [[ $ctx == 512 ]]; then chunks=8; fi
    tcq_perplexity "$M" "$ctx" "$chunks" f16
    test -s "kld-$M-$ctx-$chunks.bin"
    for kv in "${caches[@]}"; do
      tcq_perplexity "$M" "$ctx" "$chunks" "$kv" --kl-divergence 2>&1 |
        tee "$M-$ctx-$kv.log" | tcq_metrics | tee "$M-$ctx-$kv.txt"
    done
  done
done
```

- [ ] **Step 3: Alpha sweep** (V then K on Llama-3.1-8B)

Vary one side at a time with the other at 1.00. Each run starts a new process
and reads the Llama 2048/16 F16 logits from Step 2.

```bash
for a in 0.96 1.00 1.04 1.08; do
  TURBO_TCQ_ALPHA=1.00 TURBO_TCQ_ALPHA_V=$a \
    tcq_perplexity "$llama" 2048 16 turbo3_tcq --kl-divergence 2>&1 |
    tee "alpha-V-$a.log" | tcq_metrics | tee "alpha-V-$a.txt"
done
for a in 0.96 1.00 1.04; do
  TURBO_TCQ_ALPHA=$a TURBO_TCQ_ALPHA_V=1.00 \
    tcq_perplexity "$llama" 2048 16 turbo3_tcq --kl-divergence 2>&1 |
    tee "alpha-K-$a.log" | tcq_metrics | tee "alpha-K-$a.txt"
done
```

Pick the lowest mean KLD subject to 99.0% KLD no worse than at 1.00/1.00.
If changing defaults, document the calibration model and repeat Step 2
with the final pair before computing the verdict.

- [ ] **Step 4: Speed**

```bash
for M in "${models[@]}"; do
  for kv in "${caches[@]}"; do
    timeout 600 "$BUILD/bin/llama-bench" -m "$MODEL_DIR/$M.gguf" -ngl 99 -fa 1 \
      -ctk "$kv" -ctv "$kv" -p 512,4096 -n 128 -d 0,8192,32768 -r 3 |
      tee "speed-$M-$kv.txt"
  done
done
```

Report prefill and decode with percent differences against turbo3 and q8_0
for each model and depth. Include the kernel latency estimate from spec
section 4. Require an 8192-depth decode result for each model and cache.
Use the 2048/16 quality data for the decision and report 512/8 separately.

- [ ] **Step 5: Decision** - TCQ ships default-visible only if, on at least two of the three models, mean KLD improves >= 10% vs turbo3 AND 99.0% KLD does not regress by more than 10% AND decode at 8K depth is within 15% of turbo3. Otherwise it ships as documented opt-in with the measured trade-off. Write the verdict and all tables into `docs/research/tcq-port-2026-09-26/results.md`.

- [ ] **Step 6: Gate script** - add a stage-1 arm `-ctk turbo3_tcq -ctv turbo3_tcq` with the same 600 s timeout and a `PPL(turbo3_tcq) <= PPL(turbo3) * 1.01` check.

- [ ] **Step 7: Commit + PR**

```bash
git add scripts/turbo-quality-gate.sh docs/research/tcq-port-2026-09-26/results.md docs/KV-cache-quantization.md
git commit -m "docs+gate: TCQ A770 quality/speed results, alpha defaults, quality gate arm"
```
PR body: what was measured (tables), what the harness proves (bit-exact bitstreams vs CPU reference; CPU reference cross-checked against spiritbuun's numpy Viterbi), and a **Not claimed** section: no CUDA parity test (no CUDA hardware), no D=512 model measured end-to-end, codebooks not retrained per model, Vulkan numbers only if Task 8 was benchmarked, adaptive alpha not implemented.

---

### Task 10 (optional): per-model codebook retraining pipeline

**Files:** `tools/kv-dump/kv-dump.cpp` (new, derived from `/mnt/mrgr/llama-cpp-spectralquant/tools/kv-calibrate/kv-calibrate.cpp` and `src/llama-kv-empvar-calibration.{h,cpp}`), `scripts/tcq-train-codebook.sh` (new)

- [ ] Port the `observe_key_row` / `observe_value_row` hook; instead of accumulating second moments, write each 128-block after `x /= ||x||; FWHT(x)` as raw float32 to `kv-K.f32` / `kv-V.f32` (cap at 200k rows per side; 100 MB each).
- [ ] Fetch spiritbuun's trainers: `curl -sLO https://huggingface.co/datasets/spiritbuun/turboquant-tcq-kv-cache/resolve/main/training-scripts/tcq_train_vectorized.py` (and `compute_centroids.py`, `tcq_train_v2.py`); run with `k, L = 3, 9`, `n_elements = 128`, `sigma = 1/sqrt(128)`, initial coset codebook from the fork's `TURBO_CENTROIDS_3BIT`, on `kv-K.f32` and `kv-V.f32` separately (spiritbuun's later design uses separate K/V codebooks).
- [ ] Export with `export_c_codebook` into `ggml-turbo-tcq-codebooks.h` (K codebook only in v1, since one table is shared; separate K/V tables need the `pad` byte tag from spec section 6.2), rebuild, rerun Task 9 steps 2-4, keep whichever codebook wins on mean AND 99.0% KLD, document provenance.

---

## Subagent-driven execution guide

Written for the controller session that runs `superpowers:subagent-driven-development` on
this plan. It supplies what that skill asks the controller to know before Task 1 and what
each dispatch must carry. It does not replace the skill.

### Workspace, branch, build directories

- **One worktree for the whole plan.** SYCL and Vulkan build trees are heavy (a full JIT build
  is ~10-20 min, the FA instance files recompile on every `fattn-*.hpp` edit) and a build
  directory belongs to one source tree, so do not create a worktree per task. Create
  `feat/tcq-kv` from the merge-resolved commit with `superpowers:using-git-worktrees` once
  (Task 0 step 2), then every implementer works in that worktree.
- Build directories live outside the tree (`/home/svnbjrn/build-tcq-<sha12>` per the
  Task 0 recipe). Put the two paths in every dispatch: `$SRC` (the worktree) and `$BUILD`
  (and `$BUILD_VK` if Vulkan needs its own configure).
- `.superpowers/` is not in the fork's `.gitignore` as of 2026-09-26: add it in Task 0
  (`echo '.superpowers/' >> .gitignore`, committed with the baseline) so the ledger never
  shows up in `git status` for implementers.
- Ledger first line: `# SDD ledger - plan: docs/research/tcq-port-2026-09-26/plan.md`.
  Spec for rulings: `docs/research/tcq-port-2026-09-26/spec.md` (the plan header names it).

### Environment block for every dispatch that builds or runs GPU tests

Copy verbatim into the dispatch (the skill's brief carries the task; this carries the box):

```bash
set +u; source /opt/intel/oneapi/setvars.sh; set -u; unset CFLAGS CXXFLAGS
export ONEAPI_DEVICE_SELECTOR=level_zero:0      # the A770 (Level Zero); never the OpenCL CPU device
export SRC=/path/to/worktree
export BUILD="/home/svnbjrn/build-tcq-$(git -C "$SRC" rev-parse --short=12 HEAD)"
# GPU test rule: one GPU test binary at a time, always under `timeout 600`; a hang shows as
# "device lost" / the binary never returning. Do not retry a hung command; report BLOCKED
# with the exact command and the last output line.
```

Only the controller and the human can recover a wedged GPU (driver reset / reboot). A hang
is a stop condition for the implementer, not for the plan: the controller re-dispatches after
the human confirms the device is back, and ledgers the hanging command.

### Order, dependencies, and what may not run in parallel

Strictly serial (the skill forbids parallel implementers, and every task here edits shared
headers or the same test files):

```
0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> [7] -> 8 -> 9 -> [10]
```

- 1-3 are pure CPU/llama-layer work and must finish before any backend task (they define the
  ids, structs, traits, predicates, `op_params[1]`, and the CLI names every later task uses).
- 4 -> 5 -> 6 must stay in that order: 5 consumes the `turbo-quants.hpp` helpers 4 adds, 6
  consumes 5's element decoders.
- 8 (Vulkan) depends only on 1-3; if the SYCL chain is blocked on a GPU hang or IGC problem,
  the controller may run 8 before 4-6 (ledger the reordering as a ruling).
- 7 and 10 are optional; skip them unless the Task 9 verdict says TCQ ships.
- 9 needs 4-6 (and 8 for Vulkan numbers). Its model choice and PPL runs take hours of GPU
  time; dispatch it last in a session, not at the end of a context window.

### Per-task dispatch table

Model tiers use this harness's names (haiku < sonnet < opus < fable). Every task builds and
runs tests across several files, so the floor is sonnet even where the plan text is complete
code (turn count beats token price). Reviewer tier follows the diff's risk.

| Task | Implementer | Reviewer | GPU | Wall-clock (build + tests) | Extra context the brief cannot know | Reviewer lens (copy into the constraints block) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 baseline | sonnet | sonnet | yes | 30-60 min (two configures) | none | "no source changes; baseline.md must contain PPL and bench tables plus the base sha" |
| 1 core codec | sonnet | sonnet | no | 20 min | `spikes/tcq_ref.c` is the validated oracle; the Task 1 code IS that code with ggml plumbing | fresh IDs and updated COUNT; block sizes 52/36; prefix `(init >> k) & 63`; tie-break lowest index; alpha parse rejects `<=0`, `>=10`, trailing garbage; `pad = 0` |
| 2 CPU backend | sonnet | sonnet | no | 20 min (test-backend-ops link is slow) | Task 1 symbol names (`quantize_row_turbo{3,2}_tcq_ref`, `dequantize_row_turbo{3,2}_tcq`, `quantize_row_turbo{3,2}_tcq_alpha`) | `vec_dot_type = GGML_TYPE_F32`; `op_params[1]` read at offset `sizeof(int32_t)`; FA test fills all qs bytes deterministically and leaves `pad` 0 |
| 3 llama layer | sonnet | sonnet | CPU smoke only | 30-45 min (llama-cli + 2-chunk PPL) | `ggml_type_is_turbo()` now includes TCQ (Task 1); grep must come back empty | no literal triples remain; `cpy_k` writes `{128, 0}`, `cpy_v` writes `{128, 1}`; both llama-bench parsers updated |
| 4 SYCL SET_ROWS | sonnet (opus if the first attempt reports IGC errors) | opus | yes | 45-90 min per build cycle | helpers go in `turbo-quants.hpp` (step 3a) so Tasks 5-7 can include them; `WARP_SIZE` is 16; kernel C in `spikes/tcq_sycl_spike.cpp` is the validated core | bitstream byte-exact vs CPU, norm within 1 fp16 ulp; `reqd_sub_group_size(WARP_SIZE)`; early return on out-of-range `dst_row` before any barrier; alpha comes from `ggml_turbo_tcq_alpha(is_v)` only |
| 5 SYCL dequant | sonnet | sonnet | yes | 45 min | Task 4 helper signatures | three convert switches + `getrows.cpp` gather + cpy + supports_op all gain both types; nc template branch on `block_t` |
| 6 SYCL FA VEC | opus | opus | yes | 60-120 min per build cycle (instance files) | `n_centroids_lut` must stay 0 for TCQ; `nthreads_KQ = min(D/4, warp_size)` for TCQ K; 12 instance files x D 128/256/512; XMX opt-in excluded until Task 7 | no TCQ x scalar-turbo pairing reaches VEC; D in {128, 256, 512} only; K-dot and V-dequant mirror the turbo3 thread mapping; harness `[5]` TCQ probes PASS, forbidden pair rejection PASS |
| 7 XMX (optional) | sonnet | sonnet | yes | 45 min | `xmx_kv_kind` enum values 5/6 | only reachable under `GGML_SYCL_FA_XMX`; `kv_kind` returns -1 for anything else |
| 8 Vulkan | opus | opus | yes (Vulkan0, ANV) | 60-120 min; shader compile errors are the expected first failures | Vulkan execution is unverified; `$BUILD_VK`; fresh IDs must match `ggml.h`; required subgroup size 32 for set_rows pipelines, disable unsupported pipelines per step 8 | struct sizes 52/36 in std430; `fa_block_elems` returns 128 for both; SET_ROWS dispatch `ne/128` with a 64-thread group; `param1` carries alpha; supports_op lists updated for FA/GET_ROWS/SET_ROWS/CPY |
| 9 gate | sonnet | sonnet (numbers), controller rules on the verdict | yes, hours | 3-6 h of GPU time | model paths from Task 0; the decision rule in step 5 is binding | tables complete for all five KV types x three models; alpha sweep recorded; results.md carries the verdict and the "Not claimed" list |
| 10 retrain (optional) | opus | opus | CPU + long runs | days | spectralquant paths in spec section 6; HF trainer URLs | codebook provenance documented; both K and V dumps >= 100k rows; header regenerated by the Task 1 script, never hand-edited |

Reviewers get the brief, the report, and the review package only. Do not hand them the spec
or this section; the constraints column above is the lens.

### Pre-flight scan seed (write the outcome into the ledger before Task 1)

Pairs that share an interface, and what to check:

| Tasks | Interface | Check |
| --- | --- | --- |
| 1 <-> 2 | `quantize_row_turbo{3,2}_tcq_ref`, `dequantize_row_turbo{3,2}_tcq`, `quantize_row_turbo{3,2}_tcq_alpha` | names identical in `ggml-quants.h`, `ggml.c` traits, `ggml-cpu.c` traits, `ops.cpp` row dispatch |
| 1 <-> 8 | type ids | fresh IDs in `ggml.h` == `fa_types.glsl` == `test-turbo-quant.c` static assert |
| 3 <-> 2/4/8 | `op_params[1] = is_v` | writer in `cpy_k`/`cpy_v`, readers in `ops.cpp`, `set_rows.cpp`, Vulkan dispatch all use byte offset `sizeof(int32_t)` |
| 4 <-> 5 <-> 6 <-> 7 | `tcq_codebook<K>`, `tcq_state_at<K, L>` | defined once in `turbo-quants.hpp` (Task 4 step 3a); no second definition in `set_rows.cpp`, `fattn-common.hpp`, `fattn-xmx.cpp` |
| 2 <-> 4/8 | `test_set_rows_tcq` tolerance 1e-4 | only valid because bitstreams are byte-exact; if a backend legitimately differs (tie-break), the reviewer must see a ruling, not a loosened bound |
| 6 <-> fattn.cpp | instance list | every `FATTN_VEC_CASE(D, K, V)` in `fattn.cpp` has an `extern DECL_FATTN_VEC_CASE` in `fattn-vec.hpp` and a definition in one instance file, and vice versa |
| 1 <-> 1 | Task 1 test vs Task 1 code | `check_tcq_roundtrip` calls `turbo_cpu_fwht_forward`, which Task 1 step 5 defines and step 4 declares |

Self-consistency rows: Task 4's kernel reads `outs[u]` for `u <= 2*j+1 <= 127` (in range);
Task 8's shader declares `bt[128 * 64]` as `uint` (32 KB) and the pipeline capability check covers
the shared-memory limit; Task 9's decision rule references numbers Task 9 produces.

### Rulings the controller will probably have to make

Decide these when they arise, ledger each as `Ruling: ... - why - cost if wrong`:

1. **`VARS_TO_STR6` missing** in `test-backend-ops.cpp` -> build the `vars()` string by hand;
   cost if wrong: none (cosmetic).
2. **Vulkan and SYCL cannot be configured in one build** -> second build directory (Task 0
   step 3 already allows it); Task 8 dispatch carries `$BUILD_VK`.
3. **Task 9 alpha sweep prefers a value other than 1.0** -> change the defaults in
   `ggml_turbo_tcq_alpha` and document the calibration model; cost if wrong: a per-model
   quality regression elsewhere, reversible by env var.
4. **D=256 SYCL FA hang gate** (harness `[7]`): if a TCQ probe at d=256 hangs, park d=256 for
   SYCL (ledger + docs), keep d=128 GATE; do not loosen Task 6's tests to hide it.
5. **Reviewer flags the 128-barrier loop or the 32 KB Vulkan shared array as a defect** ->
   plan-mandated design; rule against the finding for v1 and record the spec section 4 levers as
   deferred minors.
6. **A backend produces a different equal-cost Viterbi path on degenerate input** (all-zero
   or exactly tied groups) -> bitstreams may legitimately differ; rule that tests compare
   decoded values for those inputs and bitstreams for random inputs. Cost if wrong: a real
   tie-break bug hidden behind the exception - require the implementer to show the tied costs.

### Stop conditions specific to this plan

Beyond the skill's four: never push `feat/tcq-kv`; never run `git clean -fdx` in the
worktree (kills the ledger); never start before Task 0 step 1 reports zero unmerged files;
never run two GPU binaries concurrently (a wedged A770 costs a reboot); never edit files
under `docs/research/tcq-port-2026-09-26/spikes/` (oracle material).

### Final review and hand-off

Dispatch the whole-branch review on the most capable available model (fable in this
harness) with the review package from `MERGE_BASE = git merge-base <merge-resolved-commit> HEAD`
and the ledger's deferred-minor and parked lines. The PR body must end with a **Not claimed**
section (user rule: what was not tested, what the verification does not prove, residual risk,
new state/deps) - seed it from spec section 8 and results.md. Then `superpowers:finishing-a-development-branch`.

## Self-review notes

- Spec coverage: section 5.1 -> Task 1; section 5.2 -> Task 2; section 5.5 -> Task 3; section 5.3 -> Tasks 4-7; section 5.4 -> Task 8; section 5.6 -> tests in each task + Task 9; section 6 (spectralquant reuse) -> Task 10; section 7 risk 1 -> Tasks 9/10, risk 2 -> Task 9 step 4 + spec section 4 levers, risk 3 -> spike variants A/B kept, risk 4 -> Task 3 step 1 grep + explicit dispatch cases in Tasks 4/5/6/8, risk 5 -> Task 0 step 1, risk 6 -> harness ulp tolerance (Task 4), risk 7 -> Task 8 step 8 capability check.
- Names used consistently across tasks (both device helpers are defined once, in `turbo-quants.hpp`, by Task 4 step 3a): `tcq_state_at<K_BITS, L_BITS>`, `tcq_codebook<K_BITS>`, `turbo3_tcq_dequant_element`, `turbo2_tcq_dequant_element`, `set_rows_sycl_tcq<TIdx, block_t, K_BITS, L_BITS>`, `vec_dot_fattn_vec_KQ_turbo{3,2}_tcq<D, nthreads>`, `dequantize_V_turbo{3,2}_tcq<T, ne>`, `ggml_turbo_tcq_alpha(int is_v)`, `ggml_turbo_tcq_parse_alpha(const char *)`, `quantize_row_turbo{3,2}_tcq_alpha`, `TURBO3_TCQ_CODEBOOK`, `TURBO2_TCQ_CODEBOOK`, GLSL `TCQ3_CB`, `TCQ2_CB`.
- Code provenance: Task 1 codec and Task 4 kernel are the validated spike code with the fork's prologues; Task 6 K-dot/V-dequant mirror `vec_dot_fattn_vec_KQ_turbo3_0` / `dequantize_V_turbo3_0` line for line; Task 8 SET_ROWS snippets compiled with glslc and passed spirv-val against the shaders at `51c97cfa4` for both TCQ types, F16/F32 sources and I32/I64 indices. Vulkan execution and the remaining shaders are unverified.
