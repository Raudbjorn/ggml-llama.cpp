# TCQ spike artifacts (2026-09-26) — THROWAWAY, kept as oracle material

These files were produced during the feasibility spike for porting TURBO3_TCQ /
TURBO2_TCQ (trellis-coded KV quantization, Madreag/turbo3-cuda commit ae6ee21b9,
origin spiritbuun) to CPU / SYCL / Vulkan. They are NOT production code. They are
kept because they were validated and the implementation plan reuses them as the
reference oracle.

| File | What | Validation performed |
| --- | --- | --- |
| `tcq_codebooks.h` | 512-entry (3-bit) and 256-entry (2-bit) GLA codebooks, extracted verbatim from `ggml/src/ggml-cuda/turbo-tcq.cuh` in Madreag/turbo3-cuda @ 369a73549 | float count 512 + 256 checked; sha256 a6a7c61f9c9b8186... |
| `tcq_ref.c` | CPU reference: norm, FWHT, 512/256-state Viterbi (full and reduced backtrace), bitpack, decode, scalar Lloyd-Max baseline, throughput, test-vector dump | full-vs-reduced backtrace bitstreams identical on 2000 groups per type; decoded state sequence == Viterbi state sequence; TCQ vs scalar rel-MSE 1.90 dB (3-bit) / 1.69 dB (2-bit) on N(0,1) data |
| `check_vs_spiritbuun.py` | Cross-check of `tcq_ref.c` output against spiritbuun's own numpy Viterbi (`training-scripts/tcq_train_vectorized.py` from HF dataset `spiritbuun/turboquant-tcq-kv-cache`) on identical rotated inputs | 0 / 512 state-sequence mismatches |
| `tcq_sycl_spike.cpp` | Standalone SYCL encoder, three designs: A (512 work-items, CUDA-style), B (one sub-group per group, register-resident), C (64 work-items, one per predecessor block) | all three bit-exact vs `tcq_ref.c` on 4096 groups on Intel Arc A770 (Level Zero, oneAPI 2026.0); 1/4096 fp16 norm off by one ulp for A and C (tree-vs-sequential sum order) |

Regenerate the test vectors (2.3 MB, deliberately not kept here):

```bash
gcc -O2 -o tcq_ref tcq_ref.c -lm && ./tcq_ref 2000        # writes tcq_vectors.bin (4096 groups)
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O2 -std=c++17 -Wno-deprecated-declarations -o tcq_sycl tcq_sycl_spike.cpp
ONEAPI_DEVICE_SELECTOR=level_zero:0 ./tcq_sycl 7           # verify + time kernels A, B, C
python3 check_vs_spiritbuun.py                             # needs numpy; ~1 min
```

`tcq_ref.c` and `tcq_sycl_spike.cpp` expect `ggml-turbo-wht-signs.h` next to them
(copy from `ggml/src/ggml-turbo-wht-signs.h`).

Measured on A770 (best of 5/20 runs, event-timed kernel only):

| Kernel | 4096 groups | 16 groups (one decode-step-like launch) |
| --- | ---: | ---: |
| A (512 WI + reduced SLM backtrace) | 1.19 us/group | 120 us |
| B (sub-group 32, register-resident) | 1.35 us/group | 363 us |
| C (64 WI, one per predecessor block) | **0.44 us/group** | **94 us** (86 us for 8 groups) |

If you copy the codebooks anywhere, keep spiritbuun's attribution.
