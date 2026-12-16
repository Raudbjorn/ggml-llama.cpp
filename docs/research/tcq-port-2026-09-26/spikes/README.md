# TCQ spike artifacts (2026-09-26) - THROWAWAY, kept as oracle material

These files were produced during the feasibility spike for porting TURBO3_TCQ /
TURBO2_TCQ (trellis-coded KV quantization, Madreag/turbo3-cuda commit ae6ee21b9,
origin spiritbuun) to CPU / SYCL / Vulkan. They are NOT production code. They are
kept because they were validated and the implementation plan reuses them as the
reference oracle.

| File | What | Validation performed |
| --- | --- | --- |
| `tcq_codebooks.h` | 512-entry (3-bit) and 256-entry (2-bit) GLA codebooks, extracted verbatim from `ggml/src/ggml-cuda/turbo-tcq.cuh` in Madreag/turbo3-cuda @ 369a73549 | float count 512 + 256 checked; sha256 a6a7c61f9c9b8186... |
| `tcq_ref.c` | CPU reference: norm, FWHT, 512/256-state Viterbi (full and reduced backtrace), bitpack, decode, scalar Lloyd-Max baseline, throughput, test-vector dump | full-vs-reduced backtrace bitstreams identical on 2000 groups per type; decoded state sequence == Viterbi state sequence; TCQ vs scalar rel-MSE 1.90 dB (3-bit) / 1.69 dB (2-bit) on a scale mixture (each N(0,1) draw multiplied by its own uniform factor in `[0.5, 1.5)`) |
| `check_vs_spiritbuun.py` | Cross-check of `tcq_ref.c` output against spiritbuun's own numpy Viterbi (`training-scripts/tcq_train_vectorized.py` from HF dataset `spiritbuun/turboquant-tcq-kv-cache`) on identical rotated inputs | 0 / 512 state-sequence mismatches |
| `tcq_sycl_spike.cpp` | Standalone SYCL encoder, three designs: A (512 work-items, CUDA-style), B (one sub-group per group, register-resident), C (64 work-items, one per predecessor block) | all three bit-exact vs `tcq_ref.c` on 4096 groups on Intel Arc A770 (i915 era, Level Zero, oneAPI 2026.0); 1/4096 fp16 norm off by one ulp for A and C (tree-vs-sequential sum order) |

## Reproduce in a scratch directory

Start at the repository root. The C generator overwrites `tcq_vectors.bin` in its
working directory. Keep contraction off so its sequential fp32 norm matches NumPy.

```bash
set -e
scratch=$(mktemp -d)
cp docs/research/tcq-port-2026-09-26/spikes/{tcq_ref.c,tcq_sycl_spike.cpp,tcq_codebooks.h,check_vs_spiritbuun.py} \
   ggml/src/ggml-turbo-wht-signs.h "$scratch/"
cd "$scratch"
gcc -O2 -ffp-contract=off -o tcq_ref tcq_ref.c -lm
./tcq_ref 2000
test "$(wc -c < tcq_vectors.bin)" -eq $((4096 * 563))
python3 check_vs_spiritbuun.py  # requires NumPy
```

Both readers require exactly 4096 records. The Python check compares the first
512 paths and allows equal-cost alternatives within its relative tolerance of
1e-5. The generator exits before opening the output if either parity check fails.
Discard the output of a failed run, including any stale file from a previous run.

### A770

Follow [GPU Discipline](../../../../AGENTS.md#gpu-discipline-mandatory-before-timing-runs)
before timing. Stop the service if active, verify sole tenancy with
`sudo fuser -v /dev/dri/renderD128` and check the kernel log for i915 or xe faults
before and after the run. Record the bound driver. Stop on contention, a timeout,
a reset or a fault. Restore the previous service state even on failure.

```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O2 -std=c++17 -Wno-deprecated-declarations -o tcq_sycl tcq_sycl_spike.cpp
basename "$(readlink /sys/bus/pci/devices/0000:03:00.0/driver)"
ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout --kill-after=10s 180s ./tcq_sycl 7
```

All selected kernels must pass before timings start. Require exact bitstreams
and finite nonnegative fp16 norms within one ulp of the CPU reference.

### Failure checks

Run in the same scratch directory. Each command under test must return 1.

```bash
expect_tcq_failure() {
    local status=0
    "$@" || status=$?
    test "$status" -eq 1
}
mkdir full short corrupt
ln -s /dev/full full/tcq_vectors.bin
(cd full && expect_tcq_failure ../tcq_ref 1)
head -c $((8 * 563)) tcq_vectors.bin > short/tcq_vectors.bin
(cd short && expect_tcq_failure timeout 10s ../tcq_sycl 7)
cp tcq_vectors.bin tcq_codebooks.h ggml-turbo-wht-signs.h corrupt/
(cd corrupt && python3 -c 'from pathlib import Path
p = Path("tcq_vectors.bin")
v = bytearray(p.read_bytes())
v[512] ^= 1
p.write_bytes(v)')
(cd corrupt && expect_tcq_failure python3 ../check_vs_spiritbuun.py)
```

Check for the write diagnostic, rejection before device selection and one
strictly worse path, respectively.

## Historical timings

The 2026-09-26 A770 measurements were made in the i915 era (best of 5/20
runs, event-timed kernel only). For xe comparisons, rerun both arms on the same boot.

| Kernel | 4096 groups | 16 groups (one decode-step-like launch) |
| --- | ---: | ---: |
| A (512 WI + reduced SLM backtrace) | 1.19 us/group | 120 us |
| B (sub-group 32, register-resident) | 1.35 us/group | 363 us |
| C (64 WI, one per predecessor block) | **0.44 us/group** | **94 us** (86 us for 8 groups) |

If you copy the codebooks anywhere, keep spiritbuun's attribution.
