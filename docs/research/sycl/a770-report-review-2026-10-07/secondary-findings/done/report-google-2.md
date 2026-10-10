Here is a direct comparison between the initial optimization hypotheses and the empirical findings from your campaign (`input_file_0.md`), followed by a consolidated set of actionable changes.

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

---

### Part 1: Recommendation vs. Empirical Benchmark Reality

| Area / Hypothesis | Previous Recommendation | Empirical Benchmark Findings (`input_file_0.md`) | Verdict & Architectural Explanation |
| :--- | :--- | :--- | :--- |
| **GPU Clock Pinning (`xe` decode regression)** | Suspected sluggish GuC frequency scaling on `xe`; recommended pinning to 2400 MHz. | **Finding 6:** `pin 2400 = default`. Pinning 2000 was -7%, pinning 1500 was -19%. Power saving had no effect. | **Refuted as root cause.** The card is already sustaining peak clocks (2400 MHz) by default. The 25-30% decode regression on `xe` vs `i915` is not frequency throttling; it stems from kernel driver submission/VM_BIND overhead and scheduler latency. |
| **Level Zero Immediate Command Lists (`ILCL`)** | Test toggling immediate command lists (`UR_L0_USE_IMMEDIATE_COMMANDLISTS`). | **Finding 4:** Unsetting ILCL behaves as `=1`. Explicitly disabling it (`ILCL0`) causes a massive **-23% tg penalty**. | **Already optimal.** Default is `=1` and must stay on. Setting it to `0` introduces unacceptable dispatch latency. |
| **Expert Offloading & Prefetching** | Turn `--moe-cache` on and investigate caching un-offloaded experts. | **Findings 7 & 9:** `--prefetch-experts-slots 4` consumed ~850 MiB outside the `--fit` budget and gave **no speedup** (44.7 vs 45.5 t/s), while triggering VMM out-of-memory aborts. | **Prefetch is counterproductive.** Host-to-device streaming overhead negates prefetch gains on DG2; the memory footprint spike pushes `--fit-target 1024` over the edge into VMM allocation aborts. |
| **FlashAttention / oneMKL vs. Head Dimension** | DG2 GRF pressure at $d=256$ causes register spills and cuts occupancy. | **Finding 2:** Confirmed with stark divergence:<br>- $d=128$ (8B): MKL is **+32% to +63% pp**.<br>- $d=256$ (Ornith / 9B): MKL is **-10% to -53% pp** (clean: 208 vs 118 t/s at 32k). | **Strongly validated.** oneMKL FA lacks efficient tiling for $d=256$ on ACM-G10, causing register thrashing. Running Ornith with MKL FA ON cuts prompt-processing speed in half. |
| **Workgroup Sizing (`MAX_WG_PER_CU`)** | Default 16 can under-saturate subslices at context depth. | **Finding 3:** `MAX_WG_PER_CU=32` gives **+5.2% @16k, +10.3% @32k, and +18.0% @64k** on Ornith with bit-identical/parity outputs. | **Validated & deployed.** Drop-in applied (`wg32.conf`). |
| **Compute Engine Mode (`ccs_mode`)** | Level Zero / compute slicing evaluation. | **Finding 1:** `ccs_mode=1` is strictly best. Mode 2 is -13% tg / -17.5% tg@8k; Mode 4 is -35%. | **Validated.** DG2 compute engines do not scale multi-instance compute slices for single-client llama.cpp; single compute engine (`ccs_mode=1`) minimizes contention. |
| **Speculative Decoding** | N-gram draft vs. target model. | **Finding 7:** On a varied 10-prompt mix, `ngram-mod` is **-6.2%** at $T=0.6$ and `ngram-simple` is **-2.8% to -3.3%**. | **Refuted for production MoE.** Verification batch cost on Ornith is too punishing (4 tokens cost 3.9x a decode step; 8 tokens cost 5.6x). The acceptance rate on non-repetitive text does not cover the verification overhead. |
| **Multi-Token Prediction (MTP)** | Low draft overhead via native heads. | **Finding 8:** Qwen4Exp MTP ($n=3$) reached **17.6 t/s vs 13.3 t/s (+32%)**. | **Strongly validated.** MTP avoids drafting overhead and leverages DG2's surplus compute during single-token passes. |
| **Host CPU Scheduling** | Asymmetric CCD affinity on 7900X3D. | **Finding 5:** Pinning to CCD0 (V-Cache) with `-t 6` gave **+2.4% tg**; CCD1 gave **-3% to -6%**; `-t 24` was **-10.5%**. | **Validated.** Memory-bound MoE offloading is heavily sensitive to cross-CCD Infinity Fabric hops. |

---

### Part 2: Consolidated Actionable Plan

Based on the empirical evidence, the system is **not** one magic environment variable away from a 50% jump, but a sequence of concrete changes will eliminate existing regressions and stabilize throughput.

#### 1. Immediate Production Changes (Ornith Service)

* **Kill `ngram-mod` in production flags:**
  Drop `--spec-type ngram-mod` from your `llama-server` runtime args. At your configured sampling (`temp 0.6`), it is a measured **6.2% net loss** on varied prompts due to verification batch costs (4 tokens = 3.9x decode step).
* **Hardcode FA head-dimension gating (File fork Issue/PR #01):**
  Ornith ($d=256$) is losing **up to 53% prompt-processing throughput** with oneMKL FA on.
  * Add a check in your fork's dispatch layer: enable the MKL FA path only when `head_dim == 128` (or when `head_dim <= 128`), and fall back to the native SYCL FA kernel for $d=256$.
* **Increase `--fit-target` to 2048 and drop expert prefetch:**
  * Keep `--fit-target 2048` (or `3072`). At `1024`, Level Zero virtual memory reservations fail under batched processing (`UR_RESULT_ERROR_OUT_OF_RESOURCES`).
  * Ensure `--prefetch-experts-slots` remains **off** (saving ~850 MiB of VRAM with zero latency penalty).
* **Pin strictly to CCD0:**
  Adjust the systemd unit/wrapper for `llama-server` to execute with:
  ```bash
  taskset -c 0-5,12-17 llama-server ... --threads 6
  ```
  This eliminates Infinity Fabric hops to CCD1, recovering +2.4% tg and avoiding thread migration noise.

#### 2. Tests to Prove / Disprove the Remaining Variables

* **Identify the `xe` vs. `i915` 25-30% Decode Gap:**
  Since frequency pinning proved DG2 is already at 2400 MHz, the regression is submission latency.
  * **Test:** Profile token submission using Level Zero tracing (`ZE_ENABLE_TRACING=1` with `ze_tracer` / Intel VTune) or `perf sched`.
  * **Test kernel parameters:** On the `xe` driver, inspect VM_BIND batching and GuC scheduling timeslices:
    ```bash
    # Test lowering timeslice from default 1000 us if supported in sysfs
    /sys/class/drm/card*/device/tile0/gt0/timeslice_duration_us
    ```
* **Verify Batch Sizes on Prompt Processing:**
  Finding 5 noted that `-ub 256` was -33% pp and `-ub 2048` was -4% pp. Verify if `-b 512 -ub 512` or `-b 1024 -ub 1024` stabilizes memory pool reservations at long context without triggering the physical allocation abort.
* **Evaluate Native 14B Dense vs Split 35B MoE:**
  Since Ornith spills over PCIe/DDR5 (real text decode is ~35-38 t/s):
  * Benchmark **Qwen2.5-14B (Q4_K_M or IQ4_XS)** natively fitting in 16 GB VRAM.
  * If 14B achieves sustained >40-45 t/s without host memory bus contention, it may deliver higher end-to-end throughput and conversational quality than a host-split 35B MoE.

#### 3. Strategic Path Forward
* **Target MTP architectures:** Multi-Token Prediction is clearly the winning speculation strategy for this hardware (+32% net gain on Qwen4Exp), whereas draft models and n-grams are choked by the verification cost and PCIe offload bottlenecks.
* **Keep `ccs_mode=1` and `MAX_WG_PER_CU=32`:** These two settings are proven solid wins for your setup and should be preserved in all persistent unit profiles.
