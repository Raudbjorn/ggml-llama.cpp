Based on your testing setup, hardware telemetry, and compiler flags, you have already extracted much of what the SYCL/Level Zero toolchain can deliver on DG2 (ACM-G10).

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

---

### 1. Are You One Configuration Change Away from a Surge in Performance?

Yes, there are **three immediate candidate levers** that can swing performance by 15% to 35% on this exact hardware:

#### A. Lock the GPU Frequency Governor (Fixing the 25-30% `xe` decode regression)
The single-token generation loop (`tg`) is bursty: a short memory-bound kernel dispatch sequence followed by CPU/driver submission overhead. On the upstream `xe` kernel driver, the frequency scaling governor on DG2 is notoriously sluggish compared to the mature GuC governor on `i915`. Between token iterations, the hardware drops to idle/base clocks (600-900 MHz) and rarely ramps to the 2100-2400 MHz peak during low-occupancy decode kernels.

Check your current clock under load:
```bash
cat /sys/class/drm/card*/device/tile0/gt0/freq0/act_freq
```
If it fluctuates below 2100 MHz during `llama-bench -m ... -n 64`, lock the minimum frequency to maximum:
```bash
# Verify the sysfs paths on your xe instance:
echo 2400 | sudo tee /sys/class/drm/card*/device/tile0/gt0/freq0/min_freq
```
*Locking the clock governor alone often recovers the 20-30% decode regression seen when migrating from `i915` to `xe`.*

#### B. Turn `--moe-cache` ON for Split Offload
Running **Ornith-35B-A3B** across 16 GB VRAM and DDR5 host RAM with `--moe-cache off` leaves substantial performance on the table.
* **The bottleneck:** PCIe 4.0 x16 delivers ~25-28 GB/s bidirectional throughput, and dual-channel DDR5 delivers ~65-75 GB/s. ACM-G10's GDDR6 delivers **512 GB/s**. Every token routed to an un-cached host expert stalls on PCIe bus latency.
* **The fix:** Allocate 2-4 GB of VRAM to an active expert cache (`--moe-cache 2048` or `--moe-cache 4096`). MoE token routing exhibits high temporal locality. Caching frequently activated experts in local GDDR6 prevents repeated host memory and PCIe round-trips.

#### C. Toggle Level Zero Immediate Command Lists
In oneAPI 2025/2026, the unified runtime (UR) Level Zero adapter can bypass standard command list closure/submission overhead via immediate command lists:
```bash
export UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
# (or the legacy flag if using older builds):
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
```
*(Note: If already set to 1 by default in your oneAPI 2026.1 environment, test with `=0`. In some SYCL graph / Level Zero workloads on Arc A-series, Intel notes that forcing explicit command batching via `=0` can outperform immediate command lists depending on graph capture semantics).*

---

### 2. What Has Been Proved to Work Well and Reliably on the A770?

1. **Sub-16 GB Native Footprints (Dense <=14B):**
   * The A770's 256-bit GDDR6 bus (512 GB/s) and 512 XMX engines punch above their weight when models fit strictly in local VRAM.
   * Models like **Llama-3.1-8B (Q4_K_M / Q8_0)** and **Qwen2.5-14B (IQ4_XS or Q3_K_L)** saturate the memory controller cleanly. Once a model spills over 16 GB, the PCIe interconnect creates an unavoidable performance drop.
2. **Head Dimension $d=128$ Architectures:**
   * DG2's compute architecture operates on an Execution Unit (EU) register file of 128 GRF (General Register File) by default, switchable to 256 GRF mode.
   * At $d=128$ (standard LLaMA/Mistral), tiling fits into GRF without register spilling, maintaining maximum thread occupancy per Subslice.
   * At $d=256$ (Qwen2.5/3.5, Gemma), GRF pressure forces the compiler to spill to scratch memory or cut workgroup occupancy in half, directly explaining your -10% to -53% prompt-processing drop on oneMKL.
3. **Mesa Vulkan Backend (radv/anv):**
   * For pure single-stream decode stability without oneAPI driver overhead, `llama.cpp` built with `-DGGML_VULKAN=1` using the latest Mesa `anv` driver has proven remarkably rock-solid on ACM-G10, often rivaling or exceeding SYCL tg latency due to lower submission overhead.

---

### 3. What Else Should You Test Out?

#### A. Investigate the `ggml_sycl_pool_vmm::alloc` Failure
Your pool abort at `--fit-target 1024` is typical of Level Zero virtual memory reservation exhausting the maximum addressable allocation slice per single virtual mapping on DG2.
* **Test:** Set the Level Zero relaxed allocation limit environment variable:
  ```bash
  export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
  # or
  export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
  ```
* Alternatively, test disabling VMM pooling (`GGML_SYCL_ENABLE_VMM=0` or `--no-mmap`) to let Level Zero fall back to standard physical block allocations.

#### B. Speculative Drafting: Draft Model vs. N-gram
You found `ngram-mod` neutral to negative (-6%) on general text and only winning on repetitive copy/edit tasks.
* **Why:** On an A770 running a ~35B MoE, token generation is memory-latency bound, but the GPU has **surplus compute headroom**.
* **What to test:** Use a lightweight speculative draft model instead of n-gram:
  * For example, pairing a 0.5B or 1.5B draft model (`--model-draft Qwen2.5-0.5B-Q4_K_M`) against a 7B/14B/35B target model.
  * Because DG2 can evaluate speculative verification batches (pp) via XMX at hundreds of tokens/sec, speculative acceptance ratios of 60-75% yield a net +30% to +50% wall-clock speedup on non-repetitive text where n-grams fail.

#### C. CPU Pinning for Split Inference (7900X3D Asymmetry)
Because your MoE setup relies on host RAM and CPU threads, the 7900X3D's asymmetric cache architecture is critical:
* **The Problem:** CCD0 has 96 MB V-Cache (lower clocks); CCD1 has higher clocks but standard cache. Inter-CCD communication over Infinity Fabric adds ~70-80 ns of latency.
* **Test:** Explicitly lock `llama-server` to CCD0 (cores 0-5 + SMT threads 6-11) using `numactl`/`taskset`:
  ```bash
  taskset -c 0-5,12-17 ./llama-server ...
  ```
  Compare this against binding exclusively to the high-frequency CCD1 (`taskset -c 6-11,18-23`). For memory bandwidth-heavy hybrid offload, avoiding cross-CCD cache invalidation is essential.

#### D. Test Quantization Formats Tailored to XMX (DPAS)
ACM-G10's XMX hardware natively executes `DPAS` (Dot Product Accumulate Systolic) instructions for INT8 and FP16.
* Compare **`Q4_0` / `IQ4_NL`** against **`Q4_K_M`**. The K-quants have more complex scale/offset decompression logic inside the inner kernel loop, which can cause register pressure on DG2 EUs. Pure `Q4_0` or `Q8_0` maps significantly cleaner to SYCL XMX vector lanes.

---

### 4. What Is Most Promising for the Arc A770 Right Now?

1. **Multi-Token Prediction (MTP) Heads:**
   Your tests with `Qwen4Exp` with MTP showed a jump from **13.3 t/s to 17.6 t/s (+32%)**. MTP does not require keeping a secondary draft model in VRAM, eliminating the draft memory footprint while taking full advantage of DG2's unused compute budget during token verification. Following models that release native MTP heads is one of the highest-ROI paths on this card.
2. **OpenVINO GenAI C++ Runtime (GGUF Reader):**
   Intel's upstream engineers optimize their proprietary GEMM kernels and XMX scheduling inside OpenVINO before those techniques trickle down to GGML SYCL. OpenVINO's GenAI pipeline includes a native GGUF reader. Benchmarking your top models through OpenVINO GenAI provides an empirical baseline for the hardware's true architectural ceiling on Linux.
3. **High-Density 14B Models (e.g., Qwen 2.5 14B):**
   14B parameter models quantized with IQ4_XS or Q4_K_S fit inside ~9-11 GB of VRAM, leaving ~4-6 GB for a 32k-64k context window with quantized KV cache (`q8_0`). This avoids the PCIe memory spill entirely, keeping all attention and feed-forward passes within the A770's 512 GB/s local memory bus.
