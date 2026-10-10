This is an incredibly thorough set of benchmarks. You have already bypassed the "beginner" and "intermediate" tuning phases and are operating at a level of hardware-software co-optimization usually reserved for the primary maintainers of the SYCL backend.

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

To answer your core question: **Are you one configuration change away from a surge in performance?**

Probably not a "surge" (e.g., 2x), because you have already optimized the primary compute paths (XMX, Flash Attention, SYCL Graphs). However, you are likely a few *architectural* and *driver* shifts away from another 15-25% gain.

Here is a breakdown of what is left to test, what is promising, and where the remaining bottlenecks lie.

---

### 1. The "Elephant in the Room": The `xe` Driver vs. `i915`
You noted a **25-30% performance drop** on the `xe` driver compared to `i915`. This is the most promising area for a "surge."

The `xe` driver is the future, but its compute scheduling and memory management are still maturing compared to the legacy `i915` path for DG2.
*   **Test:** If your workflow allows, run a side-by-side comparison with the same build on a stable `i915` kernel. If the gap persists, the "surge" isn't in your `llama.cpp` config, but in the Intel kernel's command submission overhead or power management.
*   **Investigation:** Check if `xe` is aggressively downclocking the GPU during the prompt processing phase or if there is a mismatch in how the `xe` driver handles the Blitter vs. the Copy Engine.

### 2. Memory Bound: The MoE Bottleneck
Your Ornith 35B results (37 t/s real text vs 49 t/s bench) confirm you are **bandwidth-bottlenecked** due to the VRAM/Host RAM split.

On an A770, the moment you spill out of 16GB VRAM, you move from $\approx 560$ GB/s (VRAM) to $\approx 60-100$ GB/s (DDR5). No amount of SYCL tuning can overcome this physics gap.
*   **What to test:** Try **IQ quants (Importance Quantization)**. If you can squeeze Ornith down to a size that fits entirely in 16GB (including the KV cache for your 128k context), you will see a massive jump in "real world" tokens per second.
*   **KV Cache Quantization:** You are using `q8_0` for cache. Try `q4_0` for the KV cache. This reduces the VRAM footprint of the context, potentially allowing a larger model (or a higher quant of the same model) to fit entirely on the GPU.

### 3. The XMX "Gather" and Kernel Tuning
Since `GGML_SYCL_XMX_GATHER=AUTO` is now stable but effectively avoids the problematic paths, you are essentially running XMX in a "safe" mode.
*   **What to test:** Look into the **Work-group size** further. You found `MAX_WG_PER_CU=32` helped. There may be a "sweet spot" for different model architectures.
    *   Test `MAX_WG_PER_CU` values of 48 or 64 for MoE models. MoE has different sparsity patterns that might benefit from higher occupancy.
*   **The oneDNN Paradox:** Your finding that `oneDNN` is 45-65% slower is significant. This suggests the current `ggml-sycl` kernels are better tuned for the A770's specific EU (Execution Unit) layout than the general-purpose oneDNN libraries. I would stick with `OFF` but keep an eye on oneAPI 2026.x updates.

### 4. Speculative Decoding: Moving Beyond N-grams
N-gram speculative decoding is "cheap" but low-reward. Since you have a powerful CPU (7900X3D) and 16GB VRAM:
*   **The Promising Path:** **Draft Model Speculation.**
    *   Use a tiny model (e.g., a 100M-500M parameter model or a heavily quantized Phi-2/Gemma-2B) as the drafter, and Ornith/Llama-3.1 as the verifier.
    *   If the drafter fits in the remaining VRAM, you can see speedups of 1.5x to 2.0x on structured text, far exceeding n-grams.

### 5. Summary Checklist for your next "Campaign"

| Target | Action | Expected Result |
| :--- | :--- | :--- |
| **Driver** | Re-test `i915` vs `xe` with identical build | Recover 20-30% "lost" performance |
| **Memory** | Move to IQ quants / `q4_0` KV Cache | Eliminate Host RAM spill $\rightarrow$ Huge MoE boost |
| **Speculation** | Draft Model (LLM $\rightarrow$ LLM) instead of N-gram | Significant increase in token throughput |
| **Tuning** | Test `MAX_WG_PER_CU=48/64` on MoE | Marginal (5-10%) TG improvement |
| **Models** | Test **Phi-4** or **DeepSeek-V3 (Small/Distill)** | Benchmark XMX efficiency on newer architectures |

**Final Verdict:** You have essentially "maxed out" the current software configuration for the `xe` driver. Your most promising path forward is **reducing the memory footprint to avoid the DDR5 bottleneck** and **experimenting with draft-model speculation**.
