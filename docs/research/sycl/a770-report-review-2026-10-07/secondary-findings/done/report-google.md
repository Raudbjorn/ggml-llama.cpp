This is a masterclass in hardware characterization. You have effectively mapped the performance surface of the A770 on the `xe` driver.

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

Comparing my previous general recommendations with your specific empirical data, it is clear that you have already eliminated several "generic" optimizations (like oneDNN) and discovered specific architectural sensitivities (head-dimension dependency for MKL FA) that are not yet common knowledge in the community.

Here is the consolidation of your findings into a set of **actionable changes**, categorized by the "cost" of the change and the expected impact.

### 1. Immediate "Low-Hanging Fruit" (Configuration)
These are changes you can apply now to your production service to lock in the wins from this campaign.

*   **Hardcode `MAX_WG_PER_CU=32`:** Your tests prove this is a significant win for long-context MoE (up to +18% tg @ 64k) while remaining neutral for dense 8B models.
*   **Stick to `ccs_mode=1`:** You have definitively proven that modes 2 and 4 introduce significant regressions (up to -62% on 8B).
*   **CPU Pinning/Threading:** Lock the service to **-t 12** (or -t 6 on CCD0). Avoid -t 24.
*   **Disable N-gram Speculation for General Use:** Your data shows that the verify-batch cost on the A770 (3.9x for 4 tokens) outweighs the acceptance rate for most real-world prompts. Unless the workload is specifically copy-paste/code-heavy, n-grams are a net negative or neutral.

### 2. High-Impact "Architectural" Shifts (The "Surge" Potential)
Since you are not seeing a "surge" from env-vars, the remaining gains are in memory management and model selection.

*   **The VRAM Spill Fix (Priority One):**
    *   **The Problem:** Your Ornith results (37 t/s real vs 49 t/s bench) prove the DDR5 bottleneck is your primary ceiling.
    *   **The Action:** Test **IQ quants** (e.g., IQ4_XS or IQ3_M) or **KV Cache Quantization (`-ctk q4_0 -ctv q4_0`)**.
    *   **The Goal:** Fit the entire model + KV cache within the 16GB VRAM. Eliminating the host-RAM spill will provide a larger performance jump than any SYCL kernel tuning.
*   **MTP (Multi-Token Prediction) over N-grams:**
    *   **The Finding:** Qwen4Exp with MTP (17.6 t/s) crushed the non-speculative baseline (13.3 t/s).
    *   **The Action:** Prioritize models that support MTP or implement actual Draft Model speculation (Small LLM $\rightarrow$ Large LLM) rather than N-grams.
*   **The Driver Regression:**
    *   **The Finding:** You noted a 25-30% loss on `xe` vs `i915`.
    *   **The Action:** If you have a stable `i915` environment, run a final validation on your "optimized" config (WG32, mode 1) there. If the 30% gap remains, the "surge" is waiting for an Intel kernel update, not a `llama.cpp` flag.

### 3. Upstream Contributions (The "Reviewer" Path)
Your findings are valuable enough to be merged into the main `ggml-sycl` or `llama.cpp` branches. I strongly recommend filing the issues you drafted:

*   **The Head-Dim Gate (Issue 01):** The fact that MKL FA is $+63\%$ for $d=128$ but $-53\%$ for $d=256$ is a critical finding. The codebase needs a logic gate: `if (head_dim == 128) enable_mkl_fa() else disable_mkl_fa()`.
*   **VMM Allocation/Fit-Target (Issue 02):** Your evidence regarding `UR_RESULT_ERROR_OUT_OF_RESOURCES` and the impact of `--prefetch-experts-slots` suggests a need for better memory accounting in the SYCL pool allocator.
*   **WG_PER_CU Defaults:** Your data suggests that for DG2 (acm-g10), the default `16` is too conservative for MoE models.

### Summary Table for Next Steps

| Target | Action | Expected Result |
| :--- | :--- | :--- |
| **VRAM** | IQ Quants $\rightarrow$ Fit in 16GB | **Massive** $\uparrow$ (Removes DDR5 bottleneck) |
| **Driver** | `i915` Validation | **Significant** $\uparrow$ (Recover 25-30% loss) |
| **Spec** | MTP / Draft Models | **Moderate** $\uparrow$ (1.2x - 1.5x throughput) |
| **Build** | Implement Head-Dim Gate | **Stability/Perf** $\uparrow$ (Prevents $d=256$ regression) |
| **Config** | `MAX_WG_PER_CU=32` | **Small/Moderate** $\uparrow$ (+5-18% on long context) |
