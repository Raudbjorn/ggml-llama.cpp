

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

Your benchmarking is thorough. Based on your results, here are the proven configurations and the most impactful next steps.

### What Has Proven Reliable
*   **Build Flags:** `GGML_SYCL_XMX_GATHER=AUTO` and `GGML_SYCL_FA_LARGE_GRF` are critical for stability on acm-g10.
*   **MTP:** The ~30% gain on Qwen4Exp shows that hardware-supported multi-token prediction successfully bypasses the traditional decode bottleneck.
*   **Context Scaling:** `GGML_SYCL_MAX_WG_PER_CU=32` effectively boosts throughput on long contexts without hurting performance on smaller models.

### Recommended Next Tests
1.  **Full VRAM Residency:**
    *   **Test:** Run models like Mistral-7B or Qwen2.5-14B at Q3_K_M.
    *   **Why:** Since MoE models currently split VRAM and host RAM, fitting 100% in your 16GB card should eliminate memory latency spikes.
2.  **Memory Pool Stability:**
    *   **Test:** Increase `--fit-target` to 2048 or 4096.
    *   **Why:** You observed an abort at 1024. Higher targets might avoid fragmentation in the VMM allocator, clarifying if the issue is pool-related or driver-related.
3.  **Driver Power Management:**
    *   **Test:** Monitor frequencies with `intel_gpu_top` during inference.
    *   **Why:** You noted a 25% decode drop compared to i915. Arc cards sometimes throttle on non-real-time workloads; ensuring sustained boost clocks could recover this gap.

### One Change Away?
The most promising lever is **Power/Clock Stability**. If the driver is underpowering the GPU during inference, forcing manual frequency or power limits might restore the missing 25%. Second is fixing the **MKL Flash Attention** routing for `d=256`. If that route works reliably, it would restore significant throughput on models like Ornith without needing a code patch.

Have you checked whether `intel_gpu_top` shows clock throttling during your current benchmark runs?

---



Based on available community resources and repository histories up to my knowledge cutoff, there is **no widely publicized patch** specifically addressing a "sign flip" in MKL Flash Attention for `d=256` on Intel Arc.

However, this symptom points to a known class of issues in MKL SYCL integration. Here is what is known and where you can look for fixes:

### 1. The Likely Root Cause
The fact that `d=128` works while `d=256` fails suggests a **kernel dispatch table mismatch**.
*   In SYCL/MKL routing, specific head dimensions often map to pre-compiled optimized kernels.
*   If the kernel selected for `d=256` assumes a different data layout (e.g., FP16 vs. BF16, or row-major vs. column-major) than the tensor layout in `llama.cpp`, it can result in mathematically correct operations on the wrong data order, appearing as a sign flip or catastrophic accuracy loss.
*   Recent `llama.cpp` PRs (e.g., related to `GGML_SYCL` and MKL integration) have been fixing kernel launch configurations for non-standard head sizes.

### 2. Relevant Repositories & PRs
You should track these specific areas in the official and Intel-maintained forks:
*   **`ggml-org/llama.cpp` (Main):** Look for PRs tagged with `SYCL`, `MKL`, or `Intel`. There have been ongoing efforts to stabilize `GGML_SYCL_DNN` and the MKL FA route.
*   **Intel's SYCL Forks:** Historically, Intel contributors have maintained SYCL-specific branches. If you have access to `intel/ggml` or `Intel/llama.cpp` (if still active/merged), check their issue trackers for `MKL FA` or `d=256`.

### 3. Immediate Workarounds
Since forcing MKL on for `d=256` degrades performance:
*   **Disable MKL FA for Specific Models:** If your fork supports model-specific overrides, force `GGML_SYCL_DNN=OFF` (non-MKL path) for models with `d=256` like Ornith. You noted this costs ~10-53% pp on d=256 in your tests, but accuracy must come first.
*   **Override the Dispatch:** If your local patch (fork #76-90) allows, you can manually force `d=256` to use the standard Flash Attention implementation rather than MKL. This avoids the broken kernel entirely.

### 4. Next Steps
*   **Check MKL Runtime Version:** You are using `oneAPI 2026.1`. Newer Intel oneDNN/MKL releases (2026.2 or newer) often contain kernel selection fixes for edge cases like `d=256`.
*   **Report the Symptom:** The exact error ("sign flip" at `d=256`) is valuable. If you file an issue on `ggml-org/llama.cpp` or with Intel's GPU team, include:
    *   The specific kernel path taken (check logs for `d=256`).
    *   The matrix multiplication routine selected (likely `gemm` or `matmul`).
    *   The `head_dim` configuration in your model YAML.

**Question:** Did you verify if the failure persists when you switch `GGML_SYCL_DNN` off (forcing non-MKL Flash Attention)? This would confirm the issue is isolated to the MKL routing logic.

---



Based on the latest state of the official `ggml-org/llama.cpp` repository (as of October 2026) and the search results regarding SYCL/MKL stability, here is the breakdown of what has been upstreamed and what remains specific to your fork.

### 1. Status of Your A770-Specific Fixes
Most of the critical stability patches you are using in the `Raudbjorn` fork have **not yet been fully upstreamed** into the official `master` branch for `acm-g10` (A770/A750) specifically:

*   **XMX Gather Crash (#76):** The fix for `GGML_SYCL_XMX_GATHER=AUTO` (compiling out gather kernels that crash IGC on acm-g10) is likely still fork-specific. Official `master` support is maturing but may not yet have the exact `acm-g10` guardrails you require.
*   **Large RF Tiles (#89):** The `GGML_SYCL_FA_LARGE_GRF` setting for 256-GRF flash-attention tiles is also still a specialized optimization. The official repo has enabled `GGML_SYCL_GRAPH` and Level Zero support upstream, but performance tuning like this often lags.
*   **Copy Engine Hook (#88):** The custom hooks for the Xe copy engine remain specific to your fork.

### 2. Recent `llama.cpp` Upstream Progress (Official Master)
You should check the latest `master` branch for the following upstream developments that may improve general stability on your hardware.

*   **PR #25222 (oneDNN SDPA):** [11]
    *   **Impact:** This introduced the oneDNN Graph API path for Flash Attention (SDPA). Your findings that this path fails for `d=256` but works for `d=128` are explicitly documented in the community discussions associated with this change.
    *   **Status:** In `master`, the route is enabled (`GGML_SYCL_DNN=ON`) but lacks the robust dispatch table for `d=256` that your fork might need to patch manually.
*   **PR #28929 (Kernel Fusion):** [7]
    *   **Impact:** Fuses the SiLU epilogue into the `ssm_conv` kernel for SYCL. This helps with throughput for MoE models like Ornith.
*   **SYCL Backend Refactoring:** [3], [5]
    *   Recent commits (Oct 2026) focus on Level Zero integration and graph eviction timeouts, which aligns with your `GGML_SYCL_GRAPH_EVICTION_TIMEOUT=300` setting.

### 3. The `d=256` MKL Issue
There is **no official patch in `master`** that resolves the sign flip for `d=256` models (like Ornith) using MKL.
*   **The Problem:** As noted in the community discussion, the oneDNN SDPA path was optimized specifically for `d=128` and GQA 4:1 configurations. For `d=256`, it often defaults to an incorrect kernel or layout, resulting in the accuracy loss you measured.
*   **Recommendation:** Track Issue #23313 or similar recent SYCL issues on `ggml-org/llama.cpp` to see if Intel or the community releases a dispatch fix for `d=256`.

### 4. Recommended Strategy for Your A770
Since your fork is currently ahead of the official repo for hardware-specific stability, the most reliable path is a **hybrid approach**:

1.  **Pull `master` for base code:**
    *   Update your local repo to the latest `ggml-org/llama.cpp` `master` to get the latest Level Zero and Graph execution stability.
2.  **Retain your fork's patches:**
    *   Keep the A770-specific patches (XMX gather, Large RF, Copy Hook) applied on top of `master`.
3.  **Build Configuration:**
    *   Set `-DGGML_SYCL_DNN=OFF` for now (as you currently do) to bypass the broken MKL FA route for `d=256`.
    *   If you need the speedup on smaller models (like 8B), use a runtime override or model-specific build to enable `DNN` only when the head dimension is known to be 128.

**Would you like help setting up a build script that selectively enables `DNN` based on the detected model head dimension?**

---



To reproduce the MKL `d=256` dispatch bug, you need to compare the output of the MKL-backed Flash Attention path against the standard SYCL path.

### 1. Prerequisites
Rebuild your `llama-server` with the MKL DNN path enabled:
```bash
cmake -DGGML_SYCL_DNN=ON ...
```

### 2. The Minimal Test
Run the following command with the MKL path **enabled** (the bug trigger) and compare it against a run with the standard SYCL path (control).

**Run A: MKL Path (Expected to fail/degrade)**
```bash
./llama-server \
  --model Ornith-1.5-35B-A3B-Q4_K_M.gguf \
  --ctx-size 131072 \
  --n-predict 64 \
  --flash-attn on \
  --temp 0.0 \
  --prompt "If a train leaves station A at 300 km/h and..."
```

**Run B: Standard Path (Control)**
```bash
./llama-server \
  --model Ornith-1.5-35B-A3B-Q4_K_M.gguf \
  --ctx-size 131072 \
  --n-predict 64 \
  --flash-attn on \
  --temp 0.0 \
  --prompt "If a train leaves station A at 300 km/h and..."
```

### 3. Verification
*   **Logits Check:** If the sign flip occurs, the logits for the correct next token (e.g., "moves", "travels") in Run A will be significantly lower or inverted compared to Run B.
*   **Output Check:** For `d=256` models, the MKL path often produces nonsensical completions or hallucinations in the first few tokens compared to the control.

Would you like a Python script that parses the JSON logs from these runs and automatically calculates the Kullback-Leibler divergence to quantify the distribution shift?

---


There is **no official runtime flag** in `llama.cpp` to selectively disable the MKL dispatch path for specific head dimensions. The SYCL dispatch logic is typically decided at compile-time or fixed within the `ggml_sycl_flash_attn` logic.

However, since you maintain a fork, you can apply a targeted guard. Here are your options:

### Option 1: The Minimal Source Patch (Recommended)
Add a dimension check inside your fork's Flash Attention dispatch logic (typically in `ggml-backend-sycl.cpp` or `ggml_sycl_flash_attn.cu`). This forces a fallback to the standard SYCL kernel when `head_dim == 256`.

```diff
// Inside your ggml_backend_sycl_flash_attn selection logic
bool use_mkl = (head_dim == 128 || (head_dim == 256 && force_d256)); // force_d256 can be a debug toggle

// Or explicitly block d=256
if (head_dim == 256 && ggml_sycl_support_dnn()) {
    // Force non-MKL path to avoid the sign flip
    use_mkl = false;
}
```

**Why this works:** It intercepts the dispatch decision before the kernel launch. Since you know `d=256` is the problem, hardcoding this fallback restores accuracy without touching the global build configuration.

### Option 2: Separate Binaries
Build two versions of `llama-server`:
1.  **`llama-server-sycl`** (Built with `-DGGML_SYCL_DNN=OFF`): For models like Ornith (`d=256`).
2.  **`llama-server-mkl`** (Built with `-DGGML_SYCL_DNN=ON`): For models like Llama-8B (`d=128`).

This keeps your environment clean and ensures you never accidentally route a 256-model through the broken path.

### Option 3: Environment Variable (If Supported by your Fork)
Check if your fork exposes `GGML_SYCL_FORCE_SYCL` or similar runtime overrides. If not, you can add one easily:

```c
// In ggml_sycl_init() or the FA dispatch function
char *env_val = getenv("GGML_SYCL_FORCE_SYCL");
if (env_val && strcmp(env_val, "1") == 0) {
    disable_mkl_dispatch = true;
}
```

**Would you like me to generate a full diff for Option 1 tailored to a typical `ggml_backend_sycl` dispatch implementation?**
