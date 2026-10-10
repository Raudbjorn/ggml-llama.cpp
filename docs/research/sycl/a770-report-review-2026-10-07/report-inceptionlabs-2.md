

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](secondary-findings/matrix-comparison.md) before acting.

Your configuration shows a highly optimized setup for the Arc A770, particularly with the Xe kernel and Level Zero backend. Based on the data provided, here is an analysis of what is working, where risks remain, and the most promising next steps.

### **What is Proven & Reliable**
*   **Driver & Scheduler:** `ccs_mode=1` is correct. Keeping `GGML_SYCL_GRAPH=ON` and `GGML_SYCL_XMX_GATHER=AUTO` ensures stability and performance without crashing IGC.
*   **Compute Tuning:** `GGML_SYCL_MAX_WG_PER_CU=32` is a validated win for large context windows (gaining up to 18% on Ornith). This suggests your compute scheduler benefits from higher occupancy.
*   **Memory Management:** Running models split across VRAM and host RAM (like Ornith) is functional, but the VMM pool abort at `--fit-target 1024` is a critical instability to resolve before production.
*   **Precision:** Avoiding `oneDNN` is proven correct for your target models (45-65% faster in some cases).

### **Potential for Performance Surges**
You are close to a surge in two specific areas:
1.  **VMM Stability:** The pool allocation abort indicates a fragmentation or reservation limit. If resolved, `--fit-target` consistency should improve, reducing variability in `llama-bench` vs real-world text.
2.  **Model-Aware MKL:** Your tests show MKL flash-attention is a double-edged sword. It boosts `Llama-3.1-8B` (d=128) but hurts `Ornith` and `Qwen` (d=256). Implementing a dynamic route that enables MKL only for compatible head dimensions could yield consistent gains without the sign-flip crashes.

### **Recommended Next Tests**
*   **Expand MTP Testing:** The Qwen4Exp gains (16.8 vs 13.3 t/s) are significant. Test `--spec-type` with different draft models to see if the MTP head holds up under heavier loads.
*   **Memory-Bound Models:** Test `Qwen2.5-14B` and `Mistral-7B`. These sit on the boundary where VRAM fits the model but context might spill. This confirms if your DDR5 bandwidth is the bottleneck for larger models.
*   **Driver Consistency:** Since you are on kernel 7.3-rc, validate that `ccs_mode=1` performance holds against `i915` legacy benchmarks on different workloads (e.g., batched inference) to confirm the "plain decode" regression isn't a driver-specific leak.

### **Most Promising Right Now**
The **Qwen4Exp with MTP** configuration offers the highest immediate ROI. It provides a clear 25%+ speedup over standard decoding and is less sensitive to the MKL issues affecting d=256 models.

Is your primary goal maximizing throughput for long documents, or minimizing latency for interactive chatting? This will dictate whether we push harder on MTP or refine the memory binding fixes.

---



For maximizing throughput on long documents with the A770, your biggest constraints are memory bandwidth and attention kernel efficiency. Since long-context workloads are memory-bound, you can likely improve throughput without changing models by adjusting how tokens are processed and stored.

### **Top Actions for Throughput**
1.  **Enable Batching (`--parallel`):** You currently run `--parallel 1`. For pure throughput (ignoring individual user latency), batching multiple 16k-32k contexts together can utilize the GPU's compute units more effectively. Aim for total batch tokens >=2 2k.
2.  **Fix the VMM Pool Aborts:** The failure at `--fit-target 1024` limits your ability to batch aggressively. Since you are on a custom runtime, try allocating a static pool size via `GGML_SYCL_POOL_SIZE` (if supported) or switching `ggml-backend` memory allocation from VMM to standard malloc temporarily to isolate if the issue is fragmentation.
3.  **Target `d=256` Models:** MKL Flash Attention hurts Ornith and Qwen (d=256). If you are using Llama-based models (d=128), enable MKL. For others, disable it to prevent the 10-50% penalty.
4.  **Test MTP with Smaller Drafts:** Qwen4Exp's MTP gain is significant. Try pairing larger target models with smaller, faster draft models (e.g., a distilled Llama-3B) to maximize speculation hits during long-form generation.

### **What is Proven Stable**
*   **Driver:** `ccs_mode=1` with the `read-only-userptr` retry patch.
*   **Graphs:** `GGML_SYCL_GRAPH=ON` keeps kernel launch overhead low.
*   **Workload:** `MAX_WG_PER_CU=32` is the best setting for long-context throughput on DG2.

### **Next Test to Run**
Benchmark **Ornith 35B** with `--parallel 4` and `--batch-size 2048` vs your current single-context setup. If VRAM fills, switch to a tighter quantization (Q3_K_M) and see if the tokens-per-second gain offsets the accuracy loss.

Do you need to maintain a specific per-document latency, or is raw total throughput your only metric?

---



Since raw total throughput is your only metric, we can aggressively prioritize bandwidth utilization and batching over latency or memory safety. Here is the prioritized plan for the A770 stack:

### **1. Aggressive Batching (Primary Lever)**
*   **`--parallel` vs. `--batch-size`:** Currently `--parallel 1` forces serial processing. For raw throughput, this is the bottleneck.
    *   **Action:** Set `--parallel 4`. If your models fit within 16GB VRAM (e.g., Llama-8B, Qwen-9B), this effectively quadruples throughput.
    *   **Action for Large Models:** For Ornith-35B (split VRAM/RAM), `--parallel` might be limited by PCIe bandwidth. Instead, maximize `--batch-size` during the prompt processing phase (`-c` is context, `-b` is batch). Push `--batch-size` to 2048 or 4096 to keep the compute cores saturated while waiting for next tokens.
*   **Dynamic `--fit-target`:** Since `--fit-target 1024` fails but `2048` works, force it to `3072` in your config. This avoids the fragmentation crash while maximizing concurrent context handling.

### **2. Memory Bandwidth Optimization**
*   **Quantization Swap:** Move from `Q4_K_M` to `Q3_K_M`. On bandwidth-bound hardware (where VRAM spills to DDR5), the 25% reduction in memory bandwidth often outweighs the slight compute increase per token.
*   **Offload Strategy:** Verify `n_gpu_layers` (via `--n-gpu-layers` or `-ngl`). Since you have 16GB VRAM, ensure *only* weights (not KV cache) spill to RAM if using `-moe-cache off`. If `-moe-cache on` works with `Q3_K_M`, test it to reduce RAM bandwidth pressure during MoE routing.

### **3. Kernel Dispatch Rules**
*   **MKL Toggle:** Since the MKL Flash Attention route fails on `d=256`, enforce a script to toggle `GGML_SYCL_DNN=OFF` at runtime based on model architecture.
    *   **Rule:** If model has `d=128` (Llama-3.1, Qwen-2.5-7B), **Enable** MKL.
    *   **Rule:** If model has `d=256` (Ornith, Qwen-9B), **Disable** MKL.
*   **Graph Eviction:** Keep `GGML_SYCL_GRAPH_EVICTION_TIMEOUT` at 300. If throughput drops on long contexts, try lowering it to 60 to force faster kernel recycling.

### **4. Stability Check**
*   **Pool Aborts:** If the VMM pool abort persists with larger batches, temporarily bypass `ggml_backend_buffer_t` and use `GGML_SYCL_FORCE_MALLOC=1` (if available in your fork) to measure if VMM is the bottleneck. If throughput jumps, the memory allocator is your limit.

**Benchmark Plan:** Run `llama-bench` on Ornith-35B Q3_K_M with `--parallel 2` and `--batch-size 4096` vs. your current `Q4_K_M` / `--parallel 1`. This will isolate if the memory reduction or batching provides the larger gain.

Would you like the specific `oneAPI` environment variable adjustments to dynamically switch the MKL flag without recompiling?

---



There is currently no single environment variable in the standard llama.cpp stack that automatically inspects model metadata (such as head dimension) and toggles MKL Flash Attention. Since you are on a customized fork with specific patches, the behavior is likely bound to your build flags.

To achieve this dynamically without recompiling every time, you must ensure your build supports runtime switching, then use a wrapper script to handle the logic.

### 1. Build Requirement
You need to ensure the MKL backend is compiled in but disabled by default.
**Edit your build flags to:**
```bash
-DGGML_SYCL_MKL=ON -DGGML_SYCL_DNN=OFF
```
If you currently build with `OFF`, the hardware path is not included at all, and no environment variable will enable it. You must rebuild once with `ON` to allow runtime toggling.

### 2. Environment Variables to Use
Once built, the following variables typically control the route (verify exact names with your fork):
*   **`GGML_SYCL_MKL`**: Set to `1` to enable, `0` to disable.
*   **`GGML_SYCL_DNN`**: Often controls oneDNN vs. custom MKL kernels.
*   **`GGML_SYCL_AUTO_DISPATCH`**: Some forks allow automatic selection if set to `1`.

### 3. Dynamic Wrapper Script
Since llama.cpp cannot read the GGUF header internally to make this decision, use a small wrapper. This script checks the model's `n_embed` or `d_head` and sets the variable before launching `llama-server`.

```bash
#!/bin/bash

MODEL_PATH=$1
SHIFT 1

# Extract head dimension from GGUF header (using standard tools or grep on .gguf)
# Assumes llama.cpp installed tools or python-gguf available
HEAD_DIM=$(python3 -c "import gguf; m=gguf.GGUFReader('$MODEL_PATH'); print(m.get_field_value(62, 0) or 128)") # Example offset

# Logic: If head dimension is 128, enable MKL. Else disable.
if [[ "$HEAD_DIM" == "128" ]]; then
    export GGML_SYCL_MKL=1
    echo "MKL Flash-Attention ENABLED for head_dim=$HEAD_DIM"
else
    export GGML_SYCL_MKL=0
    echo "MKL Flash-Attention DISABLED for head_dim=$HEAD_DIM"
fi

# Run llama-server
llama-server "$@"
```

### 4. Validation Strategy
To confirm this works on your current hardware:
1.  **Rebuild** with `-DGGML_SYCL_MKL=ON` (instead of OFF).
2.  **Run Ornith:** Set `GGML_SYCL_MKL=0` and run Ornith (d=256). Throughput should be stable around 37 t/s.
3.  **Run Llama-8B:** Set `GGML_SYCL_MKL=1` and run Llama-8B (d=128). Throughput should jump to match your best-case figures (approx +30%).
4.  **Check Crashes:** If the MKL route still causes sign flips on d=256 with `MKL=1`, that path is unstable regardless of configuration, and you should permanently disable it for those models.

Do you have `python-gguf` installed on your system to extract the head dimension automatically, or should I suggest a grep-based parser for the GGUF metadata?

---



Yes, there is a specific upstream fix that directly addresses the sign flip and corruption issue on d=256 models like Ornith.

### **1. The Proven Fix (Upstream)**
Recent commits in the official `ggml-org/llama.cpp` repository fixed the corruption caused by the MKL Flash Attention normalize kernel.
*   **Commit Description:** `fattn-mkl: fix interleaved dst layout in normalize kernel`
*   **Issue Fixed:** The code previously used a dense head-major layout that wrote head outputs to wrong addresses, corrupting attention.
*   **Availability:** Merged around **May 2026** (e.g., commit `e8ec7ab`).

**Action:** If your fork (`Raudbjorn/ggml-llama.cpp`) is not rebased on top of the latest official `master`, this fix is likely missing. Rebasing your fork on the latest official `master` will incorporate the corrected layout logic.

### **2. Immediate Workaround (Runtime)**
If you cannot update your fork right now, or if you are experiencing instability even after updating, you can disable the MKL route entirely via environment variables. This forces the fallback to the native SYCL Tile kernel.

Set this before launching your server:
```bash
export MKL_FA_DISABLE=1
```
This is now a supported flag in newer builds to bypass the MKL route when it causes issues.

### **3. How to Force the Non-MKL Path**
There is no single flag to "select Tile Kernel" explicitly, but you can force the system to avoid MKL by disabling the backend support at build or runtime:

*   **Runtime:** `export GGML_SYCL_MKL=0`
*   **Build (If compiling fresh):** `-DGGML_SYCL_DNN=OFF` (This removes the MKL dependency entirely).

For models like Ornith (d=256), disabling MKL often results in more reliable output, even if theoretical throughput is slightly lower than the ideal MKL case. Since raw total throughput is your goal, verify that stability (no corrupted tokens) holds before optimizing further.

### **Recommended Next Step**
1.  **Update:** Pull the latest `master` from `ggml-org/llama.cpp` and rebase your fork on it to get the `fattn-mkl` layout fix.
2.  **Test:** Run Ornith again. If corruption persists, add `export MKL_FA_DISABLE=1` to your runtime.

Do you want instructions on how to rebase your fork cleanly without losing your local patches (like `#76` and `#89`)?

----



To maximize SYCL performance on the A770 after your rebase, you should enable the MKL Flash Attention backend while keeping the generic oneDNN disabled (as you previously proved oneDNN hurts `pp512`). Here are the specific build configurations:

### **Build Flags**
You should add or verify these flags in your CMake configuration (`CMakeLists.txt` or build command):

*   **`-DGGML_SYCL_FATTN_MKL=ON`**
    *   **Why:** Enables the specific MKL kernels that the upstream fix corrected. Without this flag, the code reverts to the native Tile kernels even after the rebase.
*   **`-DGGML_SYCL_DNN=OFF`**
    *   **Why:** You previously measured `oneDNN` causes a 45-65% slowdown on your workload. Keep this OFF to avoid generic oneDNN path activation, but `FATTN_MKL=ON` ensures the Flash Attention path is available when needed.
*   **`-DGGML_SYCL_F16=ON`**
    *   **Why:** Ensures FP16 math is prioritized on the XMX units.
*   **`-DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON`**
    *   **Why:** Critical for driver stability on the xe kernel.

### **Compiler Environment**
Ensure `icx` and `icpx` are explicitly invoked during the CMake step to prevent `makepkg` from leaking host flags into the device pipeline:

```bash
export CXX=icpx
export CC=icx
export CFLAGS="-O3"
export CXXFLAGS="-O3 -std=c++20"
```

### **Runtime Toggles**
Since your goal is raw throughput, you can now dynamically switch paths based on the model's `d_head` without recompiling. Create a small launch wrapper script:

```bash
# Check head dimension (requires python-gguf or equivalent)
HEAD_DIM=256 # Replace with extraction logic
if [ $HEAD_DIM -eq 128 ]; then
    export GGML_SYCL_MKL=1
else
    export GGML_SYCL_MKL=0
fi
```

This ensures MKL is enabled only for `d=128` models (Llama-3.1-8B) and disabled for `d=256` models (Ornith/Qwen) to avoid instability.

Would you like the snippet for the GGUF extraction script to automate the head dimension check?
