# ggml-sycl Backend Architecture and Module Map

Intel SYCL backend for `ggml` (targeting Arc / Xe-HPG GPUs via oneAPI DPC++, Level Zero, oneMKL, and optional oneDNN).

See [docs/backend/SYCL.md](../../../docs/backend/SYCL.md) for build recipes, runtime environment variables, and hardware notes, and [docs/GUIDE.md](../../../docs/GUIDE.md) for the full repository source map.

## Execution Flow

1. **Graph entry**: `ggml_backend_sycl_graph_compute()` in `ggml-sycl.cpp` runs optional fusion/graph profilers, checks SYCL command-graph compatibility (`GGML_SYCL_GRAPH`), and dispatches either graph replay or direct execution via `ggml_backend_sycl_graph_compute_impl()`.
2. **Fusion & window passes**: `ggml_backend_sycl_graph_compute_impl()` attempts multi-node fusions before single-op dispatch:
   - Conv window fusion (`ssm_conv.{hpp,cpp}`)
   - Top-k MoE fusion (`topk-moe.{hpp,cpp}`)
   - GDN snapshot cache and norm-gated fusions (`gated_delta_net.{hpp,cpp}`)
   - Dense FFN SwiGLU / GEGLU and sibling matvec fusions (`fusion.{hpp,cpp}`, `mmvq.{hpp,cpp}`, `dmmv.{hpp,cpp}`)
   - Norm / add / unary / SSM-conv / L2-norm batch fusions (`fusion.{hpp,cpp}`, `norm.{hpp,cpp}`, `element_wise.{hpp,cpp}`, `ssm_conv.{hpp,cpp}`)
3. **Single-op dispatch**: `ggml_sycl_compute_forward()` in `ggml-sycl.cpp` routes individual `ggml_op` values to per-op handlers (`ggml_sycl_op_*` / `ggml_sycl_*`).

## Module Map

### Core Runtime, Device, Memory, and Multi-GPU
- `ggml-sycl.cpp`: device discovery, buffer types & memory pools, graph capture/replay, `MUL_MAT` / `MUL_MAT_ID` dispatch, `ggml_sycl_compute_forward()`, and ggml backend/device/registry interfaces.
- `common.{hpp,cpp}`, `backend.hpp`, `base.hpp`, `presets.hpp`, `type.hpp`: shared context types, `SYCL_CHECK` / error macros, block/kernel presets, and backend header umbrella.
- `sycl_hw.{hpp,cpp}`: Intel GPU architecture detection (e.g., `acm-g10`, `bmg-g21`).
- `xe-kmd.{hpp,cpp}`: Linux `xe` KMD runtime defaults and copy-engine guards.
- `persistent-cache-guard.{hpp,cpp}`: persistent SYCL kernel cache safety guards.
- `mem.{hpp,cpp}`, `mem-query.hpp`, `pool.{hpp,cpp}`: device memory queries (`zeMem` / SYCL aspects) and device pool allocators.
- `comm.{hpp,cpp}`: dual-GPU (`N=2`) tensor-parallel allreduce (`ggml_backend_sycl_comm_*`) using pinned host staging and BF16 compression above 32K elements.
- `dpct/`: Intel DPC++ compatibility helpers (`helper.hpp` for device manager/math/usm helpers, `mkl.hpp` for oneMKL GEMM wrappers).

### Matrix Multiplication, Quantization, and Weight Reordering
- `dmmv.{hpp,cpp}`: dequantize-mul-mat-vec kernels (batch 1, including ESIMD paths in `esimd.hpp`).
- `mmvq.{hpp,cpp}`: quantized matrix-vector kernels (batch 1-8), MoE `MUL_MAT_ID`, and fused SwiGLU/GEGLU kernels.
- `mmq.{hpp,cpp}`: quantized tile matrix-multiply kernels (compiled only when `GGML_SYCL_BUILD_MMQ=ON`; disabled in default routing).
- `fused-gemm.{hpp,cpp}`, `fused-gemm-esimd.{hpp,cpp}`, `gemm.hpp`, `xmx.hpp`, `xmx-compat.hpp`, `xmx-gather.cmake`: XMX dequant-GEMM paths and mixed-target AOT gather prelink (`ggml-sycl-gather`).
- `reorder.{hpp,cpp}`, `layout.hpp`: lazy SoA weight reordering (`opt_for_reorder`, `opt_for_reorder_id`, `reorder_qw_*` across Q4_0, Q8_0, K-quants, IQ2/IQ3/IQ4, and MXFP4 dense/MoE layouts).
- `fwht.{hpp,cpp}`: Fast Walsh-Hadamard Transform helper for Hadamard-hinted `MUL_MAT`.
- `dequantize.hpp`, `quantize.hpp`, `quants.hpp`, `vecdotq.hpp`, `convert.{hpp,cpp}`: shared quant formats, dot-product primitives, and `f16`/`f32` conversions.

### Flash Attention & TurboQuant
- `fattn.{hpp,cpp}`, `fattn-common.hpp`: FA kernel family selection (`NONE`, `VEC`, `ONEDNN`, `TILE`, `XMX`, `DPAS`) and shared attention helpers.
- `fattn-vec.hpp`: decode-oriented register-tile vector FA kernel (supports TurboQuant KV).
- `fattn-tile.{hpp,cpp}`: SLM-tiled prefill FA kernel.
- `fattn-dpas.{hpp,cpp}`, `fattn-xmx.{hpp,cpp}`: DPAS and experimental XMX FA paths (`GGML_SYCL_FA_DPAS`, `GGML_SYCL_FA_XMX`).
- `fattn-mkl.{hpp,cpp}`, `fattn-onednn.{hpp,cpp}`: oneMKL online-softmax and oneDNN FA paths.
- `fattn-sparse.{hpp,cpp}`, `fattn-grf.hpp`: sparse FA and 256-GRF variant policy.
- `template-instances/`: pre-compiled explicit instantiations for `fattn-vec` and `fattn-tile` (gated by `GGML_SYCL_FA_ALL_QUANTS` and `GGML_SYCL_TURBO_QUANT`).
- `turbo-quants.hpp`, `turbo-wht.{hpp,cpp}`, `innerq.cpp`: TurboQuant device quantize/dequantize helpers (shared tables in `../ggml-turbo-centroids.h`), `GGML_OP_TURBO_WHT` butterfly kernels, and InnerQ calibration helper.

### Fusions, MoE, and Recurrent / SSM / GDN Ops
- `fusion.{hpp,cpp}`, `graph-topology.hpp`: subgraph fusability checks (`ggml_sycl_can_fuse`) and graph topology tracking.
- `topk-moe.{hpp,cpp}`, `moe-cache.cpp`: MoE router fusion and expert cache management.
- `gated_delta_net.{hpp,cpp}`, `ssm_conv.{hpp,cpp}`, `ssm_scan.{hpp,cpp}`, `gla.{hpp,cpp}`, `wkv.{hpp,cpp}`, `solve_tri.{hpp,cpp}`: GDN (ESIMD + column-blocked), Mamba/SSM, GLA, RWKV, and triangular solve ops.
- `dsv4-hc.{hpp,cpp}`, `lightning-indexer.{hpp,cpp}`: DeepSeek v4 hyper-connection and lightning indexer ops.

### Elementwise, Normalization, Selection, and Misc Ops
- `element_wise.{hpp,cpp}`, `binbcast.{hpp,cpp}`, `norm.{hpp,cpp}`, `rope.{hpp,cpp}`, `softmax.{hpp,cpp}`
- `argmax.{hpp,cpp}`, `argsort.{hpp,cpp}`, `top_k.{hpp,cpp}`, `top-k-mask.{hpp,cpp}`, `topk-radix.{hpp,cpp}`, `tri.{hpp,cpp}`
- `add-id.{hpp,cpp}`, `col2im-1d.{hpp,cpp}`, `concat.{hpp,cpp}`, `conv.{hpp,cpp}`, `conv2d.{hpp,cpp}`, `conv2d-dw.{hpp,cpp}`, `conv2d-transpose.{hpp,cpp}`, `conv3d.{hpp,cpp}`, `count-equal.{hpp,cpp}`, `cpy.{hpp,cpp}`, `cross_entropy_loss.{hpp,cpp}`, `cumsum.{hpp,cpp}`, `diag.{hpp,cpp}`, `fill.{hpp,cpp}`, `getrows.{hpp,cpp}`, `im2col.{hpp,cpp}`, `opt-step.{hpp,cpp}`, `outprod.{hpp,cpp}`, `pad.{hpp,cpp}`, `pad_reflect_1d.{hpp,cpp}`, `pool.{hpp,cpp}`, `repeat_back.{hpp,cpp}`, `roll.{hpp,cpp}`, `set.{hpp,cpp}`, `set_rows.{hpp,cpp}`, `tsembd.{hpp,cpp}`, `upscale.{hpp,cpp}`

### Diagnostics, Profiling, and Probes
- `graph-profile.{hpp,cpp}`: opt-in counters for `GGML_SYCL_ROPE_FUSION_PROFILE`, `GGML_SYCL_FFN_FUSION_PROFILE`, and `GGML_SYCL_GRAPH_PROFILE`.
- `memtrace.{hpp,cpp}`: device allocation tracking (`GGML_SYCL_MEMTRACE`).
- `sycl-mutable-command-list-probe.{cpp,cl}`: Level Zero mutable command-list probe.
- `ggml-sycl-test.h`: internal test hooks exposed when `GGML_SYCL_TESTING` is defined.

## Build and Maintenance Notes

- `CMakeLists.txt` discovers sources via `file(GLOB GGML_SOURCES_SYCL CONFIGURE_DEPENDS "*.cpp")`; Ninja/Make re-runs configure automatically when `.cpp` files are added or removed.
- `GGML_SYCL_BUILD_MMQ` (default `OFF`) and `GGML_SYCL_FA_ALL_QUANTS` (default `OFF`) gate optional kernel compilation units; `GGML_SYCL_TURBO_QUANT` (default `ON`) keeps TurboQuant FA VEC instantiations built.
- `GGML_SYCL_WARP_SIZE=16` is hardcoded for Intel targets (`CMakeLists.txt`). Do not assume a 32-wide subgroup when writing reductions or `[[sycl::reqd_sub_group_size(WARP_SIZE)]]` kernels.
- `fused-gemm.cpp` has special-case object splitting and partial linking in `CMakeLists.txt` for mixed-target AOT XMX gather builds (`GGML_SYCL_XMX_GATHER`); keep unrelated ops out of that unit.
