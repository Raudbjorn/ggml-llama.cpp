#ifndef GGML_SYCL_FATTN_SPARSE_HPP
#define GGML_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// Return true when FLASH_ATTN_EXT with kv_rows (src[5]) should skip pool gather
// and execute directly in fattn-tile with in-kernel row indirection (prefill/multi-slice).
bool ggml_sycl_flash_attn_ext_kv_rows_use_direct_tile(const ggml_tensor * dst);

// Build shallow gathered-view headers for FLASH_ATTN_EXT with K/V row lists (src[5]).
// Returns false if the tensor shapes, types, or alignment are unsupported.
bool ggml_sycl_flash_attn_ext_kv_rows_make_view(const ggml_tensor * dst,
                                                ggml_tensor &       K_g,
                                                ggml_tensor &       V_g,
                                                ggml_tensor &       dst_g);

// Gather K/V rows selected by src[5] (kv_rows) into contiguous pool scratch buffers
// and re-dispatch the dense FA kernels without host synchronization (SYCL-Graph safe).
bool ggml_sycl_flash_attn_ext_kv_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Gather the K/V rows selected by a sparse mask and re-dispatch the dense
// kernels onto them. Returns false if the caller should use the dense path.
bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Reports whether ggml_sycl_flash_attn_ext_sparse() would actually take the sparse path for
// this node (enabled and applicable), without running it. The sparse kernel calls a blocking
// stream->wait(), which is not legal while a SYCL graph is recording.
bool ggml_sycl_flash_attn_ext_sparse_applicable(const ggml_tensor * dst);

#endif // GGML_SYCL_FATTN_SPARSE_HPP
