//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_TURBO_WHT_HPP
#define GGML_SYCL_TURBO_WHT_HPP

#include <sycl/sycl.hpp>
#include "common.hpp"

/**
 * Fast Walsh-Hadamard Transform (FWHT) optimized for Intel Arc GPUs.
 * 
 * This implementation uses subgroup shuffles for intra-subgroup stages
 * and Shared Local Memory (SLM) for inter-subgroup stages.
 * 
 * @tparam D The dimension of the transform. Must be a power of 2.
 * @tparam T The data type (e.g., float, sycl::half).
 * @tparam SG_SIZE Subgroup size hint, defaults to WARP_SIZE (16 on Intel Arc).
 *                Actual hardware subgroup size is queried dynamically.
 * @param val The value held by the current thread. Each thread in the 
 *            work-group (of size D) should hold one element.
 * @param item_ct1 The nd_item for the current kernel execution.
 * @param shared_mem Pointer to Shared Local Memory of size D * sizeof(T).
 *                   Required if D > SG_SIZE.
 */
template <int D, typename T, int SG_SIZE = WARP_SIZE, int DIM = 1>
static __dpct_inline__ void turbo_wht(T &val, const sycl::nd_item<DIM> &item_ct1, T *shared_mem = nullptr) {
    auto sg = item_ct1.get_sub_group();
    const int hw_sg_size = sg.get_local_linear_range();
    const int lane_id = sg.get_local_linear_id();
    const int tid = item_ct1.get_local_linear_id(); // Use linear ID for multi-dimensional work-groups

    // Intra-subgroup stages: step < hw_sg_size
    // Inter-subgroup stages: step >= hw_sg_size
    #pragma unroll
    for (int step = 1; step < D; step <<= 1) {
        if (step < hw_sg_size) {
            T other = dpct::permute_sub_group_by_xor(sg, val, step, hw_sg_size);
            if (lane_id & step) {
                val = other - val;
            } else {
                val = val + other;
            }
        } else {
            if (tid < D) shared_mem[tid] = val;
            item_ct1.barrier(sycl::access::fence_space::local_space);
            
            if (tid < D) {
                T other = shared_mem[tid ^ step];
                if (tid & step) {
                    val = other - val;
                } else {
                    val = val + other;
                }
            }
            item_ct1.barrier(sycl::access::fence_space::local_space);
        }
    }
}

// WHT is self-inverse up to scale D (unitary when divided by sqrt(D)).

// ---- Public API -------------------------------------------------------
// Called from ggml-sycl.cpp to dispatch GGML_OP_TURBO_WHT on SYCL devices.
void ggml_sycl_op_turbo_wht(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_TURBO_WHT_HPP
