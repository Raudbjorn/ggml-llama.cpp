//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_DMMV_HPP
#define GGML_SYCL_DMMV_HPP

#include "common.hpp"

// Dispatch and graph capture must agree on whether the native strided kernel runs.
static inline bool ggml_sycl_can_mul_mat_vec_nc(const ggml_tensor * src0, const ggml_tensor * src1) {
    return (src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
            || src0->type == GGML_TYPE_BF16
#endif
           ) && src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
           !ggml_is_contiguous(src0) && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
           src1->ne[1] == 1 && src1->ne[3] == 1;
}

void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Fused dense-FFN mat-vec: writes glu(gate . y, up . y) for same-type reordered
// weights (Q2_K..Q6_K, Q8_0) and a single F32 activation column, using the ESIMD DMMV kernels.
// vx is the up weight, vgate the gate weight. Only defined when GGML_SYCL_DMMV_HAS_ESIMD;
// returns false if the type is unhandled.
bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op,
    const void * vx, const void * vgate, const float * y,
    float * dst, int ncols, int nrows, dpct::queue_ptr stream);

// Routed-expert mat-vec on reordered K-quant expert slices (Q2_K..Q6_K), on the ESIMD DMMV kernel: reads the
// f32 activation directly, so no q8_1 quantize is needed. Only defined when GGML_SYCL_DMMV_HAS_ESIMD;
// returns false if the type or alignment is unhandled.
bool ggml_sycl_mul_mat_vec_q_id_reorder_esimd(
    enum ggml_type src0_type, const void * vx_base, const float * y, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows, int n_experts_used, int n_tokens, size_t expert_weight_stride, size_t dst_row_stride,
    size_t src1_row_stride, size_t ids_token_stride, size_t dst_token_stride, size_t src1_token_stride,
    dpct::queue_ptr stream);

// Fused routed-expert gate+up+GLU mat-vec on same-type reordered K-quant expert slices (Q2_K..Q6_K), on the
// ESIMD DMMV kernel: replaces five launches (2x q8_1 quant + 2x mmvq_id + glu) with one launch.
bool ggml_sycl_mul_mat_vec_q_id_glu_reorder_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op, const void * vx_gate, const void * vx_up, const float * y,
    const int32_t * ids_dev, float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t dst_row_stride, size_t src1_row_stride, size_t ids_token_stride,
    size_t dst_token_stride, size_t src1_token_stride, dpct::queue_ptr stream);

// Fused routed-expert down projection + weighted sum on reordered K-quant expert slices (Q2_K..Q6_K) for
// single-token decode: replaces MUL_MAT_ID + MUL + PERMUTE + CONT + SUM_ROWS with one ESIMD kernel and
// eliminates the [n_embd, n_experts_used] intermediate round-trip.
bool ggml_sycl_mul_mat_vec_q_id_weighted_sum_reorder_esimd(
    enum ggml_type src0_type, const void * vx_base, const float * y_base, const int32_t * ids_dev,
    const float * weights_dev, float * dst_base, int ncols, int nrows, int n_experts_used,
    size_t expert_weight_stride, size_t src1_row_stride, dpct::queue_ptr stream);

// Fused sibling dense mat-vec on two same-type reordered K-quant weights sharing one F32 activation
// column (e.g. wqkv + wqkv_gate in GDN layers, or k + v projections).
bool ggml_sycl_dequantize_mul_mat_vec_sibling_reorder_esimd(
    enum ggml_type src0_type, const void * vx_a, float * dst_a, int nrows_a,
    const void * vx_b, float * dst_b, int nrows_b, const float * y, int ncols, dpct::queue_ptr stream);

// ESIMD fused dense GLU and sibling mat-vec for persistent uniform group-256 Q4_K u4 weights.
bool ggml_sycl_dequantize_mul_mat_vec_glu_q4k_g256_u4_esimd(
    enum ggml_glu_op glu_op, const void * vx, const void * vgate, const float * y,
    float * dst, int ncols, int nrows, dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_sibling_q4k_g256_u4_esimd(
    const void * vx_a, float * dst_a, int nrows_a,
    const void * vx_b, float * dst_b, int nrows_b, const float * y, int ncols, dpct::queue_ptr stream);

#endif // GGML_SYCL_DMMV_HPP
