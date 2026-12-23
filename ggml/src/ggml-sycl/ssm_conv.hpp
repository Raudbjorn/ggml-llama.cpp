#pragma once

#include "common.hpp"

void ggml_sycl_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_ssm_conv_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * add, ggml_tensor * silu_dst);

#define GGML_SYCL_CONV_WINDOW_MAX_SLOTS 8

// Match the recurrent window, rollback cache copies, convolution and SiLU.
struct ggml_sycl_conv_window_match {
    const ggml_tensor * concat   = nullptr;
    ggml_tensor *       conv     = nullptr;
    ggml_tensor *       add      = nullptr;
    ggml_tensor *       silu     = nullptr;
    int                 conv_idx = -1;
    int                 last_idx = -1;  // the silu node: the last node the kernel writes
    int                 n_slots  = 0;
    const ggml_tensor * cont[GGML_SYCL_CONV_WINDOW_MAX_SLOTS] = {};
    const ggml_tensor * cpy[GGML_SYCL_CONV_WINDOW_MAX_SLOTS]  = {};
};

// Purely structural, so graph_optimize and the compute loop see the same answer.
bool ggml_sycl_match_conv_window(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_conv_window_match & m);
void ggml_sycl_ssm_conv_window(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_window_match & m);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. Strides in elements.
struct ggml_sycl_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const float *   x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

void ggml_sycl_op_ssm_conv_state(ggml_backend_sycl_context & ctx, const ggml_sycl_ssm_conv_state & args,
                                 const ggml_tensor * conv_w, ggml_tensor * silu_dst);
