#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_sycl_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_sycl_try_gdn_cache_fusion)
void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache);

// fused prologue: raw q, k (normed and scaled in-kernel), alpha + dt -> softplus -> * a (gate), sigmoid(beta)
struct ggml_sycl_gated_delta_net_prologue {
    const float * q;
    const float * k;
    int64_t       sq1, sq2, sq3; // head, token, seq strides in floats
    float         eps;
    float         qk_scale;
    const float * beta;
    int64_t       sb1, sb2, sb3;
    const float * alpha;
    const float * dt;
    const float * a;
};

bool ggml_sycl_gated_delta_net_prologue_supported(const ggml_tensor * dst,
                                                  const ggml_sycl_gated_delta_net_fused_cache & cache);

void ggml_sycl_op_gated_delta_net_prologue(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                           ggml_sycl_gated_delta_net_fused_cache cache,
                                           ggml_sycl_gated_delta_net_prologue pro);
