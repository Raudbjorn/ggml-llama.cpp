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

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b,
        dnnl_dim_t ldc = 0) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
        const dnnl_dim_t outer = std::min(batches_a, batches_b);
        const dnnl_dim_t ra    = batches_a / outer;
        const dnnl_dim_t rb    = batches_b / outer;
        GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

        dnnl::memory::dims a_dims    = { outer, ra, m, k };
        dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims    = { outer, rb, k, n };
        dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        const dnnl_dim_t c_ld = ldc > 0 ? ldc : m;
        dnnl::memory::dims   c_dims    = { outer, std::max(ra, rb), m, n };
        dnnl::memory::dims   c_strides = { c_ld * n * std::max(ra, rb), c_ld * n, 1, c_ld };
        const auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);
        dnnl::primitive_attr primitive_attr;
        primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        // Without this, oneDNN may split K across work-groups and reduce with atomics, so
        // identical batched inputs give run-to-run different results (small-M BF16 GDN gates).
#if defined(DNNL_VERSION_MAJOR) && (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR >= 4))
        static const bool deterministic = ggml_sycl_get_env("GGML_SYCL_DNNL_DETERMINISTIC", 1) != 0;
        if (deterministic) {
            primitive_attr.set_deterministic(true);
        }
#endif

#ifdef GGML_SYCL_F16
        primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
        auto c_mem = dnnl::memory(matmul_pd.dst_desc(), eng, c);

        const auto scratchpad_md = matmul_pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        auto matmul_prim = dnnl::matmul(matmul_pd);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });

        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        matmul_prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q,
        int ldc = 0) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1, ldc);
    }

#ifdef GGML_SYCL_F16
    static inline void q4k_get_scale_min(int j, const uint8_t * scales, uint8_t & d, uint8_t & m) {
        if (j < 4) {
            d = scales[j] & 63;
            m = scales[j + 4] & 63;
        } else {
            d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
            m = (scales[j + 4] >> 4)  | ((scales[j]     >> 6) << 4);
        }
    }

    // Exact Q4_K asymmetric INT4 oneDNN GEMM (w = s_g * q - m_g, G = 32):
    //   C[n, m] = sum_k X[n, k] * (s_g * q - m_g)
    //           = (X @ (S * Q_u4)) + ((-GroupSum_32(X)) @ M_mins)
    // Returns false if oneDNN declines dt::u4 on the current device so caller can fall back.
    static bool row_gemm_q4k_u4(ggml_backend_sycl_context & ctx,
                                int m_rows, int n_cols, int k,
                                const void * src0_q4k, bool src0_reordered,
                                const sycl::half * src1_f16,
                                float * dst_f32,
                                const queue_ptr & q,
                                int ldc = 0) {
        if (m_rows <= 0 || n_cols <= 0 || k <= 0 || (k % QK_K) != 0) {
            return false;
        }

        const int nb_k = k / QK_K;
        const int ng_k = k / 32;
        const size_t total_blks = (size_t) m_rows * (size_t) nb_k;
        const dnnl_dim_t c_ld = ldc > 0 ? ldc : m_rows;

        auto stream = ctx.stream_dnnl(q);
        auto eng    = ctx.engine_dnnl(q);

        const auto a_md   = dnnl::memory::desc({ n_cols, k },      dt::f16, { k, 1 });
        const auto bu4_md = dnnl::memory::desc({ k, m_rows },      dt::u4,  { 1, k });
        const auto s_md   = dnnl::memory::desc({ ng_k, m_rows },   dt::f16, { m_rows, 1 });
        const auto xs_md  = dnnl::memory::desc({ n_cols, ng_k },   dt::f32, { ng_k, 1 });
        const auto mn_md  = dnnl::memory::desc({ ng_k, m_rows },   dt::f32, { m_rows, 1 });
        const auto c_md   = dnnl::memory::desc({ n_cols, m_rows }, dt::f32, { c_ld, 1 });

        dnnl::primitive_attr attr_u4;
        attr_u4.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr_u4.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { 32, 1 }, dt::f16);
        attr_u4.set_fpmath_mode(dnnl::fpmath_mode::f16, true);

        dnnl::primitive_attr attr_corr;
        attr_corr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr_corr.set_post_ops(po);

        dnnl::matmul::primitive_desc pd_u4;
        dnnl::matmul::primitive_desc pd_corr;
        try {
            pd_u4   = dnnl::matmul::primitive_desc(eng, a_md, bu4_md, c_md, attr_u4);
            pd_corr = dnnl::matmul::primitive_desc(eng, xs_md, mn_md, c_md, attr_corr);
        } catch (const dnnl::error &) {
            return false;
        }

        const size_t u4_bytes  = (size_t) m_rows * (size_t) (k / 2);
        const size_t sc_elems  = (size_t) ng_k * (size_t) m_rows;
        const size_t xs_elems  = (size_t) n_cols * (size_t) ng_k;
        const size_t scr_bytes = std::max(pd_u4.scratchpad_desc().get_size(),
                                          pd_corr.scratchpad_desc().get_size());

        ggml_sycl_pool_alloc<uint8_t>    u4_alloc(ctx.pool(), u4_bytes);
        ggml_sycl_pool_alloc<sycl::half> sc_alloc(ctx.pool(), sc_elems);
        ggml_sycl_pool_alloc<float>      mn_alloc(ctx.pool(), sc_elems);
        ggml_sycl_pool_alloc<float>      xs_alloc(ctx.pool(), xs_elems);
        ggml_sycl_pool_alloc<uint8_t>    scr_alloc(ctx.pool());
        void * scr_ptr = scr_bytes > 0 ? scr_alloc.alloc(scr_bytes) : nullptr;

        uint8_t *    d_u4   = u4_alloc.get();
        sycl::half * d_sc   = sc_alloc.get();
        float *      d_mn   = mn_alloc.get();
        float *      d_xsum = xs_alloc.get();

        // Kernel 1: Coalesced 32-bit nibble repack from Q4_K qs into contiguous u4 [m_rows, k/2].
        // 16 work-items per block_q4_K: 4 pairs x 4 lanes, each lane packs 8 low + 8 high nibbles into 2x uint32_t.
        const uint8_t * src_u8 = static_cast<const uint8_t *>(src0_q4k);
        const block_q4_K * src_blk = static_cast<const block_q4_K *>(src0_q4k);
        uint32_t * d_u4_32 = reinterpret_cast<uint32_t *>(d_u4);
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_blks * 16), sycl::range<1>(16)),
            [=](sycl::nd_item<1> it) {
                const size_t blk  = it.get_group(0);
                const int    tid  = (int) it.get_local_id(0);
                const int    pair = tid >> 2;
                const int    lane = tid & 3;
                const uint8_t * qs = (src0_reordered ? (src_u8 + blk * (QK_K / 2)) : src_blk[blk].qs)
                                     + pair * 32 + lane * 8;
                uint32_t lo = 0;
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = qs[i];
                    lo |= (v & 0xFu) << (4 * i);
                    hi |= (v >> 4)   << (4 * i);
                }
                uint32_t * out = d_u4_32 + blk * 32 + pair * 8;
                out[lane]     = lo;
                out[lane + 4] = hi;
            });

        // Kernel 2: Coalesced row-major [ng_k, m_rows] scale and min extraction.
        const size_t wg_m = 64;
        const size_t global_m = (size_t) GGML_PAD(m_rows, (int) wg_m);
        q->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) nb_k, global_m), sycl::range<2>(1, wg_m)),
            [=](sycl::nd_item<2> it) {
                const int bk = (int) it.get_global_id(0);
                const int m  = (int) it.get_global_id(1);
                if (m >= m_rows) {
                    return;
                }
                const size_t blk = (size_t) m * (size_t) nb_k + (size_t) bk;
                float dall, dmin;
                const uint8_t * scales_ptr;
                if (src0_reordered) {
                    scales_ptr = src_u8 + total_blks * (QK_K / 2) + blk * K_SCALE_SIZE;
                    const sycl::half2 dm = *reinterpret_cast<const sycl::half2 *>(
                        src_u8 + total_blks * (QK_K / 2) + total_blks * K_SCALE_SIZE + blk * sizeof(sycl::half2));
                    dall = (float) dm.x();
                    dmin = (float) dm.y();
                } else {
                    const block_q4_K & b = src_blk[blk];
                    dall = (float) b.dm.x();
                    dmin = (float) b.dm.y();
                    scales_ptr = b.scales;
                }
                const size_t base_g = (size_t) bk * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc, mn;
                    q4k_get_scale_min(j, scales_ptr, sc, mn);
                    const size_t dst_idx = (base_g + (size_t) j) * (size_t) m_rows + (size_t) m;
                    d_sc[dst_idx] = sycl::half(dall * (float) sc);
                    d_mn[dst_idx] = dmin * (float) mn;
                }
            });

        // Kernel 3: Compute -GroupSum_32(X) into [n_cols, ng_k].
        const size_t wg_x = 64;
        const size_t global_x = (size_t) GGML_PAD((int64_t) xs_elems, (int64_t) wg_x);
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_x), sycl::range<1>(wg_x)),
            [=](sycl::nd_item<1> it) {
                const size_t idx = it.get_global_id(0);
                if (idx >= xs_elems) {
                    return;
                }
                const size_t n = idx / (size_t) ng_k;
                const size_t g = idx % (size_t) ng_k;
                const sycl::half * xp = src1_f16 + n * (size_t) k + g * 32;
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    sum += (float) xp[i];
                }
                d_xsum[idx] = -sum;
            });

        dnnl::memory a_mem(a_md, eng, const_cast<sycl::half *>(src1_f16));
        dnnl::memory bu4_mem(bu4_md, eng, d_u4);
        dnnl::memory s_mem(s_md, eng, d_sc);
        dnnl::memory c_mem(c_md, eng, dst_f32);
        dnnl::memory scr_u4_mem(pd_u4.scratchpad_desc(), eng, scr_ptr);

        dnnl::matmul prim_u4(pd_u4);
        prim_u4.execute(stream, {
            { DNNL_ARG_SRC, a_mem },
            { DNNL_ARG_WEIGHTS, bu4_mem },
            { DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, s_mem },
            { DNNL_ARG_DST, c_mem },
            { DNNL_ARG_SCRATCHPAD, scr_u4_mem },
        });

        dnnl::memory xs_mem(xs_md, eng, d_xsum);
        dnnl::memory mn_mem(mn_md, eng, d_mn);
        dnnl::memory scr_corr_mem(pd_corr.scratchpad_desc(), eng, scr_ptr);

        dnnl::matmul prim_corr(pd_corr);
        prim_corr.execute(stream, {
            { DNNL_ARG_SRC, xs_mem },
            { DNNL_ARG_WEIGHTS, mn_mem },
            { DNNL_ARG_DST, c_mem },
            { DNNL_ARG_SCRATCHPAD, scr_corr_mem },
        });

        return true;
    }

    // Zero-unpack persistent uniform group-256 Q4_K asymmetric INT4 oneDNN GEMM:
    // Weight buffer layout (in-place 136 B/block <= 144 B):
    //   [u4: total_blks * 128 B] [sc: total_blks * 4 B (f32)] [mn: total_blks * 4 B (f32)]
    // Eliminates Kernel 1 nibble repack, Kernel 2 scale unpacking, f16 scale truncation, and
    // u4/mn pool allocations, and shrinks GroupSum + correction GEMM by 8x (G=256 vs G=32).
    static bool row_gemm_q4k_u4_g256(ggml_backend_sycl_context & ctx,
                                     int m_rows, int n_cols, int k,
                                     const void * src0_q4k_g256,
                                     const sycl::half * src1_f16,
                                     float * dst_f32,
                                     const queue_ptr & q,
                                     int ldc = 0) {
        if (m_rows <= 0 || n_cols <= 0 || k <= 0 || (k % QK_K) != 0) {
            return false;
        }

        const int nb_k = k / QK_K;
        const size_t total_blks = (size_t) m_rows * (size_t) nb_k;
        const dnnl_dim_t c_ld = ldc > 0 ? ldc : m_rows;

        auto stream = ctx.stream_dnnl(q);
        auto eng    = ctx.engine_dnnl(q);

        const auto a_md   = dnnl::memory::desc({ n_cols, k },      dt::f16, { k, 1 });
        const auto bu4_md = dnnl::memory::desc({ k, m_rows },      dt::u4,  { 1, k });
        const auto s_md   = dnnl::memory::desc({ nb_k, m_rows },   dt::f32, { m_rows, 1 });
        const auto xs_md  = dnnl::memory::desc({ n_cols, nb_k },   dt::f32, { nb_k, 1 });
        const auto mn_md  = dnnl::memory::desc({ nb_k, m_rows },   dt::f32, { 1, nb_k });
        const auto c_md   = dnnl::memory::desc({ n_cols, m_rows }, dt::f32, { c_ld, 1 });

        dnnl::primitive_attr attr_u4;
        attr_u4.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr_u4.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { QK_K, 1 }, dt::f32);
        attr_u4.set_fpmath_mode(dnnl::fpmath_mode::f16, true);

        dnnl::primitive_attr attr_corr;
        attr_corr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr_corr.set_post_ops(po);

        dnnl::matmul::primitive_desc pd_u4;
        dnnl::matmul::primitive_desc pd_corr;
        try {
            pd_u4   = dnnl::matmul::primitive_desc(eng, a_md, bu4_md, c_md, attr_u4);
            pd_corr = dnnl::matmul::primitive_desc(eng, xs_md, mn_md, c_md, attr_corr);
        } catch (const dnnl::error &) {
            return false;
        }

        const uint8_t * d_u4 = static_cast<const uint8_t *>(src0_q4k_g256);
        const float *   d_sc = reinterpret_cast<const float *>(d_u4 + total_blks * (QK_K / 2));
        const float *   d_mn = d_sc + total_blks;

        const size_t xs_elems  = (size_t) n_cols * (size_t) nb_k;
        const size_t scr_bytes = std::max(pd_u4.scratchpad_desc().get_size(),
                                          pd_corr.scratchpad_desc().get_size());

        ggml_sycl_pool_alloc<float>   sc_t_alloc(ctx.pool(), total_blks);
        ggml_sycl_pool_alloc<float>   xs_alloc(ctx.pool(), xs_elems);
        ggml_sycl_pool_alloc<uint8_t> scr_alloc(ctx.pool());
        void * scr_ptr = scr_bytes > 0 ? scr_alloc.alloc(scr_bytes) : nullptr;

        float * d_sc_t = sc_t_alloc.get();
        float * d_xsum = xs_alloc.get();

        // Compact [m_rows, nb_k] -> [nb_k, m_rows] exact f32 scale transpose (8x smaller than G=32).
        const size_t wg_m = 64;
        const size_t global_m = (size_t) GGML_PAD(m_rows, (int) wg_m);
        q->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) nb_k, global_m), sycl::range<2>(1, wg_m)),
            [=](sycl::nd_item<2> it) {
                const int bk = (int) it.get_global_id(0);
                const int m  = (int) it.get_global_id(1);
                if (m >= m_rows) {
                    return;
                }
                d_sc_t[(size_t) bk * (size_t) m_rows + (size_t) m] =
                    d_sc[(size_t) m * (size_t) nb_k + (size_t) bk];
            });

        // Compute exact f32 -GroupSum_256(X) into [n_cols, nb_k] (8x fewer groups than G=32).
        const size_t wg_x = 64;
        const size_t global_x = (size_t) GGML_PAD((int64_t) xs_elems, (int64_t) wg_x);
        q->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_x), sycl::range<1>(wg_x)),
            [=](sycl::nd_item<1> it) {
                const size_t idx = it.get_global_id(0);
                if (idx >= xs_elems) {
                    return;
                }
                const size_t n  = idx / (size_t) nb_k;
                const size_t bk = idx % (size_t) nb_k;
                const sycl::half * xp = src1_f16 + n * (size_t) k + bk * QK_K;
                float sum = 0.0f;
                #pragma unroll 8
                for (int i = 0; i < QK_K; ++i) {
                    sum += (float) xp[i];
                }
                d_xsum[idx] = -sum;
            });

        dnnl::memory a_mem(a_md, eng, const_cast<sycl::half *>(src1_f16));
        dnnl::memory bu4_mem(bu4_md, eng, const_cast<uint8_t *>(d_u4));
        dnnl::memory s_mem(s_md, eng, d_sc_t);
        dnnl::memory c_mem(c_md, eng, dst_f32);
        dnnl::memory scr_u4_mem(pd_u4.scratchpad_desc(), eng, scr_ptr);

        dnnl::matmul prim_u4(pd_u4);
        prim_u4.execute(stream, {
            { DNNL_ARG_SRC, a_mem },
            { DNNL_ARG_WEIGHTS, bu4_mem },
            { DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, s_mem },
            { DNNL_ARG_DST, c_mem },
            { DNNL_ARG_SCRATCHPAD, scr_u4_mem },
        });

        dnnl::memory xs_mem(xs_md, eng, d_xsum);
        dnnl::memory mn_mem(mn_md, eng, const_cast<float *>(d_mn));
        dnnl::memory scr_corr_mem(pd_corr.scratchpad_desc(), eng, scr_ptr);

        dnnl::matmul prim_corr(pd_corr);
        prim_corr.execute(stream, {
            { DNNL_ARG_SRC, xs_mem },
            { DNNL_ARG_WEIGHTS, mn_mem },
            { DNNL_ARG_DST, c_mem },
            { DNNL_ARG_SCRATCHPAD, scr_corr_mem },
        });

        return true;
    }
#endif
};

#endif

#endif // GGML_SYCL_GEMM_HPP
