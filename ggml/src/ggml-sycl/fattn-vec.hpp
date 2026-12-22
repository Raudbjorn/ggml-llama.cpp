#ifndef GGML_SYCL_FATTN_VEC_HPP
#define GGML_SYCL_FATTN_VEC_HPP

#include <iostream>
#include <iomanip>

#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"
#include "fattn-common.hpp"
#include <cmath>
#include <float.h>

namespace syclex = sycl::ext::oneapi::experimental;

static int ggml_sycl_fattn_vec_get_nthreads_device(gpu_arch arch) {
    // Xe2 (Battlemage, Lunar Lake) runs the flash-attention vec kernel best with a 256-thread work group.
    return (arch == gpu_arch::intel_gpu_bmg_g21 ||
            arch == gpu_arch::intel_gpu_bmg_g31 ||
            arch == gpu_arch::intel_gpu_lnl_m) ? 256 : 128;
}

static constexpr unsigned turbo3_v_index(unsigned low, unsigned signs, int offset, int j) {
    return ((low >> (2*j)) & 3) | (((signs >> (offset + j)) & 1) << 2);
}

// VEC assigns an aligned group of four values to each lane.
template<typename T>
static __dpct_inline__ void dequantize_V_turbo3_four(const void * vx, void * dst, const int64_t i0) {
    const auto & block = static_cast<const block_turbo3_0 *>(vx)[i0 / QK_TURBO3];
    const int i = i0 % QK_TURBO3;
    const unsigned low = block.qs[i / 4];
    const unsigned signs = block.signs[i / 8];
    const float norm = __half2float(block.norm);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned idx = turbo3_v_index(low, signs, i % 8, j);
        static_cast<T *>(dst)[j] = (T) (TURBO_CENTROIDS_3BIT[idx] * norm);
    }
}

// VEC assigns an aligned group of four values to each lane.
template<typename T>
static __dpct_inline__ void dequantize_V_turbo4_four(const void * vx, void * dst, const int64_t i0) {
    const auto & block = static_cast<const block_turbo4_0 *>(vx)[i0 / QK_TURBO4];
    const int i = i0 % QK_TURBO4;
    const unsigned b0 = block.qs[i / 2 + 0];
    const unsigned b1 = block.qs[i / 2 + 1];
    const float norm = __half2float(block.norm);
    static_cast<T *>(dst)[0] = (T) (TURBO_CENTROIDS_4BIT[b0 & 0xF] * norm);
    static_cast<T *>(dst)[1] = (T) (TURBO_CENTROIDS_4BIT[(b0 >> 4) & 0xF] * norm);
    static_cast<T *>(dst)[2] = (T) (TURBO_CENTROIDS_4BIT[b1 & 0xF] * norm);
    static_cast<T *>(dst)[3] = (T) (TURBO_CENTROIDS_4BIT[(b1 >> 4) & 0xF] * norm);
}

// Currenlty llvm with the amdgcn target dose not support unrolling loops
// that contain a break that can not be resolved at compile time.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__



template <int D,
          int ncols,
          int type_K,
          int type_V,
          bool q8_quants_first,
          bool use_logit_softcap,
          int warp_size,
          int nthreads, bool turbo_v4 = false, int sparse_v_mode = 0>  // D == head size
static void flash_attn_ext_vec(const char* __restrict__ Q,
                        const char* __restrict__ K,
                        const char* __restrict__ V,
                        const char* __restrict__ mask,
                        const char* __restrict__ sinks,
                        const int* __restrict__ KV_max,
                        float* __restrict__ dst,
                        sycl::float2* __restrict__ dst_meta,
                        const float scale,
                        const float max_bias,
                        const float m0,
                        const float m1,
                        const uint32_t n_head_log2,
                        const float logit_softcap,
                        const int32_t ne00,
                        const sycl::uint3 ne01,
                        const int32_t ne02,
                        const int32_t ne03,
                        const int32_t nb01,
                        const int32_t nb02,
                        const int32_t nb03,
                        const int32_t ne10,
                        const int32_t ne11,
                        const int32_t ne12,
                        const int32_t ne13,
                        const int32_t nb11,
                        const int32_t nb12,
                        const int64_t nb13,
                        const int32_t nb21,
                        const int32_t nb22,
                        const int64_t nb23,
                        const int32_t ne31,
                        const int32_t ne32,
                        const int32_t ne33,
                        const int32_t nb31,
                        const int32_t nb32,
                        const int64_t nb33,
                        const fattn_bias_indexed bias) {
    GGML_UNUSED(bias);

#ifdef SYCL_FLASH_ATTN
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int nthreads_KQ_q = (D/4 < warp_size ? D/4 : warp_size);
    constexpr int nthreads_V_q  = (D/4 < warp_size ? D/4 : warp_size);

    constexpr bool K_is_turbo = (type_K == GGML_TYPE_TURBO2_0 || type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO4_0);
    constexpr bool V_is_turbo = (type_V == GGML_TYPE_TURBO2_0 || type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_TURBO4_0);
    constexpr bool has_turbo = K_is_turbo || V_is_turbo;
    // The Turbo path applies softcap after its dot product, including at D=512.
    if constexpr (use_logit_softcap && !(D == 128 || D == 256 || (has_turbo && D == 512))) {
        return;
    }
    constexpr bool K_is_unquantized = (type_K == GGML_TYPE_F16 || K_is_turbo);
    constexpr bool V_is_unquantized = (type_V == GGML_TYPE_F16 || V_is_turbo);

    // turbo_lut: precompute Q[d]*centroid[c] in SLM once per K stride. Measured
    // -8% at depth on Arc A770 (Intel 16x4B SLM bank conflicts + GRF spill) -
    // keep the trigger off by default; the register path below (n_centroids_lut
    // == 0) is the production path. See docs/research/ for the measurement.
    constexpr int n_centroids_lut = 0;
    constexpr int lut_stride = n_centroids_lut > 0 ? n_centroids_lut + 1 : 1; // +1 avoids bank conflicts

    constexpr int nthreads_KQ = (type_K == GGML_TYPE_F16) ? 128 / cpy_nb : nthreads_KQ_q;
#ifdef GGML_SYCL_F16
    // F16 KQ buffer: turbo_V_div=8 (nthreads_V=2); the warp-chunked combine below keeps SLM
    // inside the 64 KB work-group limit at every D.
    constexpr int turbo_V_div = 8;
#else
    // Float KQ buffer: D>256 uses turbo_V_div=4 (nthreads_V=4) to bound the combine size.
    constexpr int turbo_V_div = (D > 256) ? 4 : 8;
#endif
    constexpr int nthreads_V  = V_is_unquantized
                              ? (V_is_turbo ? (nthreads_V_q / turbo_V_div < 1 ? 1 : nthreads_V_q / turbo_V_div) : 128 / cpy_nb)
                              : nthreads_V_q;

    static_assert(warp_size % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(warp_size % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = V_is_unquantized ? (V_is_turbo ? 4 : 2*cpy_ne) : 4;
    constexpr int V_cols_per_iter   = warp_size / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = [] {
        if constexpr (q8_quants_first) {
            static_assert(D == 128 && type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0);
            return vec_dot_fattn_vec_KQ_q8_0_quants_first<D, nthreads_KQ, warp_size>;
        } else {
            return get_vec_dot_KQ<type_K, D, nthreads_KQ, warp_size>();
        }
    }();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && !K_is_turbo;
#ifdef GGML_SYCL_F16
    using v_type = sycl::half;
#else
    using v_type = float;
#endif
    constexpr dequantize_V_t dequantize_V = [] {
        if constexpr (turbo_v4 && type_V == GGML_TYPE_TURBO3_0) {
            static_assert(V_rows_per_thread == 4 && QK_TURBO3 % 4 == 0);
            return dequantize_V_turbo3_four<v_type>;
        } else if constexpr (turbo_v4 && type_V == GGML_TYPE_TURBO4_0) {
            static_assert(V_rows_per_thread == 4 && QK_TURBO4 % 4 == 0);
            return dequantize_V_turbo4_four<v_type>;
        } else if constexpr (q8_quants_first) {
            return dequantize_V_q8_0_quants_first<v_type, V_rows_per_thread>;
        } else {
            return get_dequantize_V<type_V, v_type, V_rows_per_thread>();
        }
    }();

    const int ic0 = item_ct1.get_group(2) * ncols;  // Index of the Q/QKV column to work on.

    const int sequence  = item_ct1.get_group(0) / ne02;
    const int head      = item_ct1.get_group(0) - sequence * ne02;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    Q += nb03*sequence + nb02* head              + nb01*ic0;
    K += nb13*sequence + nb12*(head / gqa_ratio);
    V += nb23*sequence + nb22*(head / gqa_ratio);

    const sycl::half * maskh = (const sycl::half *) (mask + nb33 * (sequence % ne33) + nb31 * ic0);

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1);

    static_assert(D % (2*warp_size) == 0, "D not divisible by 2*warp_size == 64.");
    constexpr int nwarps = nthreads / warp_size;
    const int     tid    = warp_size * item_ct1.get_local_id(1) + item_ct1.get_local_id(2);
    __builtin_assume(tid < nthreads);

    constexpr int    ne_KQ            = ncols * D;
    constexpr size_t lsm_size1        = ncols * warp_size;
    constexpr size_t lsm_size2        = ncols * warp_size;
    constexpr size_t turbo_lut_size   = n_centroids_lut > 0 ? D * lut_stride * sizeof(v_type) : 0;
    constexpr int    lsm_header_bytes = (int) ((lsm_size1 + lsm_size2) * sizeof(float) + turbo_lut_size);

    // Stage combine partials in power-of-2 warp chunks so total work-group SLM (including
    // KQ_max_shared / KQ_sum_shared) stays inside Xe-HPG/DG2's power-of-2 SLM buckets:
    //   - 8 KB bucket (16 WGs/Xe-core) when D <= 128 or V is non-turbo (low/zero GRF spill)
    //   - 16 KB bucket (8 WGs/Xe-core) when D >= 256 and V is turbo (avoids 16-WG spill-cache
    //     contention at D=256 and matches the 256-GRF thread cap at D=512).
    // Rounding combine_warp_chunk down to a power of 2 guarantees nwarps % combine_warp_chunk == 0
    // on power-of-2 work-group sizes so the per-chunk tail guard folds away at compile time.
    constexpr int target_slm_bytes       = (D >= 256 && V_is_turbo) ? 16384 : 8192;
    constexpr int max_combine_bytes      = target_slm_bytes > lsm_header_bytes ? (target_slm_bytes - lsm_header_bytes) : 0;
    constexpr int bytes_per_warp_combine = V_cols_per_iter * D * (int) sizeof(v_type);
    constexpr int raw_combine_chunk      = (bytes_per_warp_combine > 0 && nwarps * bytes_per_warp_combine > max_combine_bytes)
        ? ((max_combine_bytes / bytes_per_warp_combine) > 1 ? (max_combine_bytes / bytes_per_warp_combine) : 1)
        : nwarps;
    constexpr int combine_warp_chunk = [] {
        int c = 1;
        while (c * 2 <= raw_combine_chunk) {
            c *= 2;
        }
        return c;
    }();
    constexpr int    ne_combine           = combine_warp_chunk * V_cols_per_iter * D;
    constexpr size_t lsm_size3            = (ne_KQ > ne_combine ? ne_KQ : ne_combine);
    constexpr size_t local_share_mem_size = (lsm_size1 + lsm_size2) * sizeof(float) + lsm_size3 * sizeof(v_type) + turbo_lut_size;
    static_assert(lsm_size3 >= (size_t) (ncols * nthreads), "KQ SLM buffer too small");
    static_assert(local_share_mem_size <= 65536, "VEC work-group SLM exceeds 64 KB");

#ifdef GGML_SYCL_F16
    sycl::half2 VKQ[ncols][(D / 2) / nthreads_V] = { { { 0.0f, 0.0f } } };

    syclex::work_group_static<char[local_share_mem_size]> lsm;

    float *KQ_max_shared = (float *)&lsm;
    float *KQ_sum_shared = KQ_max_shared+lsm_size1;
    sycl::half* KQ = (sycl::half*)(KQ_sum_shared + lsm_size2);
    sycl::half* turbo_lut_ptr = n_centroids_lut > 0 ? (sycl::half *)((char *)&lsm + local_share_mem_size - turbo_lut_size) : nullptr;


#else
    sycl::float2 VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};

    syclex::work_group_static<char[local_share_mem_size]> lsm;
    float *KQ_max_shared = (float *)&lsm;
    float *KQ_sum_shared = KQ_max_shared+lsm_size1;
    float* KQ = KQ_sum_shared + lsm_size2;
    float* turbo_lut_ptr = n_centroids_lut > 0 ? (float *)((char *)&lsm + local_share_mem_size - turbo_lut_size) : nullptr;

#endif // GGML_SYCL_F16

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // With the turbo LUT active the KQ loop reads turbo_lut_ptr from SLM, never Q_reg.
    constexpr int Q_reg_size = n_centroids_lut > 0 ? 1 : (D/2)/nthreads_KQ;
    // Convert Q to float2 (f16 K) or q8_1 (quantized K) and store in registers:
#ifdef GGML_SYCL_F16
    sycl::half2 Q_reg[ncols][Q_reg_size] = {{{0.0f, 0.0f}}};  // Will be initialized completely.
#else
    sycl::float2 Q_reg[ncols][Q_reg_size] = {{{0.0f, 0.0f}}}; // May be only partially initialized.
#endif // GGML_SYCL_F16
    int    Q_i32[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    sycl::float2 Q_ds[ncols][1 > D / (sizeof(int) * nthreads_KQ) ? 1 : D / (sizeof(int) * nthreads_KQ)];
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + item_ct1.get_local_id(1);

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            sycl::float2 * tmp_q_ds  = (sycl::float2 *) (tmp_q_i32 + D / sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols > 1 && ic0 + j >= int(ne01.z())) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += warp_size) {
                    const int i = i0 + item_ct1.get_local_id(2);

                    if (i0 + warp_size <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (item_ct1.get_local_id(2) < D/QK8_1) {
                    tmp_q_ds[item_ct1.get_local_id(2)] = sycl::float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + j*nb01);
                constexpr int nthreads_quantize = D/sizeof(int) < warp_size ? D/sizeof(int) : warp_size;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<sycl::float2, nthreads_quantize, warp_size>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }


        item_ct1.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            sycl::float2 * tmp_q_ds  = (sycl::float2 *) (tmp_q_i32 + D / sizeof(int));

#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int i =
                    i0 + (nthreads_KQ == warp_size ? item_ct1.get_local_id(2) : item_ct1.get_local_id(2) % nthreads_KQ);

                Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
            }
        }

        item_ct1.barrier(sycl::access::fence_space::local_space);

    } else if constexpr (n_centroids_lut == 0) {
#ifdef GGML_SYCL_F16
        const sycl::half2 scale_h2 = sycl::half2(scale, scale);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const sycl::float2 * Q_j = (const sycl::float2 *) (Q + j * nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == warp_size ? item_ct1.get_local_id(2) :
                                                               item_ct1.get_local_id(2) % nthreads_KQ) *
                                       cpy_ne;

                sycl::float2 tmp[cpy_ne] = {
                    { 0.0f, 0.0f }
                };
                if (ncols == 1 || ic0 + j < int(ne01.z())) {
                    ggml_sycl_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_sycl_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0 / nthreads_KQ + i1] = sycl::half2(tmp[i1].x(), tmp[i1].y()) * scale_h2;
                }
            }
        }
#else
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const sycl::float2 * Q_j = (const sycl::float2 *) (Q + j*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == warp_size ? item_ct1.get_local_id(2) : item_ct1.get_local_id(2) % nthreads_KQ)*cpy_ne;
                if (ncols == 1 || ic0 + j < int(ne01.z())) {
                    ggml_sycl_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_sycl_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x() *= scale;
                Q_reg[j][k].y() *= scale;
            }
        }
#endif // GGML_SYCL_F16
    }

    // Build turbo_lut: Q[d]*centroid[c] precomputed in SLM (see gate at n_centroids_lut definition above).
    if constexpr (n_centroids_lut > 0 && ncols == 1) {
        const float * centroids_ptr = (type_K == GGML_TYPE_TURBO3_0) ? TURBO_CENTROIDS_3BIT :
                                                                        TURBO_CENTROIDS_2BIT;
        const float * Q_f = (const float *)Q;
        for (int d = tid; d < D; d += nthreads) {
            const float q_val = Q_f[d] * scale;
            for (int c = 0; c < n_centroids_lut; c++) {
                turbo_lut_ptr[d * lut_stride + c] = q_val * centroids_ptr[c];
            }
        }
        sycl::group_barrier(item_ct1.get_group());
    }

    const int k_VKQ_max = KV_max ? KV_max[sequence * item_ct1.get_group_range(2) + item_ct1.get_group(2)] : ne11;
    K += item_ct1.get_group(1) * nthreads * nb11;
    V += item_ct1.get_group(1) * nthreads * nb21;
    maskh += item_ct1.get_group(1) * nthreads;
    for (int k_VKQ_0 = item_ct1.get_group(1) * nthreads; k_VKQ_0 < k_VKQ_max;
         k_VKQ_0 += item_ct1.get_group_range(1) * nthreads,
             // Increment pointers after each loop:
         K += item_ct1.get_group_range(1) * nthreads * nb11, V += item_ct1.get_group_range(1) * nthreads * nb21,
             maskh += item_ct1.get_group_range(1) * nthreads) {

        // Calculate KQ tile and keep track of new maximum KQ values:
        float KQ_reg[ncols]={}; // KQ in registers.
        float KQ_max_new[ncols]={};


#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = item_ct1.get_local_id(1) * warp_size +
                             (nthreads_KQ == warp_size ? 0 : (item_ct1.get_local_id(2) & ~(nthreads_KQ - 1))) + i_KQ_0;

#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float sum;
                if constexpr (n_centroids_lut > 0 && ncols == 1 && type_K == GGML_TYPE_TURBO3_0) {
                    const block_turbo3_0 * K_turbo = (const block_turbo3_0 *)(K + i_KQ*nb11);
                    sum = 0.0f;
                    for (int d0 = 0; d0 < D; d0 += 8) {
                        const int ib  = d0 / QK_TURBO3;
                        const int jj  = d0 % QK_TURBO3;
                        const float     norm = static_cast<float>(K_turbo[ib].norm);
                        const uint8_t   qs0  = K_turbo[ib].qs[jj / 4];
                        const uint8_t   qs1  = K_turbo[ib].qs[jj / 4 + 1];
                        const uint8_t   sgn  = K_turbo[ib].signs[jj / 8];
                        sum += (turbo_lut_ptr[(d0  )*lut_stride + (((qs0>>0)&3)|((sgn>>0&1)<<2))] +
                                turbo_lut_ptr[(d0+1)*lut_stride + (((qs0>>2)&3)|((sgn>>1&1)<<2))] +
                                turbo_lut_ptr[(d0+2)*lut_stride + (((qs0>>4)&3)|((sgn>>2&1)<<2))] +
                                turbo_lut_ptr[(d0+3)*lut_stride + (((qs0>>6)&3)|((sgn>>3&1)<<2))] +
                                turbo_lut_ptr[(d0+4)*lut_stride + (((qs1>>0)&3)|((sgn>>4&1)<<2))] +
                                turbo_lut_ptr[(d0+5)*lut_stride + (((qs1>>2)&3)|((sgn>>5&1)<<2))] +
                                turbo_lut_ptr[(d0+6)*lut_stride + (((qs1>>4)&3)|((sgn>>6&1)<<2))] +
                                turbo_lut_ptr[(d0+7)*lut_stride + (((qs1>>6)&3)|((sgn>>7&1)<<2))]) * norm;
                    }
                } else if constexpr (n_centroids_lut > 0 && ncols == 1 && type_K == GGML_TYPE_TURBO2_0) {
                    const block_turbo2_0 * K_turbo = (const block_turbo2_0 *)(K + i_KQ*nb11);
                    sum = 0.0f;
                    for (int d0 = 0; d0 < D; d0 += 8) {
                        const int ib  = d0 / QK_TURBO2;
                        const int jj  = d0 % QK_TURBO2;
                        const float     norm = static_cast<float>(K_turbo[ib].norm);
                        const uint8_t   qs0  = K_turbo[ib].qs[jj / 4];
                        const uint8_t   qs1  = K_turbo[ib].qs[jj / 4 + 1];
                        sum += (turbo_lut_ptr[(d0  )*lut_stride + ((qs0>>0)&3)] +
                                turbo_lut_ptr[(d0+1)*lut_stride + ((qs0>>2)&3)] +
                                turbo_lut_ptr[(d0+2)*lut_stride + ((qs0>>4)&3)] +
                                turbo_lut_ptr[(d0+3)*lut_stride + ((qs0>>6)&3)] +
                                turbo_lut_ptr[(d0+4)*lut_stride + ((qs1>>0)&3)] +
                                turbo_lut_ptr[(d0+5)*lut_stride + ((qs1>>2)&3)] +
                                turbo_lut_ptr[(d0+6)*lut_stride + ((qs1>>4)&3)] +
                                turbo_lut_ptr[(d0+7)*lut_stride + ((qs1>>6)&3)]) * norm;
                    }
                } else {
                    sum = vec_dot_KQ(K + i_KQ*nb11, Q_reg[j], Q_i32[j], Q_ds[j]);
                }
                sum = warp_reduce_sum<nthreads_KQ>(sum);

                if (use_logit_softcap) {
                    sum = logit_softcap * sycl::tanh(sum);
                }
                if (mask) {
                    sum += slope * sycl::vec<sycl::half, 1>(maskh[j * ne11 + i_KQ])
                                       .convert<float, sycl::rounding_mode::automatic>()[0];
                }

                KQ_max_new[j] = sycl::fmax((float) KQ_max_new[j], sum);

                if (int(nthreads_KQ == warp_size ? item_ct1.get_local_id(2)
                                                 : item_ct1.get_local_id(2) %
                                                       nthreads_KQ) == i_KQ_0) {
                  KQ_reg[j] = sum;
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < warp_size; offset <<= 1) {
               KQ_max_new[j] = sycl::fmax(
                  (float)KQ_max_new[j],
                  (float)dpct::permute_sub_group_by_xor(
                      sycl::ext::oneapi::this_work_item::get_sub_group(),
                      KQ_max_new[j],
                      offset,
                      warp_size));
            }
            const float KQ_max_scale = sycl::native::exp((float) (KQ_max[j] - KQ_max_new[j]));
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j]            = sycl::native::exp((float) (KQ_reg[j] - KQ_max[j]));
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef GGML_SYCL_F16
            const sycl::half2 KQ_max_scale_h2 = sycl::half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x() *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y() *= KQ_max_scale;
            }
#endif // GGML_SYCL_F16
        }

        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());

        // Opt-in sparse V dequant (ported from release/cuda-optimized a5efe54d5 / 8e27f54bc):
        // skip turbo V centroid dequantization for KV positions whose attention weights
        // are all at or below sparse_v_threshold. Default sparse_v_mode == 0 disables this.
        constexpr float sparse_v_threshold =
            (!V_is_turbo || sparse_v_mode <= 0) ? 0.0f :
            (sparse_v_mode == 1 ? 1e-6f :
             (type_V == GGML_TYPE_TURBO2_0 ? 1e-2f : (sparse_v_mode == 2 ? 1e-3f : 5e-3f)));

#pragma unroll
        for (int k0 = 0; k0 < warp_size; k0 += V_cols_per_iter) {
            const int k = item_ct1.get_local_id(1) * warp_size + k0 +
                          (nthreads_V == warp_size ? 0 : item_ct1.get_local_id(2) / nthreads_V);

#ifdef GGML_SYCL_F16
            sycl::half2 KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = sycl::half2(KQ[j * nthreads + k]);
            }
            if constexpr (V_is_turbo && sparse_v_mode > 0) {
                bool dominated = true;
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    if (float(KQ_k[j].x()) > sparse_v_threshold) {
                        dominated = false;
                        break;
                    }
                }
                if (dominated) {
                    continue;
                }
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                sycl::half2 tmp[V_rows_per_thread / 2];
                dequantize_V(V + k * nb21, tmp,
                             2 * i_VKQ_0 + (nthreads_V == warp_size ? item_ct1.get_local_id(2) :
                                                                      item_ct1.get_local_id(2) % nthreads_V) *
                                               V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                    }
                }
            }
#else
            float KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
            if constexpr (V_is_turbo && sparse_v_mode > 0) {
                bool dominated = true;
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    if (KQ_k[j] > sparse_v_threshold) {
                        dominated = false;
                        break;
                    }
                }
                if (dominated) {
                    continue;
                }
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                sycl::float2 tmp[V_rows_per_thread/2];
                dequantize_V(V + k*nb21, tmp,
                    2*i_VKQ_0 + (nthreads_V == warp_size ? item_ct1.get_local_id(2) : item_ct1.get_local_id(2) % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x() += tmp[i_VKQ_1].x()*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y() += tmp[i_VKQ_1].y()*KQ_k[j];
                    }
                }
            }
#endif // GGML_SYCL_F16
        }
    }

    if (sinks && item_ct1.get_group(1) == 0) {
        const float sink = ((const float *) sinks)[head];

#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + item_ct1.get_local_id(1);

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }
            const float kqmax_new_j  = sycl::fmax(sink, (float) KQ_max[j]);
            const float KQ_max_scale = sycl::native::exp((float) (KQ_max[j] - kqmax_new_j));
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j] * KQ_max_scale +
                        (item_ct1.get_local_id(2) == 0 ? sycl::native::exp((float) (sink - KQ_max[j])) : 0.0f);
#ifdef GGML_SYCL_F16
            const sycl::half2 KQ_max_scale_h2 = sycl::half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x() *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y() *= KQ_max_scale;
            }
#endif // GGML_SYCL_F16
        }
    }

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (item_ct1.get_local_id(1) == 0) {
            KQ_max_shared[j*warp_size+item_ct1.get_local_id(2)] = -FLT_MAX / 2.0f;
            KQ_sum_shared[j*warp_size+item_ct1.get_local_id(2)] = 0.0f;
        }
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (item_ct1.get_local_id(2) == 0) {
            KQ_max_shared[j*warp_size+item_ct1.get_local_id(1)] = KQ_max[j];
        }
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols > 1 && ic0 + j_VKQ >= int(ne01.z())) {
            break;
        }

        float kqmax_new         = KQ_max_shared[j_VKQ*warp_size+item_ct1.get_local_id(2)];
        kqmax_new = warp_reduce_max<warp_size>(kqmax_new);
        const float kqmax_scale = sycl::native::exp((float) (KQ_max[j_VKQ] - kqmax_new));
        KQ_max[j_VKQ] = kqmax_new;

#ifdef GGML_SYCL_F16
        const sycl::half2 kqmax_scale_h2 = sycl::half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#else
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x() *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y() *= kqmax_scale;
        }
#endif // GGML_SYCL_F16

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum<warp_size>(KQ_sum[j_VKQ]);
        if (item_ct1.get_local_id(2) == 0) {
            KQ_sum_shared[j_VKQ*warp_size+item_ct1.get_local_id(1)] = KQ_sum[j_VKQ];
        }

        constexpr int n_acc = (D + nthreads - 1) / nthreads;
        float dst_acc[n_acc];
#pragma unroll
        for (int ia = 0; ia < n_acc; ++ia) {
            dst_acc[ia] = 0.0f;
        }

        constexpr bool combine_exact_chunks = (nwarps % combine_warp_chunk == 0);
        const int wid = item_ct1.get_local_id(1);
        for (int w0 = 0; w0 < nwarps; w0 += combine_warp_chunk) {
            const int w_chunk = combine_exact_chunks
                ? combine_warp_chunk
                : ((w0 + combine_warp_chunk < nwarps) ? combine_warp_chunk : (nwarps - w0));

            if (wid >= w0 && wid < w0 + w_chunk) {
#ifdef GGML_SYCL_F16
                sycl::half2 * VKQ_tmp = (sycl::half2 *) KQ + (wid - w0) * (V_cols_per_iter * D / 2) +
                                        (nthreads_V == warp_size ? 0 : item_ct1.get_local_id(2) / nthreads_V) * (D / 2);
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    const int i_VKQ =
                        i_VKQ_0 + (nthreads_V == warp_size ? item_ct1.get_local_id(2) : item_ct1.get_local_id(2) % nthreads_V) *
                                      (V_rows_per_thread / 2);

                    ggml_sycl_memcpy_1<V_rows_per_thread * sizeof(sycl::half)>(VKQ_tmp + i_VKQ,
                                                                               &VKQ[j_VKQ][i_VKQ_0 / nthreads_V]);
                }
#else
                sycl::float2 * VKQ_tmp = (sycl::float2 *) KQ + (wid - w0) * (V_cols_per_iter * D / 2) +
                                         (nthreads_V == warp_size ? 0 : item_ct1.get_local_id(2) / nthreads_V) * (D / 2);
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    const int i_VKQ = i_VKQ_0 + (nthreads_V == warp_size ? item_ct1.get_local_id(2) : item_ct1.get_local_id(2) % nthreads_V)*(V_rows_per_thread/2);

                    ggml_sycl_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
                    ggml_sycl_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
                }
#endif // GGML_SYCL_F16
            }

            item_ct1.barrier(sycl::access::fence_space::local_space);

            if (nthreads <= D || tid < D) {
#pragma unroll
                for (int ia = 0; ia < n_acc; ++ia) {
                    const int i0 = ia * nthreads;
                    if (i0 + tid < D) {
                        // constexpr bound keeps the loop unrollable; combine_exact_chunks folds
                        // away the tail guard for all power-of-2 work-group sizes
#pragma unroll
                        for (int w = 0; w < combine_warp_chunk; ++w) {
                            if (combine_exact_chunks || w < w_chunk) {
#pragma unroll
                                for (int v = 0; v < V_cols_per_iter; ++v) {
                                    dst_acc[ia] += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                                }
                            }
                        }
                    }
                }
            }

            if (w0 + combine_warp_chunk < nwarps) {
                item_ct1.barrier(sycl::access::fence_space::local_space);
            }
        }

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ*warp_size+item_ct1.get_local_id(2)];
            KQ_sum[j_VKQ] = warp_reduce_sum<warp_size>(KQ_sum[j_VKQ]);

#pragma unroll
            for (int ia = 0; ia < n_acc; ++ia) {
                const int i0 = ia * nthreads;
                if (i0 + tid < D) {
                    float dst_val = dst_acc[ia];
                    if (item_ct1.get_group_range(1) == 1) {
                        dst_val = KQ_sum[j_VKQ] == 0.0f ? 0.0f : dst_val / KQ_sum[j_VKQ];
                    }
                    dst[(((sequence * int(ne01.z()) + ic0 + j_VKQ) * ne02 + head) * item_ct1.get_group_range(1) +
                         item_ct1.get_group(1)) *
                            D +
                        i0 + tid] = dst_val;
                }
            }
        }

        if (j_VKQ < ncols-1) {
            item_ct1.barrier(sycl::access::fence_space::local_space);
        }

    }

    if (item_ct1.get_group_range(1) != 1 && tid < ncols && (ncols == 1 || ic0 + tid < int(ne01.z()))) {
        dst_meta[((sequence * int(ne01.z()) + ic0 + tid) * ne02 + head) * item_ct1.get_group_range(1) +
                 item_ct1.get_group(1)] = make_float2(KQ_max[tid], KQ_sum[tid]);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);

#endif // SYCL_FLASH_ATTN
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__



// Launch vector flash attention into dst from its source tensors on ctx's stream.
// Select the work-group size using the current SYCL device; head dimensions D
// above 256 always use 128 threads. K/V are converted to F16 when required by the
// selected template types. Exceptions from launch_fattn propagate to the caller.
template <int D, int cols_per_block, int type_K, int type_V, bool q8_quants_first, bool use_logit_softcap>
void ggml_sycl_flash_attn_ext_vec_case_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {

    constexpr int warp_size = WARP_16_SIZE; //better performance than WARP_32_SIZE

    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;

    const auto arch = ggml_sycl_info().devices[ggml_sycl_get_device()].hw_info.arch;
    // D=512 does not fit the default register file; it spills up to 343 bytes per thread, against at most 57 for D <= 256. This kernel is decode only, so thread occupancy is not the limit. It is 1.9x faster at every KV depth on Battlemage.
    constexpr bool use_large_grf = D >= 512;

    const int nthreads = ggml_sycl_fattn_vec_get_nthreads_device(arch);
    // 256 threads would overflow the 64 KB work-group local memory at D == 512, so keep 128 there.
    // if constexpr, not a runtime if: a runtime guard still instantiates the D == 512
    // 256-thread kernel, and its local memory request fails the whole module build.
    if constexpr (D <= 256) {
        if (nthreads == 256) {
            constexpr int nthreads_hw = 256;
            constexpr int nwarps = nthreads_hw / warp_size;
            launch_fattn<D, cols_per_block, 1,
                         flash_attn_ext_vec<D, cols_per_block, type_K, type_V,
                                            q8_quants_first, use_logit_softcap, warp_size, nthreads_hw>, warp_size, false, use_large_grf>(
                ctx, dst, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
            return;
        }
    }

    constexpr int nthreads_hw = 128;
    constexpr int nwarps = nthreads_hw / warp_size;
    constexpr bool V_is_turbo_launch =
        (type_V == GGML_TYPE_TURBO2_0 || type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_TURBO4_0);
    // Opt-in sparse V dequant skipping for decode turbo V (0=off, 1=1e-6, 2=1e-3/1e-2, 3=5e-3/1e-2).
    const int sparse_v_mode = [&]() -> int {
        if constexpr (V_is_turbo_launch && cols_per_block == 1) {
            static const int mode = ggml_sycl_get_env("GGML_SYCL_TURBO_SPARSE_V", 0);
            return (mode >= 1 && mode <= 3) ? mode : 0;
        } else {
            return 0;
        }
    }();
    auto launch_with_sparse_v = [&](auto turbo_v4_tag) {
        constexpr bool tv4 = decltype(turbo_v4_tag)::value;
        if constexpr (V_is_turbo_launch && cols_per_block == 1) {
            if (sparse_v_mode == 1) {
                return launch_fattn<D, cols_per_block, 1,
                    flash_attn_ext_vec<D, cols_per_block, type_K, type_V, q8_quants_first, use_logit_softcap,
                                       warp_size, nthreads_hw, tv4, 1>, warp_size, false, use_large_grf>(
                        ctx, dst, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
            }
            if (sparse_v_mode == 2) {
                return launch_fattn<D, cols_per_block, 1,
                    flash_attn_ext_vec<D, cols_per_block, type_K, type_V, q8_quants_first, use_logit_softcap,
                                       warp_size, nthreads_hw, tv4, 2>, warp_size, false, use_large_grf>(
                        ctx, dst, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
            }
            if (sparse_v_mode == 3) {
                return launch_fattn<D, cols_per_block, 1,
                    flash_attn_ext_vec<D, cols_per_block, type_K, type_V, q8_quants_first, use_logit_softcap,
                                       warp_size, nthreads_hw, tv4, 3>, warp_size, false, use_large_grf>(
                        ctx, dst, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
            }
        }
        return launch_fattn<D, cols_per_block, 1,
            flash_attn_ext_vec<D, cols_per_block, type_K, type_V, q8_quants_first, use_logit_softcap,
                               warp_size, nthreads_hw, tv4, 0>, warp_size, false, use_large_grf>(
                ctx, dst, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
    };
    if constexpr (type_V == GGML_TYPE_TURBO3_0 && cols_per_block == 1) {
        static const bool packed = ggml_sycl_get_env("GGML_SYCL_TURBO3_V4", D >= 256 ? 1 : 0) == 1;
        if (packed && arch == gpu_arch::intel_gpu_acm_g10) {
            if (ggml_sycl_fattn_profile_enabled()) {
                fprintf(stderr, "GGML_SYCL_TURBO3_V4: head_dim=%d sparse_v=%d\n", D, sparse_v_mode);
            }
            return launch_with_sparse_v(std::true_type{});
        }
    }
    if constexpr (type_V == GGML_TYPE_TURBO4_0 && cols_per_block == 1) {
        static const bool packed = ggml_sycl_get_env("GGML_SYCL_TURBO4_V4", D >= 256 ? 1 : 0) == 1;
        if (packed && arch == gpu_arch::intel_gpu_acm_g10) {
            if (ggml_sycl_fattn_profile_enabled()) {
                fprintf(stderr, "GGML_SYCL_TURBO4_V4: head_dim=%d sparse_v=%d\n", D, sparse_v_mode);
            }
            return launch_with_sparse_v(std::true_type{});
        }
    }
    launch_with_sparse_v(std::false_type{});
}

template <int D, int type_K, int type_V, bool q8_quants_first>
static void ggml_sycl_flash_attn_ext_vec_case_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q = dst->src[0];
    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (Q->ne[1] == 1) {
        constexpr int cols_per_block = 1;
        if (logit_softcap == 0.0f) {
            ggml_sycl_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, q8_quants_first, false>(ctx, dst);
        } else {
            ggml_sycl_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, q8_quants_first, true>(ctx, dst);
        }
        return;
    }

    constexpr int cols_per_block = 2;
    if (logit_softcap == 0.0f) {
        ggml_sycl_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, q8_quants_first, false>(ctx, dst);
    } else {
        ggml_sycl_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, q8_quants_first, true>(ctx, dst);
    }
}

template <int D, int type_K, int type_V>
void ggml_sycl_flash_attn_ext_vec_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_flash_attn_ext_vec_case_dispatch<D, type_K, type_V, false>(ctx, dst);
}

template <int D>
void ggml_sycl_flash_attn_ext_vec_case_q8_quants_first(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static_assert(D == 128);
    ggml_sycl_flash_attn_ext_vec_case_dispatch<D, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true>(ctx, dst);
}

#define DECL_FATTN_VEC_CASE(D, type_K, type_V)                              \
    template void ggml_sycl_flash_attn_ext_vec_case                         \
    <D, type_K, type_V>(ggml_backend_sycl_context & ctx, ggml_tensor * dst) \

#define EXTERN_DECL_FATTN_VEC_CASES(D, type_K)             \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F16);  \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q8_0);

EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q8_0)

EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q8_0)

EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q8_0)

EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(512, GGML_TYPE_Q8_0)

// Turbo blocks span 128 elements (D % 128 == 0 required, see the static_assert
// in fattn-common.hpp's turbo dequant path), so every combo below is D in
// {128, 256, 512} only - no D=64 entries.

// Turbo2 combos: same-type + f16
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO2_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO2_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO2_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_F16,      GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_F16,      GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_F16,      GGML_TYPE_TURBO2_0);

// Turbo3 combos: same-type + f16
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_F16,      GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_F16,      GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_F16,      GGML_TYPE_TURBO3_0);

// Turbo4 combos: same-type + f16
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO4_0, GGML_TYPE_F16);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_F16,      GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_F16,      GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_F16,      GGML_TYPE_TURBO4_0);

// q8_0 + turbo combos
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO2_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO2_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO2_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_Q8_0,      GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_0,  GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO4_0,  GGML_TYPE_Q8_0);

// Cross-turbo K/V combos
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0);
extern DECL_FATTN_VEC_CASE(512, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0);

#endif // GGML_SYCL_FATTN_VEC_HPP
