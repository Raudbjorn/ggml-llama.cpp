#include "fattn.hpp"
#include "fattn-sparse.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_kv || !sycl::isfinite((float) mask[i])) {
                return;
            }

            sycl::atomic_ref<int32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*count);

            const int32_t pos = ctr.fetch_add(1);
            if (pos < (int32_t) n_kv_g) {
                indices[pos] = (int32_t) i;
            }
        });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask || dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // single-token decode only; prefill amortises the scan already
    if (Q->ne[1] != 1) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    const int64_t n_kv_g = GGML_PAD((int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

bool ggml_sycl_flash_attn_ext_sparse_applicable(const ggml_tensor * dst) {
    int64_t n_kv_g = 0;
    return sparse_fa_enabled() && sparse_fa_applicable(dst, n_kv_g);
}

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    int64_t n_kv_g = 0;
    if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g)) {
        return false;
    }

    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
    stream->single_task([=]() { *d_cnt = 0; });

    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                           d_idx, d_cnt, n_kv, n_kv_g);

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                          k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                          v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                          d_idx, d_cnt, n_kv_g, n_rows_m,
                          mask->nb[1] / sizeof(sycl::half));

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t));
        stream->wait();
        fprintf(stderr, "[FA-SPARSE] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_cnt,
                h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
    }

    // shallow copies retargeted at the gathered buffers; kernels are unchanged
    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    // Gathering copies the stored bytes, including any layout inherited from the parent view.
    if (ggml_sycl_tensor_is_kv_q8_quants_first(K)) {
        K_g.flags |= GGML_TENSOR_FLAG_KV_Q8_QUANTS_FIRST;
    }
    if (ggml_sycl_tensor_is_kv_q8_quants_first(V)) {
        V_g.flags |= GGML_TENSOR_FLAG_KV_Q8_QUANTS_FIRST;
    }

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    return true;
}

template <typename WordT>
static void kv_rows_gather_rows_typed(sycl::queue * stream,
                                      const uint8_t * __restrict__ src,
                                      uint8_t * __restrict__ dst,
                                      const uint8_t * __restrict__ kv_rows_base,
                                      const size_t  kv_rows_nb1,
                                      const int64_t kv_rows_ne1,
                                      const int64_t src_ne1,
                                      const int64_t src_ne3,
                                      const size_t  row_size,
                                      const size_t  src_nb1,
                                      const size_t  src_nb2,
                                      const size_t  src_nb3,
                                      const int64_t n_kv_cols,
                                      const int64_t n_head,
                                      const int64_t n_slices) {
    GGML_ASSERT(row_size % sizeof(WordT) == 0);
    const size_t words = row_size / sizeof(WordT);

    stream->parallel_for(
        sycl::range<3>((size_t) (n_slices * n_head), (size_t) n_kv_cols, words),
        [=](sycl::id<3> id) {
            const int64_t sh   = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            const int64_t s = sh / n_head;
            const int64_t h = sh % n_head;

            const int32_t * rows = (const int32_t *) (kv_rows_base + (size_t) (s % kv_rows_ne1) * kv_rows_nb1);
            int32_t r = rows[slot];
            if (r < 0 || r >= src_ne1) {
                r = 0;
            }

            const size_t src_s = (size_t) (s % src_ne3);
            const WordT * src_row = (const WordT *) (src + (size_t) r * src_nb1 + (size_t) h * src_nb2 + src_s * src_nb3);
            WordT *       dst_row = (WordT *) (dst + ((size_t) sh * (size_t) n_kv_cols + (size_t) slot) * row_size);
            dst_row[w] = src_row[w];
        });
}

static void kv_rows_gather_rows(sycl::queue * stream,
                                const uint8_t * src,
                                uint8_t * dst,
                                const ggml_tensor * kv_rows,
                                const int64_t src_ne1,
                                const int64_t src_ne3,
                                const size_t  row_size,
                                const size_t  src_nb1,
                                const size_t  src_nb2,
                                const size_t  src_nb3,
                                const int64_t n_kv_cols,
                                const int64_t n_head,
                                const int64_t n_slices) {
    const uint8_t * rows_base = (const uint8_t *) kv_rows->data;
    if (row_size % sizeof(uint32_t) == 0) {
        kv_rows_gather_rows_typed<uint32_t>(stream, src, dst, rows_base, kv_rows->nb[1], kv_rows->ne[1],
                                            src_ne1, src_ne3, row_size, src_nb1, src_nb2, src_nb3,
                                            n_kv_cols, n_head, n_slices);
    } else {
        kv_rows_gather_rows_typed<uint16_t>(stream, src, dst, rows_base, kv_rows->nb[1], kv_rows->ne[1],
                                            src_ne1, src_ne3, row_size, src_nb1, src_nb2, src_nb3,
                                            n_kv_cols, n_head, n_slices);
    }
}

bool ggml_sycl_flash_attn_ext_kv_rows_use_direct_tile(const ggml_tensor * dst) {
    if (!dst) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * kv_rows = dst->src[5];
    if (!Q || !K || !V || !kv_rows) {
        return false;
    }
    if (kv_rows->type != GGML_TYPE_I32 || kv_rows->nb[0] != sizeof(int32_t) ||
        (kv_rows->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (kv_rows->ne[0] <= 0 || kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1) {
        return false;
    }
    if (kv_rows->ne[1] != 1 && kv_rows->ne[1] != Q->ne[3]) {
        return false;
    }
    if (K->ne[0] != Q->ne[0] || (V->ne[0] != K->ne[0] && !(K->ne[0] == 576 && V->ne[0] == 512))) {
        return false;
    }
    if (ggml_type_is_turbo(K->type) || ggml_type_is_turbo(V->type)) {
        return false;
    }
    // Single-slice decode stays on pool gather + VEC (reads small selected q8_0 rows directly).
    // Multi-query prefill and multi-slice QSA use zero-copy direct TILE indirection so K/V are
    // dequantized once at their original shape and mask_to_KV_max skips trailing padding rows.
    return Q->ne[1] > 2 || kv_rows->ne[1] > 1;
}

bool ggml_sycl_flash_attn_ext_kv_rows_make_view(const ggml_tensor * dst,
                                                ggml_tensor &       K_g,
                                                ggml_tensor &       V_g,
                                                ggml_tensor &       dst_g) {
    if (!dst) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * kv_rows = dst->src[5];
    if (!Q || !K || !V || !kv_rows) {
        return false;
    }

    if (kv_rows->type != GGML_TYPE_I32 || kv_rows->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (kv_rows->ne[0] <= 0 || kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1) {
        return false;
    }
    if (kv_rows->ne[1] != 1 && kv_rows->ne[1] != Q->ne[3]) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    int64_t k_ne0 = K->ne[0];
    int64_t k_ne2 = K->ne[2];
    if (k_ne0 != Q->ne[0] && Q->ne[0] > 0 && k_ne0 % Q->ne[0] == 0 && k_ne2 == 1) {
        k_ne2 = k_ne0 / Q->ne[0];
        k_ne0 = Q->ne[0];
    }
    int64_t v_ne0 = V->ne[0];
    int64_t v_ne2 = V->ne[2];
    if (v_ne0 != Q->ne[0] && Q->ne[0] > 0 && v_ne0 % Q->ne[0] == 0 && v_ne2 == 1) {
        v_ne2 = v_ne0 / Q->ne[0];
        v_ne0 = Q->ne[0];
    }

    const size_t k_row = ggml_row_size(K->type, k_ne0);
    const size_t v_row = ggml_row_size(V->type, v_ne0);
    if (k_row == 0 || v_row == 0 || (k_row % sizeof(uint16_t)) != 0 || (v_row % sizeof(uint16_t)) != 0) {
        return false;
    }

    const int64_t n_kv_cols  = kv_rows->ne[0];
    const int64_t n_slices_k = (kv_rows->ne[1] > 1 || K->ne[3] > 1) ? Q->ne[3] : 1;
    const int64_t n_slices_v = (kv_rows->ne[1] > 1 || V->ne[3] > 1) ? Q->ne[3] : 1;

    K_g           = *K;
    K_g.ne[0]     = k_ne0;
    K_g.ne[1]     = n_kv_cols;
    K_g.ne[2]     = k_ne2;
    K_g.ne[3]     = n_slices_k;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_cols * k_row;
    K_g.nb[3]     = (size_t) k_ne2 * (size_t) n_kv_cols * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;
    if (ggml_sycl_tensor_is_kv_q8_quants_first(K)) {
        K_g.flags |= GGML_TENSOR_FLAG_KV_Q8_QUANTS_FIRST;
    }

    V_g           = *V;
    V_g.ne[0]     = v_ne0;
    V_g.ne[1]     = n_kv_cols;
    V_g.ne[2]     = v_ne2;
    V_g.ne[3]     = n_slices_v;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_cols * v_row;
    V_g.nb[3]     = (size_t) v_ne2 * (size_t) n_kv_cols * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;
    if (ggml_sycl_tensor_is_kv_q8_quants_first(V)) {
        V_g.flags |= GGML_TENSOR_FLAG_KV_Q8_QUANTS_FIRST;
    }

    dst_g              = *dst;
    dst_g.src[1]       = &K_g;
    dst_g.src[2]       = &V_g;
    dst_g.src[5]       = nullptr;
    dst_g.op_params[4] = 0;
    return true;
}

bool ggml_sycl_flash_attn_ext_kv_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (!dst || dst->src[5] == nullptr || ggml_sycl_flash_attn_ext_kv_rows_use_direct_tile(dst)) {
        return false;
    }

    ggml_tensor K_g;
    ggml_tensor V_g;
    ggml_tensor dst_g;
    if (!ggml_sycl_flash_attn_ext_kv_rows_make_view(dst, K_g, V_g, dst_g)) {
        GGML_ABORT("Unsupported FLASH_ATTN_EXT kv_rows configuration");
    }

    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * kv_rows = dst->src[5];

    const size_t k_row   = K_g.nb[1];
    const size_t v_row   = V_g.nb[1];
    const size_t k_bytes = (size_t) K_g.ne[3] * (size_t) K_g.ne[2] * (size_t) K_g.ne[1] * k_row;
    const size_t v_bytes = (size_t) V_g.ne[3] * (size_t) V_g.ne[2] * (size_t) V_g.ne[1] * v_row;

    const bool share_kv =
        K->data == V->data && K->type == V->type &&
        K->ne[0] == V->ne[0] && K->ne[1] == V->ne[1] && K->ne[2] == V->ne[2] && K->ne[3] == V->ne[3] &&
        K->nb[1] == V->nb[1] && K->nb[2] == V->nb[2] && K->nb[3] == V->nb[3];

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<uint8_t> k_alloc(ctx.pool(), k_bytes);
    ggml_sycl_pool_alloc<uint8_t> v_alloc(ctx.pool(), share_kv ? 0 : v_bytes);

    K_g.data = k_alloc.get();
    V_g.data = share_kv ? k_alloc.get() : v_alloc.get();

    const size_t k_src_nb2 = (K->ne[0] != K_g.ne[0] && K->ne[2] == 1) ? k_row : K->nb[2];
    const size_t v_src_nb2 = (V->ne[0] != V_g.ne[0] && V->ne[2] == 1) ? v_row : V->nb[2];

    kv_rows_gather_rows(stream, (const uint8_t *) K->data, (uint8_t *) K_g.data, kv_rows,
                        K->ne[1], K->ne[3], k_row, K->nb[1], k_src_nb2, K->nb[3],
                        K_g.ne[1], K_g.ne[2], K_g.ne[3]);

    if (!share_kv) {
        kv_rows_gather_rows(stream, (const uint8_t *) V->data, (uint8_t *) V_g.data, kv_rows,
                            V->ne[1], V->ne[3], v_row, V->nb[1], v_src_nb2, V->nb[3],
                            V_g.ne[1], V_g.ne[2], V_g.ne[3]);
    }

    ggml_sycl_flash_attn_ext(ctx, &dst_g);
    return true;
}
