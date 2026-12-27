#include "reorder.hpp"

#include "layout.hpp"
#include "memtrace.hpp"
#include "mmvq.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif

bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

// Helper functions to unify device memory allocation for both async and sync paths
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        // async_malloc throws on out-of-memory; return nullptr like the sync path so callers can fall back.
        void * ptr = nullptr;
        try {
            ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: async_malloc of %zu bytes failed: %s\n", __func__, size, e.what());
            ggml_sycl_memtrace_fail(GGML_SYCL_MEM_ASYNC, size);
            return nullptr;
        }
        ggml_sycl_memtrace_add(GGML_SYCL_MEM_ASYNC, ptr, size);
        return ptr;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    return ggml_sycl_malloc_device(size, *stream);
}

static inline void sycl_ext_free(dpct::queue_ptr stream, void * ptr) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        ggml_sycl_memtrace_del(ptr);
        syclex::async_free(*stream, ptr);
        return;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    ggml_sycl_free_device(ptr, *stream);
}

// RAII wrapper for temporary reorder buffers with optional host memory fallback.
// When device allocation fails and GGML_SYCL_HOST_MEM_FALLBACK is enabled,
// falls back to host memory so the reorder kernel can still run (over PCIe).
// Device access to host memory requires Linux kernel 6.8+ (Ubuntu 26.04+).
struct sycl_reorder_temp_buffer {
    void *          ptr  = nullptr;
    dpct::queue_ptr stream;

    sycl_reorder_temp_buffer(dpct::queue_ptr stream, size_t size) : stream(stream) {
        ptr = sycl_ext_malloc_device(stream, size);
#ifdef GGML_SYCL_HOST_MEM_FALLBACK
        if (!ptr) {
            ptr = sycl::malloc_host(size, *stream);
            if (ptr) {
                host_fallback = true;
                GGML_LOG_WARN("%s: device alloc of %zu bytes failed, using host memory fallback\n", __func__, size);
            }
        }
#endif
    }

    ~sycl_reorder_temp_buffer() {
        if (!ptr) {
            return;
        }
        if (host_fallback) {
            sycl::free(ptr, *stream);
        } else {
            sycl_ext_free(stream, ptr);
        }
    }

    explicit operator bool() const { return ptr != nullptr; }

    bool is_host_fallback() const { return host_fallback; }

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

// Reorder a 2D tensor of quantized blocks in place into [head of every block][tail of every block] without a
// full-size temporary copy. The head is the contiguous `head_bytes` at `head_offset` inside each block. Heads only
// move towards the front, so they are packed in chunks that never overwrite unread blocks. The tail overlaps
// blocks that are not packed yet, so `write_tail(x, ib, tail, nblocks)` first writes every block's remaining fields
// (in their final layout, relative to the start of the tail) into a side buffer that is copied to the end afterwards.
template <typename block_t, typename tail_fn_t>
static bool reorder_qw_planar(const char * name, uint8_t * data_device, size_t size, size_t head_offset,
                              size_t head_bytes, tail_fn_t write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));

    const int64_t nblocks    = size / sizeof(block_t);
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / sizeof(block_t)));
    sycl_reorder_temp_buffer tmp(stream, chunk_blocks * sizeof(block_t));
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_blocks * sizeof(block_t));
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event event = stream->parallel_for(nblocks, [=](auto i) {
        const int64_t ib = i;
        write_tail(((const block_t *) data_device)[ib], ib, tail_buf, nblocks);
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);

        event = stream->memcpy(tmp_buf, data_device + b0 * sizeof(block_t),
                               n_chunk * sizeof(block_t));
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait();
        }

        uint8_t * head_ptr = data_device + b0 * head_bytes;
        event = stream->parallel_for(n_chunk, [=](auto i) {
            const int64_t   ib  = i;
            const uint8_t * src = tmp_buf + ib * sizeof(block_t) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                head_ptr[ib * head_bytes + j] = src[j];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }

    event = stream->memcpy(data_device + head_bytes * nblocks, tail_buf, tail_bytes);
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait();
    }
    return true;
}

// Reorder each expert slice into a self-contained SoA layout, a few experts at a time through a
// bounded temporary buffer (a whole-tensor temporary for large MoE models can exceed available VRAM).
template <typename block_t, typename reorder_fn_t>
static bool reorder_qw_moe_chunked(const char * name, uint8_t * data_device, size_t expert_bytes, int64_t n_expert,
                                   reorder_fn_t reorder_block, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_t) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_t));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t *   tmp_buf  = static_cast<uint8_t *>(tmp.ptr);
    sycl::event reorder_event;
    bool        launched = false;

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes);
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int       gb   = gb_;
            const int       e    = gb / blocks_per_expert;
            const int       ib   = gb % blocks_per_expert;
            const block_t * x    = (const block_t *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *       base = chunk + (size_t) e * expert_bytes;
            reorder_block(x[ib], base, ib, blocks_per_expert);
        });
        launched = true;
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    if (launched && tmp.is_host_fallback()) {
        reorder_event.wait_and_throw();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const size_t ncols, const size_t nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ncols * nrows / 2 == size / sizeof(block_q4_0) * (QK4_0 / 2));
    return reorder_qw_planar<block_q4_0>(__func__, data_device, size, offsetof(block_q4_0, qs), QK4_0 / 2,
        [](const block_q4_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q8_0(uint8_t * data_device, const size_t ncols, const size_t nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ncols * nrows == size / sizeof(block_q8_0) * QK8_0);
    return reorder_qw_planar<block_q8_0>(__func__, data_device, size, offsetof(block_q8_0, qs), QK8_0,
        [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q4_K>(__func__, data_device, size, offsetof(block_q4_K, qs), QK_K / 2,
        [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

static inline void q4k_unpack_scale_min_reorder(int j, const uint8_t * scales, uint8_t & sc, uint8_t & mn) {
    if (j < 4) {
        sc = scales[j] & 63;
        mn = scales[j + 4] & 63;
    } else {
        sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        mn = (scales[j + 4] >> 4)  | ((scales[j]     >> 6) << 4);
    }
}

// Detect whether every block_q4_K in a 2D tensor has uniform scale and min across all 8 sub-blocks
// (group-256 Q4_K). If so, repack in place into [u4: nblocks*128][sc_f16: nblocks*2][mn_f16: nblocks*2]
// (132 B/block <= 144 B/block, zero extra VRAM) for zero-unpack oneDNN u4 GEMM and compact ESIMD decode.
static bool reorder_qw_q4_k_g256_u4(const ggml_tensor * src0, dpct::queue_ptr stream) {
    static const bool enabled = ggml_sycl_get_env("GGML_SYCL_Q4K_G256_U4", 1) != 0;
    if (!enabled || !src0 || src0->type != GGML_TYPE_Q4_K ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) ||
        (src0->ne[0] % QK_K) != 0 || ((uintptr_t) src0->data % 16) != 0) {
        return false;
    }
    if ((size_t) src0->ne[0] * (size_t) src0->ne[1] > (size_t) 256 * 1024 * 1024) {
        return false;
    }

    const size_t  size    = ggml_nbytes(src0);
    const int64_t nblocks = (int64_t) (size / sizeof(block_q4_K));
    if (nblocks <= 0 || size != (size_t) nblocks * sizeof(block_q4_K)) {
        return false;
    }

    uint8_t *          data_device = static_cast<uint8_t *>(src0->data);
    const block_q4_K * src_blk     = reinterpret_cast<const block_q4_K *>(data_device);

    sycl_reorder_temp_buffer flag_tmp(stream, sizeof(uint32_t));
    if (!flag_tmp) {
        return false;
    }
    uint32_t * flag_dev = static_cast<uint32_t *>(flag_tmp.ptr);
    stream->memset(flag_dev, 0, sizeof(uint32_t));
    stream->parallel_for(sycl::range<1>((size_t) nblocks), [=](sycl::id<1> idx) {
        const block_q4_K & b = src_blk[idx[0]];
        uint8_t sc0, mn0;
        q4k_unpack_scale_min_reorder(0, b.scales, sc0, mn0);
        bool ok = true;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            uint8_t sc, mn;
            q4k_unpack_scale_min_reorder(j, b.scales, sc, mn);
            if (sc != sc0 || mn != mn0) {
                ok = false;
            }
        }
        const float fs = (float) b.dm.x() * (float) sc0;
        const float fm = (float) b.dm.y() * (float) mn0;
        if (!ok || !sycl::isfinite(fs) || !sycl::isfinite(fm)) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*flag_dev).store(1u);
        }
    });
    uint32_t non_uniform = 1;
    stream->memcpy(&non_uniform, flag_dev, sizeof(uint32_t)).wait();
    if (non_uniform != 0) {
        return false;
    }

    const size_t tail_bytes = (size_t) nblocks * 2 * sizeof(float);
    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        return false;
    }
    float * sc_tail = static_cast<float *>(tail_tmp.ptr);
    float * mn_tail = sc_tail + nblocks;

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, (int64_t) (max_chunk_bytes / sizeof(block_q4_K))));
    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_blocks * sizeof(block_q4_K));
    if (!tmp) {
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event ev = stream->parallel_for(sycl::range<1>((size_t) nblocks), [=](sycl::id<1> idx) {
        const size_t       ib = idx[0];
        const block_q4_K & b  = src_blk[ib];
        uint8_t sc0, mn0;
        q4k_unpack_scale_min_reorder(0, b.scales, sc0, mn0);
        sc_tail[ib] = (float) b.dm.x() * (float) sc0;
        mn_tail[ib] = (float) b.dm.y() * (float) mn0;
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        ev.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);
        ev = stream->memcpy(tmp_buf, data_device + (size_t) b0 * sizeof(block_q4_K),
                            (size_t) n_chunk * sizeof(block_q4_K));
        if (!g_ggml_sycl_use_async_mem_op) {
            ev.wait();
        }
        const block_q4_K * chunk_blk = reinterpret_cast<const block_q4_K *>(tmp_buf);
        uint32_t *         dst_u4_32 = reinterpret_cast<uint32_t *>(data_device + (size_t) b0 * (QK_K / 2));
        ev = stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_chunk * 16), sycl::range<1>(16)),
            [=](sycl::nd_item<1> it) {
                const size_t    blk  = it.get_group(0);
                const int       tid  = (int) it.get_local_id(0);
                const int       pair = tid >> 2;
                const int       lane = tid & 3;
                const uint8_t * qs   = chunk_blk[blk].qs + pair * 32 + lane * 8;
                uint32_t lo = 0;
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = qs[i];
                    lo |= (v & 0xFu) << (4 * i);
                    hi |= (v >> 4)   << (4 * i);
                }
                uint32_t * out = dst_u4_32 + blk * 32 + pair * 8;
                out[lane]     = lo;
                out[lane + 4] = hi;
            });
        if (!g_ggml_sycl_use_async_mem_op) {
            ev.wait_and_throw();
        }
    }

    ev = stream->memcpy(data_device + (size_t) nblocks * (QK_K / 2), tail_tmp.ptr, tail_bytes);
    if (!g_ggml_sycl_use_async_mem_op) {
        ev.wait();
    }
    return true;
}

static bool reorder_qw_q8_0_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_moe_chunked<block_q8_0>(__func__, data_device, expert_bytes, n_expert,
        [](const block_q8_0 & x, uint8_t * base, int ib, int blocks_per_expert) {
            auto * qs_ptr = base;
            auto * d_ptr  = (sycl::half *) (qs_ptr + (size_t) blocks_per_expert * QK8_0);
            for (int j = 0; j < QK8_0; ++j) {
                *((int8_t *) qs_ptr + ib * QK8_0 + j) = x.qs[j];
            }
            d_ptr[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_moe_chunked<block_q4_K>(__func__, data_device, expert_bytes, n_expert,
        [](const block_q4_K & x, uint8_t * base, int ib, int blocks_per_expert) {
            auto * qs_ptr     = base;
            auto * scales_ptr = qs_ptr + QK_K / 2 * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);
            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x.qs[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            dm_ptr[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q5_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_moe_chunked<block_q5_K>(__func__, data_device, expert_bytes, n_expert,
        [](const block_q5_K & x, uint8_t * base, int ib, int blocks_per_expert) {
            auto * qs_ptr     = base;
            auto * qh_ptr     = qs_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 8) * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);
            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x.qs[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                qh_ptr[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            dm_ptr[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q6_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_moe_chunked<block_q6_K>(__func__, data_device, expert_bytes, n_expert,
        [](const block_q6_K & x, uint8_t * base, int ib, int blocks_per_expert) {
            auto * ql_ptr     = base;
            auto * qh_ptr     = ql_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 4) * blocks_per_expert;
            auto * d_ptr      = (sycl::half *) (scales_ptr + (QK_K / 16) * blocks_per_expert);
            for (int j = 0; j < QK_K / 2; ++j) {
                ql_ptr[ib * (QK_K / 2) + j] = x.ql[j];
            }
            for (int j = 0; j < QK_K / 4; ++j) {
                qh_ptr[ib * (QK_K / 4) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x.scales[j];
            }
            d_ptr[ib] = x.d;
        }, stream);
}

static bool reorder_qw_mxfp4_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_moe_chunked<block_mxfp4>(__func__, data_device, expert_bytes, n_expert,
        [](const block_mxfp4 & x, uint8_t * base, int ib, int blocks_per_expert) {
            uint8_t * qs_ptr = base;
            uint8_t * e_ptr  = qs_ptr + (QK_MXFP4 / 2) * (size_t) blocks_per_expert;
            for (int j = 0; j < QK_MXFP4 / 2; ++j) {
                qs_ptr[(size_t) ib * (QK_MXFP4 / 2) + j] = x.qs[j];
            }
            e_ptr[ib] = x.e;
        }, stream);
}

static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q2_K>(__func__, data_device, size, offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q3_K>(__func__, data_device, size, offsetof(block_q3_K, qs), QK_K / 4,
        [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * hmask  = tail;
            uint8_t * scales = hmask + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                hmask[ib * (QK_K / 8) + j] = x.hmask[j];
            }
            for (int j = 0; j < 12; ++j) {
                scales[ib * 12 + j] = x.scales[j];
            }
            ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q5_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q5_K>(__func__, data_device, size, offsetof(block_q5_K, qs), QK_K / 2,
        [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                qh[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q6_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q6_K>(__func__, data_device, size, offsetof(block_q6_K, ql), QK_K / 2,
        [](const block_q6_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 4) * nblocks;
            for (int j = 0; j < QK_K / 4; ++j) {
                qh[ib * (QK_K / 4) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half *) (scales + (QK_K / 16) * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_iq3_s(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_s>(__func__, data_device, size, offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

static bool reorder_qw_iq3_xxs(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_xxs>(__func__, data_device, size, offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

// IQ4_NL / IQ4_XS: the qs go to the front, everything before them (d, plus the IQ4_XS scales) is the block's
// record in the tail
template <typename block_t>
static bool reorder_qw_iq4(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    constexpr size_t record_size = offsetof(block_t, qs);
    return reorder_qw_planar<block_t>(__func__, data_device, size, record_size, sizeof(block_t) - record_size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t) {
            const uint8_t * record = reinterpret_cast<const uint8_t *>(&x);
            for (size_t j = 0; j < record_size; ++j) {
                tail[ib * record_size + j] = record[j];
            }
        }, stream);
}

// Reorder a slice into the streams of its layout table (ggml_sycl_layout): the first field, which has a stream of
// its own, is the planar head, the other fields the tail.
template <typename block_t> static bool reorder_qw_layout(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    return reorder_qw_planar<block_t>(
        __func__, data_device, size, L::seg[0].aos, L::seg[0].size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(&x);
            for (int f = 1; f < L::N; ++f) {
                uint8_t * dst = tail + ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * L::seg[0].size;
                for (int j = 0; j < L::seg[f].size; ++j) {
                    dst[j] = b[L::seg[f].aos + j];
                }
            }
        },
        stream);
}

// Reorder each expert slice on its own with the type's dense reorder: its layout is the one the dense
// kernels, the MoE mat-vec and the grouped GEMM (ggml_sycl_layout) read.
template <typename F>
static bool reorder_qw_each_expert(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, F && reorder) {
    for (int64_t e = 0; e < n_expert; ++e) {
        if (!reorder(data_device + e * expert_bytes, expert_bytes)) {
            // experts before e are reordered and cannot be read as plain blocks
            if (e > 0) {
                GGML_ABORT("%s: reorder failed after %lld of %lld experts", __func__, (long long) e, (long long) n_expert);
            }
            return false;
        }
    }
    return true;
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t *    data_device = (uint8_t *) src0->data;
    const size_t ncols       = src0->ne[0];
    const size_t nrows       = ggml_nrows(src0);
    const size_t size        = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                return reorder_qw_q8_0_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q2_K:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_q2_k(x, n, 0, stream); });
            case GGML_TYPE_Q3_K:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_q3_k(x, n, 0, stream); });
            case GGML_TYPE_IQ3_XXS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_iq3_xxs(x, n, stream); });
            case GGML_TYPE_IQ3_S:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_iq3_s(x, n, stream); });
            case GGML_TYPE_IQ2_XXS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xxs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_XS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_S:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_s>(x, n, stream);
                });
            case GGML_TYPE_IQ4_XS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_iq4<block_iq4_xs>(x, n, stream);
                });
            case GGML_TYPE_Q4_K:
                return reorder_qw_q4_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q5_K:
                return reorder_qw_q5_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q6_K:
                return reorder_qw_q6_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_MXFP4:
                return reorder_qw_mxfp4_moe(data_device, src0->nb[2], src0->ne[2], stream);
            default:
                return false;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            return reorder_qw_q4_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q8_0:
            return reorder_qw_q8_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q2_K:
            return reorder_qw_q2_k(data_device, size, 0, stream);
        case GGML_TYPE_Q3_K:
            return reorder_qw_q3_k(data_device, size, 0, stream);
        case GGML_TYPE_Q4_K:
            return reorder_qw_q4_k(data_device, size, 0, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k(data_device, size, 0, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k(data_device, size, 0, stream);
        case GGML_TYPE_IQ3_XXS:
            return reorder_qw_iq3_xxs(data_device, size, stream);
        case GGML_TYPE_IQ3_S:
            return reorder_qw_iq3_s(data_device, size, stream);
        case GGML_TYPE_IQ4_NL:
            return reorder_qw_iq4<block_iq4_nl>(data_device, size, stream);
        case GGML_TYPE_IQ4_XS:
            return reorder_qw_iq4<block_iq4_xs>(data_device, size, stream);
        default:
            return false;
    }
}

bool should_reorder_tensor(ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    return g_ggml_sycl_enable_optimize && //allow optimize, controlled by $GGML_SYCL_ENABLE_OPT
           ctx.opt_feature.reorder &&      //allow this device due to good perf, skip the devices with bad perf.
           dst->op == GGML_OP_MUL_MAT &&   //limit to some supported cases of Q4_0, to do for more cases.
           // ne[1] <= 8 so multi-column decode (spec / MTP verify) also bootstraps the reorder;
           // all reorderable types have a _switch_ncols kernel.
           dst->src[1]->ne[1] <= 8 && dst->src[1]->ne[2] == 1 && dst->src[1]->ne[3] == 1;
}

void opt_for_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0, const ggml_tensor * /* src1 */,
                     ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (extra && extra->optimized_feature.reorder_corrupted) {
        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                              "SYCL weight tensor corrupted by interrupted in-place reorder; model reload required");
    }
    if (!should_reorder_tensor(*ctx, dst)) {
        return;
    }

    if (!extra || extra->optimized_feature.reorder || extra->optimized_feature.q4k_g256_u4) {
        return;  // Skip permutations and already reordered tensors
    }

    switch (mm_algorithm) {
        case mul_mat_algo::DMMV:
            if (!ggml_sycl_supports_reorder_dmmv(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MMVQ:
            if (!ggml_sycl_supports_reorder_mmvq(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MUL_MAT_SYCL:
            if (!ggml_sycl_supports_reorder_mul_mat_sycl(src0->type)) {
                return;
            }
            break;
    }

    try {
        if (src0->type == GGML_TYPE_Q4_K && reorder_qw_q4_k_g256_u4(src0, ctx->stream())) {
            extra->optimized_feature.q4k_g256_u4 = true;
            return;
        }
        if (reorder_qw(src0, ctx->stream())) {
            extra->optimized_feature.reorder = true;  // Used to decode/dequan in next steps and avoid re-reordering
        }
    } catch (...) {
        extra->optimized_feature.reorder           = false;
        extra->optimized_feature.q4k_g256_u4       = false;
        extra->optimized_feature.reorder_corrupted = true;
        GGML_LOG_ERROR("%s: in-place reorder failed for tensor '%s'; invalidating weights until reloaded\n",
                       __func__, src0->name);
        throw;
    }
}

void opt_for_reorder_prefill(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    static const bool enabled = ggml_sycl_get_env("GGML_SYCL_PREFILL_REORDER", 1) != 0;
    if (!enabled || !ctx || ctx->graph_recording || !g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder || !src0) {
        return;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (extra && extra->optimized_feature.reorder_corrupted) {
        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                              "SYCL weight tensor corrupted by interrupted in-place reorder; model reload required");
    }
    if (!extra || extra->optimized_feature.reorder || extra->optimized_feature.q4k_g256_u4) {
        return;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0)) {
        return;
    }
    // Skip huge vocab/lm_head matrices (>256M elements) to avoid peak reorder scratch on 16 GiB GPUs.
    if ((size_t) src0->ne[0] * (size_t) src0->ne[1] > (size_t) 256 * 1024 * 1024) {
        return;
    }
    if (src0->type == GGML_TYPE_Q8_0 && ggml_sycl_tensor_is_kv_q8_quants_first(src0)) {
        return;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            break;
        default:
            return;
    }
    try {
        if (src0->type == GGML_TYPE_Q4_K && reorder_qw_q4_k_g256_u4(src0, ctx->stream())) {
            extra->optimized_feature.q4k_g256_u4 = true;
            return;
        }
        if (reorder_qw(src0, ctx->stream())) {
            extra->optimized_feature.reorder = true;
        }
    } catch (...) {
        extra->optimized_feature.reorder           = false;
        extra->optimized_feature.q4k_g256_u4       = false;
        extra->optimized_feature.reorder_corrupted = true;
        GGML_LOG_ERROR("%s: in-place prefill reorder failed for tensor '%s'; invalidating weights until reloaded\n",
                       __func__, src0->name);
        throw;
    }
}

void opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (extra && extra->optimized_feature.reorder_corrupted) {
        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                              "SYCL weight tensor corrupted by interrupted in-place reorder; model reload required");
    }
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder) {
        return;
    }
    // Only the formats whose grouped GEMM gains from the reorder are reordered for MoE. Q4_0, Q4_1, Q5_0,
    // Q5_1, NVFP4 and IQ1_M lose 3-37% in the ESIMD grouped GEMM with it, and Q1_0, Q2_0, IQ1_S and IQ4_NL
    // gain nothing there; a weight has one layout for all its kernels.
    switch (src0->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            break;
        default:
            return;
    }
    // The MoE mat-vec has no fallback for a reordered type it cannot read.
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type)) {
        return;
    }
    // The MXFP4 reorder kernels use 8-byte vector loads, so every expert slice must stay aligned.
    if (src0->type == GGML_TYPE_MXFP4 && (src0->nb[2] % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    // The grouped GEMM loads reordered Q3_K qs and hmask as 16-byte vectors.
    if (src0->type == GGML_TYPE_Q3_K && ((src0->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    // The reordered IQ2_XXS mat-vec and dequantizer load each sub-block's sign/scale word as 4 bytes; a slice
    // of an odd number of 66-byte blocks would put every other expert at 2 mod 4.
    if (src0->type == GGML_TYPE_IQ2_XXS && (src0->nb[2] % 4 != 0 || (uintptr_t) src0->data % 4 != 0)) {
        return;
    }
    if (!extra || extra->optimized_feature.reorder) {
        return;
    }
    try {
        if (reorder_qw(src0, ctx->stream())) {
            extra->optimized_feature.reorder = true;
        }
    } catch (...) {
        extra->optimized_feature.reorder           = false;
        extra->optimized_feature.reorder_corrupted = true;
        GGML_LOG_ERROR("%s: in-place reorder failed for MoE tensor '%s'; invalidating weights until reloaded\n",
                       __func__, src0->name);
        throw;
    }
}
