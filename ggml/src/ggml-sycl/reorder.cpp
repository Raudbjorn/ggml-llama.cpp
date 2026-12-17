#include "reorder.hpp"
#include "mem.hpp"

#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif

// Helper functions to unify device memory allocation for both async and sync paths.
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        void * ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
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

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

template <typename KernelFn>
static bool run_reorder_with_temp_buffer(uint8_t * data_device, size_t total_bytes, dpct::queue_ptr stream,
                                         const char * caller, KernelFn && launch_fn) {
    sycl_reorder_temp_buffer tmp(stream, total_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n",
                      caller, total_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event copy_event;
    SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, data_device, total_bytes)));
    if (!g_ggml_sycl_use_async_mem_op) {
        copy_event.wait();
    }

    sycl::event reorder_event = launch_fn(tmp_buf);
    if (!g_ggml_sycl_use_async_mem_op) {
        reorder_event.wait_and_throw();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_q4_0) == 0);
    GGML_ASSERT(offset % sizeof(block_q4_0) == 0);

    return run_reorder_with_temp_buffer(data_device, size, stream, __func__, [&](uint8_t * tmp_buf) {
        int  offset_blks = offset / sizeof(block_q4_0);
        auto qs_ptr      = data_device + offset_blks * QK4_0 / 2;
        auto d_ptr       = (sycl::half *) (qs_ptr + ncols * nrows / 2) + offset_blks;

        return stream->parallel_for(
            size / sizeof(block_q4_0),
            [=](auto i) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const block_q4_0 * x  = (const block_q4_0 *) tmp_buf;
                const int          ib = i;

                for (int j = 0; j < QK4_0 / 2; j++) {
                    *(qs_ptr + ib * QK4_0 / 2 + j) = x[ib].qs[j];
                }
                *(d_ptr + ib) = x[ib].d;
            });
    });
}

static bool reorder_qw_q8_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_q8_0) == 0);
    GGML_ASSERT(offset % sizeof(block_q8_0) == 0);

    return run_reorder_with_temp_buffer(data_device, size, stream, __func__, [&](uint8_t * tmp_buf) {
        int  offset_blks = offset / sizeof(block_q8_0);
        auto qs_ptr      = data_device + offset_blks * QK8_0;
        auto d_ptr       = (sycl::half *) (qs_ptr + ncols * nrows) + offset_blks;

        return stream->parallel_for(
            size / sizeof(block_q8_0),
            [=](auto i) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const block_q8_0 * x  = (const block_q8_0 *) tmp_buf;
                const int          ib = i;

                for (int j = 0; j < QK8_0; j++) {
                    *((int8_t *) qs_ptr + ib * QK8_0 + j) = x[ib].qs[j];
                }
                *(d_ptr + ib) = x[ib].d;
            });
    });
}

static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_q2_K) == 0);
    GGML_ASSERT(offset % sizeof(block_q2_K) == 0);

    const int nblocks = size / sizeof(block_q2_K);

    return run_reorder_with_temp_buffer(data_device, size, stream, __func__, [&](uint8_t * tmp_buf) {
        auto *        qs_ptr     = data_device;
        auto *        scales_ptr = qs_ptr + (QK_K / 4) * nblocks;
        sycl::half2 * dm_ptr     = (sycl::half2 *) (scales_ptr + (QK_K / 16) * nblocks);

        return stream->parallel_for(nblocks, [=](auto i) {
            const block_q2_K * x  = (const block_q2_K *) tmp_buf;
            const int          ib = i;

            for (int j = 0; j < QK_K / 4; ++j) {
                qs_ptr[ib * (QK_K / 4) + j] = x[ib].qs[j];
            }

            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x[ib].scales[j];
            }

            dm_ptr[ib] = x[ib].dm;
        });
    });
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_q3_K) == 0);
    GGML_ASSERT(offset % sizeof(block_q3_K) == 0);

    const int nblocks = size / sizeof(block_q3_K);

    return run_reorder_with_temp_buffer(data_device, size, stream, __func__, [&](uint8_t * tmp_buf) {
        auto *       qs_ptr     = data_device;
        auto *       hmask_ptr  = qs_ptr + (QK_K / 4) * nblocks;
        auto *       scales_ptr = hmask_ptr + (QK_K / 8) * nblocks;
        sycl::half * d_ptr      = (sycl::half *) (scales_ptr + 12 * nblocks);

        return stream->parallel_for(nblocks, [=](auto i) {
            const block_q3_K * x  = (const block_q3_K *) tmp_buf;
            const int          ib = i;

            for (int j = 0; j < QK_K / 4; ++j) {
                qs_ptr[ib * (QK_K / 4) + j] = x[ib].qs[j];
            }

            for (int j = 0; j < QK_K / 8; ++j) {
                hmask_ptr[ib * (QK_K / 8) + j] = x[ib].hmask[j];
            }

            for (int j = 0; j < 12; ++j) {
                scales_ptr[ib * 12 + j] = x[ib].scales[j];
            }

            d_ptr[ib] = x[ib].d;
        });
    });
}

// Reorder each Q4_K slice (n_slices=1 for dense matrices, n_expert for MoE) into [qs][scales][dm].
static bool reorder_qw_q4_k_slices(uint8_t * data_device, size_t slice_bytes, int64_t n_slices, dpct::queue_ptr stream) {
    GGML_ASSERT(slice_bytes % sizeof(block_q4_K) == 0);
    const int    blocks_per_slice = (int) (slice_bytes / sizeof(block_q4_K));
    const size_t total_bytes      = slice_bytes * (size_t) n_slices;

    return run_reorder_with_temp_buffer(data_device, total_bytes, stream, __func__, [&](uint8_t * tmp_buf) {
        const int total_blocks = blocks_per_slice * (int) n_slices;
        return stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_slice;
            const int          ib   = gb % blocks_per_slice;
            const block_q4_K * x    = (const block_q4_K *) (tmp_buf + (size_t) e * slice_bytes);
            uint8_t *          base = data_device + (size_t) e * slice_bytes;

            auto * qs_ptr     = base;
            auto * scales_ptr = qs_ptr + QK_K / 2 * blocks_per_slice;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_slice);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
    });
}

// Reorder each Q5_K slice into [qs][qh][scales][dm].
static bool reorder_qw_q5_k_slices(uint8_t * data_device, size_t slice_bytes, int64_t n_slices, dpct::queue_ptr stream) {
    GGML_ASSERT(slice_bytes % sizeof(block_q5_K) == 0);
    const int    blocks_per_slice = (int) (slice_bytes / sizeof(block_q5_K));
    const size_t total_bytes      = slice_bytes * (size_t) n_slices;

    return run_reorder_with_temp_buffer(data_device, total_bytes, stream, __func__, [&](uint8_t * tmp_buf) {
        const int total_blocks = blocks_per_slice * (int) n_slices;
        return stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_slice;
            const int          ib   = gb % blocks_per_slice;
            const block_q5_K * x    = (const block_q5_K *) (tmp_buf + (size_t) e * slice_bytes);
            uint8_t *          base = data_device + (size_t) e * slice_bytes;

            auto * qs_ptr     = base;
            auto * qh_ptr     = qs_ptr + (QK_K / 2) * blocks_per_slice;
            auto * scales_ptr = qh_ptr + (QK_K / 8) * blocks_per_slice;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_slice);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                qh_ptr[ib * (QK_K / 8) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
    });
}

// Reorder each Q6_K slice into [ql][qh][scales][d].
static bool reorder_qw_q6_k_slices(uint8_t * data_device, size_t slice_bytes, int64_t n_slices, dpct::queue_ptr stream) {
    GGML_ASSERT(slice_bytes % sizeof(block_q6_K) == 0);
    const int    blocks_per_slice = (int) (slice_bytes / sizeof(block_q6_K));
    const size_t total_bytes      = slice_bytes * (size_t) n_slices;

    return run_reorder_with_temp_buffer(data_device, total_bytes, stream, __func__, [&](uint8_t * tmp_buf) {
        const int total_blocks = blocks_per_slice * (int) n_slices;
        return stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_slice;
            const int          ib   = gb % blocks_per_slice;
            const block_q6_K * x    = (const block_q6_K *) (tmp_buf + (size_t) e * slice_bytes);
            uint8_t *          base = data_device + (size_t) e * slice_bytes;

            auto * ql_ptr     = base;
            auto * qh_ptr     = ql_ptr + (QK_K / 2) * blocks_per_slice;
            auto * scales_ptr = qh_ptr + (QK_K / 4) * blocks_per_slice;
            auto * d_ptr      = (sycl::half *) (scales_ptr + (QK_K / 16) * blocks_per_slice);

            for (int j = 0; j < QK_K / 2; ++j) {
                ql_ptr[ib * (QK_K / 2) + j] = x[ib].ql[j];
            }
            for (int j = 0; j < QK_K / 4; ++j) {
                qh_ptr[ib * (QK_K / 4) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x[ib].scales[j];
            }
            d_ptr[ib] = x[ib].d;
        });
    });
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t * data_device = (uint8_t *) src0->data;
    size_t ncols = src0->ne[0];
    size_t nrows = src0->ne[1];
    size_t size  = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        switch (src0->type) {
            case GGML_TYPE_Q4_K:
                return reorder_qw_q4_k_slices(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q5_K:
                return reorder_qw_q5_k_slices(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q6_K:
                return reorder_qw_q6_k_slices(data_device, src0->nb[2], src0->ne[2], stream);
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
            return reorder_qw_q4_k_slices(data_device, size, 1, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k_slices(data_device, size, 1, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k_slices(data_device, size, 1, stream);
        default:
            return false;
    }
}

bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#if defined(__INTEL_LLVM_COMPILER)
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
    if (!should_reorder_tensor(*ctx, dst)) {
        return;
    }

    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder) {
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

    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;  // Used to decode/dequan in next steps and avoid re-reordering
    }
}

void opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder) {
        return;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder) {
        return;
    }
    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;
    }
}
