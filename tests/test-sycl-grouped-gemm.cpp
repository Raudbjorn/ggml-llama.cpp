#include "../ggml/src/ggml-sycl/fused-gemm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

struct test_pool final : ggml_sycl_pool {
    sycl::queue queue{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    int remaining = -1;
    bool denied = false;

    void * alloc(size_t size, size_t * actual_size) override {
        if (remaining == 0) {
            denied = true;
            return nullptr;
        }
        if (remaining > 0) {
            --remaining;
        }
        *actual_size = size;
        return sycl::aligned_alloc_shared(64, size, queue);
    }

    void free(void * ptr, size_t) override {
        queue.wait_and_throw();
        sycl::free(ptr, queue);
    }
};

int main() {
    if (sycl::device::get_devices(sycl::info::device_type::gpu).empty()) {
        return 77;
    }
    test_pool pool;
    constexpr int M = 32, K = 256, rows = 4;
    constexpr int blocks = M * K / QK4_NL;
    constexpr size_t stride = blocks * sizeof(block_iq4_nl);
    constexpr auto type = GGML_TYPE_IQ4_NL;
    g_ggml_sycl_dynamic_precision = GGML_SYCL_DYNAMIC_PRECISION_F16;
    g_ggml_sycl_xmx_gather_shapes = (1 << 0) | (1 << 4); // F16 8x16x16 or 8x8x16 only
    if (!pool.queue.get_device().has(sycl::aspect::usm_shared_allocations) ||
        !ggml_sycl_grouped_dequant_gemm_device_supported(type, false, GGML_PREC_F16, 2, 2, 2, M, K, &pool.queue)) {
        std::puts("No compatible F16 grouped XMX image or shared USM");
        return 77;
    }

    ggml_sycl_pool_alloc<block_iq4_nl> weights(pool, 2 * blocks);
    ggml_sycl_pool_alloc<float> src(pool, rows * K), dst(pool, rows * M);
    ggml_sycl_pool_alloc<int32_t> ids(pool, rows);
    GGML_ASSERT(weights.get() && src.get() && dst.get() && ids.get());
    for (int i = 0; i < 2 * blocks; ++i) {
        // IQ4_NL code 8 is +1, so each dot is the row sum times the expert's scale.
        weights.get()[i].d = 1 + i / blocks;
        std::memset(weights.get()[i].qs, 0x88, QK4_NL / 2);
    }
    const float values[] = { 131008.0f, 0.5f, -262016.0f, 65504.0f };
    for (int r = 0; r < rows; ++r) {
        ids.get()[r] = (r + 1) % 2;
        std::fill_n(src.get() + r * K, K, values[r]);
    }

    const int64_t offsets[] = { 0, 2, 4 };
    std::vector<ggml_sycl_grouped_gemm_tile> tiles;
    const ggml_sycl_grouped_gemm_rows input  = { (char *) src.get(), nullptr, 2, K * sizeof(float), 2 * K * sizeof(float) };
    const ggml_sycl_grouped_gemm_rows output = { (char *) dst.get(), nullptr, 2, M * sizeof(float), 2 * M * sizeof(float) };
    const auto run = [&](bool device) {
        if (device) {
            return ggml_sycl_grouped_dequant_gemm_device(type, false, weights.get(), stride, input, GGML_PREC_F16,
                output, ids.get(), 2 * sizeof(int32_t), 2, 2, 2, M, K, pool, &pool.queue);
        }
        return ggml_sycl_grouped_dequant_gemm(type, false, weights.get(), stride, src.get(), GGML_PREC_F16,
            dst.get(), offsets, 2, M, K, rows, tiles, pool, &pool.queue);
    };

    pool.remaining = 0;
    GGML_ASSERT(!ggml_sycl_fused_dequant_gemm(type, false, weights.get(), src.get(), GGML_TYPE_F32, GGML_PREC_F16,
                                             dst.get(), M, rows, K, M, pool, &pool.queue));
    GGML_ASSERT(pool.denied);
    for (bool device : { false, true }) {
        // Fail each allocation in turn, including the final row scales.
        for (int n = 0; n < (device ? 5 : 3); ++n) {
            pool.remaining = n;
            pool.denied = false;
            GGML_ASSERT(!run(device) && pool.denied);
        }
        pool.remaining = -1;
        for (int esimd : { 0, 1 }) {
            g_ggml_sycl_mmid_esimd = esimd;
            std::fill_n(dst.get(), rows * M, 0.0f);
            GGML_ASSERT(run(device)); // a library fallback cannot pass this test
            pool.queue.wait_and_throw();
            for (int r = 0; r < rows; ++r) {
                const int expert = device ? ids.get()[r] : r / 2;
                const float expected = K * values[r] * (expert + 1);
                for (int m = 0; m < M; ++m) {
                    GGML_ASSERT(dst.get()[r * M + m] == expected);
                }
            }
            std::printf("IQ4_NL F16 grouped GEMM passed (device schedule=%d, ESIMD allowed=%d)\n", device, esimd);
        }
    }
}
