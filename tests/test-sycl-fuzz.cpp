#include "ggml.h"
#include "ggml-sycl.h"
#include "ggml-backend.h"
#include <cstdio>
#include <vector>
#include <random>

// Fuzzing set_rows with random indices and types
int main() {
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) return 1;

    const int n_ctx = 1024;
    const int d     = 128;
    const int batch = 32;
    printf("Starting fuzzing test (10k iterations)...\n");

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "Failed to initialize ggml context\n");
        ggml_backend_free(backend);
        return 1;
    }

    struct ggml_tensor * kv      = ggml_new_tensor_2d(ctx, GGML_TYPE_TURBO3_0, d, n_ctx);
    struct ggml_tensor * input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, batch);
    struct ggml_tensor * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch);

    struct ggml_cgraph * gf   = ggml_new_graph(ctx);
    struct ggml_tensor * view = ggml_set_rows(ctx, kv, input, indices);
    ggml_build_forward_expand(gf, view);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        fprintf(stderr, "Failed to allocate SYCL backend buffer\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 1;
    }

    std::vector<float> input_data(d * batch);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = (static_cast<float>(i % 19) - 9.0f) * 0.125f;
    }
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));

    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(0, n_ctx - 1);
    std::vector<int32_t> idx(batch);

    for (int i = 0; i < 10000; i++) {
        if (i % 1000 == 0) printf("  Iteration %d/10000\n", i);
        for (int k = 0; k < batch; k++) idx[k] = dist(rng);
        ggml_backend_tensor_set(indices, idx.data(), 0, idx.size() * sizeof(int32_t));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "Fuzzing test FAILED at iteration %d: %s\n", i, ggml_status_to_string(st));
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
            return 1;
        }
    }
    printf("Fuzzing test PASSED\n");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
