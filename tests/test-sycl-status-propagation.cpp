#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include "../ggml/src/ggml-sycl/ggml-sycl-test.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {

struct test_resources {
    ggml_backend_t        backend = nullptr;
    ggml_context *        context = nullptr;
    ggml_backend_buffer_t buffer  = nullptr;

    ~test_resources() {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (context != nullptr) {
            ggml_free(context);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
};

static bool expect_status(const char * step, ggml_status actual, ggml_status expected) {
    if (actual == expected) {
        return true;
    }

    std::fprintf(stderr, "%s: expected %s, got %s\n",
                 step, ggml_status_to_string(expected), ggml_status_to_string(actual));
    return false;
}

static bool expect_cause(const char * step, ggml_backend_sycl_failure_cause actual, ggml_backend_sycl_failure_cause expected) {
    if (actual == expected) {
        return true;
    }

    std::fprintf(stderr, "%s: expected cause %d, got %d\n",
                 step, (int) expected, (int) actual);
    return false;
}

static void set_env_var(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

} // namespace

int main() {
    test_resources resources;
    resources.backend = ggml_backend_sycl_init(0);
    if (resources.backend == nullptr) {
        std::fprintf(stderr, "failed to initialize SYCL backend 0\n");
        return 1;
    }

    ggml_init_params params = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    resources.context = ggml_init(params);
    if (resources.context == nullptr) {
        std::fprintf(stderr, "failed to initialize ggml context\n");
        return 1;
    }

    ggml_tensor * input  = ggml_new_tensor_1d(resources.context, GGML_TYPE_F32, 4);
    ggml_tensor * output = ggml_add(resources.context, input, input);
    ggml_cgraph * graph  = ggml_new_graph(resources.context);
    ggml_build_forward_expand(graph, output);

    resources.buffer = ggml_backend_alloc_ctx_tensors(resources.context, resources.backend);
    if (resources.buffer == nullptr) {
        std::fprintf(stderr, "failed to allocate SYCL tensor buffer\n");
        return 1;
    }

    const std::array<float, 4> input_data = { 1.0f, -2.0f, 3.0f, -4.0f };
    ggml_backend_tensor_set(input, input_data.data(), 0, sizeof(input_data));

    if (!expect_status("initial graph compute",
                       ggml_backend_graph_compute(resources.backend, graph),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }

    if (!ggml_backend_sycl_test_inject_sync_failure_once(resources.backend)) {
        std::fprintf(stderr, "failed to arm one-shot SYCL synchronization failure\n");
        return 1;
    }

    if (!expect_status("injected graph compute",
                       ggml_backend_graph_compute(resources.backend, graph),
                       GGML_STATUS_FAILED)) {
        return 1;
    }

    // The synchronous wrapper consumes the status it reports: nothing stays pending.
    if (!expect_status("status consumed by synchronous wrapper",
                       ggml_backend_sycl_consume_last_status(resources.backend),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }

    if (!expect_status("graph compute after one-shot failure",
                       ggml_backend_graph_compute(resources.backend, graph),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }

    // The scheduler synchronizes a backend between splits without consuming
    // its status. A failure that surfaces there must survive the next graph
    // submission until a consumer sees it.
    if (!ggml_backend_sycl_test_inject_sync_failure_once(resources.backend)) {
        std::fprintf(stderr, "failed to arm one-shot SYCL synchronization failure\n");
        return 1;
    }
    ggml_backend_synchronize(resources.backend);

    if (!expect_status("graph submission after unconsumed sync failure",
                       ggml_backend_graph_compute_async(resources.backend, graph),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }
    ggml_backend_synchronize(resources.backend);

    if (!expect_status("sync failure survives graph submission",
                       ggml_backend_sycl_consume_last_status(resources.backend),
                       GGML_STATUS_FAILED)) {
        return 1;
    }

    if (!expect_status("graph compute after consumed sync failure",
                       ggml_backend_graph_compute(resources.backend, graph),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }

    // Synthetic runtime fault via GGML_SYCL_FAULT_INJECT=1: must return FAILED
    // with cause OTHER without aborting, then recover cleanly once cleared.
    set_env_var("GGML_SYCL_FAULT_INJECT", "1");
    set_env_var("GGML_SYCL_FAULT_INJECT_CAUSE", nullptr);
    if (!expect_status("synthetic runtime fault async submit",
                       ggml_backend_graph_compute_async(resources.backend, graph),
                       GGML_STATUS_FAILED)) {
        set_env_var("GGML_SYCL_FAULT_INJECT", nullptr);
        return 1;
    }
    set_env_var("GGML_SYCL_FAULT_INJECT", nullptr);
    {
        const ggml_backend_sycl_failure f = ggml_backend_sycl_consume_last_failure(resources.backend);
        if (!expect_status("synthetic runtime fault status", f.status, GGML_STATUS_FAILED) ||
            !expect_cause("synthetic runtime fault cause", f.cause, GGML_SYCL_FAILURE_CAUSE_OTHER)) {
            return 1;
        }
    }
    if (!expect_status("recovery after synthetic runtime fault",
                       ggml_backend_graph_compute(resources.backend, graph),
                       GGML_STATUS_SUCCESS)) {
        return 1;
    }

    // Synthetic device_lost fault (Guardrail A): sets per-device lost latch so
    // subsequent ops/sync/teardown short-circuit without hanging, and fresh
    // ggml_backend_sycl_init(0) resets the latch for recovery.
    set_env_var("GGML_SYCL_FAULT_INJECT", "1");
    set_env_var("GGML_SYCL_FAULT_INJECT_CAUSE", "device_lost");
    if (!expect_status("synthetic device_lost fault async submit",
                       ggml_backend_graph_compute_async(resources.backend, graph),
                       GGML_STATUS_FAILED)) {
        set_env_var("GGML_SYCL_FAULT_INJECT", nullptr);
        set_env_var("GGML_SYCL_FAULT_INJECT_CAUSE", nullptr);
        return 1;
    }
    set_env_var("GGML_SYCL_FAULT_INJECT", nullptr);
    set_env_var("GGML_SYCL_FAULT_INJECT_CAUSE", nullptr);
    {
        const ggml_backend_sycl_failure f = ggml_backend_sycl_consume_last_failure(resources.backend);
        if (!expect_status("synthetic device_lost status", f.status, GGML_STATUS_FAILED) ||
            !expect_cause("synthetic device_lost cause", f.cause, GGML_SYCL_FAILURE_CAUSE_DEVICE_LOST)) {
            return 1;
        }
    }
    // While device is marked lost, subsequent compute/sync must fail fast with DEVICE_LOST.
    if (!expect_status("guardrail A fail-fast on lost device",
                       ggml_backend_graph_compute_async(resources.backend, graph),
                       GGML_STATUS_FAILED)) {
        return 1;
    }
    ggml_backend_synchronize(resources.backend);
    {
        const ggml_backend_sycl_failure f = ggml_backend_sycl_consume_last_failure(resources.backend);
        if (!expect_status("guardrail A fail-fast status", f.status, GGML_STATUS_FAILED) ||
            !expect_cause("guardrail A fail-fast cause", f.cause, GGML_SYCL_FAILURE_CAUSE_DEVICE_LOST)) {
            return 1;
        }
    }

    // Tear down buffers/backend while the device is marked lost (Guardrail A:
    // teardown must short-circuit without hanging or aborting).
    ggml_backend_buffer_free(resources.buffer);
    resources.buffer = nullptr;
    ggml_free(resources.context);
    resources.context = nullptr;
    ggml_backend_free(resources.backend);
    resources.backend = nullptr;

    // Fresh backend init clears the lost latch and computes cleanly again.
    {
        test_resources fresh;
        fresh.backend = ggml_backend_sycl_init(0);
        if (fresh.backend == nullptr) {
            std::fprintf(stderr, "failed to re-initialize SYCL backend 0 after device_lost\n");
            return 1;
        }
        fresh.context = ggml_init(params);
        ggml_tensor * in2  = ggml_new_tensor_1d(fresh.context, GGML_TYPE_F32, 4);
        ggml_tensor * out2 = ggml_add(fresh.context, in2, in2);
        ggml_cgraph * g2   = ggml_new_graph(fresh.context);
        ggml_build_forward_expand(g2, out2);
        fresh.buffer = ggml_backend_alloc_ctx_tensors(fresh.context, fresh.backend);
        if (fresh.buffer == nullptr) {
            std::fprintf(stderr, "failed to allocate fresh SYCL buffer after device_lost\n");
            return 1;
        }
        ggml_backend_tensor_set(in2, input_data.data(), 0, sizeof(input_data));
        if (!expect_status("fresh backend compute after device_lost recovery",
                           ggml_backend_graph_compute(fresh.backend, g2),
                           GGML_STATUS_SUCCESS)) {
            return 1;
        }
        std::array<float, 4> got = {};
        ggml_backend_tensor_get(out2, got.data(), 0, sizeof(got));
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != 2.0f * input_data[i]) {
                std::fprintf(stderr, "fresh backend output mismatch at %zu: got %f want %f\n",
                             i, got[i], 2.0f * input_data[i]);
                return 1;
            }
        }
    }

    return 0;
}
