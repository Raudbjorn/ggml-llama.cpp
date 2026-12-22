#pragma once

#include "ggml-backend.h"

// Arms one synthetic synchronization failure for the selected SYCL backend.
// Defined only when ggml-sycl is built with GGML_SYCL_TESTING.
bool ggml_backend_sycl_test_inject_sync_failure_once(ggml_backend_t backend);

// Test the selector against device policy independently of the operand type checks.
GGML_BACKEND_API bool ggml_backend_sycl_test_onednn_enabled(int device, int64_t n_kv);
GGML_BACKEND_API bool ggml_backend_sycl_test_uses_onednn(int device, const struct ggml_tensor * op);
