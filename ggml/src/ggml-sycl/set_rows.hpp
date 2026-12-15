#ifndef GGML_SYCL_SET_ROWS_HPP
#define GGML_SYCL_SET_ROWS_HPP

#include "common.hpp"

inline bool ggml_sycl_supports_float_type(ggml_type type) {
#ifdef GGML_SYCL_HAS_BF16
    if (type == GGML_TYPE_BF16) {
        return true;
    }
#endif
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F8_E4M3;
}

void ggml_sycl_op_set_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_SET_ROWS_HPP
