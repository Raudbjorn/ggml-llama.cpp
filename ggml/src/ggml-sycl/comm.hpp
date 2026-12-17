#ifndef GGML_SYCL_COMM_HPP
#define GGML_SYCL_COMM_HPP

#include <cstddef>

#include "common.hpp"

void * ggml_backend_sycl_comm_init(ggml_backend_t * backends, size_t n_backends);
void   ggml_backend_sycl_comm_free(void * comm_ctx_v);
bool   ggml_backend_sycl_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors);

#endif  // GGML_SYCL_COMM_HPP
