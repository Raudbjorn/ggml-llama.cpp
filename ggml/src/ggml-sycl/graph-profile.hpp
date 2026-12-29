#ifndef GGML_SYCL_GRAPH_PROFILE_HPP
#define GGML_SYCL_GRAPH_PROFILE_HPP

#include <atomic>
#include <chrono>
#include <cstdint>

#include "common.hpp"

struct ggml_sycl_graph_profile {
    std::atomic<uint64_t> graph_calls       = 0;
    std::atomic<uint64_t> replay_calls      = 0;
    std::atomic<uint64_t> gen_rerecords     = 0;
    std::atomic<uint64_t> direct_calls      = 0;
    std::atomic<uint64_t> nodes             = 0;
    std::atomic<uint64_t> record_us         = 0;
    std::atomic<uint64_t> finalize_calls    = 0;
    std::atomic<uint64_t> finalize_us       = 0;
    std::atomic<uint64_t> update_calls      = 0;
    std::atomic<uint64_t> update_fallbacks  = 0;
    std::atomic<uint64_t> update_us         = 0;
    std::atomic<uint64_t> submit_us         = 0;
    std::atomic<uint64_t> wait_us           = 0;
    std::atomic<uint64_t> direct_enqueue_us = 0;

    ~ggml_sycl_graph_profile();
};

bool ggml_sycl_graph_profile_enabled();
bool ggml_sycl_ffn_fusion_profile_enabled();
ggml_sycl_graph_profile & ggml_sycl_graph_profile_data();
uint64_t ggml_sycl_elapsed_us(std::chrono::steady_clock::time_point start);

void ggml_sycl_profile_rope_fusion(const ggml_cgraph * cgraph);
void ggml_sycl_profile_ffn_fusion(const ggml_cgraph * cgraph);

#endif  // GGML_SYCL_GRAPH_PROFILE_HPP
