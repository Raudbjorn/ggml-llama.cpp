// SPDX-License-Identifier: MIT
//
// SYCL-side InnerQ device kernels. The host-side reference implementation
// of ggml_innerq_state_decide, ggml_innerq_state_k_squared_scale,
// ggml_innerq_compute_k_squared_profile, and ggml_innerq_state_recover
// lives in ggml/src/ggml-innerq.c (always compiled into ggml-base so
// src/llama-context.cpp can link without SYCL). This file only provides
// the SYCL device kernel for ggml_innerq_compute_k_squared_profile_sycl.

#include "ggml-innerq.h"
#include "ggml-impl.h"

#include <exception>
#include <optional>
#include <sycl/sycl.hpp>

// SYCL device kernel for per-position K^2 profile computation:
// computes out_scales[d] = 1 / sqrt(1 + sum_i(probe[i * D + d]^2) / N)
// on the SYCL device, returning true only when the device kernel executed and
// host readback completed cleanly. If no SYCL device is available, logs a
// warning, falls back to the CPU reference oracle, and returns false. If a
// SYCL queue was created but device execution or readback fails, logs an error
// and returns false without falling back to CPU.

extern "C" bool ggml_innerq_compute_k_squared_profile_sycl(
    const float * probe, int n_probe, int head_dim, float * out_scales) {
    // Reject dimensions that could overrun or underflow the caller-owned
    // buffer. In-range unsupported dimensions still receive the documented
    // identity fallback before returning (the harness exercises head_dim=100).
    if (out_scales == nullptr || head_dim <= 0 || head_dim > 128) {
        return false;
    }
    for (int d = 0; d < head_dim; ++d) {
        out_scales[d] = 1.0f;
    }
    if (head_dim != 16 && head_dim != 32 && head_dim != 64 && head_dim != 128) {
        return false;
    }
    if (probe == nullptr || n_probe < 1) {
        return false;
    }

    const int    D           = head_dim;
    const int    N           = n_probe;
    const size_t buf_probe_n = (size_t) N * (size_t) D;
    const size_t buf_out_n   = (size_t) D;

    std::optional<sycl::queue> q;
    try {
        q.emplace(sycl::default_selector_v);
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: no SYCL device available (%s); falling back to CPU reference\n", __func__, e.what());
        ggml_innerq_compute_k_squared_profile(probe, n_probe, head_dim, out_scales);
        return false;
    } catch (...) {
        GGML_LOG_WARN("%s: no SYCL device available (unknown exception); falling back to CPU reference\n", __func__);
        ggml_innerq_compute_k_squared_profile(probe, n_probe, head_dim, out_scales);
        return false;
    }

    try {
        sycl::buffer<float, 1> buf_probe{const_cast<float *>(probe), sycl::range<1>(buf_probe_n)};
        sycl::buffer<float, 1> buf_out{sycl::range<1>(buf_out_n)};
        buf_probe.set_write_back(false);

        q->submit([&](sycl::handler & h) {
            sycl::accessor acc_probe{buf_probe, h, sycl::read_only};
            sycl::accessor acc_out{buf_out, h, sycl::write_only, sycl::no_init};
            h.parallel_for(sycl::range<1>(D), [=](sycl::id<1> d) {
                // Accumulate in float so the device image contains no `double`,
                // which the A770 acm-g10 offline AOT path rejects. Matches the
                // double-accumulating C reference within the 1e-5f harness tolerance.
                float sumsq = 0.0f;
                const int d_idx = (int) d[0];
                for (int i = 0; i < N; ++i) {
                    const float v = acc_probe[(size_t) i * (size_t) D + (size_t) d_idx];
                    sumsq += v * v;
                }
                const float ms = sumsq / (float) N;
                acc_out[d_idx] = 1.0f / sycl::sqrt(1.0f + ms);
            });
        });
        q->wait_and_throw();

        // Read back via host_accessor inside try so a transfer failure throws
        // here rather than being swallowed by ~buffer().
        sycl::host_accessor host_out{buf_out, sycl::read_only};
        for (int d = 0; d < D; ++d) {
            out_scales[d] = host_out[d];
        }
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("%s: SYCL kernel execution or readback failed (%s); refusing CPU fallback\n", __func__, e.what());
        return false;
    } catch (...) {
        GGML_LOG_ERROR("%s: SYCL kernel execution or readback failed (unknown exception); refusing CPU fallback\n", __func__);
        return false;
    }
}
