#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "sycl-test-helpers.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

int g_failures = 0;

using metrics = sycl_test::compare_metrics;

metrics compare_f32(const std::vector<float> & ref, const std::vector<float> & got) {
    metrics m = sycl_test::compare_f32(got, ref);
    if (!m.finite) {
        m.max_abs = INFINITY;
    }
    if (m.finite && m.max_abs == 0.0 && m.cosine == 0.0) {
        m.cosine = 1.0;
    }
    return m;
}

std::vector<float> make_sin_vec(size_t n, float scale, float phase) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = std::sinf((float) i * 0.0173f + phase) * scale;
    }
    return v;
}

bool check_result(const char * name, const metrics & vs_cpu, float nmse_tol, float min_cos, float det_diff) {
    const bool ok = vs_cpu.finite &&
                    vs_cpu.nmse <= nmse_tol && vs_cpu.cosine >= min_cos &&
                    std::isfinite(det_diff) && det_diff == 0.0f;
    printf("[%s] %-40s nmse=%.3e max_abs=%.3e cos=%.7f det=%.1e\n",
           ok ? "PASS" : "FAIL", name, vs_cpu.nmse, vs_cpu.max_abs, vs_cpu.cosine, det_diff);
    if (!ok) {
        g_failures++;
    }
    return ok;
}

// 1. GDN rms_norm_gated with intervening non-constant RESHAPE view (qwen35moe pattern)
//    and without RESHAPE (direct 4-node pattern).
void test_rms_norm_gated(ggml_backend_t sycl, ggml_backend_t cpu, bool with_reshape) {
    const int64_t head_dim = 128;
    const int64_t n_heads  = 32;
    const int64_t n_elems  = head_dim * n_heads;
    const float   eps      = 1e-6f;

    const auto h_x    = make_sin_vec(n_elems, 1.5f, 0.3f);
    const auto h_w    = make_sin_vec(head_dim, 0.5f, 1.1f);
    const auto h_z0   = make_sin_vec(n_elems, 1.2f, 2.4f);
    const auto h_bias = make_sin_vec(n_elems, 0.1f, 0.7f);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * x    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_heads, 1, 1);
        ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        ggml_tensor * z_in = with_reshape ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_elems, 1)
                                          : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_heads, 1, 1);
        ggml_tensor * b    = with_reshape ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_elems, 1)
                                          : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_heads, 1, 1);

        // Produce non-constant gate activation before rms_norm, matching build_qkvz + build_norm_gated.
        ggml_tensor * z_act = ggml_add(ctx, z_in, b);
        ggml_tensor * norm  = ggml_rms_norm(ctx, x, eps);
        ggml_tensor * nw    = ggml_mul(ctx, norm, w);
        ggml_tensor * gate  = with_reshape ? ggml_reshape_4d(ctx, z_act, head_dim, n_heads, 1, 1) : z_act;
        ggml_tensor * silu  = ggml_silu(ctx, gate);
        ggml_tensor * out   = ggml_mul(ctx, nw, silu);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, z_act);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(w, h_w.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(z_in, h_z0.data(), 0, ggml_nbytes(z_in));
        ggml_backend_tensor_set(b, h_bias.data(), 0, ggml_nbytes(b));

        std::vector<float> first(n_elems), cur(n_elems);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    check_result(with_reshape ? "rms_norm_gated (with RESHAPE view)" : "rms_norm_gated (direct 4-node)",
                 compare_f32(ref, got), 1e-10f, 0.999999f, gpu_det);
}

// 1b. Negative case: self-gated {RMS_NORM, MUL(w), SILU(mul_w), MUL(mul_w, silu)} where
//     gate originates inside the subgraph; must decline fusion and compute exact output.
void test_rms_norm_self_gated_declines(ggml_backend_t sycl, ggml_backend_t cpu) {
    const int64_t head_dim = 128;
    const int64_t n_heads  = 32;
    const int64_t n_elems  = head_dim * n_heads;
    const float   eps      = 1e-6f;

    const auto h_x = make_sin_vec(n_elems, 1.5f, 0.3f);
    const auto h_w = make_sin_vec(head_dim, 0.5f, 1.1f);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * x    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_heads, 1, 1);
        ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        ggml_tensor * norm = ggml_rms_norm(ctx, x, eps);
        ggml_tensor * nw   = ggml_mul(ctx, norm, w);
        ggml_tensor * silu = ggml_silu(ctx, nw);
        ggml_tensor * out  = ggml_mul(ctx, nw, silu);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(w, h_w.data(), 0, ggml_nbytes(w));

        std::vector<float> first(n_elems), cur(n_elems);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    check_result("rms_norm_gated (self-gated declined)", compare_f32(ref, got), 1e-10f, 0.999999f, gpu_det);
}

// 2. MoE weighted expert reduction: MUL + PERMUTE(1,0,2,3) + CONT + SUM_ROWS.
void test_moe_weighted_sum(ggml_backend_t sycl, ggml_backend_t cpu) {
    const int64_t n_embd = 2048;
    const int64_t n_exp  = 8;
    const auto h_exp = make_sin_vec(n_embd * n_exp, 1.0f, 0.4f);
    const auto h_w   = make_sin_vec(n_exp, 0.25f, 1.7f);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * exp  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_exp);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_exp);
        ggml_tensor * mul  = ggml_mul(ctx, exp, w);
        ggml_tensor * perm = ggml_permute(ctx, mul, 1, 0, 2, 3);
        ggml_tensor * cont = ggml_cont(ctx, perm);
        ggml_tensor * sum  = ggml_sum_rows(ctx, cont);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sum);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(exp, h_exp.data(), 0, ggml_nbytes(exp));
        ggml_backend_tensor_set(w, h_w.data(), 0, ggml_nbytes(w));

        std::vector<float> first(n_embd), cur(n_embd);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(sum, cur.data(), 0, ggml_nbytes(sum));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    check_result("moe_weighted_sum (MUL+PERM+CONT+SUM)", compare_f32(ref, got), 1e-10f, 0.999999f, gpu_det);
}

// 3. Sibling dense K-quant mat-vecs sharing one F32 activation with intervening RESHAPE.
void test_sibling_matvec(ggml_backend_t sycl, ggml_backend_t cpu, ggml_type wtype) {
    const int64_t ncols   = 512;
    const int64_t nrows_a = 256;
    const int64_t nrows_b = 128;

    const auto h_wa_f32 = make_sin_vec(ncols * nrows_a, 0.2f, 0.1f);
    const auto h_wb_f32 = make_sin_vec(ncols * nrows_b, 0.2f, 0.9f);
    const auto h_x      = make_sin_vec(ncols, 1.0f, 0.5f);

    std::vector<uint8_t> h_wa(ggml_row_size(wtype, ncols) * nrows_a);
    std::vector<uint8_t> h_wb(ggml_row_size(wtype, ncols) * nrows_b);
    ggml_quantize_chunk(wtype, h_wa_f32.data(), h_wa.data(), 0, nrows_a, ncols, nullptr);
    ggml_quantize_chunk(wtype, h_wb_f32.data(), h_wb.data(), 0, nrows_b, ncols, nullptr);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * wa  = ggml_new_tensor_2d(ctx, wtype, ncols, nrows_a);
        ggml_tensor * wb  = ggml_new_tensor_2d(ctx, wtype, ncols, nrows_b);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, 1);
        ggml_tensor * ma  = ggml_mul_mat(ctx, wa, x);
        ggml_tensor * mar = ggml_reshape_3d(ctx, ma, nrows_a, 1, 1);
        ggml_tensor * mb  = ggml_mul_mat(ctx, wb, x);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mar);
        ggml_build_forward_expand(gf, mb);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(wa, h_wa.data(), 0, h_wa.size());
        ggml_backend_tensor_set(wb, h_wb.data(), 0, h_wb.size());
        ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));

        std::vector<float> first(nrows_a + nrows_b), cur(nrows_a + nrows_b);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(ma, cur.data(), 0, nrows_a * sizeof(float));
            ggml_backend_tensor_get(mb, cur.data() + nrows_a, 0, nrows_b * sizeof(float));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    char label[64];
    std::snprintf(label, sizeof(label), "sibling_matvec (%s)", ggml_type_name(wtype));
    check_result(label, compare_f32(ref, got), 1e-4f, 0.9999f, gpu_det);
}

// 4. Routed MoE MUL_MAT_ID_GLU (gate + up + SwiGLU) at n_tokens == 1.
void test_mul_mat_id_glu(ggml_backend_t sycl, ggml_backend_t cpu, ggml_type wtype) {
    const int64_t ncols  = 512;
    const int64_t nrows  = 128;
    const int64_t n_exps = 16;
    const int64_t n_used = 4;

    const auto h_wg_f32 = make_sin_vec(ncols * nrows * n_exps, 0.15f, 0.2f);
    const auto h_wu_f32 = make_sin_vec(ncols * nrows * n_exps, 0.15f, 1.3f);
    const auto h_x      = make_sin_vec(ncols, 0.8f, 0.6f);
    const int32_t h_ids[n_used] = { 11, 2, 15, 7 };

    std::vector<uint8_t> h_wg(ggml_row_size(wtype, ncols) * nrows * n_exps);
    std::vector<uint8_t> h_wu(ggml_row_size(wtype, ncols) * nrows * n_exps);
    ggml_quantize_chunk(wtype, h_wg_f32.data(), h_wg.data(), 0, nrows * n_exps, ncols, nullptr);
    ggml_quantize_chunk(wtype, h_wu_f32.data(), h_wu.data(), 0, nrows * n_exps, ncols, nullptr);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * wg   = ggml_new_tensor_3d(ctx, wtype, ncols, nrows, n_exps);
        ggml_tensor * wu   = ggml_new_tensor_3d(ctx, wtype, ncols, nrows, n_exps);
        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, 1, 1);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, wg, x, ids);
        ggml_tensor * up   = ggml_mul_mat_id(ctx, wu, x, ids);
        ggml_tensor * out  = ggml_swiglu_split(ctx, gate, up);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(wg, h_wg.data(), 0, h_wg.size());
        ggml_backend_tensor_set(wu, h_wu.data(), 0, h_wu.size());
        ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, h_ids, 0, ggml_nbytes(ids));

        std::vector<float> first(nrows * n_used), cur(nrows * n_used);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    char label[64];
    std::snprintf(label, sizeof(label), "mul_mat_id_glu (%s)", ggml_type_name(wtype));
    check_result(label, compare_f32(ref, got), 1e-4f, 0.9999f, gpu_det);
}

// 5. Native F32 and BF16 single-token and small-batch (speculative verify) DMMV accuracy + repeatability check.
void test_native_dmmv(ggml_backend_t sycl, ggml_backend_t cpu, ggml_type wtype, int64_t nrows, int64_t ncols, int64_t n_tokens = 1) {
    const auto h_w_f32 = make_sin_vec(ncols * nrows, 0.1f, 0.8f);
    const auto h_x     = make_sin_vec(ncols * n_tokens, 0.7f, 0.2f);

    std::vector<uint8_t> h_w(ggml_row_size(wtype, ncols) * nrows);
    if (wtype == GGML_TYPE_F32) {
        std::memcpy(h_w.data(), h_w_f32.data(), h_w.size());
    } else {
        ggml_quantize_chunk(wtype, h_w_f32.data(), h_w.data(), 0, nrows, ncols, nullptr);
    }

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, wtype, ncols, nrows);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, n_tokens);
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, h_w.data(), 0, h_w.size());
        ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));

        std::vector<float> first(nrows * n_tokens), cur(nrows * n_tokens);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 10, gpu_det);
    char label[64];
    std::snprintf(label, sizeof(label), "dmmv %s (%lldx%lld, n=%lld)",
                  ggml_type_name(wtype), (long long) nrows, (long long) ncols, (long long) n_tokens);
    check_result(label, compare_f32(ref, got), wtype == GGML_TYPE_F32 ? 1e-10f : 1e-5f, 0.999999f, gpu_det);
}

// Direct backend compute bypasses the scheduler. Inspect its optimization callback separately.
void check_alloc_deps(ggml_backend_t sycl, ggml_cgraph * graph, ggml_tensor * until,
                      std::initializer_list<ggml_tensor *> inputs, bool expected = true) {
    struct deps {
        ggml_tensor * until;
        std::vector<ggml_tensor *> kept;
    } saved = { until, {} };
    ggml_backend_graph_optimize_params params = {};
    params.user_data = &saved;
    params.add_alloc_dep = [](void * data, ggml_tensor * t, ggml_tensor * end) {
        auto & d = *static_cast<deps *>(data);
        if (end == d.until) {
            d.kept.push_back(t);
        }
    };
    sycl->iface.graph_optimize(sycl, graph, &params);
    for (auto * input : inputs) {
        GGML_ASSERT((std::find(saved.kept.begin(), saved.kept.end(), input) != saved.kept.end()) == expected);
    }
}

bool fusion_enabled(const char * name) {
    auto enabled = [](const char * key) {
        const char * value = std::getenv(key);
        unsigned n;
        return !value || std::sscanf(value, "%u", &n) != 1 || n != 0;
    };
    return enabled("GGML_SYCL_ENABLE_FUSION") && enabled(name);
}

// 6. Fused MoE down projection + weighted sum: {MUL_MAT_ID, MUL, PERMUTE, CONT, SUM_ROWS}
void test_mul_mat_id_weighted_sum(ggml_backend_t sycl, ggml_backend_t cpu, ggml_type wtype, bool with_skip, bool scaled = false) {
    constexpr int64_t n_ff      = 512;
    constexpr int64_t n_embd    = 2048;
    constexpr int64_t n_experts = 16;
    constexpr int64_t n_used    = 8;

    const auto h_w_f32 = make_sin_vec(n_ff * n_embd * n_experts, 0.17f, 0.6f);
    const auto h_act   = make_sin_vec(n_ff * n_used, 0.43f, 0.9f);
    std::vector<float> h_wts(n_used);
    for (int64_t i = 0; i < n_used; ++i) {
        h_wts[i] = 0.05f + 0.025f * (float) i;
    }
    std::vector<int32_t> h_ids = { 1, 3, 5, 7, 9, 11, 13, 15 };
    if (with_skip) {
        h_ids[2] = -1;
        h_ids[6] = -1;
    }

    const size_t expert_bytes = ggml_row_size(wtype, n_ff) * n_embd;
    std::vector<uint8_t> h_w(expert_bytes * n_experts);
    for (int64_t e = 0; e < n_experts; ++e) {
        ggml_quantize_chunk(wtype, h_w_f32.data() + e * n_ff * n_embd,
                            h_w.data() + e * expert_bytes, 0, n_embd, n_ff, nullptr);
    }

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * w       = ggml_new_tensor_3d(ctx, wtype, n_ff, n_embd, n_experts);
        ggml_tensor * act     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_used, 1);
        ggml_tensor * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);

        ggml_tensor * scales  = scaled ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_experts) : nullptr;
        ggml_tensor * experts = ggml_mul_mat_id_ext(ctx, w, act, ids, scales, nullptr);
        ggml_tensor * mul     = ggml_mul(ctx, experts, weights);
        ggml_tensor * perm    = ggml_permute(ctx, mul, 1, 0, 2, 3);
        ggml_tensor * cont    = ggml_cont(ctx, perm);
        ggml_tensor * sum     = ggml_sum_rows(ctx, cont);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sum);

        if (backend == sycl) {
            check_alloc_deps(sycl, gf, sum, { experts, weights, act, ids });
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (scaled) {
            const auto h_scales = make_sin_vec(n_experts, 0.5f, 0.7f);
            ggml_backend_tensor_set(scales, h_scales.data(), 0, ggml_nbytes(scales));
        }
        ggml_backend_tensor_set(w, h_w.data(), 0, h_w.size());
        ggml_backend_tensor_set(act, h_act.data(), 0, ggml_nbytes(act));
        ggml_backend_tensor_set(ids, h_ids.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(weights, h_wts.data(), 0, ggml_nbytes(weights));

        std::vector<float> first(n_embd), cur(n_embd);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(sum, cur.data(), 0, ggml_nbytes(sum));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 10, gpu_det);
    char label[64];
    std::snprintf(label, sizeof(label), "mul_mat_id_weighted_sum (%s%s)",
                  ggml_type_name(wtype), scaled ? ", per-expert scale" : with_skip ? ", skip=-1" : "");
    check_result(label, compare_f32(ref, got), 1e-4f, 0.9999f, gpu_det);
}

// 7. GDN prologue + cache store fusion (qwen35moe / Ornith-1.5 shape: S_v=128, H_q=16, H_v=32)
void test_gdn_prologue(ggml_backend_t sycl, ggml_backend_t cpu) {
    const int64_t S_v      = 128;
    const int64_t H_q      = 16;
    const int64_t H_v      = 32;
    const int64_t n_tokens = 1;
    const int64_t n_seqs   = 1;
    const int64_t D        = S_v * S_v * H_v;
    const float   eps      = 1e-6f;
    const float   qk_scale = 1.0f / std::sqrt((float) S_v);

    const auto h_q     = make_sin_vec(S_v * H_q * n_tokens * n_seqs, 1.3f, 0.2f);
    const auto h_k     = make_sin_vec(S_v * H_q * n_tokens * n_seqs, 1.1f, 0.9f);
    const auto h_v     = make_sin_vec(S_v * H_v * n_tokens * n_seqs, 0.9f, 1.7f);
    auto       h_alpha = make_sin_vec(H_v * n_tokens * n_seqs, 2.5f, 0.5f);
    const auto h_dt    = make_sin_vec(H_v, 1.5f, 2.1f);
    const auto h_a     = make_sin_vec(H_v, 0.4f, 3.0f);
    std::vector<float> h_a_neg(H_v);
    for (int64_t i = 0; i < H_v; ++i) {
        h_a_neg[i] = -std::fabs(h_a[i]) - 0.05f;
    }
    // Amplify the softplus tail where 1 + exp(-18) rounds to 1 in float.
    h_alpha[0] = -18.0f - h_dt[0];
    h_a_neg[0] = -1.0e7f;
    const auto h_beta  = make_sin_vec(H_v * n_tokens * n_seqs, 3.0f, 1.3f);
    const auto h_state = make_sin_vec(D * n_seqs, 0.5f, 0.4f);

    struct gdn_out {
        std::vector<float> attn;
        std::vector<float> state;
    };

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff, bool alias_dt = false) {
        struct ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * q_in   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_q, n_tokens, n_seqs);
        ggml_tensor * k_in   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_q, n_tokens, n_seqs);
        ggml_tensor * v_in   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_tokens, n_seqs);
        ggml_tensor * alp_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H_v, n_tokens, n_seqs);
        ggml_tensor * a_in   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);
        ggml_tensor * bet_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_tokens, n_seqs);
        ggml_tensor * s_in   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, n_seqs);
        ggml_tensor * s_buf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_seqs);
        ggml_tensor * dt_in  = alias_dt ? ggml_view_1d(ctx, s_buf, H_v, 0) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);

        ggml_tensor * q_n    = ggml_rms_norm(ctx, q_in, eps);
        ggml_tensor * q_s    = ggml_scale(ctx, q_n, qk_scale);
        ggml_tensor * k_n    = ggml_rms_norm(ctx, k_in, eps);
        ggml_tensor * k_s    = ggml_scale(ctx, k_n, qk_scale);
        ggml_tensor * g_add  = ggml_add(ctx, alp_in, dt_in);
        ggml_tensor * g_sp   = ggml_softplus(ctx, g_add);
        ggml_tensor * g_mul  = ggml_mul(ctx, g_sp, a_in);
        ggml_tensor * g_r    = ggml_reshape_4d(ctx, g_mul, 1, H_v, n_tokens, n_seqs);
        ggml_tensor * b_sig  = ggml_sigmoid(ctx, bet_in);

        ggml_tensor * gdn    = ggml_gated_delta_net_ext(ctx, q_s, k_s, v_in, g_r, b_sig, s_in,
                                                        nullptr, nullptr, nullptr, nullptr, false);
        if (backend == sycl && !alias_dt) {
            auto probe = [&](ggml_tensor * net, ggml_tensor * middle, bool safe) {
                ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
                ggml_build_forward_expand(graph, net->src[0]);
                ggml_build_forward_expand(graph, middle);
                ggml_build_forward_expand(graph, net);
                const bool gather = safe && fusion_enabled("GGML_SYCL_FUSE_GDN_PROLOGUE");
                check_alloc_deps(sycl, graph, net, { q_in, k_in, alp_in, dt_in, a_in, bet_in }, gather);
                GGML_ASSERT(ggml_graph_node(graph, 0) == (gather ? middle : net->src[0]->src[0]));
            };
            ggml_tensor * read = ggml_scale(ctx, q_in, 2.0f);
            probe(gdn, read, true);
            probe(gdn, ggml_cpy(ctx, k_in, q_in), false);
            probe(gdn, ggml_set_rows(ctx, q_in, k_in, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, H_q)), false);
            ggml_tensor * q_ip = ggml_scale(ctx, ggml_rms_norm_inplace(ctx, q_in, eps), qk_scale);
            probe(ggml_gated_delta_net(ctx, q_ip, k_s, v_in, g_r, b_sig, s_in, 1), read, false);
        }
        ggml_tensor * attn_v = ggml_view_4d(ctx, gdn, S_v, H_v, n_tokens, n_seqs,
                                            ggml_row_size(GGML_TYPE_F32, S_v),
                                            ggml_row_size(GGML_TYPE_F32, S_v * H_v),
                                            ggml_row_size(GGML_TYPE_F32, S_v * H_v * n_tokens), 0);
        ggml_tensor * st_src = ggml_view_2d(ctx, gdn, D, n_seqs,
                                            ggml_row_size(GGML_TYPE_F32, D),
                                            ggml_row_size(GGML_TYPE_F32, S_v * H_v * n_tokens * n_seqs));
        ggml_tensor * st_dst = ggml_view_2d(ctx, s_buf, D, n_seqs,
                                            ggml_row_size(GGML_TYPE_F32, D), 0);
        ggml_tensor * st_cpy = ggml_cpy(ctx, st_src, st_dst);
        ggml_tensor * attn_o = ggml_cont(ctx, attn_v);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        if (alias_dt) {
            ggml_build_forward_expand(gf, dt_in); // keep the prologue contiguous
        }
        ggml_build_forward_expand(gf, st_cpy);
        ggml_build_forward_expand(gf, attn_o);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q_in,   h_q.data(),     0, ggml_nbytes(q_in));
        ggml_backend_tensor_set(k_in,   h_k.data(),     0, ggml_nbytes(k_in));
        ggml_backend_tensor_set(v_in,   h_v.data(),     0, ggml_nbytes(v_in));
        ggml_backend_tensor_set(alp_in, h_alpha.data(), 0, ggml_nbytes(alp_in));
        ggml_backend_tensor_set(a_in,   h_a_neg.data(), 0, ggml_nbytes(a_in));
        ggml_backend_tensor_set(bet_in, h_beta.data(),  0, ggml_nbytes(bet_in));
        ggml_backend_tensor_set(s_in,   h_state.data(), 0, ggml_nbytes(s_in));

        // With separate allocations only the fused prologue leaves q_s unwritten.
        float q_probe = 0.0f;
        ggml_backend_tensor_set(q_s, &q_probe, 0, sizeof(q_probe));
        gdn_out first, cur;
        cur.attn.resize(S_v * H_v * n_tokens * n_seqs);
        cur.state.resize(D * n_seqs);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            ggml_backend_tensor_set(dt_in, h_dt.data(), 0, ggml_nbytes(dt_in));
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(attn_o, cur.attn.data(), 0, ggml_nbytes(attn_o));
            ggml_backend_tensor_get(s_buf,  cur.state.data(), 0, ggml_nbytes(s_buf));
            if (r == 0) {
                first = cur;
            } else {
                const float da = compare_f32(first.attn, cur.attn).max_abs;
                const float ds = compare_f32(first.state, cur.state).max_abs;
                det_diff = std::fmax(det_diff, std::fmax(da, ds));
            }
        }

        if (backend == sycl) {
            ggml_backend_tensor_get(q_s, &q_probe, 0, sizeof(q_probe));
            GGML_ASSERT((q_probe == 0.0f) == (!alias_dt && fusion_enabled("GGML_SYCL_FUSE_GDN_PROLOGUE")));
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 5, gpu_det);
    check_result("gdn_prologue (attn, Hq=16, Hv=32)",  compare_f32(ref.attn,  got.attn),  1e-7f, 0.999999f, gpu_det);
    check_result("gdn_prologue (state, Hq=16, Hv=32)", compare_f32(ref.state, got.state), 1e-7f, 0.999999f, gpu_det);
    const auto alias = run_on(sycl, 2, gpu_det, true);
    check_result("gdn_prologue (dt aliases cache)", compare_f32(ref.state, alias.state), 1e-7f, 0.999999f, gpu_det);
}

// 8. Replay window inputs and the delayed store must survive through SILU.
void test_ssm_gather(ggml_backend_t sycl) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
    ggml_tensor * cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 128);
    ggml_tensor * cat  = ggml_concat(ctx, ggml_get_rows(ctx, hist, cols), x, 1);
    ggml_tensor * tail = ggml_view_2d(ctx, cat, 128, 3, cat->nb[1], cat->nb[1]);
    ggml_tensor * dst  = ggml_view_2d(ctx, ggml_reshape_2d(ctx, hist, 128, 4), 128, 3, hist->nb[1], 0);
    ggml_tensor * read = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * silu = ggml_silu(ctx, ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), w));
    ggml_cgraph * gf   = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, dst));
    ggml_build_forward_expand(gf, read);
    ggml_build_forward_expand(gf, silu);
    const bool gather = fusion_enabled("GGML_SYCL_FUSE_SSM_CONV_STATE");
    check_alloc_deps(sycl, gf, silu, { x, hist, cols }, gather);
    GGML_ASSERT((ggml_graph_node(gf, 0) == read) == gather);
    ggml_free(ctx);
}

// 9. Batched L2_NORM fusion: independent siblings batch safely, while a WAR overlap
//    (second norm's destination aliases first norm's source) must decline batching.
void test_l2_norm_batch(ggml_backend_t sycl, ggml_backend_t cpu, bool war_overlap) {
    const int64_t ncols   = 128;
    const int64_t nrows   = 256;
    const int64_t n_elems = ncols * nrows;
    const float   eps     = 1e-6f;

    const auto h_x0 = make_sin_vec(n_elems, 1.3f, 0.2f);
    const auto h_x1 = make_sin_vec(n_elems, 0.9f, 2.7f);

    auto run_on = [&](ggml_backend_t backend, int reps, float & det_diff) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);

        ggml_tensor * x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * n0 = ggml_l2_norm(ctx, x0, eps);
        ggml_tensor * n1 = ggml_l2_norm(ctx, x1, eps);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, n0);
        ggml_build_forward_expand(gf, n1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (war_overlap) {
            // Simulate allocator reuse: n1 writes over n0's dead input x0.
            n1->data = x0->data;
        }
        ggml_backend_tensor_set(x1, h_x1.data(), 0, ggml_nbytes(x1));

        std::vector<float> first(2 * n_elems), cur(2 * n_elems);
        det_diff = 0.0f;
        for (int r = 0; r < reps; ++r) {
            // Re-upload x0 before every pass because n1 overwrites x0->data under WAR overlap.
            ggml_backend_tensor_set(x0, h_x0.data(), 0, ggml_nbytes(x0));
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(n0, cur.data(),           0, ggml_nbytes(n0));
            ggml_backend_tensor_get(n1, cur.data() + n_elems, 0, ggml_nbytes(n1));
            if (r == 0) {
                first = cur;
            } else {
                const float d = compare_f32(first, cur).max_abs;
                if (d > det_diff) {
                    det_diff = d;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return first;
    };

    float cpu_det = 0.0f;
    float gpu_det = 0.0f;
    const auto ref = run_on(cpu, 1, cpu_det);
    const auto got = run_on(sycl, 10, gpu_det);
    check_result(war_overlap ? "l2_norm_batch (WAR overlap declined)" : "l2_norm_batch (independent pair)",
                 compare_f32(ref, got), 1e-10f, 0.999999f, gpu_det);
}

} // namespace

int main() {
    ggml_backend_t sycl = ggml_backend_sycl_init(0);
    if (!sycl) {
        fprintf(stderr, "Failed to initialize SYCL backend 0\n");
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        fprintf(stderr, "Failed to initialize CPU backend\n");
        ggml_backend_free(sycl);
        return 1;
    }

    test_rms_norm_gated(sycl, cpu, true);
    test_rms_norm_gated(sycl, cpu, false);
    test_rms_norm_self_gated_declines(sycl, cpu);
    test_moe_weighted_sum(sycl, cpu);
    test_sibling_matvec(sycl, cpu, GGML_TYPE_Q6_K);
    test_sibling_matvec(sycl, cpu, GGML_TYPE_Q4_K);
    test_mul_mat_id_glu(sycl, cpu, GGML_TYPE_Q3_K);
    test_mul_mat_id_glu(sycl, cpu, GGML_TYPE_Q4_K);
    test_mul_mat_id_weighted_sum(sycl, cpu, GGML_TYPE_Q3_K, false);
    test_mul_mat_id_weighted_sum(sycl, cpu, GGML_TYPE_Q3_K, true);
    test_mul_mat_id_weighted_sum(sycl, cpu, GGML_TYPE_Q4_K, false);
    test_mul_mat_id_weighted_sum(sycl, cpu, GGML_TYPE_Q6_K, false);
    test_mul_mat_id_weighted_sum(sycl, cpu, GGML_TYPE_Q4_K, false, true);
    test_gdn_prologue(sycl, cpu);
    test_ssm_gather(sycl);
    test_l2_norm_batch(sycl, cpu, false);
    test_l2_norm_batch(sycl, cpu, true);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 1, 2048);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 256, 2048);
    test_native_dmmv(sycl, cpu, GGML_TYPE_BF16, 32, 2048);
    test_native_dmmv(sycl, cpu, GGML_TYPE_BF16, 128, 2048);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 1, 2048, 5);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 5, 515, 3);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 255, 67, 4);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 256, 2048, 5);
    test_native_dmmv(sycl, cpu, GGML_TYPE_F32, 256, 2048, 8);

    ggml_backend_free(cpu);
    ggml_backend_free(sycl);

    printf("test-sycl-decode-fusions: %s (%d failures)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
