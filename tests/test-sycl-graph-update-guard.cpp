#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "graph-topology.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

static bool check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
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

struct host_graph_fixture {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    ggml_tensor *  a   = nullptr;
    ggml_tensor *  b   = nullptr;
    ggml_tensor *  c   = nullptr;
    ggml_tensor *  out = nullptr;

    explicit host_graph_fixture(int64_t n_cols, int64_t n_rows, bool use_mul, bool swap_edges, float scale_val) {
        ggml_init_params p = {
            /* .mem_size   = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ctx = ggml_init(p);
        a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols, n_rows);
        b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols, n_rows);
        c   = use_mul ? ggml_mul(ctx, a, b) : ggml_add(ctx, a, b);
        ggml_tensor * scaled = ggml_scale(ctx, c, scale_val);
        out = swap_edges ? ggml_add(ctx, a, scaled) : ggml_add(ctx, scaled, b);
        gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }

    ~host_graph_fixture() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

static bool test_host_topology_gate() {
    const std::vector<ggml_sycl_graph_sycl_node_desc> sycl_3 = {
        { 1, 0, 1 },
        { 1, 1, 1 },
        { 1, 1, 0 },
    };
    const std::vector<ggml_sycl_graph_sycl_node_desc> sycl_2 = {
        { 1, 0, 1 },
        { 1, 1, 0 },
    };
    const std::vector<ggml_sycl_graph_sycl_node_desc> sycl_3_diff_type = {
        { 1, 0, 1 },
        { 2, 1, 1 },
        { 1, 1, 0 },
    };

    host_graph_fixture base(32, 1, false, false, 2.0f);
    host_graph_fixture same_shape_diff_ptrs(32, 1, false, false, 2.0f);
    // Assign distinct dummy data pointers: pointer-only changes must stay update-eligible.
    base.a->data                 = reinterpret_cast<void *>(0x1000);
    base.b->data                 = reinterpret_cast<void *>(0x2000);
    base.out->data               = reinterpret_cast<void *>(0x3000);
    same_shape_diff_ptrs.a->data   = reinterpret_cast<void *>(0x4000);
    same_shape_diff_ptrs.b->data   = reinterpret_cast<void *>(0x5000);
    same_shape_diff_ptrs.out->data = reinterpret_cast<void *>(0x6000);

    const ggml_sycl_graph_topology topo_base = ggml_sycl_capture_graph_topology(base.gf, sycl_3);
    const ggml_sycl_graph_topology topo_same = ggml_sycl_capture_graph_topology(same_shape_diff_ptrs.gf, sycl_3);

    if (!check(ggml_sycl_graph_can_update(true, true, false, topo_base, topo_same),
               "identical topology with different data pointers allows update")) {
        return false;
    }
    if (!check(!ggml_sycl_graph_can_update(false, true, false, topo_base, topo_same),
               "missing exec_graph forbids update")) {
        return false;
    }
    if (!check(!ggml_sycl_graph_can_update(true, false, false, topo_base, topo_same),
               "DG2 limited_graph (graph_update_support=false) forbids update")) {
        return false;
    }
    if (!check(!ggml_sycl_graph_can_update(true, true, true, topo_base, topo_same),
               "enable_native_recording forbids updatable/update")) {
        return false;
    }
    if (!check(!ggml_sycl_graph_can_finalize_updatable(true, true),
               "can_finalize_updatable rejects enable_native_recording")) {
        return false;
    }

    // Shape drift (prefill rows=16 vs decode rows=1) must refuse update().
    host_graph_fixture diff_shape(32, 16, false, false, 2.0f);
    const ggml_sycl_graph_topology topo_shape = ggml_sycl_capture_graph_topology(diff_shape.gf, sycl_3);
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_shape),
               "shape drift (prefill vs decode) forbids update")) {
        return false;
    }

    // Op drift (MUL vs ADD) must refuse update().
    host_graph_fixture diff_op(32, 1, true, false, 2.0f);
    const ggml_sycl_graph_topology topo_op = ggml_sycl_capture_graph_topology(diff_op.gf, sycl_3);
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_op),
               "op drift (MUL vs ADD) forbids update")) {
        return false;
    }

    // op_params drift (scale 3.0 vs 2.0) must refuse update().
    host_graph_fixture diff_param(32, 1, false, false, 3.0f);
    const ggml_sycl_graph_topology topo_param = ggml_sycl_capture_graph_topology(diff_param.gf, sycl_3);
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_param),
               "op_params drift forbids update")) {
        return false;
    }

    // DAG edge drift (swapped src wiring) must refuse update().
    host_graph_fixture diff_edge(32, 1, false, true, 2.0f);
    const ggml_sycl_graph_topology topo_edge = ggml_sycl_capture_graph_topology(diff_edge.gf, sycl_3);
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_edge),
               "DAG src edge drift forbids update")) {
        return false;
    }

    // Recorded SYCL command-graph node count / type drift must refuse update().
    const ggml_sycl_graph_topology topo_sycl_cnt = ggml_sycl_capture_graph_topology(same_shape_diff_ptrs.gf, sycl_2);
    const ggml_sycl_graph_topology topo_sycl_typ = ggml_sycl_capture_graph_topology(same_shape_diff_ptrs.gf, sycl_3_diff_type);
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_sycl_cnt),
               "recorded SYCL node count drift forbids update")) {
        return false;
    }
    if (!check(!ggml_sycl_graph_can_update(true, true, false, topo_base, topo_sycl_typ),
               "recorded SYCL node type drift forbids update")) {
        return false;
    }

    return true;
}

static bool run_shape_phase(
        ggml_backend_t backend,
        int64_t        n_cols,
        int64_t        n_rows,
        int            n_iters,
        float          scale_val) {
    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(p);
    if (!check(ctx != nullptr, "ggml_init")) {
        return false;
    }

    ggml_tensor * a      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols, n_rows);
    ggml_tensor * b      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols, n_rows);
    ggml_tensor * sum    = ggml_add(ctx, a, b);
    ggml_tensor * scaled = ggml_scale(ctx, sum, scale_val);
    ggml_tensor * out    = ggml_add(ctx, scaled, b);
    ggml_cgraph * gf     = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!check(buf != nullptr, "ggml_backend_alloc_ctx_tensors")) {
        ggml_free(ctx);
        return false;
    }

    const size_t n_elem = static_cast<size_t>(n_cols * n_rows);
    std::vector<float> a_host(n_elem);
    std::vector<float> b_host(n_elem);
    std::vector<float> out_host(n_elem, 0.0f);

    bool ok = true;
    for (int iter = 0; iter < n_iters; ++iter) {
        const float bias = 0.25f * static_cast<float>(iter + 1);
        for (size_t i = 0; i < n_elem; ++i) {
            a_host[i] = static_cast<float>((i % 13) + 1) * 0.5f + bias;
            b_host[i] = static_cast<float>((i % 7) + 1) * -0.25f + bias;
        }
        ggml_backend_tensor_set(a, a_host.data(), 0, n_elem * sizeof(float));
        ggml_backend_tensor_set(b, b_host.data(), 0, n_elem * sizeof(float));

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (!check(st == GGML_STATUS_SUCCESS, "SYCL graph compute under varying shapes")) {
            ok = false;
            break;
        }
        ggml_backend_tensor_get(out, out_host.data(), 0, n_elem * sizeof(float));
        for (size_t i = 0; i < n_elem; ++i) {
            const float expected = (a_host[i] + b_host[i]) * scale_val + b_host[i];
            if (std::fabs(out_host[i] - expected) > 1e-4f) {
                std::fprintf(stderr,
                             "FAIL: shape %lldx%lld iter %d idx %zu mismatch: got %f want %f\n",
                             (long long) n_cols, (long long) n_rows, iter, i, out_host[i], expected);
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool test_live_sycl_varying_shapes() {
    set_env_var("GGML_SYCL_ENABLE_GRAPH", "1");
    set_env_var("GGML_SYCL_GRAPH_MIN_NODES", "1");
    set_env_var("GGML_SYCL_GRAPH_RECORD_THRESHOLD", "2");
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!check(backend != nullptr, "ggml_backend_sycl_init(0)")) {
        return false;
    }

    // Exercise prefill (16 rows) -> decode (1 row, warmup + 3 replays) ->
    // depth/batch growth (8 rows) -> decode (1 row, warmup + 3 replays).
    bool ok = true;
    ok = ok && run_shape_phase(backend, 64, 16, 2, 1.5f);
    ok = ok && run_shape_phase(backend, 64,  1, 5, 2.0f);
    ok = ok && run_shape_phase(backend, 64,  8, 4, 0.75f);
    ok = ok && run_shape_phase(backend, 64,  1, 5, 2.0f);

    // Exercise multi-shape LRU graph cache under alternating speculative verify widths (1 <-> 4 rows).
    for (int round = 0; round < 3 && ok; ++round) {
        ok = ok && run_shape_phase(backend, 64, 1, 3, 2.0f);
        ok = ok && run_shape_phase(backend, 64, 4, 3, 2.0f);
    }

    ggml_backend_free(backend);
    return ok;
}

} // namespace

int main() {
    if (!test_host_topology_gate()) {
        return 1;
    }
    if (!test_live_sycl_varying_shapes()) {
        return 1;
    }
    std::printf("test-sycl-graph-update-guard: all cases PASS\n");
    return 0;
}
