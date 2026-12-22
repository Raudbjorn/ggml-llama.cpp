#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Synthetic GPU-like device backed by CPU execution, supporting optional private-stream
// staging, configurable allocation alignment tails, injectable pinned-host/device OOM,
// and uid / tail-zero inspection without requiring a physical GPU.
struct mock_prefetch_device {
    const char * name_str = "MockGPU";
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_device device = *backend->device;
    ggml_backend_reg reg = *device.reg;
    ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type host_buft = *ggml_backend_cpu_buffer_type();
    decltype(ggml_backend_i::graph_compute) cpu_compute = backend->iface.graph_compute;
    decltype(ggml_backend_buffer_i::clear) cpu_buf_clear = nullptr;

    bool has_private_stream = true;
    bool fail_private_stream_init = false;
    bool fail_host_buft_alloc = false;
    bool poison_tail_after_compute = false;
    bool track_device_allocs = false;
    int max_tracked_device_allocs = -1;
    size_t tail_pad = 0;

    int tracked_device_allocs = 0;
    int host_buft_alloc_attempts = 0;
    int host_buft_alloc_successes = 0;
    int private_stream_inits = 0;
    int private_uploads = 0;
    int private_tail_uploads = 0;
    int buffer_clears = 0;
    int live_events = 0;
    bool tail_zero_ok = true;
    std::vector<size_t> tracked_device_alloc_sizes;
    std::vector<uint64_t> compute_uids;

    static mock_prefetch_device & get(ggml_backend_t b) {
        return *static_cast<mock_prefetch_device *>(b->device->context);
    }

    static ggml_backend_t make_private_stream(ggml_backend_dev_t dev) {
        auto & self = *static_cast<mock_prefetch_device *>(dev->context);
        ++self.private_stream_inits;
        if (self.fail_private_stream_init) {
            return nullptr;
        }
        ggml_backend_t pb = ggml_backend_cpu_init();
        GGML_ASSERT(pb != nullptr);
        ggml_backend_cpu_set_n_threads(pb, 1);
        pb->device = dev;
        pb->iface.set_tensor_async = [](ggml_backend_t b, ggml_tensor * t,
                                        const void * data, size_t offset, size_t size) {
            auto & s = get(b);
            ++s.private_uploads;
            if (s.tail_pad > 0 && t->type == GGML_TYPE_I8 && size == s.tail_pad) {
                ++s.private_tail_uploads;
            }
            std::memcpy(static_cast<char *>(t->data) + offset, data, size);
        };
        pb->iface.event_record = [](ggml_backend_t, ggml_backend_event_t) {};
        pb->iface.event_wait   = [](ggml_backend_t, ggml_backend_event_t) {};
        pb->iface.synchronize  = [](ggml_backend_t) {};
        return pb;
    }

    explicit mock_prefetch_device(const char * name, bool private_stream = true)
        : name_str(name), has_private_stream(private_stream) {
        GGML_ASSERT(backend != nullptr);
        ggml_backend_cpu_set_n_threads(backend, 1);

        // Grab CPU buffer clear callback once via a tiny probe buffer
        ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 16);
        GGML_ASSERT(probe != nullptr);
        cpu_buf_clear = probe->iface.clear;
        ggml_backend_buffer_free(probe);

        reg.context = this;
        reg.iface.get_proc_address = [](ggml_backend_reg_t r, const char * proc) -> void * {
            auto & self = *static_cast<mock_prefetch_device *>(r->context);
            if (self.has_private_stream && std::strcmp(proc, "ggml_backend_init_private_stream") == 0) {
                return reinterpret_cast<void *>(&mock_prefetch_device::make_private_stream);
            }
            return nullptr;
        };

        device.context = this;
        device.reg = &reg;
        device.iface.get_name = [](ggml_backend_dev_t dev) {
            return static_cast<mock_prefetch_device *>(dev->context)->name_str;
        };
        device.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        device.iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
            auto & self = *static_cast<mock_prefetch_device *>(dev->context);
            props->name = self.name_str;
            props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
            props->caps.async = true;
            props->caps.events = true;
            props->caps.host_buffer = true;
        };

        buft.device = &device;
        buft.context = this;
        buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
        buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t type, const ggml_tensor * t) {
            auto & self = *static_cast<mock_prefetch_device *>(type->context);
            return ggml_nbytes(t) + self.tail_pad;
        };
        buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) -> ggml_backend_buffer_t {
            auto & self = *static_cast<mock_prefetch_device *>(type->context);
            if (self.track_device_allocs) {
                if (self.max_tracked_device_allocs >= 0 && self.tracked_device_allocs >= self.max_tracked_device_allocs) {
                    return nullptr;
                }
                ++self.tracked_device_allocs;
                self.tracked_device_alloc_sizes.push_back(size);
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
            if (!buf) {
                return nullptr;
            }
            buf->buft = type;
            buf->iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
                auto & s = *static_cast<mock_prefetch_device *>(b->buft->context);
                ++s.buffer_clears;
                if (s.cpu_buf_clear) {
                    s.cpu_buf_clear(b, value);
                } else {
                    std::memset(ggml_backend_buffer_get_base(b), value, ggml_backend_buffer_get_size(b));
                }
            };
            return buf;
        };

        host_buft.device = &device;
        host_buft.context = this;
        host_buft.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
        host_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) -> ggml_backend_buffer_t {
            auto & self = *static_cast<mock_prefetch_device *>(type->context);
            ++self.host_buft_alloc_attempts;
            if (self.fail_host_buft_alloc) {
                return nullptr;
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
            if (buf) {
                buf->buft = type;
                ++self.host_buft_alloc_successes;
            }
            return buf;
        };

        device.iface.get_buffer_type = [](ggml_backend_dev_t dev) {
            return &static_cast<mock_prefetch_device *>(dev->context)->buft;
        };
        device.iface.get_host_buffer_type = [](ggml_backend_dev_t dev) {
            return &static_cast<mock_prefetch_device *>(dev->context)->host_buft;
        };
        device.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
            return type == &static_cast<mock_prefetch_device *>(dev->context)->buft;
        };
        device.iface.event_new = [](ggml_backend_dev_t dev) -> ggml_backend_event_t {
            auto & self = *static_cast<mock_prefetch_device *>(dev->context);
            ++self.live_events;
            return new ggml_backend_event{dev, nullptr};
        };
        device.iface.event_free = [](ggml_backend_dev_t dev, ggml_backend_event_t event) {
            --static_cast<mock_prefetch_device *>(dev->context)->live_events;
            delete event;
        };
        device.iface.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t) {};

        backend->device = &device;
        backend->iface.cpy_tensor_async = nullptr;
        backend->iface.set_tensor_async = nullptr;
        backend->iface.event_record     = [](ggml_backend_t, ggml_backend_event_t) {};
        backend->iface.event_wait       = [](ggml_backend_t, ggml_backend_event_t) {};
        backend->iface.synchronize      = [](ggml_backend_t) {};
        backend->iface.graph_compute    = [](ggml_backend_t b, ggml_cgraph * graph) {
            auto & self = get(b);
            self.compute_uids.push_back(graph->uid);
            // Inspect and optionally poison any staged slot's padding tail
            if (self.tail_pad > 0) {
                for (int i = 0; i < graph->n_nodes; ++i) {
                    ggml_tensor * node = graph->nodes[i];
                    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    ggml_tensor * w = node->src[0];
                    if (w && w->buffer && w->buffer->buft == &self.buft &&
                        w->data == ggml_backend_buffer_get_base(w->buffer)) {
                        const size_t nbytes = ggml_nbytes(w);
                        const size_t bsize = ggml_backend_buffer_get_size(w->buffer);
                        if (bsize >= nbytes + self.tail_pad) {
                            auto * tail = static_cast<uint8_t *>(w->data) + nbytes;
                            for (size_t k = 0; k < self.tail_pad; ++k) {
                                if (tail[k] != 0) {
                                    self.tail_zero_ok = false;
                                }
                            }
                            if (self.poison_tail_after_compute) {
                                std::memset(tail, 0xAA, self.tail_pad);
                            }
                        }
                    }
                }
            }
            return self.cpu_compute(b, graph);
        };
    }

    ~mock_prefetch_device() {
        GGML_ASSERT(live_events == 0);
        ggml_backend_free(backend);
    }
};

static bool check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
    }
    return cond;
}

// 1. Dense prefetch stages host weights, zeros padding tails asynchronously on the private stream
//    even when a smaller weight reuses a poisoned slot, and produces exact matmul results.
// 2. Also tests staged -> unstaged -> steady unstaged split->graph.uid invalidation.
static bool test_dense_tail_zero_and_uid_invalidation() {
    mock_prefetch_device gpu("MockGPU0", true);
    gpu.tail_pad = 64;
    gpu.poison_tail_after_compute = true;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);

    ggml_backend_t backends[] = { gpu.backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched, 2, GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });

    // Two dense host weights of different sizes so the smaller one reuses a poisoned larger slot
    std::vector<float> w1_data(8 * 4, 0.0f);
    std::vector<float> w2_data(4 * 4, 0.0f);
    for (int i = 0; i < 4; ++i) {
        w1_data[i * 4 + i] = 2.0f;
        w2_data[i * 4 + i] = 3.0f;
    }
    ggml_backend_buffer_t w1_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), w1_data.size() * sizeof(float));
    ggml_backend_buffer_t w2_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), w2_data.size() * sizeof(float));
    ggml_backend_buffer_set_usage(w1_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(w2_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
    ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    GGML_ASSERT(ggml_backend_tensor_alloc(w1_buf, w1, ggml_backend_buffer_get_base(w1_buf)) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_tensor_alloc(w2_buf, w2, ggml_backend_buffer_get_base(w2_buf)) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_set(w1, w1_data.data(), 0, w1_data.size() * sizeof(float));
    ggml_backend_tensor_set(w2, w2_data.data(), 0, w2_data.size() * sizeof(float));

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    ggml_set_input(x);
    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);           // GPU split 0
    ggml_tensor * y1_cpu = ggml_view_2d(ctx, y1, 4, 2, y1->nb[1], 0);
    ggml_tensor * mid = ggml_scale(ctx, y1_cpu, 1.0f);     // CPU split 1 (forces separate GPU splits)
    ggml_tensor * y2 = ggml_mul_mat(ctx, w2, mid);         // GPU split 2
    ggml_set_output(y2);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y2);
    ggml_backend_sched_set_tensor_backend(sched, w1, cpu);
    ggml_backend_sched_set_tensor_backend(sched, w2, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, y1, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, mid, cpu);
    ggml_backend_sched_set_tensor_backend(sched, y2, gpu.backend);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    const float x_vals[8] = { 1, 2, 3, 4, -1, 0, 5, 2 };
    ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));

    bool ok = true;
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE) == 0,
                "lazy prefetch reports 0 slots before first compute");

    gpu.track_device_allocs = true;
    gpu.buffer_clears = 0;

    // Run 1 & Run 2 (staged): Run 2 reuses slots whose tails were poisoned with 0xAA after Run 1
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 1 compute");
    const int clears_after_run1 = gpu.buffer_clears;
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE) == 2,
                "active dense prefetch reports 2 slots after compute");
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_EXPERTS) == 0,
                "experts prefetch getter returns 0 when only dense kind enabled");

    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 2 compute");
    ok &= check(gpu.tail_zero_ok, "padding tail zeroed asynchronously on poisoned slot reuse");
    ok &= check(gpu.private_tail_uploads >= 4, "private stream uploaded zero tail for each staged split");
    ok &= check(gpu.buffer_clears == clears_after_run1, "no host-blocking buffer_clear on reuse when prefetch_zero present");

    float out[8] = {};
    ggml_backend_tensor_get(y2, out, 0, sizeof(out));
    for (int i = 0; i < 8; ++i) {
        ok &= check(std::fabs(out[i] - 6.0f * x_vals[i]) < 1e-4f, "dense prefetch numerical output");
    }

    // Check uid transitions: Run 1 -> Run 2 (staged) -> Run 3 (disable: staged->unstaged) -> Run 4 (unstaged steady)
    // Each run executes 2 GPU splits: indices [0,1], [2,3], [4,5], [6,7]
    ggml_backend_sched_set_prefetch(sched, 0, 0);
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE) == 0,
                "prefetch getter returns 0 after disabling");
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 3 unstaged compute");
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 4 steady unstaged compute");

    ok &= check(gpu.compute_uids.size() == 8, "expected 8 GPU split launches across 4 runs");
    if (gpu.compute_uids.size() == 8) {
        ok &= check(gpu.compute_uids[0] != gpu.compute_uids[2], "staged launch bumps split 0 uid");
        ok &= check(gpu.compute_uids[2] != gpu.compute_uids[4], "staged->unstaged transition bumps split 0 uid");
        ok &= check(gpu.compute_uids[3] != gpu.compute_uids[5], "staged->unstaged transition bumps split 2 uid");
        ok &= check(gpu.compute_uids[4] == gpu.compute_uids[6], "steady unstaged keeps split 0 uid stable");
        ok &= check(gpu.compute_uids[5] == gpu.compute_uids[7], "steady unstaged keeps split 2 uid stable");
    }

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w1_buf);
    ggml_backend_buffer_free(w2_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("test_dense_tail_zero_and_uid_invalidation: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 3. Shared host weight consumed by two separate GPU splits (e.g. tied/looped weight) is staged
//    for both splits without requiring n_users == 1.
static bool test_shared_weight_multi_split() {
    mock_prefetch_device gpu("MockGPU_shared", true);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);

    ggml_backend_t backends[] = { gpu.backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched, 2, GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
    float w_vals[16] = { 2,0,0,0, 0,2,0,0, 0,0,2,0, 0,0,0,2 };
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), sizeof(w_vals));
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    GGML_ASSERT(ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf)) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_set(w, w_vals, 0, sizeof(w_vals));

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    ggml_set_input(x);
    ggml_tensor * y1 = ggml_mul_mat(ctx, w, x);   // GPU split 0 uses w
    ggml_tensor * mid = ggml_scale(ctx, y1, 1.0f); // CPU split 1
    ggml_tensor * y2 = ggml_mul_mat(ctx, w, mid); // GPU split 2 reuses w
    ggml_set_output(y2);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y2);
    ggml_backend_sched_set_tensor_backend(sched, w, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, y1, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, mid, cpu);
    ggml_backend_sched_set_tensor_backend(sched, y2, gpu.backend);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    const float x_vals[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));

    bool ok = true;
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "shared weight compute");
    ok &= check(gpu.private_uploads == 2, "shared weight staged on both GPU splits");
    float out[8] = {};
    ggml_backend_tensor_get(y2, out, 0, sizeof(out));
    for (int i = 0; i < 8; ++i) {
        ok &= check(std::fabs(out[i] - 4.0f * x_vals[i]) < 1e-4f, "shared weight numerical output");
    }

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("test_shared_weight_multi_split: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 4. An inactive consumer node (e.g. unselected branch of ggml_build_forward_select) or an
//    earlier non-MUL_MAT_ID node referencing the same weight must NOT cause a single-token
//    MUL_MAT_ID expert weight to fall into GGML_SCHED_PREFETCH_DENSE.
static bool test_inactive_node_and_mul_mat_id_classification() {
    mock_prefetch_device gpu("MockGPU_mmid", true);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);

    ggml_backend_t backends[] = { gpu.backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched, 2, GGML_SCHED_PREFETCH_EXPERTS | GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
    // 4 experts of 4x4 weights -> threshold 2*n_expert = 8; ids has 1*1 = 1 < 8 (single-token decode)
    std::vector<float> w_vals(4 * 4 * 4, 1.0f);
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), w_vals.size() * sizeof(float));
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_tensor * w_exp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 4);
    GGML_ASSERT(ggml_backend_tensor_alloc(w_buf, w_exp, ggml_backend_buffer_get_base(w_buf)) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_set(w_exp, w_vals.data(), 0, w_vals.size() * sizeof(float));

    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_set_input(x);
    ggml_set_input(ids);

    // Inactive non-MUL_MAT_ID consumer placed BEFORE the computed MUL_MAT_ID (mimics unselected select branch)
    ggml_tensor * dead_consumer = ggml_scale(ctx, w_exp, 1.0f);
    ggml_tensor * mmid = ggml_mul_mat_id(ctx, w_exp, x, ids);
    ggml_set_output(mmid);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dead_consumer);
    ggml_build_forward_expand(graph, mmid);
    // Clear COMPUTE flag on dead_consumer just like ggml_build_forward_select does for unselected branches
    dead_consumer->flags &= ~GGML_TENSOR_FLAG_COMPUTE;

    ggml_backend_sched_set_tensor_backend(sched, w_exp, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, ids, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, dead_consumer, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, mmid, gpu.backend);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    const float x_vals[4] = { 1, 2, 3, 4 };
    const int32_t id_val[1] = { 2 };
    ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));
    ggml_backend_tensor_set(ids, id_val, 0, sizeof(id_val));

    bool ok = true;
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "mmid compute");
    ok &= check(gpu.private_uploads == 0, "small-ids MUL_MAT_ID behind inactive node must NOT stage as DENSE");
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE | GGML_SCHED_PREFETCH_EXPERTS) == 0,
                "no prefetch slots initialized when expert weight does not qualify");

    // Also verify a COMPUTED non-MUL_MAT_ID consumer preceding a computed small-ids MUL_MAT_ID
    // in the same split still respects the MUL_MAT_ID consumer and does NOT classify as DENSE.
    ggml_backend_sched_reset(sched);
    dead_consumer->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_backend_sched_set_tensor_backend(sched, w_exp, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, ids, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, dead_consumer, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, mmid, gpu.backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));
    ggml_backend_tensor_set(ids, id_val, 0, sizeof(id_val));
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "mixed consumers compute");
    ok &= check(gpu.private_uploads == 0, "mixed computed consumer + small-ids MUL_MAT_ID must NOT stage as DENSE");

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("test_inactive_node_and_mul_mat_id_classification: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 5. Optional pinned-host bounce failure is latched (not retried per split), prefetch_zero falls
//    back to plain CPU memory when pinned host fails, and device-slot OOM at i >= 2 gracefully
//    reduces effective slot count to i.
static bool test_host_bounce_latch_zero_fallback_and_oom_reduction() {
    mock_prefetch_device gpu("MockGPU_oom", true);
    gpu.tail_pad = 64;
    gpu.poison_tail_after_compute = true;
    gpu.fail_host_buft_alloc = true;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);

    ggml_backend_t backends[] = { gpu.backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched, 4, GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });

    // Use ggml_backend_cpu_buffer_from_ptr (CPU_Mapped) so pinned host bounce is attempted
    alignas(64) float w_vals[16] = { 2,0,0,0, 0,2,0,0, 0,0,2,0, 0,0,0,2 };
    ggml_backend_buffer_t w_buf = ggml_backend_cpu_buffer_from_ptr(w_vals, sizeof(w_vals));
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    GGML_ASSERT(ggml_backend_tensor_alloc(w_buf, w, w_vals) == GGML_STATUS_SUCCESS);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    ggml_set_input(x);
    ggml_tensor * y1 = ggml_mul_mat(ctx, w, x);
    ggml_tensor * mid = ggml_scale(ctx, y1, 1.0f);
    ggml_tensor * y2 = ggml_mul_mat(ctx, w, mid);
    ggml_set_output(y2);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y2);
    ggml_backend_sched_set_tensor_backend(sched, w, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, y1, gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, mid, cpu);
    ggml_backend_sched_set_tensor_backend(sched, y2, gpu.backend);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    // Arm device slot OOM on the 3rd slot (i == 2) so 4 requested slots reduce cleanly to 2
    gpu.track_device_allocs = true;
    gpu.max_tracked_device_allocs = 2;
    gpu.buffer_clears = 0;

    const float x_vals[8] = { 1, -1, 2, -2, 3, -3, 4, -4 };
    ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));

    bool ok = true;
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 1 under host/dev OOM");
    const int attempts_after_run1 = gpu.host_buft_alloc_attempts;
    const int clears_after_run1 = gpu.buffer_clears;

    // Expected host_buft attempts on run 1: 1 for prefetch_zero (fell back to CPU!) + 1 for slot 0 bounce (latched!)
    ok &= check(attempts_after_run1 == 2, "failed pinned host alloc attempted once for zero tail and once for bounce");
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE) == 2,
                "device OOM at slot 2 reduced effective slots from 4 to 2");

    // Run 2 & Run 3: must NOT retry failed host_buft allocation and must keep async tail zeroing via CPU fallback
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 2 under host/dev OOM");
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "run 3 under host/dev OOM");
    ok &= check(gpu.host_buft_alloc_attempts == attempts_after_run1, "latched host_buft failure not retried on later splits");
    ok &= check(gpu.tail_zero_ok, "CPU fallback prefetch_zero kept tail zeroing async and valid");
    ok &= check(gpu.buffer_clears == clears_after_run1, "CPU fallback prefetch_zero avoided host-blocking buffer_clear");

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("test_host_bounce_latch_zero_fallback_and_oom_reduction: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 6. Heterogeneous multi-device scheduler:
//    - An earlier unsupported device (no private stream) must NOT disable prefetch for a later capable device.
//    - The committed capable device must size its slots ONLY for its own splits (not the unsupported device's huge weight).
//    - A scheduler with only unsupported devices reports 0 active slots.
static bool test_heterogeneous_multi_device_sizing_and_skip() {
    mock_prefetch_device dev_no_stream("MockGPU_NoStream", false);
    mock_prefetch_device dev_capable("MockGPU_Capable", true);
    dev_no_stream.tail_pad = 4096;
    dev_capable.tail_pad = 32;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);

    ggml_backend_t backends[] = { dev_no_stream.backend, dev_capable.backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 3, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched, 2, GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });

    // Huge weight for dev_no_stream (64x64 f32 = 16384 B + 4096 tail), small weight for dev_capable (4x4 f32 = 64 B + 32 tail)
    std::vector<float> big_w_vals(64 * 64, 0.0f);
    std::vector<float> small_w_vals(4 * 4, 0.0f);
    for (int i = 0; i < 64; ++i) { big_w_vals[i * 64 + i] = 1.0f; }
    for (int i = 0; i < 4; ++i)  { small_w_vals[i * 4 + i] = 2.0f; }

    ggml_backend_buffer_t big_buf   = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), big_w_vals.size() * sizeof(float));
    ggml_backend_buffer_t small_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), small_w_vals.size() * sizeof(float));
    ggml_backend_buffer_set_usage(big_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(small_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_tensor * big_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    ggml_tensor * small_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    GGML_ASSERT(ggml_backend_tensor_alloc(big_buf, big_w, ggml_backend_buffer_get_base(big_buf)) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_tensor_alloc(small_buf, small_w, ggml_backend_buffer_get_base(small_buf)) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_set(big_w, big_w_vals.data(), 0, big_w_vals.size() * sizeof(float));
    ggml_backend_tensor_set(small_w, small_w_vals.data(), 0, small_w_vals.size() * sizeof(float));

    ggml_tensor * x_big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
    ggml_set_input(x_big);
    ggml_tensor * y_big = ggml_mul_mat(ctx, big_w, x_big); // Split 0 on dev_no_stream
    ggml_tensor * x_small = ggml_view_2d(ctx, y_big, 4, 2, y_big->nb[1], 0);
    ggml_tensor * mid = ggml_scale(ctx, x_small, 1.0f);    // Split 1 on cpu
    ggml_tensor * y_small = ggml_mul_mat(ctx, small_w, mid); // Split 2 on dev_capable
    ggml_set_output(y_small);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y_small);
    ggml_backend_sched_set_tensor_backend(sched, big_w, cpu);
    ggml_backend_sched_set_tensor_backend(sched, small_w, cpu);
    ggml_backend_sched_set_tensor_backend(sched, x_big, dev_no_stream.backend);
    ggml_backend_sched_set_tensor_backend(sched, y_big, dev_no_stream.backend);
    ggml_backend_sched_set_tensor_backend(sched, mid, cpu);
    ggml_backend_sched_set_tensor_backend(sched, y_small, dev_capable.backend);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    dev_capable.track_device_allocs = true;
    std::vector<float> x_vals(64 * 2, 1.0f);
    ggml_backend_tensor_set(x_big, x_vals.data(), 0, x_vals.size() * sizeof(float));

    bool ok = true;
    ok &= check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "multi-dev compute");
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched, GGML_SCHED_PREFETCH_DENSE) == 2,
                "capable second device still gets 2 prefetch slots after unsupported first device");
    ok &= check(dev_capable.private_uploads > 0, "capable device staged its weight via private stream");
    ok &= check(dev_capable.tracked_device_alloc_sizes.size() == 2, "capable device allocated 2 staging slots");
    const size_t want_small_alloc = ggml_nbytes(small_w) + dev_capable.tail_pad;
    for (size_t sz : dev_capable.tracked_device_alloc_sizes) {
        ok &= check(sz == want_small_alloc, "capable device slot sized only for its own weight, not other device's huge weight");
    }

    ggml_backend_sched_free(sched);

    // Also verify a scheduler with ONLY an unsupported device (private stream returns NULL) reports 0 slots.
    mock_prefetch_device dev_null_stream("MockGPU_NullStream", true);
    dev_null_stream.fail_private_stream_init = true;
    ggml_backend_t backends_only[] = { dev_null_stream.backend, cpu };
    ggml_backend_sched_t sched2 = ggml_backend_sched_new(backends_only, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_backend_sched_set_prefetch(sched2, 8, GGML_SCHED_PREFETCH_DENSE);

    ggml_context * ctx2 = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * x2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, 4, 2);
    ggml_set_input(x2);
    ggml_tensor * y2 = ggml_mul_mat(ctx2, small_w, x2);
    ggml_set_output(y2);
    ggml_cgraph * g2 = ggml_new_graph(ctx2);
    ggml_build_forward_expand(g2, y2);
    ggml_backend_sched_set_tensor_backend(sched2, small_w, cpu);
    ggml_backend_sched_set_tensor_backend(sched2, x2, dev_null_stream.backend);
    ggml_backend_sched_set_tensor_backend(sched2, y2, dev_null_stream.backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched2, g2));
    const float x2_vals[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(x2, x2_vals, 0, sizeof(x2_vals));
    ok &= check(ggml_backend_sched_graph_compute(sched2, g2) == GGML_STATUS_SUCCESS, "null-stream fallback compute");
    ok &= check(ggml_backend_sched_get_prefetch_slots(sched2, GGML_SCHED_PREFETCH_DENSE) == 0,
                "null-stream device reports 0 active prefetch slots");
    ok &= check(dev_null_stream.private_stream_inits == 1, "declined device is not re-probed");

    ggml_backend_sched_free(sched2);
    ggml_free(ctx2);
    ggml_backend_buffer_free(big_buf);
    ggml_backend_buffer_free(small_buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("test_heterogeneous_multi_device_sizing_and_skip: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    ok &= test_dense_tail_zero_and_uid_invalidation();
    ok &= test_shared_weight_multi_split();
    ok &= test_inactive_node_and_mul_mat_id_classification();
    ok &= test_host_bounce_latch_zero_fallback_and_oom_reduction();
    ok &= test_heterogeneous_multi_device_sizing_and_skip();
    if (ok) {
        std::printf("test-sched-prefetch: ALL CASES PASS\n");
    }
    return ok ? 0 : 1;
}
