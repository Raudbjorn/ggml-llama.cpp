#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml-sycl/persistent-cache-guard.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static bool check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

static bool test_version_parsing() {
    if (!check(ggml_sycl_parse_libsycl_oneapi_version("/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9") == 20260200,
               "parse 2026.2 -> 20260200")) {
        return false;
    }
    if (!check(ggml_sycl_parse_libsycl_oneapi_version("/opt/intel/oneapi/compiler/2026.3/lib/libsycl.so.9") == 20260300,
               "parse 2026.3 -> 20260300")) {
        return false;
    }
    if (!check(ggml_sycl_parse_libsycl_oneapi_version("/opt/intel/oneapi/compiler/2026.2.1/lib/libsycl.so.9") == 20260201,
               "parse 2026.2.1 -> 20260201")) {
        return false;
    }
    if (!check(ggml_sycl_parse_libsycl_oneapi_version("/usr/lib/libsycl.so.9") == 0,
               "unversioned path -> 0")) {
        return false;
    }
    if (!check(ggml_sycl_parse_libsycl_oneapi_version("") == 0,
               "empty path -> 0")) {
        return false;
    }
    return true;
}

static bool test_decision_matrix() {
    using Action = ggml_sycl_persistent_cache_action;

    // 1. Persistence unset / empty / "0" -> always NOOP.
    {
        auto d1 = ggml_sycl_evaluate_persistent_cache_guard(nullptr, nullptr, 20260200, "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9");
        auto d2 = ggml_sycl_evaluate_persistent_cache_guard("", nullptr, 20260200, "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9");
        auto d3 = ggml_sycl_evaluate_persistent_cache_guard("0", nullptr, 20260200, "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9");
        if (!check(d1.action == Action::NOOP_CACHE_DISABLED &&
                   d2.action == Action::NOOP_CACHE_DISABLED &&
                   d3.action == Action::NOOP_CACHE_DISABLED,
                   "unset/empty/0 SYCL_CACHE_PERSISTENT is NOOP")) {
            return false;
        }
    }

    // 2. Affected oneAPI <= 2026.2.0 with SYCL_CACHE_PERSISTENT=1 -> DISABLED_FOR_AFFECTED_TOOLCHAIN.
    {
        auto d = ggml_sycl_evaluate_persistent_cache_guard("1", nullptr, 20260200, "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9");
        if (!check(d.action == Action::DISABLED_FOR_AFFECTED_TOOLCHAIN &&
                   d.effective_version == 20260200 &&
                   d.from_runtime_path,
                   "oneAPI 2026.2 runtime triggers guard")) {
            return false;
        }
    }

    // 3. Fallback to compile-time __INTEL_LLVM_COMPILER when runtime path has no version segment.
    {
        auto d = ggml_sycl_evaluate_persistent_cache_guard("1", nullptr, 20260200, "/usr/lib/libsycl.so.9");
        if (!check(d.action == Action::DISABLED_FOR_AFFECTED_TOOLCHAIN &&
                   d.effective_version == 20260200 &&
                   !d.from_runtime_path,
                   "unversioned runtime path falls back to compile-time version")) {
            return false;
        }
    }

    // 4. Upgraded runtime libsycl (2026.3) lifts guard even if binary was compiled with 2026.2.
    {
        auto d = ggml_sycl_evaluate_persistent_cache_guard("1", nullptr, 20260200, "/opt/intel/oneapi/compiler/2026.3/lib/libsycl.so.9");
        if (!check(d.action == Action::NOOP_TOOLCHAIN_UNAFFECTED &&
                   d.effective_version == 20260300 &&
                   d.from_runtime_path,
                   "patched 2026.3 runtime path leaves SYCL_CACHE_PERSISTENT untouched")) {
            return false;
        }
    }

    // 5. Patched compile-time toolchain (> 20260200) or non-IntelLLVM (0) leaves cache untouched.
    {
        auto d1 = ggml_sycl_evaluate_persistent_cache_guard("1", nullptr, 20260300, "/usr/lib/libsycl.so.9");
        auto d2 = ggml_sycl_evaluate_persistent_cache_guard("1", nullptr, 0, "/usr/lib/libsycl.so.9");
        if (!check(d1.action == Action::NOOP_TOOLCHAIN_UNAFFECTED &&
                   d2.action == Action::NOOP_TOOLCHAIN_UNAFFECTED,
                   "patched or unknown non-IntelLLVM toolchain is unaffected")) {
            return false;
        }
    }

    // 6. Explicit opt-out GGML_SYCL_PERSISTENT_CACHE_GUARD=0 bypasses guard.
    {
        auto d = ggml_sycl_evaluate_persistent_cache_guard("1", "0", 20260200, "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9");
        if (!check(d.action == Action::BYPASSED_BY_USER,
                   "GGML_SYCL_PERSISTENT_CACHE_GUARD=0 bypasses guard")) {
            return false;
        }
    }

    return true;
}

static bool test_live_bf16_kernel_no_crash() {
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!check(backend != nullptr, "ggml_backend_sycl_init(0)")) {
        return false;
    }

    // Launch a real F32 -> BF16 copy kernel on SYCL0. Before this guard, launching
    // this binary with SYCL_CACHE_PERSISTENT=1 on oneAPI 2026.2.0 deterministically
    // segfaulted in libsycl PersistentDeviceCodeCache::getSortedImages().
    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor *  src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_tensor *  dst = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 32);
    ggml_tensor *  cpy = ggml_cpy(ctx, src, dst);
    ggml_cgraph *  gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!check(buf != nullptr, "alloc BF16 copy graph")) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    std::vector<float> in(32);
    for (size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<float>(i) * 0.5f - 4.0f;
    }
    ggml_backend_tensor_set(src, in.data(), 0, in.size() * sizeof(float));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    bool ok = check(st == GGML_STATUS_SUCCESS, "BF16 CPY graph compute succeeded");

    if (ok) {
        std::vector<ggml_bf16_t> out_bf16(32);
        ggml_backend_tensor_get(dst, out_bf16.data(), 0, out_bf16.size() * sizeof(ggml_bf16_t));
        for (size_t i = 0; i < in.size(); ++i) {
            const float got = ggml_bf16_to_fp32(out_bf16[i]);
            if (std::fabs(got - in[i]) > 1e-2f) {
                std::fprintf(stderr, "FAIL: BF16 mismatch at %zu: got %f want %f\n", i, got, in[i]);
                ok = false;
                break;
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return ok;
}

}  // namespace

int main() {
    if (!test_version_parsing()) {
        return 1;
    }
    if (!test_decision_matrix()) {
        return 1;
    }
    if (!test_live_bf16_kernel_no_crash()) {
        return 1;
    }
    std::printf("test-sycl-persistent-cache-guard: all cases PASS (guard_applied=%d)\n",
                ggml_sycl_persistent_cache_guard_applied() ? 1 : 0);
    return 0;
}
