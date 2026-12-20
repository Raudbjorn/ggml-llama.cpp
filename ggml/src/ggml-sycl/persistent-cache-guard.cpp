//
// MIT license
// Copyright (C) 2026 Raudbjorn/ggml-llama.cpp contributors
// SPDX-License-Identifier: MIT
//

#include "persistent-cache-guard.hpp"

#include "ggml-impl.h"

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#    include <link.h>
#endif

namespace {

constexpr const char * ENV_SYCL_CACHE_PERSISTENT = "SYCL_CACHE_PERSISTENT";
constexpr const char * ENV_GUARD_OVERRIDE        = "GGML_SYCL_PERSISTENT_CACHE_GUARD";

struct deferred_log_line {
    ggml_log_level level;
    std::string    text;
};

std::mutex                     g_log_mutex;
std::vector<deferred_log_line> g_deferred_logs;
std::atomic<bool>              g_guard_applied{ false };

void log_later(ggml_log_level level, std::string text) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_deferred_logs.push_back({ level, std::move(text) });
}

std::string fmt(const char * format, ...) {
    va_list ap;
    va_start(ap, format);
    va_list ap_copy;
    va_copy(ap_copy, ap);
    const int n = std::vsnprintf(nullptr, 0, format, ap_copy);
    va_end(ap_copy);
    if (n <= 0) {
        va_end(ap);
        return {};
    }
    std::string out(static_cast<size_t>(n) + 1, '\0');
    std::vsnprintf(out.data(), out.size(), format, ap);
    va_end(ap);
    out.resize(static_cast<size_t>(n));
    return out;
}

bool env_is_truthy(const char * val) {
    return val != nullptr && val[0] != '\0' && std::strcmp(val, "0") != 0;
}

bool env_is_zero(const char * val) {
    return val != nullptr && std::strcmp(val, "0") == 0;
}

void set_env_zero(const char * name) {
#if defined(_WIN32)
    _putenv_s(name, "0");
#else
    setenv(name, "0", 1);
#endif
}

int compiled_intel_llvm_version() {
#if defined(__INTEL_LLVM_COMPILER)
    return static_cast<int>(__INTEL_LLVM_COMPILER);
#else
    return 0;
#endif
}

std::string format_version_human(int version) {
    if (version <= 0) {
        return "unknown";
    }
    const int year  = version / 10000;
    const int minor = (version / 100) % 100;
    const int patch = version % 100;
    return fmt("%d.%d.%d (%d)", year, minor, patch, version);
}

#if defined(__linux__)
int find_libsycl_phdr_cb(struct dl_phdr_info * info, size_t, void * data) {
    if (info == nullptr || info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') {
        return 0;
    }
    const std::string name(info->dlpi_name);
    if (name.find("libsycl.so") != std::string::npos) {
        *static_cast<std::string *>(data) = name;
        return 1;
    }
    return 0;
}
#endif

}  // namespace

int ggml_sycl_parse_libsycl_oneapi_version(const std::string & libsycl_path) {
    if (libsycl_path.empty()) {
        return 0;
    }

    // Walk path segments separated by '/' or '\\' looking for "YYYY.M" or "YYYY.MM"
    // (e.g. /opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9 -> 20260200).
    size_t pos = 0;
    while (pos < libsycl_path.size()) {
        size_t end = libsycl_path.find_first_of("/\\", pos);
        if (end == std::string::npos) {
            end = libsycl_path.size();
        }
        const std::string seg = libsycl_path.substr(pos, end - pos);
        if (seg.size() >= 6 && seg.size() <= 10 && seg[4] == '.') {
            bool year_ok = true;
            for (int i = 0; i < 4; ++i) {
                if (!std::isdigit(static_cast<unsigned char>(seg[static_cast<size_t>(i)]))) {
                    year_ok = false;
                    break;
                }
            }
            if (year_ok) {
                const int year = std::stoi(seg.substr(0, 4));
                if (year >= 2020 && year <= 2099) {
                    size_t m_end = 5;
                    while (m_end < seg.size() && std::isdigit(static_cast<unsigned char>(seg[m_end]))) {
                        ++m_end;
                    }
                    if (m_end > 5 && m_end <= 7) {
                        const int minor = std::stoi(seg.substr(5, m_end - 5));
                        int       patch = 0;
                        bool      tail_ok = (m_end == seg.size());
                        if (!tail_ok && seg[m_end] == '.' && m_end + 1 < seg.size()) {
                            size_t p_end = m_end + 1;
                            while (p_end < seg.size() && std::isdigit(static_cast<unsigned char>(seg[p_end]))) {
                                ++p_end;
                            }
                            if (p_end > m_end + 1 && p_end == seg.size() && p_end - (m_end + 1) <= 2) {
                                patch   = std::stoi(seg.substr(m_end + 1, p_end - (m_end + 1)));
                                tail_ok = true;
                            }
                        }
                        if (tail_ok && minor >= 0 && minor <= 99 && patch >= 0 && patch <= 99) {
                            return year * 10000 + minor * 100 + patch;
                        }
                    }
                }
            }
        }
        pos = (end < libsycl_path.size()) ? end + 1 : libsycl_path.size();
    }
    return 0;
}

ggml_sycl_persistent_cache_decision ggml_sycl_evaluate_persistent_cache_guard(
        const char *        sycl_cache_persistent,
        const char *        guard_override,
        int                 compiler_version,
        const std::string & loaded_libsycl_path) {
    ggml_sycl_persistent_cache_decision decision;
    if (!env_is_truthy(sycl_cache_persistent)) {
        decision.action = ggml_sycl_persistent_cache_action::NOOP_CACHE_DISABLED;
        return decision;
    }

    const int runtime_ver = ggml_sycl_parse_libsycl_oneapi_version(loaded_libsycl_path);
    if (runtime_ver > 0) {
        decision.effective_version = runtime_ver;
        decision.from_runtime_path = true;
    } else {
        decision.effective_version = compiler_version;
        decision.from_runtime_path = false;
    }

    if (decision.effective_version <= 0 ||
        decision.effective_version > GGML_SYCL_PERSISTENT_CACHE_BUG_MAX_VERSION) {
        decision.action = ggml_sycl_persistent_cache_action::NOOP_TOOLCHAIN_UNAFFECTED;
        return decision;
    }

    if (env_is_zero(guard_override)) {
        decision.action = ggml_sycl_persistent_cache_action::BYPASSED_BY_USER;
        return decision;
    }

    decision.action = ggml_sycl_persistent_cache_action::DISABLED_FOR_AFFECTED_TOOLCHAIN;
    return decision;
}

std::string ggml_sycl_find_loaded_libsycl_path() {
    std::string found;
#if defined(__linux__)
    dl_iterate_phdr(find_libsycl_phdr_cb, &found);
#endif
    return found;
}

bool ggml_sycl_apply_persistent_cache_guard_with(int compiler_version, const std::string & loaded_libsycl_path) {
    const char * cache_val = std::getenv(ENV_SYCL_CACHE_PERSISTENT);
    const char * guard_val = std::getenv(ENV_GUARD_OVERRIDE);

    const ggml_sycl_persistent_cache_decision d =
        ggml_sycl_evaluate_persistent_cache_guard(cache_val, guard_val, compiler_version, loaded_libsycl_path);

    if (d.action == ggml_sycl_persistent_cache_action::DISABLED_FOR_AFFECTED_TOOLCHAIN) {
        set_env_zero(ENV_SYCL_CACHE_PERSISTENT);
        g_guard_applied.store(true);
        log_later(
            GGML_LOG_LEVEL_WARN,
            fmt("%s: detected SYCL_CACHE_PERSISTENT=%s with affected Intel oneAPI SYCL runtime %s (%s): "
                "forced SYCL_CACHE_PERSISTENT=0 to prevent libsycl PersistentDeviceCodeCache::getSortedImages "
                "SIGSEGV on empty BF16 devicelib offload images (intel/llvm#22853, fixed upstream in #23200; "
                "see docs/backend/SYCL.md). Set GGML_SYCL_PERSISTENT_CACHE_GUARD=0 to opt out.\n",
                __func__,
                cache_val != nullptr ? cache_val : "",
                format_version_human(d.effective_version).c_str(),
                d.from_runtime_path ? loaded_libsycl_path.c_str() : "compile-time __INTEL_LLVM_COMPILER"));
        return true;
    }

    if (d.action == ggml_sycl_persistent_cache_action::BYPASSED_BY_USER) {
        log_later(
            GGML_LOG_LEVEL_WARN,
            fmt("%s: SYCL_CACHE_PERSISTENT=%s left enabled on affected Intel oneAPI SYCL runtime %s "
                "because GGML_SYCL_PERSISTENT_CACHE_GUARD=0 was set (intel/llvm#22853 SIGSEGV may occur "
                "when BF16 SYCL kernels run).\n",
                __func__,
                cache_val != nullptr ? cache_val : "",
                format_version_human(d.effective_version).c_str()));
    }

    return false;
}

void ggml_sycl_apply_persistent_cache_guard() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_sycl_apply_persistent_cache_guard_with(
            compiled_intel_llvm_version(),
            ggml_sycl_find_loaded_libsycl_path());
    });
}

bool ggml_sycl_persistent_cache_guard_applied() {
    return g_guard_applied.load();
}

void ggml_sycl_persistent_cache_guard_flush_log() {
    std::vector<deferred_log_line> lines;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        lines.swap(g_deferred_logs);
    }
    for (const auto & entry : lines) {
        ggml_log_internal(entry.level, "%s", entry.text.c_str());
    }
}

namespace {
struct ggml_sycl_persistent_cache_guard_loader {
    ggml_sycl_persistent_cache_guard_loader() { ggml_sycl_apply_persistent_cache_guard(); }
} const g_ggml_sycl_persistent_cache_guard_loader [[maybe_unused]];
}  // namespace
