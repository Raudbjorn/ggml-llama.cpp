//
// MIT license
// Copyright (C) 2026 Raudbjorn/ggml-llama.cpp contributors
// SPDX-License-Identifier: MIT
//
// Toolchain-scoped mitigation for intel/llvm#22853 (fixed upstream in intel/llvm#23200):
// libsycl's PersistentDeviceCodeCache::getSortedImages() dereferences EntriesBegin[0]
// without checking EntriesBegin == EntriesEnd when sorting device images. Any SYCL
// library using sycl::ext::oneapi::bfloat16 links Intel's BF16 devicelib SPIR-V images
// with zero kernel offload entries, causing deterministic SIGSEGV (rc=139) when
// SYCL_CACHE_PERSISTENT=1 on unpatched oneAPI releases (verified through 2026.2.0.20261001).
//
// No SYCL includes in this header: the check runs at library load before libsycl's lazy
// PersistentDeviceCodeCache::isEnabled() reads SYCL_CACHE_PERSISTENT, and is unit-tested
// independently of GPU/KMD state.

#pragma once

#include <string>

// Last IntelLLVM/oneAPI release version confirmed to ship unpatched getSortedImages()
// (oneAPI 2026.2.0.20261001 -> __INTEL_LLVM_COMPILER == 20260200).
inline constexpr int GGML_SYCL_PERSISTENT_CACHE_BUG_MAX_VERSION = 20260200;

enum class ggml_sycl_persistent_cache_action {
    NOOP_CACHE_DISABLED = 0,
    NOOP_TOOLCHAIN_UNAFFECTED,
    BYPASSED_BY_USER,
    DISABLED_FOR_AFFECTED_TOOLCHAIN,
};

struct ggml_sycl_persistent_cache_decision {
    ggml_sycl_persistent_cache_action action            = ggml_sycl_persistent_cache_action::NOOP_CACHE_DISABLED;
    int                               effective_version = 0;
    bool                              from_runtime_path = false;
};

// Parses a oneAPI release version segment (e.g. "/compiler/2026.2/lib/libsycl.so.9" -> 20260200,
// "/2026.3/lib/libsycl.so.9" -> 20260300) from a loaded libsycl shared-object path.
// Returns 0 when no YYYY.M / YYYY.MM version segment is found.
int ggml_sycl_parse_libsycl_oneapi_version(const std::string & libsycl_path);

// Pure decision helper for unit testing and production load-time application.
// Precedence:
//   1. If SYCL_CACHE_PERSISTENT is unset, empty, or "0": NOOP_CACHE_DISABLED.
//   2. Determine effective version from runtime libsycl path if present, else compiler_version.
//   3. If effective_version <= 0 or effective_version > GGML_SYCL_PERSISTENT_CACHE_BUG_MAX_VERSION:
//      NOOP_TOOLCHAIN_UNAFFECTED (leaves SYCL_CACHE_PERSISTENT untouched).
//   4. If GGML_SYCL_PERSISTENT_CACHE_GUARD == "0": BYPASSED_BY_USER.
//   5. Otherwise: DISABLED_FOR_AFFECTED_TOOLCHAIN (caller sets SYCL_CACHE_PERSISTENT=0).
ggml_sycl_persistent_cache_decision ggml_sycl_evaluate_persistent_cache_guard(
    const char *        sycl_cache_persistent,
    const char *        guard_override,
    int                 compiler_version,
    const std::string & loaded_libsycl_path);

// Inspects the current process's dynamic link map for libsycl.so (Linux) and returns its path,
// or empty string if unavailable.
std::string ggml_sycl_find_loaded_libsycl_path();

// Applies the guard against the current process environment (exposed for unit tests).
// Returns true when SYCL_CACHE_PERSISTENT was forced to "0".
bool ggml_sycl_apply_persistent_cache_guard_with(int compiler_version, const std::string & loaded_libsycl_path);

// Applies the guard once per process (invoked at library load).
void ggml_sycl_apply_persistent_cache_guard();

// True if the guard forced SYCL_CACHE_PERSISTENT=0 in this process.
bool ggml_sycl_persistent_cache_guard_applied();

// Flushes deferred load-time diagnostic messages through GGML_LOG_*.
void ggml_sycl_persistent_cache_guard_flush_log();
