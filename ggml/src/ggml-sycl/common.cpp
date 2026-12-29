//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "common.hpp"
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <sycl/backend.hpp>
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#endif

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

thread_local int g_sycl_current_device_id = -1;

static std::atomic<bool> g_sycl_device_lost[GGML_SYCL_MAX_DEVICES] = {};

bool ggml_sycl_device_is_lost(int device) {
  if (device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
    return false;
  }
  return g_sycl_device_lost[device].load(std::memory_order_acquire);
}

void ggml_sycl_device_mark_lost(int device, bool lost) {
  if (device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
    return;
  }
  g_sycl_device_lost[device].store(lost, std::memory_order_release);
}

int get_current_device_id() {
  if (g_sycl_current_device_id >= 0) {
    return g_sycl_current_device_id;
  }
  g_sycl_current_device_id = static_cast<int>(dpct::dev_mgr::instance().current_device_id());
  return g_sycl_current_device_id;
}

void* ggml_sycl_host_malloc(size_t size) try {
  if (getenv("GGML_SYCL_NO_PINNED") != nullptr) {
    return nullptr;
  }

  void* ptr = (void*)sycl::malloc_host(size, dpct::get_in_order_queue());
  if (!ptr) {
    GGML_LOG_ERROR("WARNING: failed to allocate %.2f MB of pinned memory\n", size / 1024.0 / 1024.0);
    return nullptr;
  }

  return ptr;
} catch (sycl::exception const& exc) {
  GGML_LOG_ERROR("%s: SYCL host_malloc failed: %s\n", __func__, exc.what());
  return nullptr;
}

void ggml_sycl_host_free(void* ptr) try {
  if (!ptr) {
    return;
  }
  // Guardrail A: avoid blocking/aborting teardown on a lost device.
  if (ggml_sycl_device_is_lost(get_current_device_id())) {
    return;
  }
  sycl::free(ptr, dpct::get_in_order_queue());
} catch (sycl::exception const& exc) {
  GGML_LOG_ERROR("%s: SYCL host_free failed: %s\n", __func__, exc.what());
}

bool gpu_has_xmx(sycl::device &dev) {
    return dev.has(sycl::aspect::ext_intel_matrix);
}

int ggml_sycl_get_env(const char *env_name, int default_val) {
    char *user_device_string = getenv(env_name);
    int user_number = default_val;

    unsigned n;
    if (user_device_string != NULL &&
        sscanf(user_device_string, " %u", &n) == 1) {
        user_number = (int)n;
    } else {
        user_number = default_val;
    }
    return user_number;
}

int ggml_sycl_get_env_strict(const char * env_name, int default_val, int min_val, int max_val,
                             bool * is_explicit) {
    if (is_explicit != nullptr) {
        *is_explicit = false;
    }
    const char * env = getenv(env_name);
    if (env == nullptr || env[0] == '\0') {
        return default_val;
    }
    errno = 0;
    char * end = nullptr;
    const long parsed = strtol(env, &end, 10);
    if (errno == ERANGE || end == env || *end != '\0' ||
        parsed < (long) min_val || parsed > (long) max_val) {
        GGML_LOG_WARN("%s: ignoring invalid %s=\"%s\", using %d\n", __func__, env_name, env, default_val);
        return default_val;
    }
    if (is_explicit != nullptr) {
        *is_explicit = true;
    }
    return (int) parsed;
}

bool ggml_sycl_dnnl_deterministic() {
    static const bool deterministic = ggml_sycl_get_env("GGML_SYCL_DNNL_DETERMINISTIC", 1) != 0;
    return deterministic;
}

int64_t downsample_sycl_global_range(int64_t accumulate_block_num, int64_t block_size) {
  const int64_t max_range = std::numeric_limits<int>::max();
  int64_t sycl_down_blk_size = block_size;
  int64_t global_range = accumulate_block_num * sycl_down_blk_size;
  while(global_range > max_range) {
      sycl_down_blk_size /= 2;
      global_range = accumulate_block_num * sycl_down_blk_size;
  }
  return sycl_down_blk_size;
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static bool ggml_sycl_use_level_zero_device_alloc(sycl::queue &q) {
    return g_ggml_sycl_use_level_zero_api &&
        q.get_device().is_gpu() &&
        q.get_backend() == sycl::backend::ext_oneapi_level_zero;
}
#endif

// Device bytes allocated through ggml_sycl_malloc_device, per device and per pointer
static std::mutex g_ggml_sycl_dev_alloc_mutex;
static std::unordered_map<void *, std::pair<int, size_t>> g_ggml_sycl_dev_allocs;
static size_t g_ggml_sycl_dev_alloc_bytes[GGML_SYCL_MAX_DEVICES] = {};
// free memory reported when we had nothing allocated (0 = not taken yet)
static size_t g_ggml_sycl_dev_free_baseline[GGML_SYCL_MAX_DEVICES] = {};

// Use Level Zero zeMemAllocDevice to avoid sycl::malloc_device triggering
// DMA-buf/TTM system RAM staging in the xe kernel driver during multi-GPU inference.
static void * ggml_sycl_malloc_device_impl(size_t size, sycl::queue &q, ggml_sycl_mem_type type) {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    if (ggml_sycl_use_level_zero_device_alloc(q)) {
        void *ptr = nullptr;
        auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
#ifdef ZE_RELAXED_ALLOCATION_LIMITS_EXP_NAME
        ze_relaxed_allocation_limits_exp_desc_t relaxed_desc = {
            ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC,
            nullptr,
            ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE,
        };
        ze_device_mem_alloc_desc_t alloc_desc = {
            ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            &relaxed_desc,
            0,
            0,
        };
#else
        ze_device_mem_alloc_desc_t alloc_desc = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
#endif
        // request SYCL_BUFFER_ALIGNMENT so tensor offsets aligned to it stay aligned in absolute terms
        ze_result_t r = zeMemAllocDevice(ze_ctx, &alloc_desc, size, SYCL_BUFFER_ALIGNMENT, ze_dev, &ptr);
        if (r == ZE_RESULT_SUCCESS && ptr) {
            ggml_sycl_memtrace_add(type, ptr, size);
            return ptr;
        }
        ggml_sycl_memtrace_fail(type, size);
        return nullptr;
    }
#endif
    void * ptr = sycl::malloc_device(size, q);
    if (ptr == nullptr) {
        ggml_sycl_memtrace_fail(type, size);
        return nullptr;
    }
    ggml_sycl_memtrace_add(type, ptr, size);
    return ptr;
}

// The driver accepts device allocations beyond VRAM on these GPUs and moves the overflow to system RAM with no error.
// TODO: remove BMG once https://github.com/intel/compute-runtime/issues/1047 is fixed
static bool ggml_sycl_arch_overcommits_vram(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_pvc     || arch == gpu_arch::intel_gpu_pvc_vg;
}

// caller holds g_ggml_sycl_dev_alloc_mutex
static bool ggml_sycl_free_mem_enough(int device, size_t size, ggml_sycl_mem_type type) {
    const size_t allocated = g_ggml_sycl_dev_alloc_bytes[device];

    // Only model/split buffers are checked.
    const bool check    = g_ggml_sycl_vram_check && type == GGML_SYCL_MEM_BUFFER &&
                          ggml_sycl_arch_overcommits_vram(ggml_sycl_info().devices[device].hw_info.arch);
    const bool trace    = type == GGML_SYCL_MEM_BUFFER && ggml_sycl_memtrace_enabled();
    size_t free_mem = 0, total_mem = 0;
    if (check || trace) {
        sycl_get_mem_info(device, &free_mem, &total_mem);
    }
    if (trace) {
        ggml_sycl_memtrace_report_device("before buffer alloc", device, free_mem, total_mem);
    }
    if (check) {
        size_t & baseline = g_ggml_sycl_dev_free_baseline[device];
        if (allocated == 0) {
            baseline = free_mem;
        }
        // the drop in free memory since the baseline is ours once written, the rest of ours is not counted yet
        const size_t written   = baseline > free_mem ? baseline - free_mem : 0;
        const size_t unwritten = baseline && allocated > written ? allocated - written : 0;
        const size_t usable    = free_mem > unwritten ? free_mem - unwritten : 0;
        if (allocated + size > total_mem || size > usable) {
            GGML_LOG_ERROR("%s: SYCL%d: cannot allocate %zu MiB: %zu MiB already allocated, %zu MiB usable "
                           "(%zu MiB free of %zu MiB), set GGML_SYCL_VRAM_CHECK=0 to disable this check\n",
                           __func__, device, size >> 20, allocated >> 20, usable >> 20, free_mem >> 20, total_mem >> 20);
            return false;
        }
    }
    return true;
}

static void ggml_sycl_dev_alloc_record(void * ptr, int device, size_t size) {
    g_ggml_sycl_dev_allocs[ptr] = { device, size };
    g_ggml_sycl_dev_alloc_bytes[device] += size;
}

void * ggml_sycl_malloc_device(size_t size, sycl::queue &q, ggml_sycl_mem_type type) {
    const int device = (int) dpct::dev_mgr::instance().get_device_id(q.get_device());
    GGML_ASSERT(device >= 0 && device < GGML_SYCL_MAX_DEVICES);

    std::lock_guard<std::mutex> lock(g_ggml_sycl_dev_alloc_mutex);
    if (!ggml_sycl_free_mem_enough(device, size, type)) {
        ggml_sycl_memtrace_fail(type, size);
        return nullptr;
    }

    void * ptr = ggml_sycl_malloc_device_impl(size, q, type);
    if (ptr) {
        ggml_sycl_dev_alloc_record(ptr, device, size);
    }
    return ptr;
}

static int ggml_sycl_dev_alloc_untrack(void * ptr) {
    int alloc_device = -1;
    {
        std::lock_guard<std::mutex> lock(g_ggml_sycl_dev_alloc_mutex);
        auto it = g_ggml_sycl_dev_allocs.find(ptr);
        if (it != g_ggml_sycl_dev_allocs.end()) {
            alloc_device = it->second.first;
            g_ggml_sycl_dev_alloc_bytes[alloc_device] -= it->second.second;
            if (g_ggml_sycl_dev_alloc_bytes[alloc_device] == 0) {
                g_ggml_sycl_dev_free_baseline[alloc_device] = 0;
            }
            g_ggml_sycl_dev_allocs.erase(it);
        }
    }
    ggml_sycl_memtrace_del(ptr);
    return alloc_device;
}

void ggml_sycl_free_device(void *ptr, sycl::queue &q) {
    if (!ptr) return;
    const int alloc_device = ggml_sycl_dev_alloc_untrack(ptr);
    // Guardrail A: avoid blocking/crashing inside zeMemFree/sycl::free on a lost device.
    if (alloc_device >= 0 && ggml_sycl_device_is_lost(alloc_device)) {
        return;
    }
    try {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        if (ggml_sycl_use_level_zero_device_alloc(q)) {
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
            zeMemFree(ze_ctx, ptr);
            return;
        }
#endif
        sycl::free(ptr, q);
    } catch (sycl::exception const& exc) {
        GGML_LOG_ERROR("%s: SYCL free_device failed: %s\n", __func__, exc.what());
    }
}

void release_extra_gpu(ggml_tensor_extra_gpu * extra, std::vector<queue_ptr> streams) {
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        const bool dev_lost = ggml_sycl_device_is_lost(i);
        for (int64_t is = 0; is < GGML_SYCL_MAX_STREAMS; ++is) {
            if (extra->events[i][is] != nullptr) {
                if (!dev_lost) {
                    try {
                        dpct::destroy_event(extra->events[i][is]);
                    } catch (sycl::exception const& exc) {
                        GGML_LOG_ERROR("%s: SYCL destroy_event failed: %s\n", __func__, exc.what());
                    }
                }
                extra->events[i][is] = nullptr;
            }
        }
        if (extra->data_device[i] != nullptr && streams.size() > (size_t) i && streams[i] != nullptr) {
            if (!dev_lost) {
                try {
                    ggml_sycl_set_device(i);
                    streams[i]->wait();
                    ggml_sycl_free_device(extra->data_device[i], *(streams[i]));
                } catch (sycl::exception const& exc) {
                    GGML_LOG_ERROR("%s: SYCL free extra data_device failed: %s\n", __func__, exc.what());
                }
            } else {
                // Keep allocation accounting clean without touching the lost device.
                ggml_sycl_dev_alloc_untrack(extra->data_device[i]);
            }
            extra->data_device[i] = nullptr;
        }
    }
    delete extra;
}
