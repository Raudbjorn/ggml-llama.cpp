//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//


#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-tile.hpp"
#include "fattn-vec.hpp"
#include "fattn-xmx.hpp"
#include "fattn.hpp"
#include "fattn-onednn.hpp"
#include "fattn-sparse.hpp"
#include "fattn-dpas.hpp"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <tuple>

#ifdef GGML_SYCL_TESTING
#include "ggml-sycl-test.h"

// Pack every four-index combination, leaving the unused nibble set to catch leakage.
static constexpr bool check_turbo3_v_indices(int offset) {
    for (unsigned bits = 0; bits < 4096; ++bits) {
        unsigned low = 0;
        unsigned signs = offset ? 0x0f : 0xf0;
        for (int j = 0; j < 4; ++j) {
            const unsigned idx = (bits >> (3*j)) & 7;
            low |= (idx & 3) << (2*j);
            signs |= (idx >> 2) << (offset + j);
        }
        for (int j = 0; j < 4; ++j) {
            if (turbo3_v_index(low, signs, offset, j) != ((bits >> (3*j)) & 7)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(check_turbo3_v_indices(0));
static_assert(check_turbo3_v_indices(4));
#endif

bool ggml_sycl_fa_large_grf_variants() {
    return GGML_SYCL_FA_LARGE_GRF_VARIANTS != 0;
}

// Whole-value parse: ggml_sycl_get_env() takes a leading number and ignores the rest,
// which would turn "1junk" into mode 1 and "abc" into a silent 0. This knob promises a
// warning for anything it does not understand.
ggml_sycl_fa_grf_parse_result ggml_sycl_fa_large_grf_parse(const char * raw, bool variants_compiled,
                                                           ggml_sycl_fa_grf_mode * mode) {
    *mode = GGML_SYCL_FA_GRF_OFF;
    if (raw == nullptr || raw[0] == '\0') {
        return GGML_SYCL_FA_GRF_PARSE_UNSET;
    }
    char *     end = nullptr;
    const long v   = strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || v < GGML_SYCL_FA_GRF_OFF || v > GGML_SYCL_FA_GRF_TILE) {
        return GGML_SYCL_FA_GRF_PARSE_INVALID;
    }
    if (v != GGML_SYCL_FA_GRF_OFF && !variants_compiled) {
        return GGML_SYCL_FA_GRF_PARSE_NO_VARIANTS;
    }
    *mode = (ggml_sycl_fa_grf_mode) v;
    return GGML_SYCL_FA_GRF_PARSE_OK;
}

bool ggml_sycl_fa_large_grf_wanted(ggml_sycl_fa_grf_mode mode, bool tile_route, int64_t q_rows) {
    return mode == GGML_SYCL_FA_GRF_TILE && tile_route && q_rows > 1;
}

ggml_sycl_fa_grf_mode ggml_sycl_fa_large_grf_mode() {
    static const ggml_sycl_fa_grf_mode mode = [] {
        const char *          raw = getenv("GGML_SYCL_FA_LARGE_GRF");
        ggml_sycl_fa_grf_mode m   = GGML_SYCL_FA_GRF_OFF;
        switch (ggml_sycl_fa_large_grf_parse(raw, ggml_sycl_fa_large_grf_variants(), &m)) {
            case GGML_SYCL_FA_GRF_PARSE_INVALID:
                GGML_LOG_WARN("ggml_sycl_fa_large_grf_mode: ignoring invalid GGML_SYCL_FA_LARGE_GRF=\"%s\" (0 or 1)\n", raw);
                break;
            case GGML_SYCL_FA_GRF_PARSE_NO_VARIANTS:
                GGML_LOG_WARN("ggml_sycl_fa_large_grf_mode: GGML_SYCL_FA_LARGE_GRF=%s ignored: built without the "
                              "256-GRF FA variants (CMake GGML_SYCL_FA_LARGE_GRF=OFF)\n", raw);
                break;
            default:
                break;
        }
        return m;
    }();
    return mode;
}

int ggml_sycl_fa_large_grf_max_wg_per_cu(int device_max_wg_per_cu) {
    // An override that the device-info parser rejected fell back to the default, so it is
    // not an explicit choice and gets halved like the default.
    return ggml_sycl_max_wg_per_cu_is_explicit() ? device_max_wg_per_cu : std::max(1, device_max_wg_per_cu / 2);
}

// The 256-entry register file exists on Xe-HPG (DG2), Xe-HPC (PVC) and Xe2 (BMG, LNL);
// earlier generations have no large-GRF mode, and the kernel property would fail at JIT
// or submission instead of falling back. Measured on acm_g10 only; the other entries
// are on documentation. One warning per device when the request is ignored.
bool ggml_sycl_fa_large_grf_supported(int device) {
    static std::atomic<bool> warned[GGML_SYCL_MAX_DEVICES] = {};
    switch (ggml_sycl_info().devices[device].hw_info.arch) {
        case gpu_arch::intel_gpu_acm_g10:
        case gpu_arch::intel_gpu_acm_g11:
        case gpu_arch::intel_gpu_acm_g12:
        case gpu_arch::intel_gpu_pvc:
        case gpu_arch::intel_gpu_pvc_vg:
        case gpu_arch::intel_gpu_bmg_g21:
        case gpu_arch::intel_gpu_bmg_g31:
        case gpu_arch::intel_gpu_lnl_m:
            return true;
        default:
            break;
    }
    if (!warned[device].exchange(true)) {
        GGML_LOG_WARN("ggml_sycl_fa_large_grf_supported: GGML_SYCL_FA_LARGE_GRF ignored on SYCL%d: this architecture "
                      "has no 256-GRF mode (Xe-HPG, Xe-HPC or Xe2 needed)\n", device);
    }
    return false;
}


#define FATTN_VEC_CASE(D, type_K, type_V)                                                                        \
    {                                                                                                            \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16); \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16); \
        if (Q->ne[0] == (D) && type_K_okay && type_V_okay) {                                                     \
            if constexpr ((D) == 128 && (type_K) == GGML_TYPE_Q8_0 && (type_V) == GGML_TYPE_Q8_0) {              \
                const bool K_quants_first = ggml_sycl_tensor_is_kv_q8_quants_first(K);                                     \
                const bool V_quants_first = ggml_sycl_tensor_is_kv_q8_quants_first(V);                                     \
                GGML_ASSERT(K_quants_first == V_quants_first);                                                     \
                if (K_quants_first) {                                                                             \
                    ggml_sycl_flash_attn_ext_vec_case_q8_quants_first<D>(ctx, dst);                               \
                    return;                                                                                      \
                }                                                                                               \
            }                                                                                                   \
            ggml_sycl_flash_attn_ext_vec_case<D, type_K, type_V>(ctx, dst);                                      \
            return;                                                                                              \
        }                                                                                                       \
    }                                                                    \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \
    FATTN_VEC_CASE(512, type_K, type_V)       \

// Turbo blocks span 128 elements, so turbo K/V only supports head sizes that are
// multiples of 128 (see the D % 128 gate in ggml_sycl_get_best_fattn_kernel).
#define FATTN_VEC_CASES_TURBO_D(type_K, type_V) \
    FATTN_VEC_CASE(128, type_K, type_V)         \
    FATTN_VEC_CASE(256, type_K, type_V)         \
    FATTN_VEC_CASE(512, type_K, type_V)         \

static void ggml_sycl_flash_attn_ext_vec(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_SYCL_FA_ALL_QUANTS
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_F16)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
#else
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
#endif // GGML_SYCL_FA_ALL_QUANTS

#ifdef GGML_SYCL_TURBO_QUANT
    // Turbo KV cache type combos. Turbo blocks span 128 elements (D % 128 == 0
    // required), so every row here uses FATTN_VEC_CASES_TURBO_D (D in
    // {128,256,512}), never FATTN_VEC_CASES_ALL_D (which includes D=64).
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_F16,       GGML_TYPE_TURBO2_0)

    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_F16,       GGML_TYPE_TURBO3_0)

    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_F16,       GGML_TYPE_TURBO4_0)

    // q8_0 + turbo combos
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_Q8_0,      GGML_TYPE_TURBO2_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_0,  GGML_TYPE_Q8_0)

    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_Q8_0,      GGML_TYPE_TURBO3_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_0,  GGML_TYPE_Q8_0)

    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_Q8_0,      GGML_TYPE_TURBO4_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO4_0,  GGML_TYPE_Q8_0)

    // Cross-turbo K/V combos
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO2_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO4_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0)
    FATTN_VEC_CASES_TURBO_D(GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0)
#endif // GGML_SYCL_TURBO_QUANT

    GGML_ABORT("Not match KV type in vec");
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE,
    BEST_FATTN_KERNEL_VEC,
    BEST_FATTN_KERNEL_DPAS,
    BEST_FATTN_KERNEL_ONEDNN,
    BEST_FATTN_KERNEL_TILE,
    BEST_FATTN_KERNEL_XMX,
    BEST_FATTN_KERNEL_MKL,
};

static constexpr const char * fattn_route_names[] = { "NONE", "VEC", "DPAS", "ONEDNN", "TILE", "XMX", "MKL" };

struct ggml_sycl_fattn_profile_bucket {
    uint64_t launches = 0;
    uint64_t conversion_us = 0;
    uint64_t conversion_bytes = 0;
    uint64_t stage1_us = 0;
    uint64_t combine_us = 0;
    uint64_t gqa_ratio = 0;
    uint64_t repeated_packed_kv_bytes = 0;
    // Launch geometry of the most recent launch in this bucket. These are shapes,
    // not accumulators, so they record last-value-wins like gqa_ratio.
    uint64_t parallel_blocks = 0;
    uint64_t ntiles_total = 0;
    uint64_t blocks_total = 0;
    uint64_t work_items_total = 0;
    uint64_t max_wg_per_cu = 0;
    uint64_t nsm = 0;
};

class ggml_sycl_fattn_profile_collector {
public:
    ~ggml_sycl_fattn_profile_collector() {
        for (int route = 0; route < 2; ++route) {
            for (int layout = 0; layout < 2; ++layout) {
                const ggml_sycl_fattn_profile_bucket & bucket = buckets[route][layout];
                if (bucket.launches == 0) {
                    continue;
                }
                fprintf(
                    stderr,
                    "GGML_SYCL_FA_PROFILE: route=%s layout=%s launches=%llu "
                    "conversion_us=%llu conversion_bytes=%llu stage1_us=%llu "
                    "combine_us=%llu gqa=%llu repeated_packed_kv_bytes=%llu "
                    "parallel_blocks=%llu ntiles_total=%llu blocks_total=%llu "
                    "work_items_total=%llu max_wg_per_cu=%llu nsm=%llu\n",
                    route == 0 ? "VEC" : "TILE",
                    layout == 0 ? "canonical" : "quants-first",
                    (unsigned long long) bucket.launches,
                    (unsigned long long) bucket.conversion_us,
                    (unsigned long long) bucket.conversion_bytes,
                    (unsigned long long) bucket.stage1_us,
                    (unsigned long long) bucket.combine_us,
                    (unsigned long long) bucket.gqa_ratio,
                    (unsigned long long) bucket.repeated_packed_kv_bytes,
                    (unsigned long long) bucket.parallel_blocks,
                    (unsigned long long) bucket.ntiles_total,
                    (unsigned long long) bucket.blocks_total,
                    (unsigned long long) bucket.work_items_total,
                    (unsigned long long) bucket.max_wg_per_cu,
                    (unsigned long long) bucket.nsm);
            }
        }
        fflush(stderr);
    }

    void record(
        bool tile_route,
        bool quants_first,
        uint64_t conversion_us,
        uint64_t conversion_bytes,
        uint64_t stage1_us,
        uint64_t combine_us,
        uint64_t gqa_ratio,
        uint64_t repeated_packed_kv_bytes,
        uint64_t parallel_blocks,
        uint64_t ntiles_total,
        uint64_t blocks_total,
        uint64_t work_items_total,
        uint64_t max_wg_per_cu,
        uint64_t nsm) {
        std::lock_guard<std::mutex> lock(mutex);
        ggml_sycl_fattn_profile_bucket & bucket =
            buckets[tile_route ? 1 : 0][quants_first ? 1 : 0];
        bucket.launches++;
        bucket.conversion_us += conversion_us;
        bucket.conversion_bytes += conversion_bytes;
        bucket.stage1_us += stage1_us;
        bucket.combine_us += combine_us;
        bucket.gqa_ratio = gqa_ratio;
        bucket.repeated_packed_kv_bytes += repeated_packed_kv_bytes;
        bucket.parallel_blocks = parallel_blocks;
        bucket.ntiles_total = ntiles_total;
        bucket.blocks_total = blocks_total;
        bucket.work_items_total = work_items_total;
        bucket.max_wg_per_cu = max_wg_per_cu;
        bucket.nsm = nsm;
    }

private:
    std::mutex mutex;
    ggml_sycl_fattn_profile_bucket buckets[2][2] = {};
};

bool ggml_sycl_fattn_profile_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_SYCL_FA_PROFILE");
        return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

// Sync-free geometry table, keyed by route x phase. Values are shapes, so the last
// launch in each bucket wins; only the launch counter accumulates.
struct ggml_sycl_fattn_geometry_bucket {
    uint64_t launches = 0;
    char type_k[16] = {};
    uint64_t parallel_blocks = 0;
    uint64_t ntiles_total = 0;
    uint64_t blocks_total = 0;
    uint64_t work_items_total = 0;
    uint64_t max_wg_per_cu = 0;  // value the launch planned with (halved for 256 GRF)
    uint64_t nsm = 0;
    uint64_t stream_k = 0;
    uint64_t grf_size = 0;
};

class ggml_sycl_fattn_geometry_collector {
public:
    ~ggml_sycl_fattn_geometry_collector() {
        for (int route = 0; route < 2; ++route) {
            for (int phase = 0; phase < 2; ++phase) {
                const ggml_sycl_fattn_geometry_bucket & bucket = buckets[route][phase];
                if (bucket.launches == 0) {
                    continue;
                }
                fprintf(
                    stderr,
                    "GGML_SYCL_FA_GEOMETRY: route=%s phase=%s type_k=%s launches=%llu "
                    "parallel_blocks=%llu ntiles_total=%llu blocks_total=%llu "
                    "work_items_total=%llu max_wg_per_cu=%llu nsm=%llu stream_k=%llu grf=%llu\n",
                    route == 0 ? "VEC" : "TILE",
                    phase == 0 ? "decode" : "prefill",
                    bucket.type_k,
                    (unsigned long long) bucket.launches,
                    (unsigned long long) bucket.parallel_blocks,
                    (unsigned long long) bucket.ntiles_total,
                    (unsigned long long) bucket.blocks_total,
                    (unsigned long long) bucket.work_items_total,
                    (unsigned long long) bucket.max_wg_per_cu,
                    (unsigned long long) bucket.nsm,
                    (unsigned long long) bucket.stream_k,
                    (unsigned long long) bucket.grf_size);
            }
        }
        fflush(stderr);
    }

    void record(
        bool tile_route,
        bool decode,
        const char * type_k,
        uint64_t parallel_blocks,
        uint64_t ntiles_total,
        uint64_t blocks_total,
        uint64_t work_items_total,
        uint64_t max_wg_per_cu,
        uint64_t nsm,
        uint64_t stream_k,
        uint64_t grf_size) {
        std::lock_guard<std::mutex> lock(mutex);
        ggml_sycl_fattn_geometry_bucket & bucket =
            buckets[tile_route ? 1 : 0][decode ? 0 : 1];
        bucket.launches++;
        if (type_k != nullptr) {
            std::snprintf(bucket.type_k, sizeof(bucket.type_k), "%s", type_k);
        }
        bucket.parallel_blocks  = parallel_blocks;
        bucket.ntiles_total     = ntiles_total;
        bucket.blocks_total     = blocks_total;
        bucket.work_items_total = work_items_total;
        bucket.max_wg_per_cu    = max_wg_per_cu;
        bucket.nsm              = nsm;
        bucket.stream_k         = stream_k;
        bucket.grf_size         = grf_size;
    }

private:
    std::mutex mutex;
    ggml_sycl_fattn_geometry_bucket buckets[2][2] = {};
};

void ggml_sycl_fattn_profile_record_geometry(
    bool tile_route,
    bool decode,
    const char * type_k,
    uint64_t parallel_blocks,
    uint64_t ntiles_total,
    uint64_t blocks_total,
    uint64_t work_items_total,
    uint64_t max_wg_per_cu,
    uint64_t nsm,
    uint64_t stream_k,
    uint64_t grf_size) {
    static ggml_sycl_fattn_geometry_collector collector;
    collector.record(
        tile_route,
        decode,
        type_k,
        parallel_blocks,
        ntiles_total,
        blocks_total,
        work_items_total,
        max_wg_per_cu,
        nsm,
        stream_k,
        grf_size);
}

void ggml_sycl_fattn_profile_record(
    bool tile_route,
    bool quants_first,
    uint64_t conversion_us,
    uint64_t conversion_bytes,
    uint64_t stage1_us,
    uint64_t combine_us,
    uint64_t gqa_ratio,
    uint64_t repeated_packed_kv_bytes,
    uint64_t parallel_blocks,
    uint64_t ntiles_total,
    uint64_t blocks_total,
    uint64_t work_items_total,
    uint64_t max_wg_per_cu,
    uint64_t nsm) {
    static ggml_sycl_fattn_profile_collector collector;
    collector.record(
        tile_route,
        quants_first,
        conversion_us,
        conversion_bytes,
        stage1_us,
        combine_us,
        gqa_ratio,
        repeated_packed_kv_bytes,
        parallel_blocks,
        ntiles_total,
        blocks_total,
        work_items_total,
        max_wg_per_cu,
        nsm);
}

static void ggml_sycl_log_fattn_route(best_fattn_kernel route, const ggml_tensor * dst) {
    if (!ggml_sycl_fattn_profile_enabled() || route == BEST_FATTN_KERNEL_NONE) {
        return;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool is_decode = Q->ne[1] == 1;
    const bool K_quants_first =
        K->type == GGML_TYPE_Q8_0 && ggml_sycl_tensor_is_kv_q8_quants_first(K);
    const bool V_quants_first =
        V->type == GGML_TYPE_Q8_0 && ggml_sycl_tensor_is_kv_q8_quants_first(V);
    // A prefix fill can take the same route as the timed turn at a different padded KV length.
    auto shape = std::make_tuple(route, Q->ne[1], K->ne[1], K->ne[0], Q->ne[2], K->ne[2],
                                 K->type, V->type, K_quants_first, V_quants_first);
    static thread_local decltype(shape) last;
    if (shape == last) {
        return;
    }
    last = shape;

    // llama-bench suppresses GGML_LOG_INFO in JSON mode; trace output must bypass its callback.
    fprintf(
        stderr,
        "GGML_SYCL_FA_ROUTE: route=%s phase=%s q_tokens=%lld head_dim=%lld gqa=%lld "
        "type_k=%s type_v=%s k_quants_first=%d v_quants_first=%d kv_tokens=%lld\n",
        fattn_route_names[route],
        is_decode ? "decode" : "prefill",
        (long long) Q->ne[1],
        (long long) K->ne[0],
        (long long) (Q->ne[2] / K->ne[2]),
        ggml_type_name(K->type),
        ggml_type_name(V->type),
        K_quants_first ? 1 : 0,
        V_quants_first ? 1 : 0,
        (long long) K->ne[1]);
    fflush(stderr);
}

static bool ggml_sycl_fattn_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#ifndef GGML_SYCL_FA_ALL_QUANTS
            return false;
#endif // GGML_SYCL_FA_ALL_QUANTS
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mkl_fa_debug_enabled() {
    static const bool enabled = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DEBUG", 0) == 1;
    return enabled;
}

static bool ggml_sycl_fa_xmx_enabled() {
    // Presence-only semantics per docs/backend/SYCL.md (any set value enables XMX).
    static const bool enabled = std::getenv("GGML_SYCL_FA_XMX") != nullptr;
    return enabled;
}

static best_fattn_kernel fattn_route_turbo(const int device, const gpu_arch arch, const ggml_tensor * dst,
                                           const bool allow_onednn, const bool bias_indexed,
                                           const bool K_quants_first, const bool V_quants_first,
                                           const bool xmx_features_ok) {
#ifndef GGML_SYCL_TURBO_QUANT
    GGML_UNUSED(device);
    GGML_UNUSED(arch);
    GGML_UNUSED(dst);
    GGML_UNUSED(allow_onednn);
    GGML_UNUSED(bias_indexed);
    GGML_UNUSED(K_quants_first);
    GGML_UNUSED(V_quants_first);
    GGML_UNUSED(xmx_features_ok);
    return BEST_FATTN_KERNEL_NONE;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    // VEC and opt-in XMX decode Turbo KV and back up oneDNN prefill.
    const auto supported = [](ggml_type type) {
        // Match the compiled VEC pairs, not the full CPU turbo family.
        return ggml_sycl_is_turbo_kv_type(type) || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
    };
    const int64_t d = Q->ne[0];
    if (!supported(K->type) || !supported(V->type) || K_quants_first || V_quants_first ||
        bias_indexed || (mask && mask->ne[2] != 1) || d != K->ne[0] || d != V->ne[0] ||
        (d != 128 && d != 256 && d != 512)) {
        return BEST_FATTN_KERNEL_NONE;
    }
    const bool xmx_ok = ggml_sycl_fa_xmx_enabled() && xmx_features_ok && K->type == V->type && d <= 256;
    // VEC reads a whole work-group of K/V rows per iteration, without a checked tail.
    const int sparse_v_mode = ggml_sycl_can_skip_v(V->type, Q->ne[1]) ? ggml_sycl_turbo_sparse_v_mode() : 0;
    const int nthreads = d == 512 ? 128 : ggml_sycl_fattn_vec_get_nthreads_device(arch, sparse_v_mode);
    const bool vec_ok = K->ne[1] % nthreads == 0;
    // oneDNN only where XMX or VEC can take over if the partition is declined or execute throws.
    if (allow_onednn && (xmx_ok || vec_ok) && Q->ne[1] >= 32 &&
        !ggml_sycl_flash_attn_ext_onednn_failed(device) && ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }
    if (xmx_ok) {
        return BEST_FATTN_KERNEL_XMX;
    }
    return vec_ok ? BEST_FATTN_KERNEL_VEC : BEST_FATTN_KERNEL_NONE;
#endif
}

// MKL path: XMX-accelerated GEMM for prompt processing (all KV cache types).
// The MKL kernel converts non-F16 K/V to F16 via to_fp16_sycl before GEMM,
// so quantized, F16, BF16, and F32 caches all benefit from XMX acceleration.
// Activates automatically when flash-attn is enabled (--flash-attn on or -fa)
// and n_kv >= 1024. Falls through to TILE/VEC for ALiBi, logit softcap,
// and mismatched batch dimensions (unsupported by the MKL kernel).
// Set GGML_SYCL_ENABLE_MKL_FA=0 to force TILE/VEC path for A/B testing.
// Note: MKL GEMM calls are incompatible with SYCL graph capture replay.
static best_fattn_kernel fattn_route_mkl(const ggml_tensor * dst, const int gqa_ratio,
                                         const float max_bias, const float logit_softcap,
                                         const bool bias_indexed, const bool kv_types_ok) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const bool standard_shape = Q->ne[0] >= 64 && Q->ne[0] <= 512 &&
        Q->ne[0] % 64 == 0 && Q->ne[0] == V->ne[0];
    // GLM-4.7 Flash's MLA shape is already expressible by the MKL pipeline:
    // KQ GEMM uses DKQ=576 while VKQ and output use DV=512. Keep this narrow
    // until other mismatched K/V shapes have independent correctness data.
    const bool glm_mla_shape = Q->ne[0] == 576 && K->ne[0] == 576 &&
        V->ne[0] == 512 && gqa_ratio == 20 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16;

    if (g_ggml_sycl_enable_mkl_fa != 1 || !kv_types_ok || bias_indexed || !mask || sinks || gqa_ratio < 2 ||
        !(standard_shape || glm_mla_shape) ||
        Q->ne[1] < 32 || K->ne[1] < 1024 ||
        max_bias != 0.0f || logit_softcap != 0.0f ||
        !(Q->ne[3] == K->ne[3] || K->ne[3] == 1)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // F16 K/V strides must be a multiple of ne[0]*2 (the natural row size
    // in bytes). This passes both dense (nb1 == ne0*2) and interleaved
    // (nb1 == H * ne0*2). Only pathological test strides like nb1=32 or
    // nb1=75 for ne0=40 fall through to TILE.
    for (const ggml_tensor * t : {K, V}) {
        const bool glm_v_stride = glm_mla_shape && t == V &&
            V->view_src && V->nb[1] == K->nb[1];
        if (!glm_v_stride && t->type == GGML_TYPE_F16 &&
                t->nb[1] % (t->ne[0] * 2) != 0) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
    return BEST_FATTN_KERNEL_MKL;
}

static best_fattn_kernel fattn_route_decode_vec_or_tile(const gpu_arch arch, const ggml_tensor * Q,
                                                        const ggml_tensor * K, const ggml_tensor * V,
                                                        const bool can_use_vector_kernel,
                                                        const bool gqa_opt_applies) {
    if (!can_use_vector_kernel) {
        return BEST_FATTN_KERNEL_TILE;
    }
    if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
        if (Q->ne[1] == 1) {
            // BMG (D=256) and Alchemist (D=128, 256): single-query f16 decode runs
            // substantially faster on VEC than on GQA-optimized TILE (+37%..+40% on A770).
            const bool bmg_vec_decode = (arch == gpu_arch::intel_gpu_bmg_g21 ||
                                         arch == gpu_arch::intel_gpu_bmg_g31) && Q->ne[0] == 256;
            const bool acm_vec_decode = (arch == gpu_arch::intel_gpu_acm_g10 ||
                                         arch == gpu_arch::intel_gpu_acm_g11 ||
                                         arch == gpu_arch::intel_gpu_acm_g12) &&
                                        (Q->ne[0] == 128 || Q->ne[0] == 256);
            if (bmg_vec_decode || acm_vec_decode || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    } else if (Q->ne[1] <= 2) {
        // TILE is faster for quantized KV decode on Xe2 (BMG); keep VEC on untested archs
        if (arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31) {
            return BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_VEC;
    }
    return BEST_FATTN_KERNEL_TILE;
}

// allow_onednn = false picks the native kernel that recovers a declined or failed oneDNN SDPA.
static best_fattn_kernel ggml_sycl_get_best_fattn_kernel(const int device, const ggml_tensor * dst,
                                                         bool allow_onednn = true) {
#ifndef SYCL_FLASH_ATTN
    GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// SYCL_FLASH_ATTN

    if(!g_ggml_sycl_enable_flash_attention) return BEST_FATTN_KERNEL_NONE;

    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    const bool direct_kv_rows_tile =
        kv_rows != nullptr && ggml_sycl_flash_attn_ext_kv_rows_use_direct_tile(dst);
    if (kv_rows != nullptr && !direct_kv_rows_tile) {
        ggml_tensor K_g;
        ggml_tensor V_g;
        ggml_tensor dst_g;
        if (!ggml_sycl_flash_attn_ext_kv_rows_make_view(dst, K_g, V_g, dst_g)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        return ggml_sycl_get_best_fattn_kernel(device, &dst_g, allow_onednn);
    }
    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    // The XMX FA kernel ignores ALiBi (max_bias), logit soft-capping, attention
    // sinks (src[4]) and multi-sequence batches (ne[3] > 1). Route any of those to
    // the existing VEC/TILE kernels so GGML_SYCL_FA_XMX cannot silently change results.
    const auto arch = ggml_sycl_info().devices[device].hw_info.arch;
    const bool xmx_features_ok = GGML_SYCL_FA_XMX_BUILD &&
        (arch == gpu_arch::intel_gpu_acm_g10 || arch == gpu_arch::intel_gpu_acm_g11 ||
         arch == gpu_arch::intel_gpu_acm_g12 || arch == gpu_arch::intel_gpu_arl_h) &&
        max_bias == 0.0f && logit_softcap == 0.0f && dst->src[4] == nullptr &&
        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 && (mask == nullptr || mask->ne[3] == 1);

    // The GQA-optimized TILE variant handles a trailing partial chunk (out-of-bounds
    // checked iteration), so n_kv no longer needs to be a multiple of FATTN_KQ_STRIDE.
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f;

    const bool K_quants_first = K->type == GGML_TYPE_Q8_0 && ggml_sycl_tensor_is_kv_q8_quants_first(K);
    const bool V_quants_first = V->type == GGML_TYPE_Q8_0 && ggml_sycl_tensor_is_kv_q8_quants_first(V);
    if (ggml_type_is_turbo(K->type) || ggml_type_is_turbo(V->type)) {
        return fattn_route_turbo(device, arch, dst, allow_onednn, bias_indexed,
                                 K_quants_first, V_quants_first, xmx_features_ok);
    }

    const bool kv_types_ok = ggml_sycl_fattn_kv_type_supported(K->type) && ggml_sycl_fattn_kv_type_supported(V->type);

    // Prefer fused oneDNN SDPA over oneMKL FA when supported: oneDNN runs systolic SDPA
    // in a single fused partition (up to 1.96x faster than parallel MKL FA on Arc A770).
    // MKL FA remains the fallback for unsupported shapes (e.g. MLA 576/512) or GGML_SYCL_FA_ONEDNN=0.
    if (!direct_kv_rows_tile && allow_onednn && Q->ne[1] >= 32 && !ggml_sycl_flash_attn_ext_onednn_failed(device) &&
        ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }

    if (!direct_kv_rows_tile &&
        fattn_route_mkl(dst, gqa_ratio, max_bias, logit_softcap, bias_indexed, kv_types_ok) == BEST_FATTN_KERNEL_MKL) {
        return BEST_FATTN_KERNEL_MKL;
    }
    if (!kv_types_ok) {
        return BEST_FATTN_KERNEL_NONE;
    }

    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            // TILE only supports DKQ=576, DV=512 when gqa_ratio is a multiple of 4
            if (!gqa_opt_applies || gqa_ratio % 4 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    // TILE and VEC implement softcap only for head sizes 128 and 256; for other sizes the kernel returns early.
    if (logit_softcap != 0.0f && V->ne[0] != 128 && V->ne[0] != 256) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // The indexed bias is supported for head size 128, and 64 without softcap, as in CUDA's kernel selection.
    if (bias_indexed && (K->ne[0] != V->ne[0] || !(K->ne[0] == 128 || (K->ne[0] == 64 && logit_softcap == 0.0f)))) {
        return BEST_FATTN_KERNEL_NONE;
    }

#ifndef GGML_SYCL_FA_ALL_QUANTS
    if (K->type != V->type) {
        return BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_SYCL_FA_ALL_QUANTS

    if (mask && mask->ne[2] != 1) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // only the tile kernel implements the indexed bias or direct kv_rows indirection
    if (bias_indexed || direct_kv_rows_tile) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // BF16 is excluded: the VEC kernel has no BF16 template (it needs GGML_SYCL_FA_ALL_QUANTS for non-F16/Q4_0/Q8_0).
    const bool has_bf16 = (K->type == GGML_TYPE_BF16 || V->type == GGML_TYPE_BF16);
    const bool can_use_vector_kernel = Q->ne[0] <= 512 && Q->ne[0] % 64 == 0 && K->ne[1] % FATTN_KQ_STRIDE == 0
        && !has_bf16 && (!(K_quants_first || V_quants_first) ||
                         (K_quants_first && V_quants_first && K->ne[0] == 128));
    // TILE's quantized staging uses the source-aware non-contiguous converter,
    // so both canonical and quants-first q8_0 rows are supported here.
    const bool force_q8_gqa_tile =
        g_ggml_sycl_fa_q8_gqa_tile == 1 &&
        Q->ne[1] == 1 &&
        K->ne[0] == 128 &&
        K->type == GGML_TYPE_Q8_0 &&
        V->type == GGML_TYPE_Q8_0 &&
        gqa_opt_applies &&
        gqa_ratio >= 2;
    if (force_q8_gqa_tile) {
        return BEST_FATTN_KERNEL_TILE;
    }
    const bool force_vec_standard =
        g_ggml_sycl_fa_force_vec_standard == 1 &&
        Q->ne[1] == 1 &&
        K->ne[0] == 128 &&
        K->type == V->type &&
        (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_Q8_0) &&
        can_use_vector_kernel;
    if (force_vec_standard) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // XMX (DPAS) path -- opt-in via GGML_SYCL_FA_XMX. Scope: f16 or q8_0 KV,
    // D in {128, 256}, additive mask (ne[2]==1). The math is validated
    // (docs/research/xmx_fa_*.cpp) and oracle-gated; off by default. D=512 is
    // excluded (staging tiles exceed the 64KB SLM budget).
    const bool xmx_kv_ok =
        (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_Q8_0) &&
        K->type == V->type &&
        !K_quants_first && !V_quants_first;
    if (ggml_sycl_fa_xmx_enabled() && xmx_features_ok && xmx_kv_ok && (Q->ne[0] == 128 || Q->ne[0] == 256)) {
        return BEST_FATTN_KERNEL_XMX;
    }

    // Xe2 DPAS consumes the canonical q4_0/q8_0 blocks directly, without staging K and V.
    if (!K_quants_first && !V_quants_first && ggml_sycl_flash_attn_ext_dpas_supported(device, dst)) {
        return BEST_FATTN_KERNEL_DPAS;
    }

    return fattn_route_decode_vec_or_tile(arch, Q, K, V, can_use_vector_kernel, gqa_opt_applies);
}

bool ggml_backend_sycl_flash_attn_ext_uses_mkl(int device, const ggml_tensor * op) {
    return op && op->op == GGML_OP_FLASH_ATTN_EXT &&
        ggml_sycl_get_best_fattn_kernel(device, op) == BEST_FATTN_KERNEL_MKL;
}

#ifdef GGML_SYCL_TESTING
bool ggml_backend_sycl_test_onednn_enabled(int device, int64_t n_kv) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn && ggml_sycl_dnnl_has_optimized_gemm(device) &&
           (g_ggml_sycl_fa_onednn_max_kv <= 0 || n_kv <= g_ggml_sycl_fa_onednn_max_kv);
#else
    GGML_UNUSED(device);
    GGML_UNUSED(n_kv);
    return false;
#endif
}

bool ggml_backend_sycl_test_uses_onednn(int device, const ggml_tensor * op) {
    return op && op->op == GGML_OP_FLASH_ATTN_EXT &&
           ggml_sycl_get_best_fattn_kernel(device, op) == BEST_FATTN_KERNEL_ONEDNN;
}
#endif

static void ggml_sycl_fattn_run(ggml_backend_sycl_context & ctx, ggml_tensor * dst, best_fattn_kernel route) {
    switch (route) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("Not support Flash-Attention");
        case BEST_FATTN_KERNEL_ONEDNN:
            // guarded: ggml_sycl_flash_attn_ext_onednn() is only defined under GGML_SYCL_DNNL;
            // the reference must be compiled out here or the GGML_SYCL_DNNL=0 build fails to link.
#if GGML_SYCL_DNNL
            ggml_sycl_flash_attn_ext_onednn(ctx, dst);
#endif
            break;
        case BEST_FATTN_KERNEL_TILE:
            ggml_sycl_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_sycl_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_DPAS:
            ggml_sycl_flash_attn_ext_dpas(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_XMX:
#if GGML_SYCL_FA_XMX_BUILD
            ggml_sycl_flash_attn_ext_xmx(ctx, dst);
#else
            GGML_ABORT("sub-group 8 XMX flash attention not compiled");
#endif
            break;
        case BEST_FATTN_KERNEL_MKL:
            ggml_sycl_flash_attn_ext_mkl(ctx, dst);
            break;
    }
}

void ggml_sycl_flash_attn_ext_onednn_fallback(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const best_fattn_kernel route = ggml_sycl_get_best_fattn_kernel(ctx.device, dst, /*allow_onednn=*/false);
    // TILE when no native route exists: the behaviour before the router chose the fallback
    ggml_sycl_fattn_run(ctx, dst, route == BEST_FATTN_KERNEL_NONE ? BEST_FATTN_KERNEL_TILE : route);
}

// n_kv watchdog: log when n_kv differs from the last FA call with
// the same D -- helps detect cache-truncation issues.
static void fattn_debug_log_nkv(const best_fattn_kernel route, const ggml_tensor * dst) {
    if (!ggml_sycl_mkl_fa_debug_enabled()) {
        return;
    }
    const ggml_tensor * K_dbg = dst->src[1];
    const ggml_tensor * V_dbg = dst->src[2];
    static int64_t last_nkv_d256 = 0;
    static int64_t last_nkv_d512 = 0;
    static int     fa_call_seq   = 0;
    fa_call_seq++;
    const int64_t cur_nkv = K_dbg->ne[1];
    const int     Dk      = (int) K_dbg->ne[0];
    const char *  kname   = fattn_route_names[route];
    int64_t       delta   = 0;
    if (Dk == 256) {
        delta         = cur_nkv - last_nkv_d256;
        last_nkv_d256 = cur_nkv;
    } else if (Dk == 512) {
        delta         = cur_nkv - last_nkv_d512;
        last_nkv_d512 = cur_nkv;
    }
    GGML_LOG_INFO("[FA-DISP] #%d %s D=%d n_kv=%lld delta=%lld V_ne1=%lld\n",
                  fa_call_seq, kname, Dk, (long long) cur_nkv, (long long) delta,
                  (long long) V_dbg->ne[1]);
}

// Output fingerprint (GGML_SYCL_MKL_FA_DIAG=1): copy first 64 float output
// values to host for comparing MKL vs TILE (GGML_SYCL_ENABLE_MKL_FA=0).
// Only fingerprints the first 6 FA calls with n_kv >= 1024.
static void fattn_diag_fingerprint(ggml_backend_sycl_context & ctx, const best_fattn_kernel route,
                                   const ggml_tensor * dst) {
    static const bool fa_diag       = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DIAG", 0) == 1;
    static int        fa_diag_count = 0;
    if (!fa_diag || fa_diag_count >= 6) {
        return;
    }
    const ggml_tensor * K_diag = dst->src[1];
    const ggml_tensor * V_diag = dst->src[2];
    const ggml_tensor * Q_diag = dst->src[0];
    dpct::queue_ptr     q      = ctx.stream();
    if (K_diag->ne[1] < 1024 ||
        q->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) {
        return;
    }
    fa_diag_count++;
    float diag_buf[64];
    q->memcpy(diag_buf, dst->data, sizeof(diag_buf));
    q->wait();
    const char * kname = fattn_route_names[route];
    GGML_LOG_INFO("[FA-DIAG] #%d %s D=%d n_kv=%lld n_q=%lld n_qh=%lld n_kvh=%lld K=%s V=%s "
                  "nb1=%zu nb2=%zu first 64 floats:\n",
                  fa_diag_count, kname, (int) K_diag->ne[0], (long long) K_diag->ne[1],
                  (long long) Q_diag->ne[1], (long long) Q_diag->ne[2], (long long) K_diag->ne[2],
                  ggml_type_name(K_diag->type), ggml_type_name(V_diag->type),
                  K_diag->nb[1], K_diag->nb[2]);
    static_assert(sizeof(uint32_t) == sizeof(float), "unexpected float size");
    for (int i = 0; i < 64; i += 8) {
        uint32_t bits[8];
        std::memcpy(bits, &diag_buf[i], sizeof(bits));
        GGML_LOG_INFO("  [%2d] %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
                      " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
                      i, bits[0], bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7]);
    }
}

void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];
    if (K && Q && K->ne[0] != Q->ne[0] && Q->ne[0] > 0 && K->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (K->ne[0] * K->ne[2]) / d;
        K->ne[0] = d;
        K->ne[2] = n_heads;
    }
    if (V && Q && V->ne[0] != Q->ne[0] && Q->ne[0] > 0 && V->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (V->ne[0] * V->ne[2]) / d;
        V->ne[0] = d;
        V->ne[2] = n_heads;
    }

    // K/V row lists (src[5], e.g. qwen4exp QSA and unified-KV slices) are gathered
    // without host synchronization and re-dispatched here.
    if (ggml_sycl_flash_attn_ext_kv_rows(ctx, dst)) {
        return;
    }

    // sparse nodes are gathered down to n_kv_max rows and re-dispatched here
    if (ggml_sycl_flash_attn_ext_sparse(ctx, dst)) {
        return;
    }

    const best_fattn_kernel route =
        ggml_sycl_get_best_fattn_kernel(ggml_sycl_get_device(), dst);
    ggml_sycl_log_fattn_route(route, dst);
    fattn_debug_log_nkv(route, dst);

    ggml_sycl_fattn_run(ctx, dst, route);
    fattn_diag_fingerprint(ctx, route, dst);
}

bool ggml_sycl_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    // Turbo KV runs on the VEC kernel. The historical veto here (IGC hang + garbage
    // output) traced to vec_dot_fattn_vec_KQ_turbo_generic reading Q_v as a full
    // row instead of the caller's per-thread register slice; fixed in fattn-common.hpp.
    return ggml_sycl_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

bool ggml_sycl_flash_attn_ext_uses_library(int device, const ggml_tensor * dst) {
    const best_fattn_kernel kernel = ggml_sycl_get_best_fattn_kernel(device, dst);
    return kernel == BEST_FATTN_KERNEL_ONEDNN || kernel == BEST_FATTN_KERNEL_MKL;
}

static uintptr_t ggml_sycl_fattn_reserve_halves(ggml_sycl_fattn_extra & extra, size_t n_halves) {
    if (n_halves == 0) {
        return 0;
    }
    extra.end = GGML_PAD(extra.end, SYCL_BUFFER_ALIGNMENT);
    const uintptr_t block = extra.end;
    extra.end += n_halves * sizeof(sycl::half);
    return block;
}

ggml_sycl_fattn_extra ggml_sycl_fattn_get_extra(const ggml_tensor * dst) {
    ggml_sycl_fattn_extra extra;

    extra.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return extra;
    }

    const bool direct_kv_rows_tile =
        dst->src[5] != nullptr && ggml_sycl_flash_attn_ext_kv_rows_use_direct_tile(dst);
    if (dst->src[5] != nullptr && !direct_kv_rows_tile) {
        ggml_tensor K_g;
        ggml_tensor V_g;
        ggml_tensor dst_g;
        if (ggml_sycl_flash_attn_ext_kv_rows_make_view(dst, K_g, V_g, dst_g)) {
            return ggml_sycl_fattn_get_extra(&dst_g);
        }
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!Q || !K || !V) {
        return extra;
    }
    const int64_t d = K->ne[0];
    const int64_t H = Q->ne[2];
    const int64_t q = Q->ne[1];

    // calculate the worst-case memory consumption across all kernels
    const bool onednn_supported = !direct_kv_rows_tile && ggml_sycl_flash_attn_ext_onednn_supported(dst, /* use_shape_limit */ false);
    if (!onednn_supported && (ggml_type_is_turbo(K->type) || ggml_type_is_turbo(V->type))) {
        return extra; // Native Turbo VEC/XMX consume K and V in place.
    }

    const bool tile_needs_K = K->type != GGML_TYPE_F16;
    const bool tile_needs_V = V->type != GGML_TYPE_F16;

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    size_t need_K = 0, need_V = 0, need_Q = 0, need_out = 0, need_scale = 0;
    if (onednn_supported) {
        need_Q     = (size_t) H * q * d;
        need_out   = (size_t) H * q * d;
        need_scale = 1;
        need_K = ggml_sycl_fattn_onednn_can_bind(K) ? 0 : (size_t) ggml_nelements(K);
        need_V = ggml_sycl_fattn_onednn_can_bind(V) ? 0 : (size_t) ggml_nelements(V);
    }
    if (tile_needs_K) {
        need_K = std::max(need_K, (size_t) ggml_nelements(K));
    }
    if (tile_needs_V) {
        need_V = std::max(need_V, (size_t) ggml_nelements(V));
    }

    extra.Q_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_Q);
    extra.K_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_K);
    extra.V_buffer_ptr = (V_is_K_view && !onednn_supported && need_V)
                       ? extra.K_buffer_ptr
                       : ggml_sycl_fattn_reserve_halves(extra, need_V);
    extra.scale_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_scale);
    extra.out_buffer_ptr   = ggml_sycl_fattn_reserve_halves(extra, need_out);

    return extra;
}

size_t ggml_sycl_flash_attn_ext_get_alloc_size(const ggml_tensor * dst) {
    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);
    return (size_t) (extra.end - (uintptr_t) dst->data);
}
