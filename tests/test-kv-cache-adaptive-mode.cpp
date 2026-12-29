#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-hparams.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

static int failures = 0;

static void check(int got, int want, const char * msg) {
    if (got != want) {
        std::printf("FAIL: %s (want %d, got %d)\n", msg, want, got);
        ++failures;
    }
}

static void check_bytes(const uint8_t * got, const uint8_t * want, size_t size, const char * msg) {
    if (std::memcmp(got, want, size) != 0) {
        std::printf("FAIL: %s\n", msg);
        ++failures;
    }
}

static void test_turbo_type_predicate() {
    check(ggml_type_is_turbo(GGML_TYPE_TURBO2_0), 1, "turbo2 is a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_TURBO3_0), 1, "turbo3 is a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_TURBO4_0), 1, "turbo4 is a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_TURBO5_0), 1, "turbo5 is a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_TURBO6_0), 1, "turbo6 is a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_F16),      0, "f16 is not a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_F32),      0, "f32 is not a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_BF16),     0, "bf16 is not a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_Q8_0),     0, "q8_0 is not a turbo KV type");
    check(ggml_type_is_turbo(GGML_TYPE_TQ3_1S),   0, "turbo weight types are not turbo KV types");
    check(ggml_type_is_turbo(GGML_TYPE_TQ3_4S),   0, "TQ3_4S is a weight type, not a KV type");

    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_TURBO5_0), 1, "turbo5 is CPU-only turbo");
    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_TURBO6_0), 1, "turbo6 is CPU-only turbo");
    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_TURBO2_0), 0, "turbo2 is not CPU-only turbo");
    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_TURBO3_0), 0, "turbo3 is not CPU-only turbo");
    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_TURBO4_0), 0, "turbo4 is not CPU-only turbo");
    check(llama_kv_cache_is_cpu_only_turbo(GGML_TYPE_Q8_0),     0, "q8_0 is not CPU-only turbo");

    check((int) llama_kv_cache_turbo_pad_head_dim(0),     0, "pad head_dim 0 -> 0");
    check((int) llama_kv_cache_turbo_pad_head_dim(48),  128, "pad head_dim 48 -> 128");
    check((int) llama_kv_cache_turbo_pad_head_dim(64),  128, "pad head_dim 64 -> 128");
    check((int) llama_kv_cache_turbo_pad_head_dim(128), 128, "pad head_dim 128 -> 128");
    check((int) llama_kv_cache_turbo_pad_head_dim(129), 256, "pad head_dim 129 -> 256");
    check((int) llama_kv_cache_turbo_pad_head_dim(192), 256, "pad head_dim 192 -> 256");
    check((int) llama_kv_cache_turbo_pad_head_dim(576), 640, "pad head_dim 576 -> 640");
}

static void test_innerq_env_enabled() {
    const auto saved = common_get_env("LLAMA_ENABLE_INNERQ");
    common_set_env("LLAMA_ENABLE_INNERQ", "");
    check(llama_turbo_innerq_env_enabled() ? 1 : 0, 0, "unset LLAMA_ENABLE_INNERQ is disabled");
    common_set_env("LLAMA_ENABLE_INNERQ", "0");
    check(llama_turbo_innerq_env_enabled() ? 1 : 0, 0, "LLAMA_ENABLE_INNERQ=0 is disabled");
    common_set_env("LLAMA_ENABLE_INNERQ", "1");
    check(llama_turbo_innerq_env_enabled() ? 1 : 0, 1, "LLAMA_ENABLE_INNERQ=1 is enabled");
    common_set_env("LLAMA_ENABLE_INNERQ", saved);
}

static void test_adaptive_mode_matrix() {
    static const bool supported[] = { false, true, true, false, false, true, true, true, false, false };
    static const bool changes_k[] = { false, true, true, false, false, false, false, false, false, false };
    static const bool changes_v[] = { false, true, true, false, false, true, true, true, false, false };

    for (int mode = 0; mode < 10; ++mode) {
        check(llama_kv_cache_adaptive_mode_is_supported(mode), supported[mode], "adaptive mode support matrix");
        check(llama_kv_cache_adaptive_mode_changes_k(mode), changes_k[mode], "adaptive mode K-change matrix");
        check(llama_kv_cache_adaptive_mode_changes_v(mode), changes_v[mode], "adaptive mode V-change matrix");
    }
    check(llama_kv_cache_adaptive_mode_is_supported(-1), 0, "negative adaptive mode is unsupported");
    check(llama_kv_cache_adaptive_mode_changes_k(-1), 0, "negative adaptive mode does not change K");
    check(llama_kv_cache_adaptive_mode_changes_v(-1), 0, "negative adaptive mode does not change V");
}

// "engages" must agree with what the per-layer selectors actually do.
static void test_adaptive_mode_engages() {
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0 };
    for (int mode : { 0, 1, 2, 3, 5, 6, 7 }) {
        for (ggml_type type_k : types) {
            for (ggml_type type_v : types) {
                for (uint32_t n_layer : { 7u, 8u, 28u }) {
                    bool changed = false;
                    for (uint32_t il = 0; il < n_layer; ++il) {
                        changed |= llama_kv_cache_turbo_layer_adaptive_type_k(mode, type_k, type_v, il, n_layer) != type_k;
                        changed |= llama_kv_cache_turbo_layer_adaptive_type_v(mode, type_k, type_v, il, n_layer) != type_v;
                    }
                    check(llama_kv_cache_adaptive_mode_engages(mode, type_k, type_v, n_layer), changed,
                          "adaptive mode engages exactly when it changes a layer");
                }
            }
        }
    }
}

static void test_q8_kv_repack_round_trip() {
    constexpr size_t blocks_per_group = 4;
    constexpr size_t quants_per_block = 32;
    constexpr size_t scale_bytes = sizeof(ggml_fp16_t);
    constexpr size_t block_bytes = scale_bytes + quants_per_block;
    constexpr size_t group_bytes = blocks_per_group * block_bytes;

    std::vector<uint8_t> data(2 * group_bytes);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((37 * i + 11) & 0xff);
    }
    const std::vector<uint8_t> canonical = data;

    llama_kv_cache_q8_repack_groups(data.data(), data.size(), true);
    for (size_t group = 0; group < 2; ++group) {
        const size_t group_offset = group * group_bytes;
        for (size_t block = 0; block < blocks_per_group; ++block) {
            const size_t canonical_offset = group_offset + block * block_bytes;
            const size_t quants_offset = group_offset + block * quants_per_block;
            const size_t scale_offset = group_offset + blocks_per_group * quants_per_block + block * scale_bytes;
            check_bytes(
                data.data() + quants_offset,
                canonical.data() + canonical_offset + scale_bytes,
                quants_per_block,
                "quants-first q8_0 quant placement");
            check_bytes(
                data.data() + scale_offset,
                canonical.data() + canonical_offset,
                scale_bytes,
                "quants-first q8_0 scale placement");
        }
    }

    llama_kv_cache_q8_repack_groups(data.data(), data.size(), false);
    check_bytes(data.data(), canonical.data(), data.size(), "quants-first q8_0 canonical round trip");
}

static void test_auto_asymmetric_turbo_k() {
    // Two independent triggers (GQA ratio, Qwen-family), an opt-out that beats
    // both, and the symmetric-type precondition that also beats both. See
    // llama_kv_cache_auto_asymmetric_turbo_k() in llama-kv-cache.cpp.
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 2, true, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        true, "low-GQA Qwen fires on the family trigger alone");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 2, false, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        false, "low-GQA non-Qwen does not fire");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 6, false, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        true, "high-GQA non-Qwen fires on the ratio trigger alone");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 6, false, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO6_0),
        true, "high-GQA CPU turbo6 uses the same K policy");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 6, false, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO5_0),
        false, "explicit asymmetric CPU KV types stay unchanged");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 6, true, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        true, "high-GQA Qwen fires (both triggers hold)");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 1, false, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        false, "low-GQA non-Qwen baseline (neither trigger) does not fire");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(true, 2, true, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        false, "opt-out beats the Qwen-family trigger");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(true, 6, false, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0),
        false, "opt-out beats the GQA-ratio trigger");
    check(
        llama_kv_cache_auto_asymmetric_turbo_k(false, 6, true, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0),
        false, "asymmetric K/V type already beats both triggers");
}

static void test_hybrid_ssm_max_gqa_ratio() {
    // Hybrid SSM/GDN model: layers 0..2 are recurrent (no KV, n_head_kv == 0),
    // layer 3 is full attention (16 Q heads / 2 KV heads = 8:1),
    // layer 7 is full attention (16 Q heads / 4 KV heads = 4:1).
    llama_hparams hparams = {};
    hparams.n_layer_all = 8;
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);
    hparams.n_head_arr.fill(16);
    hparams.n_head_kv_arr.fill(0);
    hparams.n_head_kv_arr[3] = 2;
    hparams.n_head_kv_arr[7] = 4;
    hparams.set_recr_pattern(4, false);
    // Layer 5 shares KV from layer 3 (has_kv(5) == false) with bogus head count to ensure it is skipped.
    hparams.kv_source_impl[5] = 3;
    hparams.n_head_kv_arr[5]  = 1;

    check(
        (int) llama_kv_cache_max_gqa_ratio(hparams),
        8, "hybrid SSM scans KV-bearing layers instead of collapsing on layer 0");

    // Empty layer count must return 1 without out-of-bounds abort.
    llama_hparams empty_hparams = {};
    empty_hparams.n_layer_all = 0;
    check(
        (int) llama_kv_cache_max_gqa_ratio(empty_hparams),
        1, "empty hparams returns safe gqa_ratio 1");
}

static void test_moe_v_floor_and_ordering() {
    // B4 MoE 4-bit V floor promotes turbo2/3 -> turbo4 on MoE (n_expert > 0).
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO2_0, nullptr),
        GGML_TYPE_TURBO4_0, "MoE turbo2 V upgrades to turbo4");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO3_0, nullptr),
        GGML_TYPE_TURBO4_0, "MoE turbo3 V upgrades to turbo4");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO4_0, nullptr),
        GGML_TYPE_TURBO4_0, "MoE turbo4 V stays turbo4");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_Q8_0, nullptr),
        GGML_TYPE_Q8_0, "MoE q8_0 V stays q8_0");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_F16, nullptr),
        GGML_TYPE_F16, "MoE f16 V stays f16");

    // Dense models (n_expert == 0) are unchanged.
    check(
        llama_kv_cache_apply_moe_v_floor(0, GGML_TYPE_TURBO2_0, nullptr),
        GGML_TYPE_TURBO2_0, "dense turbo2 V stays turbo2");
    check(
        llama_kv_cache_apply_moe_v_floor(0, GGML_TYPE_TURBO3_0, nullptr),
        GGML_TYPE_TURBO3_0, "dense turbo3 V stays turbo3");

    // Opt-out via TURBO_MOE_V_FLOOR=0 preserves requested V type.
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO2_0, "0"),
        GGML_TYPE_TURBO2_0, "TURBO_MOE_V_FLOOR=0 opts out for turbo2");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO3_0, "0"),
        GGML_TYPE_TURBO3_0, "TURBO_MOE_V_FLOOR=0 opts out for turbo3");
    check(
        llama_kv_cache_apply_moe_v_floor(128, GGML_TYPE_TURBO2_0, "1"),
        GGML_TYPE_TURBO4_0, "TURBO_MOE_V_FLOOR=1 keeps floor enabled");

    // Ordering invariant: C7 runs on requested V first, then B4 promotes V,
    // which suppresses Boundary-V mode 7 auto-enable on MoE.
    const ggml_type req_k = GGML_TYPE_TURBO2_0;
    const ggml_type req_v = GGML_TYPE_TURBO2_0;
    const bool upgrade_k = llama_kv_cache_auto_asymmetric_turbo_k(false, 8, true, req_k, req_v);
    const ggml_type eff_v = llama_kv_cache_apply_moe_v_floor(128, req_v, nullptr);
    const int eff_mode = llama_kv_cache_adaptive_mode(nullptr, eff_v, 48);
    check(upgrade_k ? 1 : 0, 1, "C7 upgrades K before B4 changes V");
    check(eff_v, GGML_TYPE_TURBO4_0, "B4 upgrades MoE turbo2 V to turbo4");
    check(eff_mode, 0, "B4 suppresses Boundary-V mode 7 auto-enable on MoE");
}

static void test_cpu_rejects_quants_first_q8() {
    ggml_init_params params = { 16 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 32);
    ggml_tensor * op = ggml_dup(ctx, src);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);

    check(ggml_backend_dev_supports_op(cpu_dev, op), 1, "CPU accepts canonical q8_0");
    src->flags |= GGML_TENSOR_FLAG_KV_Q8_QUANTS_FIRST;
    check(ggml_backend_dev_supports_op(cpu_dev, op), 0, "CPU rejects quants-first q8_0");

    ggml_backend_free(cpu);
    ggml_free(ctx);
}

static void check_dims(ggml_type tk, ggml_type tv, uint32_t hk, uint32_t hv, bool mla, bool gpu,
                       uint32_t want_k, uint32_t want_v, const char * msg) {
    const llama_kv_cache_head_dims d = llama_kv_cache_turbo_head_dims(tk, tv, hk, hv, mla, gpu);
    if (d.k != want_k) {
        std::printf("FAIL: %s [K] (want %u, got %u)\n", msg, want_k, d.k);
        ++failures;
    }
    if (d.v != want_v) {
        std::printf("FAIL: %s [V] (want %u, got %u)\n", msg, want_v, d.v);
        ++failures;
    }
}

static void test_turbo_head_dims() {
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const ggml_type F16 = GGML_TYPE_F16;
    const ggml_type T3 = GGML_TYPE_TURBO3_0;
    const ggml_type T5 = GGML_TYPE_TURBO5_0;
    const ggml_type T6 = GGML_TYPE_TURBO6_0;

    // CPU flash attention takes DK != DV: only the turbo side pads (the #136 follow-up)
    check_dims(Q8, T3,  64,  64, false, false,  64, 128, "cpu q8_0 K / turbo3 V at 64 pads V only");
    check_dims(T3, Q8,  64,  64, false, false, 128,  64, "cpu turbo3 K / q8_0 V at 64 pads K only");
    check_dims(Q8, T3,  96,  96, false, false,  96, 128, "cpu q8_0 K / turbo3 V at 96 pads V only");
    // GPU flash attention needs matching dims: both sides pad
    check_dims(Q8, T3,  64,  64, false, true,  128, 128, "gpu q8_0 K / turbo3 V at 64 pads both");
    check_dims(T3, Q8,  96,  96, false, true,  128, 128, "gpu turbo3 K / q8_0 V at 96 pads both");
    check_dims(F16, T3, 48,  48, false, true,  128, 128, "gpu f16 K / turbo3 V at 48 pads both to 128");
    check_dims(Q8, T3, 160, 160, false, true,  256, 256, "gpu q8_0 K / turbo3 V at 160 pads both to 256");
    // CPU-only turbo5/turbo6 never run GPU FA, so do not pad the plain side even on GPU layers
    check_dims(Q8, T5,  64,  64, false, true,   64, 128, "gpu q8_0 K / cpu-only turbo5 V pads V only");
    check_dims(T6, Q8,  96,  96, false, true,  128,  96, "gpu cpu-only turbo6 K / q8_0 V pads K only");
    // symmetric turbo pads both on either device
    check_dims(T3, T3,  64,  64, false, false, 128, 128, "cpu turbo3 K/V at 64 pads both");
    check_dims(T3, T3,  64,  64, false, true,  128, 128, "gpu turbo3 K/V at 64 pads both");
    // aligned heads and plain types never pad
    check_dims(Q8, T3, 128, 128, false, true,  128, 128, "aligned 128 heads stay");
    check_dims(T3, T3, 256, 256, false, true,  256, 256, "aligned 256 heads stay");
    check_dims(Q8, Q8,  64,  64, false, true,   64,  64, "plain q8_0 KV never pads");
    check_dims(F16, Q8, 96,  96, false, true,   96,  96, "plain f16/q8_0 KV never pads");
    // unequal head dims: the plain side keeps its width even on GPU
    check_dims(Q8, T3, 192, 128, false, true,  192, 128, "gpu unequal heads keep the plain K");
    check_dims(Q8, T3, 192,  64, false, true,  192, 128, "gpu unequal heads pad only turbo V");
    // MLA has no V: turbo K pads, turbo type_v is ignored
    check_dims(T3, T3, 576, 512, true,  true,  640, 512, "mla turbo K pads 576 -> 640");
    check_dims(Q8, T3, 576, 512, true,  true,  576, 512, "mla ignores turbo V");
}

static void test_gqa_width_eff() {
    // Unpadded layers preserve n_embd_gqa verbatim, including transposed variable-V caches where
    // n_embd_v_gqa_max() is not divisible by this layer's head_v.
    check((int) llama_kv_cache_gqa_width_eff(768, 512, 512), 768, "unpadded variable-V keeps 768 when head_v=512");
    check((int) llama_kv_cache_gqa_width_eff(384, 256, 256), 384, "unpadded variable-V keeps 384 when head_v=256");
    check((int) llama_kv_cache_gqa_width_eff(256,  64,  64), 256, "unpadded normal width stays unchanged");
    // Padded layers scale per-head width.
    check((int) llama_kv_cache_gqa_width_eff(256,  64, 128), 512, "padded head 64 -> 128 doubles 4-head width");
    check((int) llama_kv_cache_gqa_width_eff(384,  96, 128), 512, "padded head 96 -> 128 scales 4-head width");
    check((int) llama_kv_cache_gqa_width_eff(640, 160, 256), 1024, "padded head 160 -> 256 scales 4-head width");
}

static void test_hybrid_kv_layer_ordinals() {
    auto verify_sequential_ordinals = [](llm_arch arch, const llama_hparams & hparams, uint32_t want_n_kv, const char * tag) {
        const uint32_t got_n_kv = llama_kv_cache_kv_layer_count(arch, hparams);
        check((int) got_n_kv, (int) want_n_kv, tag);
        uint32_t seq_ord = 0;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            const uint32_t got = llama_kv_cache_layer_owns_kv(arch, hparams, il) ? seq_ord++ : UINT32_MAX;
            check(got == llama_kv_cache_kv_layer_ordinal(arch, hparams, il) ? 1 : 0, 1,
                  "running KV ordinal matches llama_kv_cache_kv_layer_ordinal");
        }
        check((int) seq_ord, (int) want_n_kv, "running KV ordinal final count matches n_kv_layer");
    };

    // Dense 32-layer model: kv_layer_count == n_layer and kv_ord == il.
    llama_hparams dense = {};
    dense.n_layer_all = 32;
    dense.n_layer_nextn = 0;
    std::iota(dense.kv_source_impl.begin(), dense.kv_source_impl.end(), 0);
    dense.n_head_kv_arr.fill(8);
    verify_sequential_ordinals(LLM_ARCH_LLAMA, dense, 32, "dense model has 32 KV layers");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_LLAMA, dense, 0), 0, "dense layer 0 -> ord 0");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_LLAMA, dense, 31), 31, "dense layer 31 -> ord 31");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_LLAMA, dense, 32) == UINT32_MAX ? 1 : 0, 1, "dense out-of-range -> UINT32_MAX");

    // Gemma 4-style aliases have KV heads but must not displace the last two cache owners.
    llama_hparams shared = dense;
    shared.kv_source_impl[30] = 28;
    shared.kv_source_impl[31] = 29;
    verify_sequential_ordinals(LLM_ARCH_GEMMA4, shared, 30, "shared KV layers do not count as owners");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_GEMMA4, shared, 30) == UINT32_MAX, 1, "KV alias has no ordinal");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_GEMMA4, shared, 28), llama_kv_cache_kv_layer_count(LLM_ARCH_GEMMA4, shared)),
          GGML_TYPE_Q8_0, "Boundary V protects the penultimate KV owner before trailing aliases");

    // Hybrid Qwen3.5/Ornith-style 40-layer model + 1 MTP nextn layer:
    // 30 recurrent layers and 10 full-attention KV layers at indices 3, 7, ..., 39.
    llama_hparams hybrid = {};
    hybrid.n_layer_all = 41;
    hybrid.n_layer_nextn = 1;
    std::iota(hybrid.kv_source_impl.begin(), hybrid.kv_source_impl.end(), 0);
    hybrid.n_head_kv_arr.fill(2);
    for (uint32_t il = 0; il < 40; ++il) {
        hybrid.is_recr_impl[il] = (il % 4 != 3) ? 1 : 0;
    }
    hybrid.is_recr_impl[40] = 0; // MTP nextn layer

    const uint32_t n_kv = llama_kv_cache_kv_layer_count(LLM_ARCH_QWEN35MOE, hybrid);
    verify_sequential_ordinals(LLM_ARCH_QWEN35MOE, hybrid, 10, "hybrid 40-layer 3:1 model has 10 KV layers");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 0) == UINT32_MAX ? 1 : 0, 1, "recurrent layer 0 has no KV ordinal");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 40) == UINT32_MAX ? 1 : 0, 1, "MTP nextn layer 40 excluded from KV ordinals");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 3), 0, "first KV layer 3 -> ord 0");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 7), 1, "second KV layer 7 -> ord 1");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 35), 8, "penultimate KV layer 35 -> ord 8");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 39), 9, "last KV layer 39 -> ord 9");

    // Boundary V (mode 7) protects first 2 (3, 7) and last 2 (35, 39) KV layers,
    // not raw layer indices 0, 1, 38, 39 (which previously missed 3, 7, and 35).
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 3), n_kv), GGML_TYPE_Q8_0, "hybrid boundary V protects KV layer 3");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 7), n_kv), GGML_TYPE_Q8_0, "hybrid boundary V protects KV layer 7");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 11), n_kv), GGML_TYPE_TURBO2_0, "hybrid interior KV layer 11 stays turbo2");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 35), n_kv), GGML_TYPE_Q8_0, "hybrid boundary V protects KV layer 35");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_ordinal(LLM_ARCH_QWEN35MOE, hybrid, 39), n_kv), GGML_TYPE_Q8_0, "hybrid boundary V protects KV layer 39");

    // Out-of-range / UINT32_MAX ordinals (such as MTP nextn layer 40) must NOT wrap into
    // >= n_layer - 4 / - 2 boundary promotion.
    check(llama_kv_cache_turbo_layer_adaptive_type_k(1, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0,
          UINT32_MAX, n_kv), GGML_TYPE_TURBO3_0, "UINT32_MAX ordinal leaves K unchanged");
    check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
          UINT32_MAX, n_kv), GGML_TYPE_TURBO2_0, "UINT32_MAX ordinal leaves V unchanged");

    // Parallel hybrids (Falcon-H1, Zaya1): is_recr is true on every layer, yet every
    // layer owns an attention KV cache and must keep full layer-adaptive coverage.
    llama_hparams parallel_hybrid = {};
    parallel_hybrid.n_layer_all = 36;
    std::iota(parallel_hybrid.kv_source_impl.begin(), parallel_hybrid.kv_source_impl.end(), 0);
    parallel_hybrid.n_head_kv_arr.fill(2);
    parallel_hybrid.is_recr_impl.fill(1);
    verify_sequential_ordinals(LLM_ARCH_FALCON_H1, parallel_hybrid, 36, "Falcon-H1 counts all 36 parallel-hybrid KV layers");
    verify_sequential_ordinals(LLM_ARCH_ZAYA1,     parallel_hybrid, 36, "Zaya1 counts all 36 parallel-hybrid KV layers");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_FALCON_H1, parallel_hybrid, 0), 0, "Falcon-H1 layer 0 -> ord 0");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_ZAYA1,     parallel_hybrid, 35), 35, "Zaya1 layer 35 -> ord 35");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_count(LLM_ARCH_FALCON_H1, parallel_hybrid)), 7, "Falcon-H1 keeps Boundary V auto-enable");

    // Non-recurrent zero-KV-head layers (Nemotron-H-MoE): 52 layers with 6 attention
    // layers (n_head_kv=2), 23 Mamba layers (is_recr=1, n_head_kv=0), and 23 MLP/MoE-only
    // layers (is_recr=0, n_head_kv=0). Only the 6 attention layers own KV.
    llama_hparams nemotron = {};
    nemotron.n_layer_all = 52;
    std::iota(nemotron.kv_source_impl.begin(), nemotron.kv_source_impl.end(), 0);
    nemotron.n_head_kv_arr.fill(0);
    nemotron.is_recr_impl.fill(0);
    const uint32_t nemotron_attn[] = { 5, 14, 23, 32, 41, 50 };
    for (uint32_t il = 0; il < 52; ++il) {
        if (il % 2 == 0) {
            nemotron.is_recr_impl[il] = 1; // Mamba
        }
    }
    for (uint32_t il : nemotron_attn) {
        nemotron.is_recr_impl[il] = 0;
        nemotron.n_head_kv_arr[il] = 2;
    }
    verify_sequential_ordinals(LLM_ARCH_NEMOTRON_H_MOE, nemotron, 6, "Nemotron-H-MoE counts only 6 attention KV layers");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_NEMOTRON_H_MOE, nemotron, 1) == UINT32_MAX ? 1 : 0, 1,
          "Nemotron-H-MoE MLP-only layer (is_recr=0, n_head_kv=0) excluded");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_NEMOTRON_H_MOE, nemotron, 5), 0, "Nemotron-H-MoE first attn layer 5 -> ord 0");
    check((int) llama_kv_cache_kv_layer_ordinal(LLM_ARCH_NEMOTRON_H_MOE, nemotron, 50), 5, "Nemotron-H-MoE last attn layer 50 -> ord 5");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_count(LLM_ARCH_NEMOTRON_H_MOE, nemotron)), 0, "Nemotron-H-MoE with 6 KV layers stays uniform");

    // As in test-llama-archs, Nemotron-H FFN-only blocks can have positive KV head counts.
    nemotron = dense;
    nemotron.n_ff_arr[30] = nemotron.n_ff_arr[31] = 512;
    for (llm_arch arch : { LLM_ARCH_NEMOTRON_H, LLM_ARCH_NEMOTRON_H_MOE }) {
        verify_sequential_ordinals(arch, nemotron, 30, "Nemotron-H excludes trailing FFN-only blocks");
        check(llama_kv_cache_kv_layer_ordinal(arch, nemotron, 30) == UINT32_MAX, 1, "FFN-only block has no ordinal");
        check(llama_kv_cache_turbo_layer_adaptive_type_v(7, GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0,
              llama_kv_cache_kv_layer_ordinal(arch, nemotron, 29), llama_kv_cache_kv_layer_count(arch, nemotron)),
              GGML_TYPE_Q8_0, "Boundary V protects the last attention layer before FFN-only blocks");
    }

    // Deci variable attention: attention-free/linear-attention layers have n_head_kv=0, is_recr=0.
    llama_hparams deci = {};
    deci.n_layer_all = 16;
    std::iota(deci.kv_source_impl.begin(), deci.kv_source_impl.end(), 0);
    deci.n_head_kv_arr.fill(0);
    for (uint32_t il = 0; il < 16; ++il) {
        if (il < 10) {
            deci.n_head_kv_arr[il] = 8;
        }
    }
    verify_sequential_ordinals(LLM_ARCH_DECI, deci, 10, "Deci counts only layers with n_head_kv > 0");
    check(llama_kv_cache_kv_layer_ordinal(LLM_ARCH_DECI, deci, 10) == UINT32_MAX ? 1 : 0, 1, "Deci zero-KV-head layer excluded");

    // Shallow hybrid model (24 total layers, only 6 KV layers): < 8 KV layers stays uniform.
    llama_hparams shallow_hybrid = {};
    shallow_hybrid.n_layer_all = 24;
    std::iota(shallow_hybrid.kv_source_impl.begin(), shallow_hybrid.kv_source_impl.end(), 0);
    shallow_hybrid.n_head_kv_arr.fill(2);
    for (uint32_t il = 0; il < 24; ++il) {
        shallow_hybrid.is_recr_impl[il] = (il % 4 != 3) ? 1 : 0;
    }
    verify_sequential_ordinals(LLM_ARCH_QWEN35MOE, shallow_hybrid, 6, "24-layer 3:1 hybrid has 6 KV layers");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0,
          llama_kv_cache_kv_layer_count(LLM_ARCH_QWEN35MOE, shallow_hybrid)), 0, "hybrid with < 8 KV layers stays uniform");
}

static void test_extreme_gqa_warning() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", 256);
    gguf_set_val_u32(meta.get(), "llama.context_length", 256);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 512);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 512);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 16);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    params.devices = devices;
    params.no_alloc = true;

    const auto old_auto = common_get_env("TURBO_AUTO_ASYMMETRIC");
    const auto old_mode = common_get_env("TURBO_LAYER_ADAPTIVE");
    common_set_env("TURBO_AUTO_ASYMMETRIC", "0");
    int warnings = 0;
    llama_log_set([](ggml_log_level level, const char * text, void * data) {
        if (level == GGML_LOG_LEVEL_WARN && std::strstr(text, "extreme GQA ratio")) {
            ++*static_cast<int *>(data);
        } else if (level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, &warnings);
    // Both modes replace eight keys. Mode 1 leaves surviving turbo keys in the middle.
    for (uint32_t n : { 8u, 9u, 10u }) {
        gguf_set_val_u32(meta.get(), "llama.block_count", n);
        llama_model_ptr model(llama_model_init_from_user(meta.get(), [](ggml_tensor *, void *) {}, nullptr, params));
        GGML_ASSERT(model);
        for (const char * mode : { "1", "2" }) {
            common_set_env("TURBO_LAYER_ADAPTIVE", mode);
            warnings = 0;
            llama_kv_cache kv(*model, true, model->hparams, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0,
                    false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            check(warnings, n > 8, "extreme GQA warning follows constructed K types");
        }
    }
    llama_log_set(nullptr, nullptr);
    common_set_env("TURBO_LAYER_ADAPTIVE", old_mode);
    common_set_env("TURBO_AUTO_ASYMMETRIC", old_auto);
}

static void test_context_kv_block_size_validation() {
    llama_backend_init();

    // CPU-backed mock GPU device so llama_model::dev_layer() reports GPU without
    // requiring real GPU hardware.
    static ggml_backend_device mock_gpu;
    mock_gpu = *ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    mock_gpu.iface.get_name = [](ggml_backend_dev_t) { return "MockGPU0"; };
    mock_gpu.iface.get_description = [](ggml_backend_dev_t) { return "Mock GPU backed by CPU"; };
    mock_gpu.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    mock_gpu.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * props) {
        ggml_backend_dev_get_props(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), props);
        props->name        = "MockGPU0";
        props->description = "Mock GPU backed by CPU";
        props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    mock_gpu.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
        if (op->op == GGML_OP_SET_ROWS && (op->type == GGML_TYPE_TQ3_1S || op->type == GGML_TYPE_TQ4_1S)) {
            return false;
        }
        return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
    };

    auto make_model = [&](uint32_t head_k, uint32_t head_v, uint32_t n_head, uint32_t n_head_kv,
                          uint32_t n_layer, bool use_gpu) -> llama_model_ptr {
        const std::string arch = (head_k == head_v) ? "llama" : "plamo3";
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", arch.c_str());
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
        gguf_set_val_u32(meta.get(), (arch + ".vocab_size").c_str(), 64);
        gguf_set_val_u32(meta.get(), (arch + ".context_length").c_str(), 128);
        gguf_set_val_u32(meta.get(), (arch + ".embedding_length").c_str(), n_head * head_k);
        gguf_set_val_u32(meta.get(), (arch + ".feed_forward_length").c_str(), 128);
        gguf_set_val_u32(meta.get(), (arch + ".attention.head_count").c_str(), n_head);
        gguf_set_val_u32(meta.get(), (arch + ".attention.head_count_kv").c_str(), n_head_kv);
        gguf_set_val_u32(meta.get(), (arch + ".attention.key_length").c_str(), head_k);
        gguf_set_val_u32(meta.get(), (arch + ".attention.value_length").c_str(), head_v);
        gguf_set_val_f32(meta.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
        gguf_set_val_u32(meta.get(), (arch + ".block_count").c_str(), n_layer);

        auto mparams = llama_model_default_params();
        ggml_backend_dev_t gpu_devs[] = { &mock_gpu, nullptr };
        ggml_backend_dev_t cpu_devs[] = { nullptr };
        mparams.devices      = use_gpu ? gpu_devs : cpu_devs;
        mparams.n_gpu_layers = use_gpu ? 99 : 0;
        mparams.no_alloc     = false;
        auto zero_tensor = [](ggml_tensor * t, void *) {
            std::vector<uint8_t> zeros(ggml_nbytes(t), 0);
            ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
        };
        llama_model_ptr model(llama_model_init_from_user(meta.get(), zero_tensor, nullptr, mparams));
        GGML_ASSERT(model);
        return model;
    };

    const auto old_auto = common_get_env("TURBO_AUTO_ASYMMETRIC");
    const auto old_mode = common_get_env("TURBO_LAYER_ADAPTIVE");

    std::string errors;
    llama_log_set([](ggml_log_level level, const char * text, void * data) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            *static_cast<std::string *>(data) += text;
        }
    }, &errors);

    auto try_init = [&](llama_model * model, ggml_type type_k, ggml_type type_v,
                        const char * auto_asym, const char * adaptive, bool offload_kqv = false) -> bool {
        common_set_env("TURBO_AUTO_ASYMMETRIC", auto_asym ? auto_asym : "");
        common_set_env("TURBO_LAYER_ADAPTIVE",  adaptive  ? adaptive  : "");
        errors.clear();
        auto cparams = llama_context_default_params();
        cparams.n_ctx           = 32;
        cparams.n_batch         = 8;
        cparams.n_ubatch        = 8;
        cparams.type_k          = type_k;
        cparams.type_v          = type_v;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.offload_kqv     = offload_kqv;
        llama_context_ptr ctx(llama_init_from_model(model, cparams));
        return ctx != nullptr;
    };

    // (a) Equal 80-wide heads (Phi-2 style, GQA 1:1): GPU pads both sides to 128 when
    //     either side is GPU-supported turbo, so q8_0/turbo3 and mode-7 boundary V succeed
    //     on GPU while CPU layers (no dual-side pad) still reject q8_0 at width 80.
    {
        auto gpu_80 = make_model(80, 80, 4, 4, 8, true);
        auto cpu_80 = make_model(80, 80, 4, 4, 8, false);

        check(try_init(gpu_80.get(), GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0, "1", "0") ? 1 : 0, 1,
              "gpu head=80 q8_0 K / turbo3 V accepted via dual-side padding");
        check(try_init(gpu_80.get(), GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0, "1", "7") ? 1 : 0, 1,
              "gpu head=80 turbo2/turbo2 mode-7 (K=turbo2, boundary V=q8_0) accepted via dual-side padding");
        check(try_init(cpu_80.get(), GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0, "1", "0") ? 1 : 0, 0,
              "cpu head=80 q8_0 K / turbo3 V rejected (no dual-side padding)");
        check(errors.find("does not divide n_embd_head_k=80") != std::string::npos ? 1 : 0, 1,
              "cpu head=80 q8_0 K rejection reports K block-size error");
        check(try_init(cpu_80.get(), GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0, "1", "7") ? 1 : 0, 0,
              "cpu head=80 turbo2/turbo2 mode-7 boundary V=q8_0 rejected");
        check(errors.find("does not divide n_embd_head_v=80") != std::string::npos ? 1 : 0, 1,
              "cpu head=80 mode-7 boundary V rejection reports V block-size error");
    }

    // (a2) Equal 80-wide heads with high GQA (8:1) + turbo2/turbo2 mode 7: auto-asymmetric
    //      upgrades K to q8_0 and mode 7 upgrades boundary V to q8_0, leaving no turbo side on
    //      boundary layers so neither side pads and validation must reject even on GPU.
    {
        auto gpu_80_gqa8 = make_model(80, 80, 8, 1, 8, true);
        check(try_init(gpu_80_gqa8.get(), GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0, "1", "7") ? 1 : 0, 0,
              "gpu head=80 high-GQA turbo2/turbo2 mode-7 rejected (boundary layer is q8_0/q8_0)");
    }

    // (b) Unequal heads K=128, V=80 with -ctk turbo3 -ctv f16: adaptive modes 1 and 2
    //     promote boundary V layers from f16 to q8_0 without padding V (head_k != head_v),
    //     so validation must NOT return early on unquantized resolved V and must reject.
    {
        auto gpu_128_80 = make_model(128, 80, 4, 4, 8, true);
        check(try_init(gpu_128_80.get(), GGML_TYPE_TURBO3_0, GGML_TYPE_F16, "0", "0") ? 1 : 0, 1,
              "gpu K=128 V=80 turbo3/f16 uniform mode accepted");
        for (const char * mode : { "1", "2" }) {
            check(try_init(gpu_128_80.get(), GGML_TYPE_TURBO3_0, GGML_TYPE_F16, "0", mode) ? 1 : 0, 0,
                  "gpu K=128 V=80 turbo3/f16 adaptive mode 1/2 rejected (boundary V becomes q8_0)");
            check(errors.find("V cache type q8_0") != std::string::npos &&
                  errors.find("does not divide n_embd_head_v=80") != std::string::npos ? 1 : 0, 1,
                  "adaptive mode 1/2 rejection reports boundary V q8_0 block-size error");
        }
    }

    // (c) A cache type the device cannot SET_ROWS into is a clean error, on either side alone.
    {
        auto gpu_128 = make_model(128, 128, 4, 4, 8, true);
        for (ggml_type type : { GGML_TYPE_TQ3_1S, GGML_TYPE_TQ4_1S }) {
            check(try_init(gpu_128.get(), type, GGML_TYPE_F16, "0", "0", true) ? 1 : 0, 0,
                  "unwritable device K type rejected");
            check(errors.find("K cache type") != std::string::npos &&
                  errors.find("cannot be written on") != std::string::npos ? 1 : 0, 1,
                  "unwritable device K type reports the reason");
            check(try_init(gpu_128.get(), GGML_TYPE_F16, type, "0", "0", true) ? 1 : 0, 0,
                  "unwritable device V type rejected");
            check(errors.find("V cache type") != std::string::npos &&
                  errors.find("cannot be written on") != std::string::npos ? 1 : 0, 1,
                  "unwritable device V type reports the reason");
            check(try_init(gpu_128.get(), type, type, "0", "0", false) ? 1 : 0, 1,
                  "host-resident cache still accepts the type");
        }
        check(try_init(gpu_128.get(), GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0, "0", "0", true) ? 1 : 0, 1,
              "writable device cache types accepted");
    }

    llama_log_set(nullptr, nullptr);
    common_set_env("TURBO_LAYER_ADAPTIVE", old_mode);
    common_set_env("TURBO_AUTO_ASYMMETRIC", old_auto);
}

int main() {
    test_turbo_type_predicate();
    test_innerq_env_enabled();
    test_adaptive_mode_matrix();
    // auto-enable path (env unset)
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0, 32), 7, "turbo2 V, 32 layers auto-enables Boundary V");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0, 7),  0, "turbo2 V, 7 layers stays uniform");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO3_0, 32), 0, "turbo3 V does not auto-enable");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_F16, 32),      0, "f16 V stays uniform");
    // env override path (env always wins, including opt-out)
    check(llama_kv_cache_adaptive_mode("0", GGML_TYPE_TURBO2_0, 32), 0, "explicit opt-out beats auto-enable");
    check(llama_kv_cache_adaptive_mode("7", GGML_TYPE_TURBO4_0, 32), 7, "env 7 applies regardless of V type");
    check(llama_kv_cache_adaptive_mode("5", GGML_TYPE_F16, 32),      5, "env 5 applies regardless of V type");
    check(llama_kv_cache_adaptive_mode("2", GGML_TYPE_TURBO3_0, 32), 2, "env 2 applies");
    check(llama_kv_cache_adaptive_mode("", GGML_TYPE_TURBO2_0, 32),  0, "empty env suppresses auto-enable");
    // unsupported env values must NOT silently fall through; mode 0 = uniform
    check(llama_kv_cache_adaptive_mode("3", GGML_TYPE_F16, 32), 0, "unsupported mode 3 falls back to uniform");
    check(llama_kv_cache_adaptive_mode("4", GGML_TYPE_F16, 32), 0, "unsupported mode 4 falls back to uniform");
    check(llama_kv_cache_adaptive_mode("8", GGML_TYPE_F16, 32), 0, "out-of-range mode 8 falls back to uniform");
    check(llama_kv_cache_adaptive_mode("99", GGML_TYPE_F16, 32), 0, "two-digit mode 99 falls back to uniform");
    check(llama_kv_cache_adaptive_mode("1junk", GGML_TYPE_F16, 32), 0, "trailing junk rejected (not 1)");
    check(llama_kv_cache_adaptive_mode("-1", GGML_TYPE_F16, 32), 0, "negative sign rejected");
    // per-call independence: same process, interleaved differing inputs
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0, 32), 7, "call A unaffected by prior calls");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_F16, 32),      0, "call B after A does not inherit A's mode");
    check(llama_kv_cache_adaptive_mode(nullptr, GGML_TYPE_TURBO2_0, 32), 7, "call A repeated after B still selects its own mode");

    test_q8_kv_repack_round_trip();
    test_auto_asymmetric_turbo_k();
    test_hybrid_ssm_max_gqa_ratio();
    test_moe_v_floor_and_ordering();
    test_cpu_rejects_quants_first_q8();
    test_turbo_head_dims();
    test_gqa_width_eff();
    test_hybrid_kv_layer_ordinals();
    test_extreme_gqa_warning();
    test_context_kv_block_size_validation();
    test_adaptive_mode_engages();

    if (failures == 0) {
        std::printf("test-kv-cache-adaptive-mode: all cases PASS\n");
    }
    return failures == 0 ? 0 : 1;
}
