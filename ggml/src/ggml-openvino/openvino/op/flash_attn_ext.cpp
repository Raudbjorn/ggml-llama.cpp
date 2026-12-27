#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/minimum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reduce_logical_or.hpp>
#include <openvino/op/reduce_max.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scaled_dot_product_attention.hpp>
#include <openvino/op/scatter_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/softmax.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/tanh.hpp>
#include <openvino/op/tile.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <optional>
#include <string>
#include <unordered_set>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {
static std::optional<ov::Output<ov::Node>> find_scatter_updates(const ov::Output<ov::Node> & root) {
    std::vector<ov::Output<ov::Node>> pending{root};
    std::unordered_set<const ov::Node *> visited;
    std::optional<ov::Output<ov::Node>> updates;
    while (!pending.empty()) {
        auto output = pending.back();
        pending.pop_back();
        auto node = output.get_node_shared_ptr();
        if (!node || !visited.insert(node.get()).second) {
            continue;
        }
        if (auto scatter = ov::as_type_ptr<ov::op::v3::ScatterUpdate>(node)) {
            OPENVINO_ASSERT(!updates.has_value(), "HFA KV input contains multiple ScatterUpdate ancestors");
            updates = scatter->input_value(2);
            continue;
        }
        for (const auto & input : node->inputs()) {
            pending.push_back(input.get_source_output());
        }
    }
    return updates;
}

static ov::Output<ov::Node> reshape_present_kv(const ov::Output<ov::Node> & updates,
                                                int64_t n_heads_kv,
                                                int64_t head_size) {
    auto shape = updates.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 4,
                    "HFA present KV updates must be rank 4");
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(
        updates,
        ov::op::v0::Constant::create(
            ov::element::i64, {4}, std::vector<int64_t>{1, -1, n_heads_kv, head_size}),
        false);
    return std::make_shared<ov::op::v1::Transpose>(
        reshaped, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
}

static int extract_layer(const std::string & name) {
    const auto begin = name.find("_l");
    OPENVINO_ASSERT(begin != std::string::npos, "HFA KV input has no layer suffix: ", name);
    return std::stoi(name.substr(begin + 2));
}

static ov::Output<ov::Node> reshape_flat_kv(const ov::Output<ov::Node> & kv_flat,
                                            size_t view_offset_bytes,
                                            size_t nb1_bytes,
                                            int64_t n_head,
                                            int64_t head_size,
                                            const ov::Output<ov::Node> & attention_size) {
    int64_t n_state = n_head * head_size;
    int64_t layer_start_elem = (int64_t) (view_offset_bytes / (nb1_bytes / n_state));
    // Dynamic slice: [layer_start_elem, layer_start_elem + n_kv * n_state)
    auto start_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {layer_start_elem});
    auto n_state_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {n_state});
    // end = start + attention_size * n_state  (both static + dynamic)
    auto kv_len_elems = std::make_shared<ov::op::v1::Multiply>(attention_size, n_state_c);
    auto end_c = std::make_shared<ov::op::v1::Add>(start_c, kv_len_elems);
    auto step_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axis_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    auto sliced = std::make_shared<ov::op::v8::Slice>(kv_flat, start_c, end_c, step_c, axis_c);

    // KV cache is laid out as {n_kv, n_head, head_size} in memory
    // Reshape to {1, n_kv, n_head, head_size}, then transpose to {1, n_head, n_kv, head_size}
    // as required by SDPA.
    auto one_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto n_head_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {n_head});
    auto head_size_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {head_size});
    // reshape: {n_kv*n_state} -> {1, n_kv, n_head, head_size}
    auto new_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{one_c, attention_size, n_head_c, head_size_c}, 0);
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(sliced, new_shape, false);
    // transpose: {1, n_kv, n_head, head_size} -> {1, n_head, n_kv, head_size}
    auto perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    auto ret = std::make_shared<ov::op::v1::Transpose>(reshaped, perm);
    return ret;
}

OutputVector translate_flash_attn_ext(const NodeContext & context) {
    num_inputs_check(context, 3, 6);
    // Inputs are q, k, v, optional mask, optional sinks (f32), optional kv_rows (i32).
    // ggml-decoder skips null srcs, so kv_rows is always the last input when its type is i32.
    const size_t n_in = context.get_input_size();
    const bool has_kv_rows = n_in >= 5 && context.get_input(n_in - 1).get_element_type() == ov::element::i32;
    const bool has_mask = n_in >= 4;
    const bool has_sink = has_kv_rows ? (n_in == 6) : (n_in == 5);

    auto q_f32 = context.get_input(0);
    auto k = context.get_input(1);
    auto v = context.get_input(2);
    const auto k_cache = k;
    const auto v_cache = v;
    const int op_case = context.get_op_case();

    if (op_case == 1 || op_case == 2) {
        int64_t n_state_head = (int64_t) context.get_view_input_ggml_shape(1, 0)[3];
        int64_t n_head = (int64_t) context.get_view_input_ggml_shape(1, 0)[1];
        size_t nb1 = context.get_view_input_stride(1, 0)[2];
        size_t offset = context.get_view_input_offset(1, 0);
        ov::Output<ov::Node> attention_size;
        if (op_case == 1) {
            attention_size = context.get_input("attention_size");
        } else {
            attention_size = context.get_input("attention_size_static");
        }
        k = reshape_flat_kv(k, offset, nb1, n_head, n_state_head, attention_size);
        v = reshape_flat_kv(v, offset, nb1, n_head, n_state_head, attention_size);
    }

    float * params = reinterpret_cast<float *>(context.get_output_op_params());
    float scale = params[0];
    const float logit_softcap = params[2];

    auto q = std::make_shared<ov::op::v0::Convert>(q_f32, ov::element::f16);
    if (k.get_element_type() != ov::element::f16) {
        k = std::make_shared<ov::op::v0::Convert>(k, ov::element::f16);
    }
    if (v.get_element_type() != ov::element::f16) {
        v = std::make_shared<ov::op::v0::Convert>(v, ov::element::f16);
    }
    auto scale_node = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, std::vector<float>{scale});

    ov::Output<ov::Node> res;

    ov::Output<ov::Node> mask;
    ov::Output<ov::Node> row_valid_scale;
    if (has_mask) {
        mask = get_kq_mask_input(context, 3);
        if (mask.get_element_type() != ov::element::f16) {
            mask = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16);
        }
    }

    if (has_kv_rows) {
        // kv_rows has OV shape [1, 1, B, n_sel] (i32), where -1 marks padded/unused entries.
        // K/V have OV shape [1, n_heads_kv, n_kv_total, head_size].
        auto kv_rows = context.get_input(n_in - 1);
        auto zero_i32 = ov::op::v0::Constant::create(ov::element::i32, {}, {int32_t(0)});
        auto kv_rows_valid = std::make_shared<ov::op::v1::GreaterEqual>(kv_rows, zero_i32);
        auto kv_rows_safe  = std::make_shared<ov::op::v1::Maximum>(kv_rows, zero_i32);
        auto kv_rows_2d = std::make_shared<ov::op::v1::Reshape>(
            kv_rows_safe,
            get_dimensions(kv_rows.get_node_shared_ptr(), {2, 3}),
            false);

        auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, {}, {2});
        auto sq_axis     = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto perm_bhnd   = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, 0, 2, 3});

        auto k_g = std::make_shared<ov::op::v8::Gather>(k, kv_rows_2d, gather_axis);
        k = std::make_shared<ov::op::v1::Transpose>(std::make_shared<ov::op::v0::Squeeze>(k_g, sq_axis), perm_bhnd);
        auto v_g = std::make_shared<ov::op::v8::Gather>(v, kv_rows_2d, gather_axis);
        v = std::make_shared<ov::op::v1::Transpose>(std::make_shared<ov::op::v0::Squeeze>(v_g, sq_axis), perm_bhnd);

        // Ensure negative kv_rows entries are masked to -inf and zero out completely-masked query rows.
        auto one_i64 = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto b_dim   = get_dimensions(kv_rows.get_node_shared_ptr(), {2});
        auto sel_dim = get_dimensions(kv_rows.get_node_shared_ptr(), {3});
        auto valid_4d_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{b_dim, one_i64, one_i64, sel_dim}, 0);
        auto kv_valid_4d = std::make_shared<ov::op::v1::Reshape>(kv_rows_valid, valid_4d_shape, false);
        auto ninf_f16 = ov::op::v0::Constant::create(ov::element::f16, {}, {ov::float16(-std::numeric_limits<float>::infinity())});
        mask = std::make_shared<ov::op::v1::Select>(kv_valid_4d, mask, ninf_f16);

        auto elem_valid = std::make_shared<ov::op::v1::Greater>(mask, ninf_f16);
        auto row_has_valid = std::make_shared<ov::op::v1::ReduceLogicalOr>(
            elem_valid, ov::op::v0::Constant::create(ov::element::i64, {1}, {3}), true);
        row_valid_scale = std::make_shared<ov::op::v0::Convert>(row_has_valid, ov::element::f16);
        auto zero_f16 = ov::op::v0::Constant::create(ov::element::f16, {}, {ov::float16(0.0f)});
        if (!ggml_openvino_is_gpu()) {
            // Preserve all finite mask biases and -inf on valid rows; only replace fully-masked rows so Softmax avoids NaN.
            mask = std::make_shared<ov::op::v1::Select>(row_has_valid, mask, zero_f16);
        } else {
            // GPU blocked SDPA turns all-(-inf) K-blocks into NaN. Shift negative row maxima up to 0
            // (exact by softmax shift-invariance) before substituting -30000 for -inf so masked/padded
            // entries always stay strictly below valid finite biases (including values below -30000).
            auto min_f16 = ov::op::v0::Constant::create(ov::element::f16, {}, {ov::float16(-65504.0f)});
            auto neg_sentinel = ov::op::v0::Constant::create(ov::element::f16, {}, {ov::float16(-30000.0f)});
            if (!has_sink) {
                auto valid_or_min = std::make_shared<ov::op::v1::Select>(elem_valid, mask, min_f16);
                auto row_max = std::make_shared<ov::op::v1::ReduceMax>(
                    valid_or_min, ov::op::v0::Constant::create(ov::element::i64, {1}, {3}), true);
                auto shift = std::make_shared<ov::op::v1::Minimum>(row_max, zero_f16);
                auto shifted = std::make_shared<ov::op::v1::Subtract>(mask, shift);
                mask = std::make_shared<ov::op::v1::Select>(elem_valid, shifted, neg_sentinel);
            } else {
                mask = std::make_shared<ov::op::v1::Select>(elem_valid, mask, min_f16);
            }
            mask = std::make_shared<ov::op::v1::Select>(row_has_valid, mask, zero_f16);
        }
    }

    ov::Output<ov::Node> sink;
    if (has_sink) {
        sink = context.get_input(4);
        if (sink.get_element_type() != q->get_element_type()) {
            sink = std::make_shared<ov::op::v0::Convert>(sink, q->get_element_type());
        }
        sink = std::make_shared<ov::op::v1::Reshape>(
            sink,
            ov::op::v0::Constant::create(ov::element::i64, {4},
                                         std::vector<int64_t>{1, context.get_input_shape(0)[1].get_length(), 1, 1}),
            false);
    }

    auto q_shape = context.get_input_shape(0).to_shape();
    auto k_shape = context.get_input_shape(1).to_shape();
    auto v_shape = context.get_input_shape(2).to_shape();
    const int64_t num_heads = q_shape[1];
    const int64_t num_heads_kv = k_shape[1];
    const int64_t head_size = q_shape[3];
    const int64_t factor = num_heads / num_heads_kv;

    // Manual GQA attention: enabled by default on GPU in stateless mode.
    // Set GGML_OPENVINO_MANUAL_GQA_ATTN to a positive value (e.g. 1) to force-enable,
    // or to 0 to force-disable. Unset falls back to the device-based default.
    static const bool manual_gqa_enabled = ggml_openvino_manual_gqa_enabled();
    // The manual path reshapes Q, K, V and the output with one head size; models whose K/V head sizes differ
    // from Q's (e.g. MLA) take the SDPA path.
    const bool same_head_size = k_shape[3] == q_shape[3] && v_shape[3] == q_shape[3];
    // SDPA has no logit soft-capping (gemma-2), so soft-capped attention always takes the manual path, also in
    // stateful execution. Only SDPA applies sinks, so attention with sinks never takes the manual path
    // (supports_op rejects sinks with soft-capping)
    const bool use_manual_gqa_attention =
        !has_sink &&
        (logit_softcap != 0.0f || (manual_gqa_enabled && factor > 1 && num_heads_kv > 1 && !context.is_stateful())) &&
        same_head_size;
    FRONT_END_OP_CONVERSION_CHECK(logit_softcap == 0.0f || use_manual_gqa_attention,
                                  "FLASH_ATTN_EXT with logit soft-capping is not supported with different K/V head "
                                  "sizes");

    if (use_manual_gqa_attention) {
        // Q, K, V arrive as [B, n_heads(_kv), S, head_size], where B is the active
        // batch (n_seq_active) and may be > 1 (llama-perplexity, llama-server -np > 1)
        // or dynamic. K and V are Transposes of the KV cache; they must feed the MatMuls
        // directly (4-D, no Reshape in between) so that the GPU plugin folds the transpose
        // into the Gemm instead of copying the whole transposed cache on every token.
        // The query heads that share a KV head are stacked along the row axis:
        //   Q:      [B, num_heads, S_q, head_size] -> [B, num_heads_kv, factor * S_q, head_size]
        //           (a pure reshape: the query heads of one KV head are adjacent)
        //   scores: [B, num_heads_kv, factor * S_q, S_k]
        // The leading 0 + special_zero=true copies B at runtime, so this is correct for
        // B == 1, B > 1, and dynamic B alike.
        auto q_r = std::make_shared<ov::op::v1::Reshape>(
            q,
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, num_heads_kv, -1, head_size}),
            true);

        // QK^T -> [B, num_heads_kv, factor * S_q, S_k]
        auto qk = std::make_shared<ov::op::v0::MatMul>(q_r, k, /*tA=*/false, /*tB=*/true);
        ov::Output<ov::Node> probs;
        if (logit_softcap != 0.0f) {
            // as ggml: softcap * tanh(qk * scale / softcap)
            probs = std::make_shared<ov::op::v1::Multiply>(
                qk,
                ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{scale / logit_softcap}));
            probs = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v0::Tanh>(probs),
                ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{logit_softcap}));
        } else {
            probs = std::make_shared<ov::op::v1::Multiply>(qk, scale_node);
        }

        if (has_mask) {
            // Mask arrives as [B, 1, S_q, S_k]. Row j * S_q + s of the scores belongs to query position s, so
            // repeat the mask factor times along the rows, [B, 1, factor * S_q, S_k], and add it to the 4-D
            // scores. Keeping the scores 4-D from the MatMul to the Softmax lets the GPU plugin fuse the scale
            // and the mask into the Gemm: a reshape of the scores in between costs a full pass over them per
            // layer, which is large in prefill. The tiled mask is the same in every layer.
            // The GPU plugin fuses this attention into its SDPA kernel, which works on blocks of keys: a block
            // fully masked with -inf for a row gives NaN (see the SDPA path below), so use a large finite value.
            // kv_rows masks are already shifted and sanitized above.
            ov::Output<ov::Node> mask_finite = has_kv_rows ?
                mask :
                ov::Output<ov::Node>(std::make_shared<ov::op::v1::Maximum>(
                    mask, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f})));
            auto mask_tiled = std::make_shared<ov::op::v0::Tile>(
                mask_finite,
                ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, factor, 1}));
            probs = std::make_shared<ov::op::v1::Add>(probs, mask_tiled);
        }
        probs = std::make_shared<ov::op::v8::Softmax>(probs, /*axis=*/-1);

        // softmax @ V -> [B, num_heads_kv, factor * S_q, head_size]
        auto attn = std::make_shared<ov::op::v0::MatMul>(probs, v);

        // Reshape back to [B, num_heads, S_q, head_size] (combine num_heads_kv * factor).
        auto out_4d_shape =
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, num_heads, -1, head_size});
        ov::Output<ov::Node> out_4d = std::make_shared<ov::op::v1::Reshape>(attn, out_4d_shape, true);
        if (has_kv_rows) {
            out_4d = std::make_shared<ov::op::v1::Multiply>(out_4d, row_valid_scale);
        }

        // The standard SDPA path's downstream is Transpose(0,2,1,3) -> Convert(f32).
        // Replicate it here so callers see the same output layout/dtype.
        res = std::make_shared<ov::op::v1::Transpose>(
            out_4d, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    // Default path: explicit Broadcast → SDPA. Kept as the fallback because
    // (a) it goes through the GPU plugin's micro-SDPA fast path (FlashAttention
    // tiles via DPAS), and (b) the manual path above is still being validated.
    auto tile_kv = [&](int64_t n_heads, int64_t n_heads_kv, int64_t hs, ov::Output<Node> kv, bool transposed = false) {
        int64_t f = n_heads / n_heads_kv;
        if (f > 1 && n_heads_kv > 1) {
            ov::Output<ov::Node> kv_broadcast_shape;
            ov::Output<ov::Node> kv_unsqueezed;
            ov::Output<ov::Node> new_kv_shape;
            auto unsqueeze_axes = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {2});
            kv_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(kv, unsqueeze_axes);

            kv_broadcast_shape = ov::op::v0::Constant::create(ov::element::i64, {5},
                                                              {(int64_t) 1, (int64_t) 1, f, (int64_t) 1, (int64_t) 1});
            new_kv_shape = ov::op::v0::Constant::create(
                ov::element::i64, {4},
                transposed ? std::vector<int64_t>{0, n_heads, hs, -1} : std::vector<int64_t>{0, n_heads, -1, hs});

            kv = std::make_shared<ov::op::v3::Broadcast>(kv_unsqueezed, kv_broadcast_shape,
                                                         ov::op::BroadcastType::BIDIRECTIONAL);
            kv = std::make_shared<ov::op::v1::Reshape>(kv, new_kv_shape, true);
        }
        return kv;
    };

    // Transposed V cache [1, heads, head_size, rows] (GenAI's NPUW_LLM_OPTIMIZE_V_TENSORS layout).
    const bool v_transposed = ggml_openvino_npu_kv_head_major_enabled() && context.is_static() &&
                              context.get_input_names()[2].find("cache_v_l") != std::string::npos;

    // the HFA prefill path has no sinks, and attends the rows of a whole chunk (not those of gemma-4's KV-shared layers)
    const bool use_hfa_gate = ggml_openvino_npu_hfa_prefill_enabled() && context.is_static() && context.is_prefill() &&
                              has_mask && !has_sink && !is_pruned_mask_name(context.get_input_names()[3]);
    if (use_hfa_gate) {
        const int layer = extract_layer(context.get_input_names()[1]);
        auto past_k = context.get_input("ggml_hfa_past_cache_k_l" + std::to_string(layer));
        auto past_v = context.get_input("ggml_hfa_past_cache_v_l" + std::to_string(layer));
        auto hfa_mask = context.get_input("ggml_hfa_mask");
        auto present_k_updates = find_scatter_updates(k_cache);
        auto present_v_updates = find_scatter_updates(v_cache);
        if (!present_v_updates && v_transposed) {
            // Transposed V prefill outputs the chunk rows themselves (see set_rows); the window Slice wraps them.
            ov::Output<ov::Node> rows = v_cache;
            while (auto slice = ov::as_type_ptr<ov::op::v8::Slice>(rows.get_node_shared_ptr())) {
                rows = slice->input_value(0);
            }
            present_v_updates = rows;
        }
        OPENVINO_ASSERT(present_k_updates.has_value() && present_v_updates.has_value(),
                        "HFA prefill requires ScatterUpdate-backed K/V cache inputs");
        if (ggml_openvino_npu_kv_head_major_enabled()) {
            // Head-major cache: past and the new rows are already [1, heads, rows, head_size]
            // (V: [1, heads, head_size, rows] when transposed).
            k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_k, *present_k_updates}, 2);
            v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_v, *present_v_updates},
                                                     v_transposed ? 3 : 2);
        } else {
            auto present_k = reshape_present_kv(*present_k_updates, num_heads_kv, head_size);
            auto present_v = reshape_present_kv(*present_v_updates, num_heads_kv, head_size);
            // Past K/V come in ggml cache layout [1, past, heads, head_size]; NPUW HFA reads tiles from it directly.
            auto to_bhsd = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
            k = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{std::make_shared<ov::op::v1::Transpose>(past_k, to_bhsd), present_k}, 2);
            v = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{std::make_shared<ov::op::v1::Transpose>(past_v, to_bhsd), present_v}, 2);
        }
        k = tile_kv(num_heads, num_heads_kv, head_size, k);
        v = tile_kv(num_heads, num_heads_kv, head_size, v, v_transposed);

        auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, scale_node);
        auto scores = std::make_shared<ov::op::v0::MatMul>(q_scaled, k, false, true);
        auto masked_scores = std::make_shared<ov::op::v1::Add>(scores, hfa_mask);
        auto probs = std::make_shared<ov::op::v8::Softmax>(masked_scores, -1);
        auto attended = std::make_shared<ov::op::v0::MatMul>(probs, v, false, v_transposed);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(
            attended, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        auto output_shape = ov::op::v0::Constant::create(
            ov::element::i64, {3}, std::vector<int64_t>{0, -1, num_heads * head_size});
        res = std::make_shared<ov::op::v1::Reshape>(transposed, output_shape, true);
        auto restored_shape = ov::op::v0::Constant::create(
            ov::element::i64, {4}, std::vector<int64_t>{0, -1, num_heads, head_size});
        res = std::make_shared<ov::op::v1::Reshape>(res, restored_shape, true);
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    k = tile_kv(num_heads, num_heads_kv, head_size, k);
    v = tile_kv(num_heads, num_heads_kv, head_size, v, v_transposed);

    // The NPU 4000 compiler (Lunar Lake) computes ScaledDotProductAttention wrongly when K has one KV head and is
    // square, that is when the attended rows equal the head size (gemma-4 E2B: 512 rows with its 512-wide
    // full-attention heads, 256 rows with its 256-wide sliding-window heads). The same attention as separate MatMuls
    // is correct there. Remove when the NPU compiler computes the op correctly for this shape.
    const auto k_dims = k.get_partial_shape();
    const bool npu_square_k = ggml_openvino_npu_is_4000() && !has_sink && num_heads_kv == 1 &&
                              k_dims.rank().is_static() && k_dims.size() == 4 && k_dims[2].is_static() &&
                              k_dims[3].is_static() && k_dims[2].get_length() == k_dims[3].get_length();

    if (v_transposed || npu_square_k) {
        // The attention as separate ops. SDPA has no transposed-V form: as GenAI does, that case uses
        // MatMul(probs, V^T, transpose_b).
        auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, scale_node);
        ov::Output<ov::Node> scores = std::make_shared<ov::op::v0::MatMul>(q_scaled, k, false, true);
        if (has_mask) {
            scores = std::make_shared<ov::op::v1::Add>(scores, mask);
        }
        auto probs = std::make_shared<ov::op::v8::Softmax>(scores, -1);
        auto attended = std::make_shared<ov::op::v0::MatMul>(probs, v, false, v_transposed);
        res = std::make_shared<ov::op::v1::Transpose>(
            attended, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    // With n_seq_active read from the mask shape, the GPU plugin knows Q's head size and uses its fused SDPA kernel.
    // That kernel works on blocks of keys: a block fully masked with -inf for a row gives exp(-inf - -inf) = NaN,
    // which spreads to the row's result, so mask with a large finite value instead. kv_rows masks are already
    // shifted and sanitized above.
    if (has_mask && !has_kv_rows && ggml_openvino_is_gpu() && !context.is_stateful() &&
        ggml_openvino_shape_from_mask_enabled()) {
        mask = std::make_shared<ov::op::v1::Maximum>(
            mask, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f}));
    }

    constexpr auto causal = false;
    ov::Output<ov::Node> sdpa;
    if (has_mask && has_sink) {
        sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, scale_node, sink, causal);
    } else if (has_mask) {
        sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, scale_node, causal);
    } else {
        // SDPA's fourth input is a mask; use a neutral mask to pass the requested scale as input five.
        auto neutral_mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f});
        sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, neutral_mask, scale_node, causal);
    }
    if (has_kv_rows) {
        sdpa = std::make_shared<ov::op::v1::Multiply>(sdpa, row_valid_scale);
    }
    res = std::make_shared<ov::op::v1::Transpose>(
        sdpa, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
    res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
