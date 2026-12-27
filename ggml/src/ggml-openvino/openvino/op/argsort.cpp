#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"
#include "ggml.h"

#include <cstdint>
#include <limits>
#include <openvino/frontend/exception.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/gather_elements.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/logical_and.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/minimum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scatter_elements_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/tile.hpp>
#include <openvino/op/topk.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_argsort(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);

    const int32_t order = context.get_output_op_params()[0];

    ov::op::v11::TopK::Mode mode;
    switch (order) {
    case GGML_SORT_ORDER_ASC:
        mode = ov::op::v11::TopK::Mode::MIN;
        break;
    case GGML_SORT_ORDER_DESC:
        mode = ov::op::v11::TopK::Mode::MAX;
        break;
    default:
        FRONT_END_OP_CONVERSION_CHECK(false, "Unsupported GGML_OP_ARGSORT order: ", order);
    }

    // Stateful models drop the leading size-1 batch dim, so the expert axis is 2 there
    // instead of 3 (same rank-3-vs-rank-4 split as get_rows.cpp / process_view_input).
    const int axis = (context.is_stateful() && input.get_partial_shape().rank() == 3) ? 2 : 3;

    auto k = std::make_shared<ov::op::v0::Squeeze>(get_dimensions(input.get_node_shared_ptr(), {axis}),
                                                   ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));

    auto topk = std::make_shared<ov::op::v11::TopK>(input, k, axis, mode, ov::op::v11::TopK::SortType::SORT_VALUES,
                                                    context.get_output_type(), false);

    return rename_outputs_with_suffix({topk->output(1)}, context.get_name());
}

OutputVector translate_top_k(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    const int64_t k = context.get_output_shape()[3].get_length();
    const auto shape = input.get_partial_shape();
    if (ggml_openvino_is_gpu() && shape.rank() == 4 && shape[3].is_static() &&
        shape[3].get_length() > 65535 && shape[3].get_length() <= INT32_MAX && k <= 64) {
        const int64_t width = shape[3].get_length();
        int64_t chunk_size = 4096;
        while (chunk_size >= 1024 && width % chunk_size != 0) {
            --chunk_size;
        }
        if (chunk_size >= 1024) {
            const int64_t chunks = width / chunk_size;
            auto chunked = std::make_shared<ov::op::v1::Reshape>(input,
                ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{-1, 1, chunks, chunk_size}), false);
            // Each global top-k candidate is in its chunk's top-k set.
            // Value sorting selects the parallel GPU kernel; ggml allows any index order.
            auto local = std::make_shared<ov::op::v11::TopK>(chunked,
                ov::op::v0::Constant::create(ov::element::i32, {}, {k}), -1,
                ov::op::v11::TopK::Mode::MAX, ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i32, false);
            std::vector<int32_t> offsets(chunks);
            for (int64_t i = 0; i < chunks; ++i) {
                offsets[i] = i * chunk_size;
            }
            auto indices = std::make_shared<ov::op::v1::Add>(local->output(1),
                ov::op::v0::Constant::create(ov::element::i32, {1, 1, size_t(chunks), 1}, offsets));
            auto candidate_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, -1, chunks * k});
            auto values = std::make_shared<ov::op::v1::Reshape>(local->output(0), candidate_shape, false);
            auto candidate_indices = std::make_shared<ov::op::v1::Reshape>(indices, candidate_shape, false);
            auto selected = std::make_shared<ov::op::v11::TopK>(values,
                ov::op::v0::Constant::create(ov::element::i32, {}, {k}), -1,
                ov::op::v11::TopK::Mode::MAX, ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i32, false);
            auto result = std::make_shared<ov::op::v6::GatherElements>(candidate_indices, selected->output(1), 3);
            auto output_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{
                get_dimensions(input.get_node_shared_ptr(), {0, 1, 2}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {k})}, 0);
            return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(result, output_shape, false)}, context.get_name());
        }
    }
    auto topk = std::make_shared<ov::op::v11::TopK>(
        input, ov::op::v0::Constant::create(ov::element::i32, {}, {k}), -1,
        ov::op::v11::TopK::Mode::MAX, ov::op::v11::TopK::SortType::NONE, ov::element::i32, false);
    return rename_outputs_with_suffix({topk->output(1)}, context.get_name());
}

OutputVector translate_top_k_mask(const NodeContext & context) {
    num_inputs_check(context, 2, 5);
    const int op_case    = context.get_op_case();
    const bool has_score  = (op_case & 1) != 0;
    const bool has_blocks = (op_case & 2) != 0;
    const bool has_extra  = (op_case & 4) != 0;

    auto mask  = process_view_input_new(context, 0);
    auto top_k = process_view_input_new(context, 1);

    size_t next_idx = 2;
    ov::Output<ov::Node> score;
    ov::Output<ov::Node> blocks;
    ov::Output<ov::Node> extra;
    if (has_score)  { score  = process_view_input_new(context, next_idx++); }
    if (has_blocks) { blocks = process_view_input_new(context, next_idx++); }
    if (has_extra)  { extra  = process_view_input_new(context, next_idx++); }

    const auto mask_et = mask.get_element_type();
    const auto mask_shape = mask.get_partial_shape();
    const auto topk_shape = top_k.get_partial_shape();
    FRONT_END_OP_CONVERSION_CHECK(mask_shape.rank().is_static() && mask_shape.rank().get_length() == 4 &&
                                  topk_shape.rank().is_static() && topk_shape.rank().get_length() == 4,
                                  "TOP_K_MASK expects rank-4 tensors");

    const auto n_kv_dim = get_dimensions(mask.get_node_shared_ptr(), {3}); // [1] i64
    const auto out_dims_012 = get_dimensions(top_k.get_node_shared_ptr(), {0, 1, 2}); // [3] i64
    const auto out_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{out_dims_012, n_kv_dim}, 0);

    // Tile mask cyclically along dims 0, 1, 2 to match top_k (works for both static and dynamic dims).
    ov::Output<ov::Node> mask_bcast = mask;
    if (mask_shape[0] != topk_shape[0] || mask_shape[1] != topk_shape[1] || mask_shape[2] != topk_shape[2]) {
        auto mask_dims_012 = get_dimensions(mask.get_node_shared_ptr(), {0, 1, 2});
        auto rep_012 = std::make_shared<ov::op::v1::Divide>(out_dims_012, mask_dims_012);
        auto repeats = std::make_shared<ov::op::v0::Concat>(
            OutputVector{rep_012, ov::op::v0::Constant::create(ov::element::i64, {1}, {1})}, 0);
        mask_bcast = std::make_shared<ov::op::v0::Tile>(mask, repeats);
    }

    auto zero_i32 = ov::op::v0::Constant::create(ov::element::i32, {}, {int32_t(0)});
    auto one_i32  = ov::op::v0::Constant::create(ov::element::i32, {}, {int32_t(1)});
    auto neg1_i32 = ov::op::v0::Constant::create(ov::element::i32, {}, {int32_t(-1)});

    // Determine n_pick (valid range for top_k indices).
    ov::Output<ov::Node> n_pick_i64;
    if (has_blocks) {
        n_pick_i64 = get_dimensions(blocks.get_node_shared_ptr(), {2});
    } else if (has_score) {
        n_pick_i64 = get_dimensions(score.get_node_shared_ptr(), {3});
    } else {
        n_pick_i64 = n_kv_dim;
    }
    auto n_pick_i32 = std::make_shared<ov::op::v0::Convert>(
        std::make_shared<ov::op::v0::Squeeze>(n_pick_i64, ov::op::v0::Constant::create(ov::element::i64, {1}, {0})),
        ov::element::i32);
    auto n_pick_max = std::make_shared<ov::op::v1::Maximum>(
        std::make_shared<ov::op::v1::Add>(n_pick_i32, neg1_i32), zero_i32);

    ov::Output<ov::Node> p_valid = std::make_shared<ov::op::v1::LogicalAnd>(
        std::make_shared<ov::op::v1::GreaterEqual>(top_k, zero_i32),
        std::make_shared<ov::op::v1::Less>(top_k, n_pick_i32));
    ov::Output<ov::Node> p_safe = std::make_shared<ov::op::v1::Minimum>(
        std::make_shared<ov::op::v1::Maximum>(top_k, zero_i32), n_pick_max);

    if (has_score) {
        // Pad score with 1 sentinel -inf column on axis 3 so GatherElements stays in-bounds even when n_pick == 0.
        auto ninf_f32 = ov::op::v0::Constant::create(ov::element::f32, {}, {-std::numeric_limits<float>::infinity()});
        auto score_pad_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{
            get_dimensions(score.get_node_shared_ptr(), {0, 1, 2}),
            ov::op::v0::Constant::create(ov::element::i64, {1}, {1})}, 0);
        auto score_pad = std::make_shared<ov::op::v3::Broadcast>(ninf_f32, score_pad_shape);
        auto score_padded = std::make_shared<ov::op::v0::Concat>(OutputVector{score, score_pad}, 3);
        auto gathered_score = std::make_shared<ov::op::v6::GatherElements>(score_padded, p_safe, 3);
        auto score_ok = std::make_shared<ov::op::v1::Greater>(gathered_score, ninf_f32);
        p_valid = std::make_shared<ov::op::v1::LogicalAnd>(p_valid, score_ok);
    }

    ov::Output<ov::Node> cols;
    if (has_blocks) {
        // blocks has OV shape [1, 1, n_pick, n_blk] -> reshape dynamically to [n_pick, n_blk]
        // and append 1 sentinel row (-1) so Gather stays in-bounds even when n_pick == 0.
        auto blocks_2d = std::make_shared<ov::op::v1::Reshape>(
            blocks, get_dimensions(blocks.get_node_shared_ptr(), {2, 3}), false);
        auto blk_pad_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{
            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
            get_dimensions(blocks.get_node_shared_ptr(), {3})}, 0);
        auto blk_pad = std::make_shared<ov::op::v3::Broadcast>(neg1_i32, blk_pad_shape);
        auto blocks_padded = std::make_shared<ov::op::v0::Concat>(OutputVector{blocks_2d, blk_pad}, 0);
        // Gather(blocks_padded, p_safe, axis=0) -> [ne3, ne2, ne1, n_top, n_blk]
        auto gathered_blks = std::make_shared<ov::op::v8::Gather>(
            blocks_padded, p_safe, ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        // Mask out blocks whose pick p was invalid by mapping them to -1.
        auto p_valid_5d = std::make_shared<ov::op::v1::Reshape>(
            p_valid,
            std::make_shared<ov::op::v0::Concat>(OutputVector{
                get_dimensions(top_k.get_node_shared_ptr(), {0, 1, 2, 3}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {1})}, 0),
            false);
        auto masked_blks = std::make_shared<ov::op::v1::Select>(p_valid_5d, gathered_blks, neg1_i32);
        auto flat_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{
            out_dims_012, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1})}, 0);
        cols = std::make_shared<ov::op::v1::Reshape>(masked_blks, flat_shape, false);
    } else {
        cols = std::make_shared<ov::op::v1::Select>(p_valid, top_k, neg1_i32);
    }

    if (has_extra) {
        cols = std::make_shared<ov::op::v0::Concat>(OutputVector{cols, extra}, 3);
    }

    // Build output initialized to -INFINITY with 1 extra sentinel column at index n_kv for out-of-range indices.
    auto n_kv_i32 = std::make_shared<ov::op::v0::Convert>(
        std::make_shared<ov::op::v0::Squeeze>(n_kv_dim, ov::op::v0::Constant::create(ov::element::i64, {1}, {0})),
        ov::element::i32);
    auto n_kv_max = std::make_shared<ov::op::v1::Maximum>(
        std::make_shared<ov::op::v1::Add>(n_kv_i32, neg1_i32), zero_i32);
    auto col_valid = std::make_shared<ov::op::v1::LogicalAnd>(
        std::make_shared<ov::op::v1::GreaterEqual>(cols, zero_i32),
        std::make_shared<ov::op::v1::Less>(cols, n_kv_i32));
    auto col_gather = std::make_shared<ov::op::v1::Minimum>(
        std::make_shared<ov::op::v1::Maximum>(cols, zero_i32), n_kv_max);
    auto col_scatter = std::make_shared<ov::op::v1::Select>(col_valid, cols, n_kv_i32);

    auto ninf_val = (mask_et == ov::element::f16)
        ? ov::op::v0::Constant::create(ov::element::f16, {}, {ov::float16(-std::numeric_limits<float>::infinity())})
        : ov::op::v0::Constant::create(ov::element::f32, {}, {-std::numeric_limits<float>::infinity()});

    auto mask_vals = std::make_shared<ov::op::v6::GatherElements>(mask_bcast, col_gather, 3);
    auto updates   = std::make_shared<ov::op::v1::Select>(col_valid, mask_vals, ninf_val);

    auto one_i64 = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto n_kv_plus1 = std::make_shared<ov::op::v1::Add>(n_kv_dim, one_i64);
    auto padded_shape = std::make_shared<ov::op::v0::Concat>(OutputVector{out_dims_012, n_kv_plus1}, 0);
    auto dst_padded = std::make_shared<ov::op::v3::Broadcast>(ninf_val, padded_shape);

    auto scattered = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        dst_padded, col_scatter, updates, ov::op::v0::Constant::create(ov::element::i64, {}, {3}));

    auto start_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto step_c  = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axis_c  = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    auto res = std::make_shared<ov::op::v8::Slice>(scattered, start_c, n_kv_dim, step_c, axis_c);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
