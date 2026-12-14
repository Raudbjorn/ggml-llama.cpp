#pragma once

#include "llama-ext.h"
#include "llama-graph.h"

#include <algorithm>

// Chained MTP runs a single sequence. Only the first output row is supplied by the
// caller; each subsequent step consumes the preceding token and hidden state.
// Keep projected and hidden rows flat, including Qwen4Exp's parallel HC streams.
template <typename Block, typename Head, typename Next>
static void build_qwen_mtp_chain(
        llm_graph_context & g, ggml_tensor * projected, ggml_tensor * pos, ggml_tensor * out_ids,
        const Block & block, const Head & head, const Next & next) {
    auto * ctx = g.ctx0;
    const int64_t n_catchup = g.n_tokens - g.n_outputs;
    GGML_ASSERT(n_catchup >= 0 && n_catchup < g.n_tokens && g.ubatch.n_seqs_unq == 1);

    // Project the complete input before taking views so backend splits copy full input tensors.
    auto rows = [&](int64_t start, int64_t width) {
        return ggml_view_2d(ctx, projected, projected->ne[0], width, projected->nb[1], start*projected->nb[1]);
    };
    auto step = [&](ggml_tensor * x, int64_t start) {
        const int64_t width = x->ne[1];
        // M-RoPE stores positions section-major, with one full batch per section.
        const int64_t sections = pos->ne[0] / g.n_tokens;
        ggml_tensor * p = ggml_view_2d(ctx, pos, width, sections, g.n_tokens*pos->nb[0], start*pos->nb[0]);
        p = ggml_cont_1d(ctx, p, width*sections);
        return block(x, p, start);
    };

    ggml_tensor * hidden_all = nullptr;
    if (n_catchup > 0) {
        // The attention block expands the KV stores even if no output needs these rows.
        ggml_tensor * catchup = step(rows(0, n_catchup), 0);
        if (!g.cparams.embeddings_nextn_masked) {
            ggml_build_forward_expand(g.gf, catchup);
            hidden_all = catchup;
        }
    }

    ggml_tensor * x = rows(n_catchup, 1);
    ggml_tensor * outputs = nullptr;
    for (int64_t row = n_catchup; row < g.n_tokens; ++row) {
        ggml_tensor * hidden = step(x, row);
        ggml_tensor * logits = head(hidden);
        ggml_tensor * id = ggml_argmax(ctx, logits);

        // Match the sequential draft sampler's top-K confidence. The winning id
        // comes from the full logits because top_k does not promise ordering.
        const int64_t k = std::min<int64_t>(LLAMA_DRAFT_TOP_K, logits->ne[0]);
        ggml_tensor * candidates = ggml_top_k(ctx, logits, k);
        ggml_tensor * top = ggml_get_rows(ctx, ggml_reshape_2d(ctx, logits, 1, logits->ne[0]), candidates);
        top = ggml_reshape_2d(ctx, top, k, 1);
        ggml_tensor * probs = ggml_soft_max(ctx, top);
        ggml_tensor * prob = ggml_get_rows(ctx, ggml_reshape_2d(ctx, probs, 1, k), ggml_argmax(ctx, top));
        ggml_tensor * id_f = ggml_cast(ctx, ggml_reshape_2d(ctx, id, 1, 1), GGML_TYPE_F32);
        ggml_tensor * output = ggml_concat(ctx, id_f, prob, 0);
        outputs = outputs ? ggml_concat(ctx, outputs, output, 1) : output;
        hidden_all = hidden_all ? ggml_concat(ctx, hidden_all, hidden, 1) : hidden;
        if (row + 1 < g.n_tokens) {
            x = next(id, hidden);
        }
    }

    g.cb(hidden_all, "h_nextn", -1);
    g.res->t_h_nextn = hidden_all;
    ggml_build_forward_expand(g.gf, hidden_all);
    // The registered output-index input must remain allocated even though the
    // packed output suffix is selected when the graph is built.
    ggml_build_forward_expand(g.gf, ggml_view_1d(ctx, out_ids, out_ids->ne[0], 0));
    g.cb(outputs, "result_output", -1);
    g.res->t_logits = outputs;
}
