#include "speculative-mtp-policy.h"

#include "../src/llama-ext.h"

#include <algorithm>

common_speculative_mtp_export_policy common_speculative_mtp_resolve_policy(
        const common_speculative_mtp_model_facts & facts,
        bool                                       chain_enabled,
        bool                                       ctx_other_is_target) {
    common_speculative_mtp_export_policy p;
    if (!facts.has_mtp || facts.n_layer_nextn <= 0) {
        return p;
    }

    p.valid               = true;
    p.n_mtp_layers        = facts.n_layer_nextn;
    p.is_mem_shared       = ctx_other_is_target && facts.shares_target_kv;
    p.same_position_draft = p.is_mem_shared && facts.uses_shared_position;
    p.chain_heads         = p.n_mtp_layers > 1 && !p.is_mem_shared;
    p.chain_graph         = !p.is_mem_shared && !p.chain_heads && chain_enabled && facts.supports_mtp_chain;
    // Deferred catch-up stores host rows across target decodes; currently enabled iff chained drafting is active.
    p.defer_enabled       = p.chain_graph;

    p.export_nextn_tgt    = true;
    p.export_masked_tgt   = p.is_mem_shared;
    p.export_nextn_dft    = true;
    p.export_masked_dft   = true;
    // Device-row extraction replaces host output and cannot coexist with shared KV, multi-head chaining, or host deferral.
    p.want_dev_rows       = !p.is_mem_shared && !p.chain_heads && !p.defer_enabled;

    return p;
}

common_speculative_mtp_export_policy common_speculative_mtp_resolve_policy(
        const llama_model * model_dft,
        bool                chain_enabled,
        bool                ctx_other_is_target) {
    if (model_dft == nullptr) {
        return {};
    }

    common_speculative_mtp_model_facts facts;
    facts.has_mtp              = llama_model_has_mtp(model_dft);
    facts.n_layer_nextn        = llama_model_n_layer_nextn(model_dft);
    facts.shares_target_kv     = llama_model_shares_target_kv(model_dft);
    facts.uses_shared_position = llama_model_uses_shared_position_draft(model_dft);
    facts.supports_mtp_chain   = llama_model_supports_mtp_chain(model_dft);

    return common_speculative_mtp_resolve_policy(facts, chain_enabled, ctx_other_is_target);
}

bool common_speculative_mtp_dev_rows_compatible(
        ggml_backend_dev_t                      dev_out_tgt,
        bool                                    dev_out_has_events,
        int32_t                                 n_embd_nextn_tgt,
        const std::vector<ggml_backend_dev_t> & dft_devs,
        int32_t                                 n_embd_nextn_dft,
        bool                                    shares_or_borrows_ctx_other) {
    if (dev_out_tgt == nullptr || !dev_out_has_events) {
        return false;
    }
    if (n_embd_nextn_tgt <= 0 || n_embd_nextn_tgt != n_embd_nextn_dft) {
        return false;
    }
    if (shares_or_borrows_ctx_other) {
        return true;
    }
    return std::find(dft_devs.begin(), dft_devs.end(), dev_out_tgt) != dft_devs.end();
}

bool common_speculative_mtp_models_can_share_dev_rows(
        const llama_model                     * model_tgt,
        const std::vector<ggml_backend_dev_t> & dft_devs,
        int32_t                                 n_embd_nextn_dft,
        bool                                    shares_or_borrows_ctx_other) {
    if (model_tgt == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev_out = llama_model_dev_output(model_tgt);
    if (dev_out == nullptr) {
        return false;
    }
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev_out, &props);
    const int32_t n_embd_nextn_tgt = llama_model_n_embd_nextn(model_tgt);
    if (common_speculative_mtp_dev_rows_compatible(
            dev_out,
            props.caps.events,
            n_embd_nextn_tgt,
            dft_devs,
            n_embd_nextn_dft,
            shares_or_borrows_ctx_other)) {
        return true;
    }
    if (!props.caps.events || n_embd_nextn_tgt <= 0 || n_embd_nextn_tgt != n_embd_nextn_dft) {
        return false;
    }
    ggml_backend_buffer_type_t buft_out = ggml_backend_dev_buffer_type(dev_out);
    for (ggml_backend_dev_t dev : dft_devs) {
        if (dev != nullptr && ggml_backend_dev_supports_buft(dev, buft_out)) {
            return true;
        }
    }
    return false;
}

bool common_speculative_mtp_activate_exports(
        llama_context                              * ctx_tgt,
        llama_context                              * ctx_dft,
        const common_speculative_mtp_export_policy & policy) {
    if (ctx_tgt == nullptr || ctx_dft == nullptr) {
        return false;
    }

    if (policy.export_nextn_tgt) {
        llama_set_embeddings_nextn(ctx_tgt, true, policy.export_masked_tgt);
    }
    if (policy.export_nextn_dft) {
        llama_set_embeddings_nextn(ctx_dft, true, policy.export_masked_dft);
    }

    if (!policy.want_dev_rows) {
        return false;
    }

    const bool dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
    if (!dev_rows) {
        llama_set_ctx_state_src(ctx_dft, nullptr);
        llama_set_embeddings_nextn_dev(ctx_tgt, false);
    }
    return dev_rows;
}
