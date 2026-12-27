#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <vector>

// Pure model capabilities used to derive MTP hidden-state export and draft-mode policy.
struct common_speculative_mtp_model_facts {
    bool    has_mtp              = false; // llama_model_has_mtp(model)
    int32_t n_layer_nextn        = 0;     // raw nextn_predict_layers from model hparams
    bool    shares_target_kv     = false; // llama_model_shares_target_kv(model)
    bool    uses_shared_position = false; // llama_model_uses_shared_position_draft(model)
    bool    supports_mtp_chain   = false; // llama_model_supports_mtp_chain(model)
};

// Resolved MTP export and draft-mode policy shared by memory fitting and live drafting.
// Pure value type: carries no context handles, backend state, or allocations.
struct common_speculative_mtp_export_policy {
    bool    valid               = false; // true iff model is MTP-capable
    int32_t n_mtp_layers        = 0;     // raw n_layer_nextn when valid, else 0
    bool    is_mem_shared       = false; // ctx_other_is_target && shares_target_kv
    bool    same_position_draft = false; // is_mem_shared && uses_shared_position
    bool    chain_heads         = false; // valid && n_mtp_layers > 1 && !is_mem_shared
    bool    chain_graph         = false; // valid && !is_mem_shared && !chain_heads && chain_enabled && supports_mtp_chain
    bool    defer_enabled       = false; // catch-up rows deferred on host (currently == chain_graph)

    bool    export_nextn_tgt    = false; // enable target h_nextn export
    bool    export_masked_tgt   = false; // masked target h_nextn export (shared-KV only)
    bool    export_nextn_dft    = false; // enable draft h_nextn export
    bool    export_masked_dft   = false; // masked draft h_nextn export
    bool    want_dev_rows       = false; // eligible for target h_nextn device buffer sharing
};

// Pure policy derivation from explicit model facts.
// ctx_other_is_target must reflect the runtime pairing invariant (llama_get_ctx_other(ctx_dft) == ctx_tgt).
common_speculative_mtp_export_policy common_speculative_mtp_resolve_policy(
        const common_speculative_mtp_model_facts & facts,
        bool                                       chain_enabled,
        bool                                       ctx_other_is_target);

// Policy derivation from a loaded draft model (works in both no_alloc and allocated modes).
common_speculative_mtp_export_policy common_speculative_mtp_resolve_policy(
        const llama_model * model_dft,
        bool                chain_enabled,
        bool                ctx_other_is_target);

// Pure target-to-draft h_nextn device-row compatibility check.
// Mirrors llama_context::h_nextn_dev_alloc() and llama_context::supports_state_row():
//   - target output device must exist and support events
//   - target and draft NextN hidden widths must be positive and equal
//   - draft must share/borrow target devices (shares_model || ctx_other borrows target devices)
//     or hold dev_out_tgt in its own device list
bool common_speculative_mtp_dev_rows_compatible(
        ggml_backend_dev_t                      dev_out_tgt,
        bool                                    dev_out_has_events,
        int32_t                                 n_embd_nextn_tgt,
        const std::vector<ggml_backend_dev_t> & dft_devs,
        int32_t                                 n_embd_nextn_dft,
        bool                                    shares_or_borrows_ctx_other);

// Model-level wrapper around common_speculative_mtp_dev_rows_compatible().
bool common_speculative_mtp_models_can_share_dev_rows(
        const llama_model                     * model_tgt,
        const std::vector<ggml_backend_dev_t> & dft_devs,
        int32_t                                 n_embd_nextn_dft,
        bool                                    shares_or_borrows_ctx_other);

// Activate target and draft MTP hidden-state exports on live contexts.
// When policy.want_dev_rows is true, attempts device-row sharing and rolls back cleanly
// to host rows if either target allocation or draft state-source attachment fails.
// Returns true iff target h_nextn device rows are active.
bool common_speculative_mtp_activate_exports(
        llama_context                              * ctx_tgt,
        llama_context                              * ctx_dft,
        const common_speculative_mtp_export_policy & policy);
