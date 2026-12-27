#include "speculative-mtp-policy.h"
#include "../src/llama-ext.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static ggml_backend_dev_t fake_dev(uintptr_t id) {
    return reinterpret_cast<ggml_backend_dev_t>(id);
}

static void test_policy_truth_table() {
    // 1. Non-MTP model -> invalid, all exports disabled.
    {
        common_speculative_mtp_model_facts f;
        f.has_mtp       = false;
        f.n_layer_nextn = 0;
        const auto p = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/true, /*ctx_other_is_target=*/true);
        require(!p.valid, "non-MTP model is invalid");
        require(!p.export_nextn_tgt && !p.export_masked_tgt, "non-MTP disables target export");
        require(!p.export_nextn_dft && !p.export_masked_dft, "non-MTP disables draft export");
        require(!p.want_dev_rows && !p.is_mem_shared && !p.chain_heads && !p.chain_graph && !p.defer_enabled,
                "non-MTP disables all MTP modes");
    }

    // 2. Repurposed router layer (GraniteSwitch: n_layer_nextn=1, router_layer>=0 -> has_mtp=false).
    {
        common_speculative_mtp_model_facts f;
        f.has_mtp       = false;
        f.n_layer_nextn = 1;
        const auto p = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/false, /*ctx_other_is_target=*/false);
        require(!p.valid && !p.export_nextn_tgt && !p.want_dev_rows,
                "repurposed router_layer model is rejected for MTP exports");
    }

    // 3. Shared-KV model (Gemma4Assistant): paired vs unpaired ctx_other_is_target.
    {
        common_speculative_mtp_model_facts f;
        f.has_mtp              = true;
        f.n_layer_nextn        = 2;
        f.shares_target_kv     = true;
        f.uses_shared_position = true;
        f.supports_mtp_chain   = false;

        const auto paired = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/true, /*ctx_other_is_target=*/true);
        require(paired.valid && paired.n_mtp_layers == 2, "shared-KV paired is valid");
        require(paired.is_mem_shared && paired.same_position_draft, "shared-KV paired sets shared flags");
        require(!paired.chain_heads && !paired.chain_graph && !paired.defer_enabled,
                "shared-KV paired disables head/graph chaining and deferral");
        require(paired.export_nextn_tgt && paired.export_masked_tgt, "shared-KV paired uses masked target export");
        require(paired.export_nextn_dft && paired.export_masked_dft, "shared-KV paired uses masked draft export");
        require(!paired.want_dev_rows, "shared-KV paired disables target device rows");

        const auto unpaired = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/true, /*ctx_other_is_target=*/false);
        require(unpaired.valid && !unpaired.is_mem_shared && !unpaired.same_position_draft,
                "shared-KV model without target ctx_other pairing does not claim shared memory");
        require(unpaired.chain_heads && !unpaired.export_masked_tgt && !unpaired.want_dev_rows,
                "unpaired multi-layer shared-KV model falls back to multi-head unmasked export");
    }

    // 4. Multi-head model (Step35 / HyV3 / MiMo2: n_layer_nextn > 1, own KV).
    for (bool chain_enabled : {false, true}) {
        common_speculative_mtp_model_facts f;
        f.has_mtp            = true;
        f.n_layer_nextn      = 3;
        f.shares_target_kv   = false;
        f.supports_mtp_chain = true; // even if advertised, chain_heads takes precedence

        const auto p = common_speculative_mtp_resolve_policy(f, chain_enabled, /*ctx_other_is_target=*/true);
        require(p.valid && p.n_mtp_layers == 3, "multi-head is valid");
        require(!p.is_mem_shared && p.chain_heads && !p.chain_graph && !p.defer_enabled,
                "multi-head selects chain_heads and suppresses chain_graph/defer");
        require(p.export_nextn_tgt && !p.export_masked_tgt, "multi-head uses unmasked target export");
        require(p.export_nextn_dft && p.export_masked_dft, "multi-head uses masked draft export");
        require(!p.want_dev_rows, "multi-head disables target device rows");
    }

    // 5. Single-head chainable model (Qwen3.5 / uncompressed Qwen4Exp): sequential vs chained.
    {
        common_speculative_mtp_model_facts f;
        f.has_mtp            = true;
        f.n_layer_nextn      = 1;
        f.shares_target_kv   = false;
        f.supports_mtp_chain = true;

        const auto seq = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/false, /*ctx_other_is_target=*/true);
        require(seq.valid && !seq.is_mem_shared && !seq.chain_heads && !seq.chain_graph && !seq.defer_enabled,
                "chainable model with chain disabled runs sequential");
        require(seq.export_nextn_tgt && !seq.export_masked_tgt, "sequential uses unmasked target export");
        require(seq.export_nextn_dft && seq.export_masked_dft, "sequential uses masked draft export");
        require(seq.want_dev_rows, "sequential requests target device rows");

        const auto ch = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/true, /*ctx_other_is_target=*/true);
        require(ch.valid && !ch.is_mem_shared && !ch.chain_heads && ch.chain_graph && ch.defer_enabled,
                "chainable model with chain enabled activates chain_graph and defer_enabled");
        require(ch.export_nextn_tgt && !ch.export_masked_tgt, "chained uses unmasked target export");
        require(ch.export_nextn_dft && ch.export_masked_dft, "chained uses masked draft export");
        require(!ch.want_dev_rows, "chained disables target device rows because catch-up is deferred on host");
    }

    // 6. Single-head non-chainable model (compressed Qwen4Exp / DeepSeek / GLM / Qwen3.5MoE).
    {
        common_speculative_mtp_model_facts f;
        f.has_mtp            = true;
        f.n_layer_nextn      = 1;
        f.shares_target_kv   = false;
        f.supports_mtp_chain = false;

        const auto p = common_speculative_mtp_resolve_policy(f, /*chain_enabled=*/true, /*ctx_other_is_target=*/false);
        require(p.valid && !p.chain_graph && !p.defer_enabled && p.want_dev_rows,
                "non-chainable single-head model stays sequential with dev_rows even when chain is requested");
    }

    // 7. Null-safety on model-handle wrappers and staging getters.
    {
        const auto p = common_speculative_mtp_resolve_policy(
                static_cast<const llama_model *>(nullptr), /*chain_enabled=*/true, /*ctx_other_is_target=*/true);
        require(!p.valid && !p.export_nextn_tgt && !p.want_dev_rows, "null model yields invalid policy");
        require(!llama_model_has_mtp(nullptr), "llama_model_has_mtp(nullptr) is false");
        require(!llama_model_uses_ctx_other(nullptr), "llama_model_uses_ctx_other(nullptr) is false");
        require(llama_model_dev_output(nullptr) == nullptr, "llama_model_dev_output(nullptr) is null");
        require(!common_speculative_mtp_models_can_share_dev_rows(nullptr, {}, 128, true),
                "null target model cannot share dev rows");
        require(!common_speculative_mtp_activate_exports(nullptr, nullptr, p),
                "null contexts do not activate dev rows");
    }
}

static void test_dev_rows_compatibility() {
    const ggml_backend_dev_t d0 = fake_dev(0x1000);
    const ggml_backend_dev_t d1 = fake_dev(0x2000);
    const ggml_backend_dev_t d2 = fake_dev(0x3000);

    // Single matching GPU with events and matching NextN width.
    require(common_speculative_mtp_dev_rows_compatible(d0, true, 10240, {d0}, 10240, false),
            "matching single GPU with events and equal width allows dev_rows");

    // Multi-GPU false-positive regression:
    // target spans [d0, d1] with output layer on d1; standalone draft is pinned to [d0].
    // Draft backends do NOT include d1, so supports_state_row() fails at runtime.
    require(!common_speculative_mtp_dev_rows_compatible(d1, true, 10240, {d0}, 10240, false),
            "multi-GPU output on d1 with standalone draft on d0 rejects dev_rows");

    // Multi-GPU positive: draft includes target's output device d1.
    require(common_speculative_mtp_dev_rows_compatible(d1, true, 10240, {d0, d1}, 10240, false),
            "multi-GPU standalone draft containing output device d1 allows dev_rows");

    // Table-borrowing false-negative regression:
    // target output is on d1; bare draft is on [d0] or CPU ({}), but ctx_other inherits target devices.
    require(common_speculative_mtp_dev_rows_compatible(d1, true, 10240, {d0}, 10240, true),
            "table-borrowing draft on d0 with target output on d1 allows dev_rows via ctx_other inheritance");
    require(common_speculative_mtp_dev_rows_compatible(d1, true, 10240, {}, 10240, true),
            "CPU-only table-borrowing draft with target output on d1 allows dev_rows via ctx_other inheritance");

    // Embedding width mismatch must reject even when devices match or share ctx_other.
    require(!common_speculative_mtp_dev_rows_compatible(d0, true, 10240, {d0}, 2560, false),
            "width mismatch rejects dev_rows on matching device");
    require(!common_speculative_mtp_dev_rows_compatible(d1, true, 10240, {d1}, 2560, true),
            "width mismatch rejects dev_rows even when sharing/borrowing");
    require(!common_speculative_mtp_dev_rows_compatible(d0, true, 0, {d0}, 0, true),
            "zero NextN width rejects dev_rows");
    require(!common_speculative_mtp_dev_rows_compatible(d0, true, -1, {d0}, -1, true),
            "negative NextN width rejects dev_rows");

    // Missing output device or device without events (e.g. CPU output layer when n_gpu_layers == 0).
    require(!common_speculative_mtp_dev_rows_compatible(nullptr, true, 10240, {d0}, 10240, true),
            "null output device rejects dev_rows");
    require(!common_speculative_mtp_dev_rows_compatible(d2, false, 10240, {d2}, 10240, true),
            "output device without events rejects dev_rows");
}

int main() {
    test_policy_truth_table();
    test_dev_rows_compatibility();
    fprintf(stderr, "PASS test-mtp-export-policy\n");
    return 0;
}
