#include "graph-profile.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool ggml_sycl_rope_fusion_profile_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_SYCL_ROPE_FUSION_PROFILE");
        return value != nullptr && strcmp(value, "1") == 0;
    }();
    return enabled;
}

struct ggml_sycl_rope_fusion_profile {
    std::atomic<uint64_t> graph_calls             = 0;
    std::atomic<uint64_t> rope_nodes              = 0;
    std::atomic<uint64_t> structural_matches      = 0;
    std::atomic<uint64_t> eligible_matches        = 0;
    std::atomic<uint64_t> decode_eligible_matches = 0;
    std::atomic<uint64_t> batched_eligible_matches = 0;
    std::atomic<uint64_t> eligible_index_rows     = 0;
    std::atomic<uint64_t> reject_ne3              = 0;
    std::atomic<uint64_t> reject_set_rows_type    = 0;
    std::atomic<uint64_t> reject_index_type       = 0;
    std::atomic<uint64_t> reject_view_shape       = 0;
    std::atomic<uint64_t> reject_rope_mode        = 0;

    ~ggml_sycl_rope_fusion_profile() {
        if (!ggml_sycl_rope_fusion_profile_enabled()) {
            return;
        }
        fprintf(
            stderr,
            "GGML_SYCL_ROPE_FUSION_PROFILE: graph_calls=%" PRIu64 " rope_nodes=%" PRIu64
            " structural_matches=%" PRIu64 " eligible_matches=%" PRIu64
            " decode_eligible_matches=%" PRIu64 " batched_eligible_matches=%" PRIu64
            " eligible_index_rows=%" PRIu64 " reject_ne3=%" PRIu64
            " reject_set_rows_type=%" PRIu64 " reject_index_type=%" PRIu64
            " reject_view_shape=%" PRIu64 " reject_rope_mode=%" PRIu64 "\n",
            graph_calls.load(), rope_nodes.load(), structural_matches.load(), eligible_matches.load(),
            decode_eligible_matches.load(), batched_eligible_matches.load(), eligible_index_rows.load(),
            reject_ne3.load(), reject_set_rows_type.load(), reject_index_type.load(),
            reject_view_shape.load(), reject_rope_mode.load());
    }
};

static ggml_sycl_rope_fusion_profile & ggml_sycl_rope_fusion_profile_data() {
    static ggml_sycl_rope_fusion_profile profile;
    return profile;
}

static bool ggml_sycl_rope_view_set_rows_eligible(
        const ggml_cgraph * cgraph, int node_idx, ggml_sycl_rope_fusion_profile & profile) {
    const ggml_tensor * rope     = cgraph->nodes[node_idx + 0];
    const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
    const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

    if (rope->src[0]->ne[3] != 1) {
        profile.reject_ne3.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        profile.reject_set_rows_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        profile.reject_index_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        profile.reject_view_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE) {
        profile.reject_rope_mode.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

// FFN fusion eligibility profiler.
//
// Upstream CUDA fuses the dense feed-forward block as
// (ffn_up MUL_MAT, ffn_gate MUL_MAT, GLU) into a single kernel, optionally
// absorbing bias and scale. The fork's build_ffn emits exactly that shape for
// LLM_FFN_SILU with LLM_FFN_PAR: two MUL_MAT nodes feeding ggml_swiglu_split
// (src/llama-graph.cpp:1336). SYCL currently fuses only the MoE MUL_MAT_ID path.
//
// This counts how many production sites would actually qualify before any kernel
// is written. The ROPE fusion effort proved the value of measuring first: it was
// structurally matched but 0% production-eligible because SET_ROWS destinations
// were q8_0.
bool ggml_sycl_ffn_fusion_profile_enabled() {
    static const bool enabled = ggml_sycl_get_env("GGML_SYCL_FFN_FUSION_PROFILE", 0) != 0;
    return enabled;
}

struct ggml_sycl_ffn_fusion_profile {
    std::atomic<uint64_t> graph_calls              = 0;
    std::atomic<uint64_t> glu_nodes                = 0;
    std::atomic<uint64_t> structural_matches       = 0;
    std::atomic<uint64_t> eligible_matches         = 0;
    std::atomic<uint64_t> decode_eligible_matches  = 0;
    std::atomic<uint64_t> batched_eligible_matches = 0;
    std::atomic<uint64_t> reject_not_mul_mat       = 0;
    std::atomic<uint64_t> reject_src_mismatch      = 0;
    std::atomic<uint64_t> reject_glu_op            = 0;
    std::atomic<uint64_t> reject_type              = 0;
    std::atomic<uint64_t> reject_shape             = 0;
    std::atomic<uint64_t> reject_non_contig        = 0;

    ~ggml_sycl_ffn_fusion_profile() {
        if (!ggml_sycl_ffn_fusion_profile_enabled()) {
            return;
        }
        fprintf(
            stderr,
            "GGML_SYCL_FFN_FUSION_PROFILE: graph_calls=%" PRIu64 " glu_nodes=%" PRIu64
            " structural_matches=%" PRIu64 " eligible_matches=%" PRIu64
            " decode_eligible_matches=%" PRIu64 " batched_eligible_matches=%" PRIu64
            " reject_not_mul_mat=%" PRIu64 " reject_src_mismatch=%" PRIu64
            " reject_glu_op=%" PRIu64 " reject_type=%" PRIu64
            " reject_shape=%" PRIu64 " reject_non_contig=%" PRIu64 "\n",
            graph_calls.load(), glu_nodes.load(), structural_matches.load(),
            eligible_matches.load(), decode_eligible_matches.load(),
            batched_eligible_matches.load(), reject_not_mul_mat.load(),
            reject_src_mismatch.load(), reject_glu_op.load(), reject_type.load(),
            reject_shape.load(), reject_non_contig.load());
    }
};

static ggml_sycl_ffn_fusion_profile & ggml_sycl_ffn_fusion_profile_data() {
    static ggml_sycl_ffn_fusion_profile profile;
    return profile;
}

// Mirrors the upstream CUDA ggml_cuda_should_fuse_mul_mat predicate: both
// producers must be MUL_MAT feeding one GLU, sharing the same activation input,
// with matching quantized weight types and contiguous, shape-identical outputs.
static bool ggml_sycl_ffn_fusion_eligible(
    const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
    ggml_sycl_ffn_fusion_profile & profile) {
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT) {
        profile.reject_not_mul_mat.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Both projections must consume the same normalized activation, otherwise the
    // fused kernel cannot share its load of the input.
    if (up->src[1] != gate->src[1]) {
        profile.reject_src_mismatch.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        profile.reject_glu_op.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (up->src[0]->type != gate->src[0]->type || up->type != gate->type) {
        profile.reject_type.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!ggml_are_same_shape(up, gate)) {
        profile.reject_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!ggml_is_contiguous(up) || !ggml_is_contiguous(gate)) {
        profile.reject_non_contig.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void ggml_sycl_profile_ffn_fusion(const ggml_cgraph * cgraph) {
    if (!ggml_sycl_ffn_fusion_profile_enabled()) {
        return;
    }

    ggml_sycl_ffn_fusion_profile & profile = ggml_sycl_ffn_fusion_profile_data();
    profile.graph_calls.fetch_add(1, std::memory_order_relaxed);
    for (int node_idx = 0; node_idx < cgraph->n_nodes; ++node_idx) {
        if (cgraph->nodes[node_idx]->op == GGML_OP_GLU) {
            profile.glu_nodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (node_idx + 2 >= cgraph->n_nodes ||
            !ggml_can_fuse_subgraph(
                cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU },
                { node_idx + 2 })) {
            continue;
        }
        const ggml_tensor * first  = cgraph->nodes[node_idx];
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu    = cgraph->nodes[node_idx + 2];
        // ggml_swiglu_split(gate, up) passes gate as src[0] and up as src[1]; the
        // graph may emit either producer first, so accept both orderings.
        const bool ordered = glu->src[0] == first && glu->src[1] == second;
        const bool swapped = glu->src[0] == second && glu->src[1] == first;
        if (!ordered && !swapped) {
            continue;
        }
        profile.structural_matches.fetch_add(1, std::memory_order_relaxed);

        const ggml_tensor * gate = ordered ? first : second;
        const ggml_tensor * up   = ordered ? second : first;
        if (!ggml_sycl_ffn_fusion_eligible(up, gate, glu, profile)) {
            continue;
        }
        profile.eligible_matches.fetch_add(1, std::memory_order_relaxed);
        if (up->ne[1] == 1) {
            profile.decode_eligible_matches.fetch_add(1, std::memory_order_relaxed);
        } else {
            profile.batched_eligible_matches.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void ggml_sycl_profile_rope_fusion(const ggml_cgraph * cgraph) {
    if (!ggml_sycl_rope_fusion_profile_enabled()) {
        return;
    }

    ggml_sycl_rope_fusion_profile & profile = ggml_sycl_rope_fusion_profile_data();
    profile.graph_calls.fetch_add(1, std::memory_order_relaxed);
    for (int node_idx = 0; node_idx < cgraph->n_nodes; ++node_idx) {
        if (cgraph->nodes[node_idx]->op == GGML_OP_ROPE) {
            profile.rope_nodes.fetch_add(1, std::memory_order_relaxed);
        }
        if (node_idx + 2 >= cgraph->n_nodes ||
            !ggml_can_fuse_subgraph(
                cgraph, node_idx, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { node_idx + 2 }) ||
            !ggml_check_edges(cgraph, node_idx, { { 1, 0, 0 }, { 2, 0, 1 } })) {
            continue;
        }
        profile.structural_matches.fetch_add(1, std::memory_order_relaxed);
        if (!ggml_sycl_rope_view_set_rows_eligible(cgraph, node_idx, profile)) {
            continue;
        }
        const uint64_t index_rows = ggml_nelements(cgraph->nodes[node_idx + 2]->src[1]);
        profile.eligible_matches.fetch_add(1, std::memory_order_relaxed);
        profile.eligible_index_rows.fetch_add(index_rows, std::memory_order_relaxed);
        if (index_rows == 1) {
            profile.decode_eligible_matches.fetch_add(1, std::memory_order_relaxed);
        } else {
            profile.batched_eligible_matches.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

bool ggml_sycl_graph_profile_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_SYCL_GRAPH_PROFILE");
        return value != nullptr && strcmp(value, "1") == 0;
    }();
    return enabled;
}

ggml_sycl_graph_profile::~ggml_sycl_graph_profile() {
    if (!ggml_sycl_graph_profile_enabled()) {
        return;
    }
    fprintf(
        stderr,
        "GGML_SYCL_GRAPH_PROFILE: graph_calls=%" PRIu64 " replay_calls=%" PRIu64
        " gen_rerecords=%" PRIu64 " direct_calls=%" PRIu64
        " nodes=%" PRIu64 " record_us=%" PRIu64
        " finalize_calls=%" PRIu64 " finalize_us=%" PRIu64
        " update_calls=%" PRIu64 " update_fallbacks=%" PRIu64
        " update_us=%" PRIu64 " submit_us=%" PRIu64
        " wait_us=%" PRIu64 " direct_enqueue_us=%" PRIu64 "\n",
        graph_calls.load(), replay_calls.load(), gen_rerecords.load(), direct_calls.load(), nodes.load(),
        record_us.load(), finalize_calls.load(), finalize_us.load(), update_calls.load(),
        update_fallbacks.load(), update_us.load(), submit_us.load(), wait_us.load(),
        direct_enqueue_us.load());
}

ggml_sycl_graph_profile & ggml_sycl_graph_profile_data() {
    static ggml_sycl_graph_profile profile;
    return profile;
}

uint64_t ggml_sycl_elapsed_us(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
}
