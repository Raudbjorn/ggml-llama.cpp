// Check that pending replay and the fork's ingredient snapshots use distinct GDN parameters.

#include "ggml.h"
#include "llama-memory-recurrent.h"

#include <cstdio>
#include <type_traits>

static_assert(std::is_constructible_v<
        llama_memory_recurrent,
        const llama_model &, bool, ggml_type, ggml_type, bool, uint32_t, uint32_t, uint32_t, bool,
        const llama_memory_i::layer_filter_cb &>,
    "llama_memory_recurrent must keep the upstream constructor signature");

static int check(bool ok, const char * what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    return ok ? 0 : 1;
}

int main(void) {
    const int64_t S = 16, H = 2, n_tokens = 4, n_seqs = 1;

    ggml_init_params params = { 16 * 1024 * 1024, nullptr, /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, n_seqs);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, n_seqs);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, n_seqs);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, n_seqs);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, n_seqs);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);

    int failures = 0;

    ggml_tensor * up = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, /*K=*/2);
    failures += check(up->op == GGML_OP_GATED_DELTA_NET, "upstream ggml_gated_delta_net builds GATED_DELTA_NET");
    failures += check(up->op_params[0] == 2, "upstream form stores K in op_params[0]");
    failures += check(up->op_params[3] == 0, "upstream snapshots do not emit replay ingredients");

    ggml_tensor * ext0 = ggml_gated_delta_net_snapshots(ctx, q, k, v, g, beta, state, /*K=*/2, /*emit_mode=*/0);
    failures += check(ext0->ne[1] == up->ne[1], "ext emit_mode 0 has the same output rows as the upstream form");

    ggml_tensor * ext1 = ggml_gated_delta_net_snapshots(ctx, q, k, v, g, beta, state, /*K=*/2, /*emit_mode=*/1);
    failures += check(ext1->op_params[1] == 0 && ext1->op_params[2] == 0 && ext1->op_params[3] == 1,
                      "ingredient snapshots do not request pending replay");
    // emit_mode 1 with n_tokens > K: K*4 ingredient rows + final state + checkpoint state per seq.
    const int64_t expect_rows = n_tokens * n_seqs + (2 * 4 * n_seqs + S * n_seqs + S * n_seqs);
    failures += check(ext1->ne[1] == expect_rows, "ext emit_mode 1 output rows include ingredients and both state blocks");

    ggml_free(ctx);

    printf("%s: %s\n", "test-upstream-api-shims", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
