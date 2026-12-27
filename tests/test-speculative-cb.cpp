#include "arg.h"
#include "speculative.h"

#include <cstdio>
#include <cstdlib>

static void require(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "test-speculative-cb:%d: assertion failed: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

static void test_disabled_by_default() {
    common_speculative_cb_config cfg;
    CHECK(cfg.window == 0);
    common_speculative_cb_state st;
    for (int i = 0; i < 20; ++i) {
        CHECK(!st.should_skip_and_tick(cfg));
        CHECK(!st.record_result(cfg, 4, 0));
    }
    CHECK(st.n_trips == 0);
    CHECK(st.n_skipped == 0);
}

static void test_trip_cooldown_and_recovery() {
    common_speculative_cb_config cfg;
    cfg.window   = 8;
    cfg.min_acc  = 0.55f;
    cfg.cooldown = 32;

    common_speculative_cb_state st;

    // High acceptance (3/4 = 0.75 >= 0.55): never trips.
    for (int i = 0; i < 16; ++i) {
        CHECK(!st.should_skip_and_tick(cfg));
        CHECK(!st.record_result(cfg, 4, 3));
    }
    CHECK(st.n_trips == 0);
    CHECK(st.cooldown_remaining == 0);

    // Drop to 1/4 = 0.25: rolling window crosses below 0.55 after 4 low steps
    // (4*3 + 4*1 = 16 / 32 = 0.50 < 0.55).
    bool tripped = false;
    int low_steps = 0;
    for (int i = 0; i < 8; ++i) {
        CHECK(!st.should_skip_and_tick(cfg));
        ++low_steps;
        if (st.record_result(cfg, 4, 1)) {
            tripped = true;
            break;
        }
    }
    CHECK(tripped);
    CHECK(low_steps == 4);
    CHECK(st.n_trips == 1);
    CHECK(st.cooldown_remaining == 32);

    // Next 32 draft opportunities must be skipped.
    for (int i = 0; i < 32; ++i) {
        CHECK(st.should_skip_and_tick(cfg));
    }
    CHECK(st.n_skipped == 32);
    CHECK(st.cooldown_remaining == 0);

    // Probe after cooldown with high acceptance (3/4 = 0.75): stays active.
    for (int i = 0; i < 10; ++i) {
        CHECK(!st.should_skip_and_tick(cfg));
        CHECK(!st.record_result(cfg, 4, 3));
    }
    CHECK(st.n_trips == 1);

    // Reset sequence clears window and cooldown but keeps cumulative counters.
    for (int i = 0; i < 4; ++i) {
        st.record_result(cfg, 4, 1);
    }
    CHECK(st.n_trips == 2);
    CHECK(st.cooldown_remaining == 32);
    st.reset_sequence();
    CHECK(st.cooldown_remaining == 0);
    CHECK(st.history.empty());
    CHECK(!st.should_skip_and_tick(cfg));
    CHECK(st.n_trips == 2);
}

static void test_replay_correction_excluded() {
    common_speculative_cb_config cfg;
    cfg.window   = 4;
    cfg.min_acc  = 0.55f;
    cfg.cooldown = 8;

    // A rejected 1-token draft replayed with 1 correction token yields verified_drafts=1,
    // n_accepted_draft=0. Excluding the correction token must trip the breaker after window steps.
    common_speculative_cb_state st;
    bool tripped = false;
    for (int i = 0; i < 4; ++i) {
        CHECK(!st.should_skip_and_tick(cfg));
        tripped = st.record_result(cfg, /*n_drafted=*/1, /*n_accepted=*/0);
    }
    CHECK(tripped);
    CHECK(st.n_trips == 1);
    CHECK(st.cooldown_remaining == 8);

    // Exercise the 4-argument overload (n_accepted vs n_accepted_draft) alongside the 3-arg ABI overload.
    common_params_speculative sparams;
    sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    sparams.ngram_simple.size_n = 2;
    sparams.ngram_simple.size_m = 2;
    common_speculative_ptr spec(common_speculative_init(sparams, 1));
    CHECK(spec != nullptr);
    const llama_tokens prompt = { 9, 1, 2, 3, 4, 8, 1 };
    llama_tokens draft_out;
    common_speculative_begin(spec.get(), 0, prompt);
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.n_max    = 1;
    dp.pos0     = 7;
    dp.id_last  = 2;
    dp.prompt   = &prompt;
    dp.result   = &draft_out;
    common_speculative_draft(spec.get());
    CHECK(draft_out == llama_tokens({ 3 }));
    common_speculative_accept(spec.get(), 0, /*n_accepted=*/1, /*n_accepted_draft=*/0);
}

static void test_cli_flags() {
    common_params params;
    const char * argv[] = {
        "test-speculative-cb",
        "--spec-cb-window", "8",
        "--spec-cb-min-acc", "0.55",
        "--spec-cb-cooldown", "32",
    };
    const bool ok = common_params_parse(sizeof(argv) / sizeof(argv[0]), const_cast<char **>(argv), params, LLAMA_EXAMPLE_SERVER);
    CHECK(ok);
    CHECK(params.speculative.draft.cb_window == 8);
    CHECK(params.speculative.draft.cb_min_acc > 0.549f && params.speculative.draft.cb_min_acc < 0.551f);
    CHECK(params.speculative.draft.cb_cooldown == 32);
}

int main() {
    test_disabled_by_default();
    test_trip_cooldown_and_recovery();
    test_replay_correction_excluded();
    test_cli_flags();
    std::printf("test-speculative-cb: PASS\n");
    return 0;
}
