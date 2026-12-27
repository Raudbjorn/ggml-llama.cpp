#include "arg.h"
#include "speculative.h"

#include <cassert>
#include <cstdio>

static void test_disabled_by_default() {
    common_speculative_cb_config cfg;
    assert(cfg.window == 0);
    common_speculative_cb_state st;
    for (int i = 0; i < 20; ++i) {
        assert(!st.should_skip_and_tick(cfg));
        assert(!st.record_result(cfg, 4, 0));
    }
    assert(st.n_trips == 0);
    assert(st.n_skipped == 0);
}

static void test_trip_cooldown_and_recovery() {
    common_speculative_cb_config cfg;
    cfg.window   = 8;
    cfg.min_acc  = 0.55f;
    cfg.cooldown = 32;

    common_speculative_cb_state st;

    // High acceptance (3/4 = 0.75 >= 0.55): never trips.
    for (int i = 0; i < 16; ++i) {
        assert(!st.should_skip_and_tick(cfg));
        assert(!st.record_result(cfg, 4, 3));
    }
    assert(st.n_trips == 0);
    assert(st.cooldown_remaining == 0);

    // Drop to 1/4 = 0.25: rolling window crosses below 0.55 after 4 low steps
    // (4*3 + 4*1 = 16 / 32 = 0.50 < 0.55).
    bool tripped = false;
    int low_steps = 0;
    for (int i = 0; i < 8; ++i) {
        assert(!st.should_skip_and_tick(cfg));
        ++low_steps;
        if (st.record_result(cfg, 4, 1)) {
            tripped = true;
            break;
        }
    }
    assert(tripped);
    assert(low_steps == 4);
    assert(st.n_trips == 1);
    assert(st.cooldown_remaining == 32);

    // Next 32 draft opportunities must be skipped.
    for (int i = 0; i < 32; ++i) {
        assert(st.should_skip_and_tick(cfg));
    }
    assert(st.n_skipped == 32);
    assert(st.cooldown_remaining == 0);

    // Probe after cooldown with high acceptance (3/4 = 0.75): stays active.
    for (int i = 0; i < 10; ++i) {
        assert(!st.should_skip_and_tick(cfg));
        assert(!st.record_result(cfg, 4, 3));
    }
    assert(st.n_trips == 1);

    // Reset sequence clears window and cooldown but keeps cumulative counters.
    for (int i = 0; i < 4; ++i) {
        st.record_result(cfg, 4, 1);
    }
    assert(st.n_trips == 2);
    assert(st.cooldown_remaining == 32);
    st.reset_sequence();
    assert(st.cooldown_remaining == 0);
    assert(st.history.empty());
    assert(!st.should_skip_and_tick(cfg));
    assert(st.n_trips == 2);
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
    assert(ok);
    assert(params.speculative.draft.cb_window == 8);
    assert(params.speculative.draft.cb_min_acc > 0.549f && params.speculative.draft.cb_min_acc < 0.551f);
    assert(params.speculative.draft.cb_cooldown == 32);
}

int main() {
    test_disabled_by_default();
    test_trip_cooldown_and_recovery();
    test_cli_flags();
    std::printf("test-speculative-cb: PASS\n");
    return 0;
}
