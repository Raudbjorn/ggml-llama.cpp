#!/usr/bin/env bash
# Exercise the gate with recorded-format results, without a GPU or model.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" LLAMA="$work" CORRECTNESS_BIN="$work/harness" MODEL="$work/model" WIKI="$work/wiki"
unset LLAMA_TEST_TURBO_FA LLAMA_TEST_INNERQ
touch "$MODEL" "$WIKI"
cat > "$CORRECTNESS_BIN" <<'EOF'
#!/usr/bin/env bash
printf '%s:%s\n' "${LLAMA_TEST_TURBO_FA:-0}" "${LLAMA_TEST_INNERQ-unset}" >> "$LLAMA/calls"
if [[ ${LLAMA_TEST_TURBO_FA:-0} == 1 ]]; then
    printf '%s\n' "$SECOND"
    exit "${SECOND_RC:-0}"
else
    printf '%s\n' "$FIRST"
    exit "${FIRST_RC:-0}"
fi
EOF
cat > "$LLAMA/llama-perplexity" <<'EOF'
#!/usr/bin/env bash
echo 'Final estimate: PPL = 5.0'
echo 'prompt eval time = 100.0 tokens per second'
EOF
chmod +x "$CORRECTNESS_BIN" "$LLAMA/llama-perplexity"

summary() {
    printf '== summary: %d GATE-FAIL, %d XPASS (promote to GATE!), %d xfail (expected-broken), %d SKIP ==' "$@"
}
clean=$(summary 0 0 0 0)
check() {
    local want=$1 strict=$2 count=$3 first=$4 second=$5 status=$6 rc=0 calls='0:unset'
    : > "$work/calls"
    TURBO_QUALITY_STRICT=$strict FIRST="$first" SECOND="$second" FIRST_RC=${7:-0} SECOND_RC=${8:-0} \
        bash "$root/scripts/turbo-quality-gate.sh" > "$work/out" 2>&1 || rc=$?
    if (( count == 2 )); then calls+=$'\n1:1'; fi
    if [[ $rc != "$want" || $(<"$work/calls") != "$calls" ]] || ! grep -Fq "$status" "$work/out" ||
        { [[ $status != PASS* ]] && grep -Fq "PASS | ${status##* }" "$work/out"; }; then
        cat "$work/calls" "$work/out" >&2
        printf 'expected exit %s with %s, got exit %s\n' "$want" "$status" "$rc" >&2
        exit 1
    fi
}

mixed=$(summary 0 0 4 3)
malformed='== summary: 0 GATE-FAIL,'
duplicate="$clean"$'\n'"$clean"

# Expected exit, strict mode, call count, first and second summaries, verdict, optional exit codes.
check 0 1 2 "$clean" "$clean" 'PASS | 0.2'
check 0 1 2 $'[8] InnerQ FA - SKIPPED\n'"$clean" "$clean" 'PASS | 0.1'
check 1 1 1 "$mixed" "$clean" 'FAIL | 0.1'
grep -Eq 'failures: +4$' "$work/out"
grep -Eq 'skips: +3$' "$work/out"
check 1 1 2 "$clean" "$mixed" 'FAIL | 0.2'
grep -Eq 'failures: +4$' "$work/out"
grep -Eq 'skips: +3$' "$work/out"
check 2 1 1 "$(summary 0 0 0 2)" "$clean" 'SKIP | 0.1'
check 2 1 2 "$clean" "$(summary 0 0 0 1)" 'SKIP | 0.2'
check 1 1 2 "$clean" "$(summary 0 0 1 0)" 'FAIL | 0.2'
check 1 1 1 '' "$clean" 'FAIL | 0.1'
check 1 1 1 "$malformed" "$clean" 'FAIL | 0.1'
check 1 1 2 "$clean" "$malformed" 'FAIL | 0.2'
check 1 1 1 "$duplicate" "$clean" 'FAIL | 0.1'
check 1 1 2 "$clean" "$duplicate" 'FAIL | 0.2'
check 1 1 1 "$clean" "$clean" 'FAIL | 0.1' 7
check 1 1 2 "$clean" "$clean" 'FAIL | 0.2' 0 7
check 124 1 1 "$clean" "$clean" 'TIMEOUT | 0.1' 124
check 124 1 2 "$clean" "$clean" 'TIMEOUT | 0.2' 0 124
check 0 0 1 "$mixed" '' 'SKIP | 0.1'
check 0 0 1 "$(summary 0 0 4 0)" '' 'PASS | 0.1'
check 1 0 1 "$(summary 1 0 0 0)" '' 'FAIL | 0.1'
check 1 0 1 "$(summary 0 1 0 0)" '' 'FAIL | 0.1'
