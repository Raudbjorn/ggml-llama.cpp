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
else
    printf '%s\n' "$FIRST"
fi
exit "${HARNESS_RC:-0}"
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
    local want=$1 strict=$2 first=$3 second=$4 status=$5 rc=0 calls='0:unset'
    : > "$work/calls"
    TURBO_QUALITY_STRICT=$strict FIRST="$first" SECOND="$second" HARNESS_RC=${6:-0} \
        bash "$root/scripts/turbo-quality-gate.sh" > "$work/out" 2>&1 || rc=$?
    if (( strict )); then calls+=$'\n1:1'; fi
    if [[ $rc != "$want" || $(<"$work/calls") != "$calls" ]] || ! grep -Fq "$status" "$work/out"; then
        cat "$work/calls" "$work/out" >&2
        printf 'expected exit %s with %s, got exit %s\n' "$want" "$status" "$rc" >&2
        exit 1
    fi
}

check 0 1 "$clean" "$clean" 'PASS | 0.2'
check 1 1 "$(summary 0 0 4 3)" "$clean" 'FAIL | 0.1'
check 1 1 "$clean" "$(summary 0 0 4 3)" 'FAIL | 0.2'
grep -Eq 'failures: +4$' "$work/out"
grep -Eq 'skips: +3$' "$work/out"
check 2 1 "$(summary 0 0 0 2)" "$clean" 'SKIP | 0.1'
check 2 1 "$clean" "$(summary 0 0 0 1)" 'SKIP | 0.2'
check 1 1 "$clean" "$(summary 0 0 1 0)" 'FAIL | 0.2'
check 1 1 '' "$clean" 'FAIL | 0.1'
check 1 1 "$clean" '== summary: 0 GATE-FAIL,' 'FAIL | 0.2'
check 1 1 "$clean" "$clean"$'\n'"$clean" 'FAIL | 0.2'
check 1 1 "$clean" "$clean" 'FAIL | 0.1' 7
check 124 1 "$clean" "$clean" 'TIMEOUT | 0.2' 124
check 0 0 "$(summary 0 0 4 3)" '' 'SKIP | 0.1'
check 1 0 "$(summary 1 0 0 0)" '' 'FAIL | 0.1'
check 1 0 "$(summary 0 1 0 0)" '' 'FAIL | 0.1'
