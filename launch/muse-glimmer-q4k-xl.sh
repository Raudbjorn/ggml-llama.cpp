#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Muse-Glimmer-1.5-30B-UD-Q4_K_XL (Meta INT4 QAT, 100% Q4_K).
# Measured (xe driver, PR #184 AOT): 86/100 hidden-assert C++17 single-shot, 49/50 tools,
# 591.6 pp512 (+29.3% via Q4_K u4), 22.6 t/s novel, 31.8 t/s edit (+41.8% via ngram-mod).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

MODEL="${MODEL:-/mnt/mrgr/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
CTX="${CTX:-16384}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
ENABLE_NGRAM="${ENABLE_NGRAM:-1}"

ARGS=(
    -ngl 99 -fit off
    -ot token_embd.weight=CPU
    -fa on
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format auto
    --chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}"
)

if [[ -n "${REASONING_BUDGET:-}" ]]; then
    ARGS+=(--reasoning-budget "${REASONING_BUDGET}")
fi
if [[ "${ENABLE_NGRAM}" == "1" ]]; then
    ARGS+=(--spec-type ngram-mod)
fi

launch_server "${MODEL}" "${ARGS[@]}" "$@"
