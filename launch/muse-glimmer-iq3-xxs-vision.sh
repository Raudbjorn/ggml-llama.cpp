#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Muse-Glimmer-1.5-30B-UD-IQ3_XXS (12.21 GiB all-VRAM).
# Leaves ~3.8 GiB VRAM free -- fits mmproj-Q4_K_M (1.6 GiB) for all-VRAM vision/video input.
# Measured (xe driver, PR #184 AOT): 89/100 hidden-assert C++17 single-shot, 50/50 tools,
# 888 pred tok/solved, 312.3 pp512 (475.9 @ d4k), 18.4 t/s decode.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

MODEL="${MODEL:-/mnt/mrgr/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf}"
MMPROJ="${MMPROJ:-/mnt/mrgr/models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
ENABLE_VISION="${ENABLE_VISION:-1}"
CTX="${CTX:-16384}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
ENABLE_NGRAM="${ENABLE_NGRAM:-1}"

ARGS=(
    -ngl 99 -fit off
    -fa on
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format auto
    --chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}"
)

if [[ "${ENABLE_VISION}" == "1" ]]; then
    if [[ ! -f "${MMPROJ}" ]]; then
        echo "error: mmproj file not found: ${MMPROJ} (set ENABLE_VISION=0 or MMPROJ=...)" >&2
        exit 1
    fi
    ARGS+=(--mmproj "${MMPROJ}")
fi
if [[ -n "${REASONING_BUDGET:-}" ]]; then
    ARGS+=(--reasoning-budget "${REASONING_BUDGET}")
fi
if [[ "${ENABLE_NGRAM}" == "1" ]]; then
    ARGS+=(--spec-type ngram-mod)
fi

launch_server "${MODEL}" "${ARGS[@]}" "$@"
