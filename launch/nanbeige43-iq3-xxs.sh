#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Nanbeige4.3-33B-IQ3_XXS (13.49 GiB all-VRAM dense).
# Measured (xe driver, PR #184 AOT): 223.7 pp512 (382.0 @ d4k), 14.9 t/s decode, 49/50 tools,
# 32/100 hidden-assert C++17 single-shot (enable_thinking=false).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

MODEL="${MODEL:-/mnt/mrgr/models/gguf/candidates/nanbeige4.3-33b/Nanbeige_Nanbeige4.3-33B-IQ3_XXS.gguf}"
CTX="${CTX:-16384}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"

ARGS=(
    -ngl 99 -fa on -fit off
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format auto
    --reasoning-budget "${REASONING_BUDGET}"
)

launch_server "${MODEL}" "${ARGS[@]}" "$@"
