#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS (24.90 GiB MoE).
# Measured (xe driver, PR #184 AOT): 75/100 hidden-assert C++17 single-shot, 49/50 tools,
# 342.5 pp512, 29.7 t/s decode. Note: --moe-cache off and no MTP (3.3 GiB MTP slows decode 42-49%).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

MODEL="${MODEL:-/mnt/mrgr/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf}"
CTX="${CTX:-8192}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"

ARGS=(
    -fa on
    -fit on --fit-target 1024
    --moe-cache off
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format auto
    --reasoning-budget "${REASONING_BUDGET}"
    --chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}"
)

launch_server "${MODEL}" "${ARGS[@]}" "$@"
