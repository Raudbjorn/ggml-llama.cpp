#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Swift-Qwen4-35B-A3B-IQ2_S (qwen4exp QSA kv_rows + lazy PLE).
# Measured (xe driver, PR #184 AOT): 50/50 tools, 52/100 non-thinking single-shot, 72/100 adaptive
# llama-fission, 48.2 t/s d0 / 44.5 t/s d16k (+20-27% via SYCL kv_rows).
# Set ENABLE_MTP=1 for 61.8 t/s on code edits (93.5% acceptance; novel ~43.5 t/s).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

MODEL="${MODEL:-/run/media/svnbjrn/ext-nvme/swift-qwen4-gguf/IQ2_S/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf}"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/mrgr/models/gguf/swift-qwen4/mtp-Swift-Qwen4-35B-A3B-Q8_0.gguf}"
ENABLE_MTP="${ENABLE_MTP:-0}"
CTX="${CTX:-32768}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"

ARGS=(
    -fa on
    -fit on --fit-target 1024
    --moe-cache off
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format deepseek
    --reasoning-budget "${REASONING_BUDGET}"
)

if [[ "${ENABLE_MTP}" == "1" ]]; then
    if [[ ! -f "${DRAFT_MODEL}" ]]; then
        echo "error: MTP draft file not found: ${DRAFT_MODEL} (set ENABLE_MTP=0 or DRAFT_MODEL=...)" >&2
        exit 1
    fi
    ARGS+=(-md "${DRAFT_MODEL}" --spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-3}")
fi

launch_server "${MODEL}" "${ARGS[@]}" "$@"
