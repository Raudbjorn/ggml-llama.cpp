#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2 (15.57 GiB all-VRAM).
# Lowest-KLD Ornith variant (beats 20.47 GiB Q4_K_M on held-out code and WikiText-2 KLD).
# Measured (xe driver, PR #184 AOT): 910.4 pp512, 75.7 t/s d0 / 61.7 t/s d16k, 50/50 tools,
# 27/100 single-shot / 56/100 adaptive llama-fission.
# For 64K all-VRAM context: KV_TYPE=q4_0 CTX=65536 ./launch/ornith-q6k-sens-v2.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

export GGML_SYCL_ENABLE_MKL_FA="${GGML_SYCL_ENABLE_MKL_FA:-0}"
export GGML_SYCL_FA_FORCE_VEC_STANDARD="${GGML_SYCL_FA_FORCE_VEC_STANDARD:-1}"

MODEL="${MODEL:-/mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2.gguf}"
CTX="${CTX:-32768}"
KV_TYPE="${KV_TYPE:-q8_0}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"
ENABLE_NGRAM="${ENABLE_NGRAM:-1}"

ARGS=(
    -ngl 99 -fa on -fit off -lm none
    -ot token_embd.weight=CPU
    -ctk "${KV_TYPE}" -ctv "${KV_TYPE}"
    -c "${CTX}" -b 512 -ub 256
    --jinja
    --reasoning-format deepseek
    --reasoning-budget "${REASONING_BUDGET}"
)

if [[ "${ENABLE_NGRAM}" == "1" ]]; then
    ARGS+=(--spec-type ngram-mod)
fi

launch_server "${MODEL}" "${ARGS[@]}" "$@"
