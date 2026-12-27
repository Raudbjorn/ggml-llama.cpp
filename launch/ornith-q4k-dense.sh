#!/usr/bin/env bash
# Ideal Arc A770 16 GiB config for Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE (15.04 GiB all-VRAM).
# Fastest interactive model on A770; beats Q6K_SENS_v2 on both speed and task pass rate while
# freeing 530 MiB VRAM. Measured (xe driver, PR #184 AOT): 952.2 pp512, 78.8 t/s d0 / 63.7 t/s d16k,
# 49/50 tools, 34/100 single-shot / 60/100 adaptive llama-fission.
# For 64K all-VRAM context: KV_TYPE=q4_0 CTX=65536 ./launch/ornith-q4k-dense.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

export GGML_SYCL_ENABLE_MKL_FA="${GGML_SYCL_ENABLE_MKL_FA:-0}"
export GGML_SYCL_FA_FORCE_VEC_STANDARD="${GGML_SYCL_FA_FORCE_VEC_STANDARD:-1}"

MODEL="${MODEL:-/mnt/mrgr/models/gguf/ornith/Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE.gguf}"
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
