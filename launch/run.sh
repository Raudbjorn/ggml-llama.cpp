#!/usr/bin/env bash
# Unified launcher for Intel Arc A770 16 GiB model profiles.
# Usage:
#   ./launch/run.sh list
#   ./launch/run.sh <profile> [extra llama-server args...]
#   DRY_RUN=1 ./launch/run.sh muse-glimmer-q4k-xl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage: ./launch/run.sh <profile|list> [extra llama-server args...]

Profiles (Intel Arc A770 16 GiB, xe driver):
  muse-glimmer-q4k-xl         Peak text coding (86/100 single, 22.6/31.8 t/s, 592 pp512, Q4_K INT4 QAT)
  muse-glimmer-iq3-xxs-vision Peak accuracy + all-VRAM vision/video (89/100, 50/50 tools, 18.4 t/s)
  swift-qwen4-iq2-s           Fast long-ctx QSA MoE (52/100 single, 72/100 fission, 48.2 t/s; ENABLE_MTP=1 -> 61.8 edit)
  nemochonk-nano-iq2-xxs      95B-A7B high-accuracy MoE (75/100 single, 49/50 tools, 29.7 t/s)
  ornith-q4k-dense            Fastest decode (78.8 t/s d0, 63.7 t/s d16k, 34/100 single, 60/100 fission)
  ornith-q6k-sens-v2          Lowest-KLD Ornith (75.7 t/s d0, 50/50 tools, 27/100 single, 56/100 fission)
  nanbeige43-iq3-xxs          Dense 33B reference (14.9 t/s, 49/50 tools, 32/100 single)

Common environment overrides:
  BIN_DIR=/path/to/build/bin  PORT=8080  HOST=127.0.0.1  CTX=16384  KV_TYPE=q8_0
  THREADS=6  CPUSET=0-5  REASONING_EFFORT=low  REASONING_BUDGET=512  DRY_RUN=1
EOF
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]] || [[ "$1" == "list" ]]; then
    usage
    exit 0
fi

PROFILE="$1"
shift

TARGET="${SCRIPT_DIR}/${PROFILE}.sh"
if [[ ! -f "${TARGET}" ]] || [[ "${PROFILE}" == "_common" ]] || [[ "${PROFILE}" == "run" ]]; then
    echo "error: unknown profile '${PROFILE}'" >&2
    usage >&2
    exit 1
fi

exec bash "${TARGET}" "$@"
