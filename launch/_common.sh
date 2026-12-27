#!/usr/bin/env bash
# Shared environment and execution helper for Intel Arc A770 SYCL model launchers.
# Source this file from launch/<model>.sh after setting MODEL and SERVER_ARGS.

# Source Intel oneAPI environment before enabling nounset/errexit (setvars.sh returns 1 if already sourced).
if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
fi

set -euo pipefail

LAUNCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${LAUNCH_DIR}/.." && pwd)"

find_bin_dir() {
    if [[ -n "${BIN_DIR:-}" ]]; then
        echo "${BIN_DIR}"
        return 0
    fi
    local candidates=(
        "${REPO_ROOT}/build-aot/bin"
        "${REPO_ROOT}/build-sycl/bin"
        "/mnt/ssd2/build-sycl-pr-aot/bin"
    )
    local d
    for d in "${candidates[@]}"; do
        if [[ -x "${d}/llama-server" ]]; then
            echo "${d}"
            return 0
        fi
    done
    echo "error: could not locate llama-server binary; set BIN_DIR=/path/to/build/bin" >&2
    return 1
}

launch_server() {
    local model_path="$1"
    shift

    if [[ ! -f "${model_path}" ]]; then
        echo "error: model file not found: ${model_path}" >&2
        echo "hint: override MODEL=/path/to/model.gguf" >&2
        exit 1
    fi

    local bin_dir
    bin_dir="$(find_bin_dir)"
    local server_bin="${bin_dir}/llama-server"

    export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0}"
    export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-0}"
    export GGML_SYCL_ENABLE_GRAPH="${GGML_SYCL_ENABLE_GRAPH:-1}"
    export GGML_SYCL_GRAPH_MAX_CACHED="${GGML_SYCL_GRAPH_MAX_CACHED:-16}"
    export GGML_SYCL_DNNL_Q4K_U4="${GGML_SYCL_DNNL_Q4K_U4:-1}"
    export GGML_SYCL_FFN_FUSION="${GGML_SYCL_FFN_FUSION:-1}"
    export LD_LIBRARY_PATH="${bin_dir}:${LD_LIBRARY_PATH:-}"

    local host="${HOST:-127.0.0.1}"
    local port="${PORT:-8080}"
    local threads="${THREADS:-6}"
    local cpuset="${CPUSET:-0-5}"

    local cmd=()
    if [[ -n "${cpuset}" ]] && command -v taskset >/dev/null 2>&1; then
        cmd+=(taskset -c "${cpuset}")
    fi
    cmd+=(
        "${server_bin}"
        -m "${model_path}"
        -t "${threads}"
        -np "${SLOTS:-1}"
        --host "${host}"
        --port "${port}"
        "$@"
    )

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return 0
    fi

    local eff_host="${host}"
    local eff_port="${port}"
    local prev=""
    local arg
    for arg in "$@"; do
        case "${prev}" in
            --host) eff_host="${arg}"; prev=""; continue ;;
            --port) eff_port="${arg}"; prev=""; continue ;;
        esac
        case "${arg}" in
            --host|--port) prev="${arg}" ;;
            --host=*) eff_host="${arg#--host=}" ;;
            --port=*) eff_port="${arg#--port=}" ;;
        esac
    done

    echo "[launch] bin=${server_bin} model=${model_path} url=http://${eff_host}:${eff_port}" >&2
    exec "${cmd[@]}"
}
