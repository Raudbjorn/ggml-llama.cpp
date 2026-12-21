#!/usr/bin/env bash
# Sandboxed C++17 compile + execute verifier for llama-fission (--verify-cmd).
# Uses bubblewrap (bwrap) with user/pid/net/ipc/uts/cgroup isolation, a unique
# per-invocation work directory cleaned up on EXIT, a 60 s compile timeout,
# a 2 GiB virtual address space cap, and a 10 s execution timeout.

set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: scripts/fission-verify.sh <candidate.cpp> [program-args...]

Environment overrides (positive integers unless noted):
  FISSION_VERIFY_COMPILE_TIMEOUT  Compile timeout in seconds (default: 60)
  FISSION_VERIFY_RUN_TIMEOUT      Execution timeout in seconds (default: 10)
  FISSION_VERIFY_MEM_BYTES        RLIMIT_AS cap in bytes (default: 2147483648)
  FISSION_VERIFY_TMPFS_BYTES      Sandbox /tmp tmpfs size in bytes (default: 67108864)
  FISSION_VERIFY_FSIZE_BYTES      RLIMIT_FSIZE cap in bytes (default: 67108864)
  FISSION_VERIFY_APPEND_FILE      Optional host test-harness .cpp file appended
                                  to the candidate before sandboxed compile
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
fi

src="$1"
shift

if [[ ! -f "$src" || ! -r "$src" ]]; then
    echo "fission-verify: candidate source file not readable: $src" >&2
    exit 2
fi

validate_pos_int() {
    local name="$1"
    local val="$2"
    if [[ ! "$val" =~ ^[1-9][0-9]*$ ]]; then
        echo "fission-verify: $name must be a positive integer (got: '$val')" >&2
        exit 2
    fi
}

compile_timeout="${FISSION_VERIFY_COMPILE_TIMEOUT:-60}"
run_timeout="${FISSION_VERIFY_RUN_TIMEOUT:-10}"
mem_bytes="${FISSION_VERIFY_MEM_BYTES:-2147483648}"
tmpfs_bytes="${FISSION_VERIFY_TMPFS_BYTES:-67108864}"
fsize_bytes="${FISSION_VERIFY_FSIZE_BYTES:-67108864}"

validate_pos_int FISSION_VERIFY_COMPILE_TIMEOUT "$compile_timeout"
validate_pos_int FISSION_VERIFY_RUN_TIMEOUT "$run_timeout"
validate_pos_int FISSION_VERIFY_MEM_BYTES "$mem_bytes"
validate_pos_int FISSION_VERIFY_TMPFS_BYTES "$tmpfs_bytes"
validate_pos_int FISSION_VERIFY_FSIZE_BYTES "$fsize_bytes"

for req_bin in bwrap timeout prlimit g++; do
    if ! command -v "$req_bin" >/dev/null 2>&1; then
        echo "fission-verify: required tool not found on PATH: $req_bin" >&2
        exit 127
    fi
done

work="$(mktemp -d "${TMPDIR:-/tmp}/fission-verify.XXXXXX")"
cleanup() {
    if [[ -n "${work:-}" && -d "$work" ]]; then
        # Restore owner permissions on candidate-created directories without
        # following symlinks so chmod 000 cannot defeat cleanup.
        find "$work" -type d -exec chmod u+rwx -- {} + 2>/dev/null || true
        rm -rf -- "$work"
    fi
}
trap cleanup EXIT

cp -- "$src" "$work/cand.cpp"

if [[ -n "${FISSION_VERIFY_APPEND_FILE:-}" ]]; then
    if [[ ! -f "$FISSION_VERIFY_APPEND_FILE" || ! -r "$FISSION_VERIFY_APPEND_FILE" ]]; then
        echo "fission-verify: append file not readable: $FISSION_VERIFY_APPEND_FILE" >&2
        exit 2
    fi
    {
        printf '\n#line 1 "test_harness.cpp"\n'
        cat -- "$FISSION_VERIFY_APPEND_FILE"
    } >> "$work/cand.cpp"
fi

bwrap_args=(
    --unshare-all
    --die-with-parent
    --new-session
    --ro-bind /usr /usr
)

for p in /bin /sbin /lib /lib64; do
    if [[ -L "$p" ]]; then
        target="$(readlink -- "$p" || true)"
        if [[ -z "$target" ]]; then
            echo "fission-verify: failed to read symlink target for $p" >&2
            exit 1
        fi
        bwrap_args+=(--symlink "$target" "$p")
    elif [[ -d "$p" ]]; then
        bwrap_args+=(--ro-bind "$p" "$p")
    fi
done

for p in /etc/ld.so.cache /etc/alternatives; do
    if [[ -e "$p" ]]; then
        bwrap_args+=(--ro-bind "$p" "$p")
    fi
done

bwrap_args+=(
    --proc /proc
    --dev /dev
    --size "$tmpfs_bytes"
    --tmpfs /tmp
    --bind "$work" /work
    --chdir /work
    --remount-ro /
    --clearenv
    --setenv PATH /usr/bin:/bin
    --setenv HOME /work
    --setenv TMPDIR /tmp
)

# Compile inside the sandbox so #include / #embed cannot read host files and
# compiler resource consumption is bounded by the same memory/file-size caps.
timeout --kill-after=5 "$compile_timeout" \
    bwrap "${bwrap_args[@]}" \
    -- prlimit --as="$mem_bytes" --fsize="$fsize_bytes" \
    -- g++ -std=c++17 -O2 -Wall -Wextra -o /work/cand /work/cand.cpp

# Execute inside the sandbox with 2 GiB virtual memory cap and 10 s wall cap.
outer_timeout=$((run_timeout + 5))
timeout --kill-after=2 "$outer_timeout" \
    bwrap "${bwrap_args[@]}" \
    -- prlimit --as="$mem_bytes" --fsize="$fsize_bytes" \
    -- timeout --kill-after=1 "$run_timeout" /work/cand "$@"
