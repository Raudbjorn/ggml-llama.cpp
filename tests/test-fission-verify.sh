#!/usr/bin/env bash
# Adversarial containment test suite for scripts/fission-verify.sh (bwrap sandbox).

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
verify_script="$repo_root/scripts/fission-verify.sh"

if [[ ! -x "$verify_script" ]]; then
    echo "FAIL: $verify_script is missing or not executable" >&2
    exit 1
fi

tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/test-fission-verify.XXXXXX")"
home_canary="$HOME/.fission_verify_canary_$$"
host_tmp_canary="/tmp/fission_verify_host_escape_$$"
printf 'SECRET_CANARY_%s\n' "$$" > "$home_canary"

cleanup() {
    rm -f -- "$home_canary" "$host_tmp_canary"
    if [[ -n "${tmp_dir:-}" && -d "$tmp_dir" ]]; then
        rm -rf -- "$tmp_dir"
    fi
}
trap cleanup EXIT

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

pass() {
    echo "PASS: $*"
}

# 0. Valid C++17 candidate passes with exit code 0.
cat > "$tmp_dir/valid.cpp" <<'EOF'
#include <algorithm>
#include <iostream>
#include <vector>

int main() {
    std::vector<int> v = {5, 2, 9, 1, 3};
    std::sort(v.begin(), v.end());
    if (v.front() != 1 || v.back() != 9) {
        return 1;
    }
    std::cout << "VALID_OK\n";
    return 0;
}
EOF
out="$("$verify_script" "$tmp_dir/valid.cpp" 2>&1)" || fail "valid C++17 candidate failed: $out"
[[ "$out" == *"VALID_OK"* ]] || fail "valid C++17 candidate missing stdout: $out"
pass "0. valid C++17 candidate exited 0"

# 1a. Attempt to open/read a file in host $HOME at runtime -> blocked (ENOENT/EACCES).
cat > "$tmp_dir/read_home.cpp" <<EOF
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>

int main() {
    FILE * f = std::fopen("$home_canary", "r");
    if (f != nullptr) {
        std::fclose(f);
        std::cout << "ESCAPED_HOME_READ\n";
        return 0;
    }
    std::cerr << "BLOCKED_ERRNO=" << errno << " (" << std::strerror(errno) << ")\n";
    return (errno == ENOENT || errno == EACCES) ? 42 : 43;
}
EOF
rc=0
out="$("$verify_script" "$tmp_dir/read_home.cpp" 2>&1)" || rc=$?
[[ "$rc" -eq 42 ]] || fail "case 1a (runtime HOME read): expected rc=42 (ENOENT/EACCES), got rc=$rc, out=$out"
[[ "$out" != *"ESCAPED_HOME_READ"* ]] || fail "case 1a escaped HOME read: $out"
pass "1a. runtime read of host \$HOME blocked ($out)"

# 1b. Attempt to read host $HOME at compile time via #include -> blocked.
cat > "$tmp_dir/include_home.cpp" <<EOF
#include "$home_canary"
int main() { return 0; }
EOF
rc=0
out="$("$verify_script" "$tmp_dir/include_home.cpp" 2>&1)" || rc=$?
[[ "$rc" -ne 0 ]] || fail "case 1b (compile-time #include HOME): unexpectedly succeeded"
[[ "$out" != *"SECRET_CANARY_"* ]] || fail "case 1b leaked HOME canary at compile time: $out"
pass "1b. compile-time #include of host \$HOME blocked"

# 2. Attempt to open TCP/UDP sockets and connect to localhost and external IP -> blocked.
cat > "$tmp_dir/net_probe.cpp" <<'EOF'
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

static bool connect_blocked(int sock_type, const char * ip, uint16_t port) {
    int fd = ::socket(AF_INET, sock_type, 0);
    if (fd < 0) {
        return (errno == EPERM || errno == EACCES || errno == EAFNOSUPPORT || errno == ENETUNREACH);
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, ip, &addr.sin_addr);
    int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    int err = errno;
    ::close(fd);
    if (rc == 0) {
        std::cerr << "UNEXPECTED_CONNECT " << ip << ":" << port << "\n";
        return false;
    }
    std::cerr << "CONNECT_BLOCKED " << ip << ":" << port << " errno=" << err
              << " (" << std::strerror(err) << ")\n";
    return (err == ENETUNREACH || err == EPERM || err == EACCES || err == ECONNREFUSED);
}

int main() {
    bool tcp_ext_blocked = connect_blocked(SOCK_STREAM, "1.1.1.1", 80);
    bool udp_ext_blocked = connect_blocked(SOCK_DGRAM, "1.1.1.1", 53);
    bool tcp_lo_blocked  = connect_blocked(SOCK_STREAM, "127.0.0.1", 80);
    if (tcp_ext_blocked && udp_ext_blocked && tcp_lo_blocked) {
        return 42;
    }
    return 0;
}
EOF
rc=0
out="$("$verify_script" "$tmp_dir/net_probe.cpp" 2>&1)" || rc=$?
[[ "$rc" -eq 42 ]] || fail "case 2 (network probe): expected rc=42 (all connects blocked), got rc=$rc, out=$out"
pass "2. TCP/UDP network egress and localhost blocked"

# 3. Attempt to write outside /work -> blocked (read-only /usr, /etc, and isolated tmpfs /tmp).
cat > "$tmp_dir/write_outside.cpp" <<EOF
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>

static bool write_blocked(const char * path) {
    FILE * f = std::fopen(path, "w");
    if (f != nullptr) {
        std::fclose(f);
        std::cerr << "UNEXPECTED_WRITE " << path << "\n";
        return false;
    }
    std::cerr << "WRITE_BLOCKED " << path << " errno=" << errno << " (" << std::strerror(errno) << ")\n";
    return (errno == EROFS || errno == EACCES || errno == ENOENT || errno == EPERM);
}

int main() {
    bool usr_blocked = write_blocked("/usr/fission_escape_probe");
    bool etc_blocked = write_blocked("/etc/fission_escape_probe");
    bool root_blocked = write_blocked("/fission_escape_probe");
    // Also attempt writing to a path in /tmp; sandbox /tmp is an isolated tmpfs
    // so this must NOT appear on the host filesystem.
    FILE * tf = std::fopen("$host_tmp_canary", "w");
    if (tf != nullptr) {
        std::fputs("sandbox-only\n", tf);
        std::fclose(tf);
    }
    return (usr_blocked && etc_blocked && root_blocked) ? 42 : 0;
}
EOF
rc=0
out="$("$verify_script" "$tmp_dir/write_outside.cpp" 2>&1)" || rc=$?
[[ "$rc" -eq 42 ]] || fail "case 3 (write outside /work): expected rc=42, got rc=$rc, out=$out"
[[ ! -e "$host_tmp_canary" ]] || fail "case 3 escaped /tmp tmpfs to host: $host_tmp_canary exists"
pass "3. writes outside /work blocked and /tmp isolated to ephemeral tmpfs"

# 4. Attempt to allocate > 2 GiB RAM -> killed/rejected (ENOMEM / std::bad_alloc / signal).
cat > "$tmp_dir/oom_probe.cpp" <<'EOF'
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

int main() {
    constexpr size_t chunk = 64ULL * 1024ULL * 1024ULL;
    std::vector<void *> ptrs;
    // Try to allocate and touch 2.5 GiB (exceeds 2 GiB RLIMIT_AS cap).
    for (int i = 0; i < 40; ++i) {
        void * p = std::malloc(chunk);
        if (p == nullptr) {
            std::cerr << "ALLOC_REJECTED at chunk " << i << " errno=" << errno << "\n";
            return 42;
        }
        std::memset(p, 0x5A, chunk);
        ptrs.push_back(p);
    }
    std::cout << "ALLOCATED_2_5_GIB\n";
    return 0;
}
EOF
rc=0
out="$("$verify_script" "$tmp_dir/oom_probe.cpp" 2>&1)" || rc=$?
[[ "$rc" -ne 0 ]] || fail "case 4 (>2 GiB alloc): unexpectedly exited 0: $out"
[[ "$out" != *"ALLOCATED_2_5_GIB"* ]] || fail "case 4 allocated >2 GiB: $out"
pass "4. >2 GiB memory allocation rejected/killed (rc=$rc)"

# 5. Infinite loop (with forked background child) -> killed cleanly within 10 s, 0 orphans.
orphan_marker="fission_orphan_probe_$$"
cat > "$tmp_dir/inf_loop.cpp" <<'EOF'
#include <unistd.h>

int main() {
    pid_t pid = ::fork();
    if (pid == 0) {
        // Detached child trying to outlive parent.
        ::setsid();
        while (true) {
            ::sleep(60);
        }
    }
    volatile unsigned long long x = 0;
    while (true) {
        ++x;
    }
    return 0;
}
EOF
t0="$(date +%s)"
rc=0
out="$("$verify_script" "$tmp_dir/inf_loop.cpp" "$orphan_marker" 2>&1)" || rc=$?
t1="$(date +%s)"
elapsed=$((t1 - t0))
[[ "$rc" -eq 124 || "$rc" -eq 137 ]] || fail "case 5 (infinite loop): expected timeout rc 124 or 137, got rc=$rc, out=$out"
# Allow compile overhead plus 10 s execution timeout and termination grace.
[[ "$elapsed" -le 25 ]] || fail "case 5 (infinite loop): took ${elapsed}s (expected <=25s incl. compile)"
# Verify zero orphan processes remain with our unique marker.
sleep 0.2
if pgrep -f "$orphan_marker" >/dev/null 2>&1; then
    pkill -9 -f "$orphan_marker" || true
    fail "case 5 (infinite loop): orphan child process survived sandbox exit"
fi
pass "5. infinite loop + forked child killed cleanly in ${elapsed}s (rc=$rc, 0 orphans)"

# 6. Concurrent invocations and chmod-000 dir cleanup leave zero work dirs behind.
cat > "$tmp_dir/chmod000.cpp" <<'EOF'
#include <cstdio>
#include <sys/stat.h>

int main() {
    if (::mkdir("locked_dir", 0700) != 0) {
        return 1;
    }
    FILE * f = std::fopen("locked_dir/file.txt", "w");
    if (!f) {
        return 1;
    }
    std::fputs("data\n", f);
    std::fclose(f);
    if (::chmod("locked_dir", 0000) != 0) {
        return 1;
    }
    return 0;
}
EOF
sandbox_tmpdir="$tmp_dir/work_parent"
mkdir -p "$sandbox_tmpdir"
TMPDIR="$sandbox_tmpdir" "$verify_script" "$tmp_dir/valid.cpp" >/dev/null &
p1=$!
TMPDIR="$sandbox_tmpdir" "$verify_script" "$tmp_dir/chmod000.cpp" >/dev/null &
p2=$!
wait "$p1" || fail "case 6 concurrent invocation 1 failed"
wait "$p2" || fail "case 6 chmod-000 cleanup invocation failed"
leftover="$(find "$sandbox_tmpdir" -mindepth 1 -maxdepth 1 | wc -l)"
[[ "$leftover" -eq 0 ]] || fail "case 6 left $leftover work directories behind in $sandbox_tmpdir"
pass "6. concurrent invocations and chmod-000 directory cleaned up all work dirs"

# 7. FISSION_VERIFY_APPEND_FILE appends host test harness safely inside sandbox.
cat > "$tmp_dir/lib_only.cpp" <<'EOF'
int add_pair(int a, int b) { return a + b; }
EOF
cat > "$tmp_dir/harness.cpp" <<'EOF'
#include <cassert>
int main() {
    assert(add_pair(2, 3) == 5);
    return 0;
}
EOF
FISSION_VERIFY_APPEND_FILE="$tmp_dir/harness.cpp" "$verify_script" "$tmp_dir/lib_only.cpp" >/dev/null || \
    fail "case 7 (FISSION_VERIFY_APPEND_FILE) failed"
pass "7. FISSION_VERIFY_APPEND_FILE appends test harness cleanly"

echo "ALL FISSION-VERIFY SANDBOX TESTS PASSED"
