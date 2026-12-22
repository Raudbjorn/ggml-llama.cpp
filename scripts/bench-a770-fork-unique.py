#!/usr/bin/env python3
"""Benchmark fork-only Arc A770 surfaces against upstream controls.

This runner is intentionally explicit about environment-controlled modes:
- default: lets TURBO_LAYER_ADAPTIVE / TURBO_AUTO_ASYMMETRIC apply.
- pure: disables both auto policies so requested turbo K/V is what runs.
- xmx: enables GGML_SYCL_FA_XMX to route eligible FA cases to the XMX path.

--campaign compare profiles rep zero separately, then rotates two or three
arms for each depth and writes compare.json only after all launches pass.
Run from the checkout that built the binary. Use --experiment fa at a depth
where MKL is eligible (e.g. 8192), grf at 0, wg at 16384,32768,65536.

The legacy matrix writes JSONL records plus a compact Markdown summary.

`--campaign product` adds a sole-tenancy product/depth harness used for the
SYCL performance plan. One `llama-bench -r 1` invocation per sample with
`-m MODEL -ngl NGL -fa on -ctk KV -ctv KV -n 128 -b 512 -ub 512 --no-warmup
-o json` (plus `-d DEPTH` only when DEPTH > 0); `NGL` defaults to 99 and is
overridable with `--ngl` for models too large to fully offload on the
target device. Six samples per cell,
paired percent samples (candidate/baseline - 1)*100 with 95% t-interval.
The runner reads the A770's DRM client list (debugfs, through `sudo -n`;
it covers the card and render nodes) immediately before each leg; if any
client is listed, or the list cannot be read, the leg is aborted with exit
70 and the holders, marked idle or active, are printed to stderr. The
runner never closes or kills a holder.

By default both arms use `--bin-dir`. Supplying `--candidate-bin-dir`
routes the candidate arm through an independently built `llama-bench`,
which is required for compile-time/code-generation comparisons.
The canonical baseline is the empty env and runs alone (six launches per
cell) when no `--env` is supplied. `--env NAME=VALUE` (repeatable) enables
the candidate arm; both arms run the same number of launches under
alternating pair order.

Pairing rule: paired percent samples align by sample index (rep 1 of
baseline is paired with rep 1 of candidate, etc.). A cell with any
missing or failed retained sample is recorded as invalid and emits no
candidate/paired stats; the failure list names the dropped reps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf"))
from bench_submission import DMESG_RE, parse_graph_profile_records as _parse_graph_profile_records
from gpu_tenancy import DEFAULT_NODE, TenancyProbeError, describe_holders, probe_holders

MODELS_ROOT = os.environ.get("MODELS_ROOT", "/mnt/mrgr")

# Model paths are relative to MODELS_ROOT (default /mnt/mrgr); override the env var to relocate.
DEFAULT_MODELS = [
    ("llama31-8b-heretic", "models/llama31-8b-heretic/Meta-Llama-3.1-8B-Instruct-heretic.Q4_K_M.gguf"),
    ("qwen3-coder-30b-a3b", "gguf/Qwen3-Coder-30B-A3B-UD-Q3_K_XL/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"),
]

FA_ROUTE_RE = re.compile(
    r"GGML_SYCL_FA_ROUTE: route=(?P<route>VEC|TILE|XMX|Q8_GQA|MKL|ONEDNN) "
    r"phase=(?P<phase>decode|prefill) q_tokens=(?P<q_tokens>\d+) "
    r"head_dim=(?P<head_dim>\d+) gqa=(?P<gqa>\d+) "
    r"type_k=(?P<type_k>\S+) type_v=(?P<type_v>\S+) "
    r"k_quants_first=(?P<k_quants_first>[01]) "
    r"v_quants_first=(?P<v_quants_first>[01])(?: kv_tokens=(?P<kv_tokens>\d+))?"
)
FA_PROFILE_RE = re.compile(
    r"GGML_SYCL_FA_PROFILE: route=(?P<route>VEC|TILE) "
    r"layout=(?P<layout>canonical|quants-first) "
    r"launches=(?P<launches>\d+) conversion_us=(?P<conversion_us>\d+) "
    r"conversion_bytes=(?P<conversion_bytes>\d+) stage1_us=(?P<stage1_us>\d+) "
    r"combine_us=(?P<combine_us>\d+) gqa=(?P<gqa>\d+) "
    r"repeated_packed_kv_bytes=(?P<repeated_packed_kv_bytes>\d+)"
)


def _effective_env(env_extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    for knob in (
        "GGML_SYCL_FA_XMX",
        "GGML_SYCL_FA_FORCE_VEC_STANDARD",
        "GGML_SYCL_FA_Q8_GQA_TILE",
        "GGML_SYCL_FA_Q8_GQA_DIRECT",
        "GGML_SYCL_FA_LARGE_GRF",
        "GGML_SYCL_FA_PROFILE",
        "GGML_SYCL_FFN_FUSION",
        "GGML_SYCL_FFN_FUSION_PROFILE",
        "GGML_SYCL_ROPE_FUSION_PROFILE",
        "GGML_SYCL_MKL_FA_DIAG",
        "GGML_SYCL_MKL_FA_DEBUG",
        "GGML_SYCL_GRAPH_PROFILE",
        "GGML_SYCL_MAX_WG_PER_CU",
        "GGML_SYCL_MKL_FA_PARALLEL",
        "GGML_SYCL_MKL_FA_ACCUMULATE",
        "GGML_SYCL_MKL_FA_COMBINE_HEADS",
        "GGML_SYCL_MKL_FA_Q_TILE",
        "GGML_SYCL_Q4_K_ROWS_N4",
        "GGML_SYCL_Q4_K_ROWS_N8",
        "GGML_SYCL_Q4_K_N8_UNSHARED",
        "GGML_SYCL_Q4_K_ESIMD_FIRST",
        "GGML_SYCL_TURBO3_V4",
        "GGML_SYCL_MOE_MMVQ_BATCH",
        "GGML_SYCL_MMID_SCHED",
        "GGML_SYCL_IQ3_S_ESIMD",
        "GGML_SYCL_DEBUG",
        "GGML_SYCL_MEMTRACE",
        "GGML_SYCL_MEMTRACE_STEP",
        "GGML_SYCL_TURBO_SPARSE_V",
        "GGML_SYCL_TURBO_NORM_ALPHA_V",
        "GGML_SYCL_TURBO4_NORM_ALPHA_V",
        "GGML_SYCL_Q8_KV_QUANTS_FIRST",
        "LLAMA_ENABLE_INNERQ",
        "TURBO_LAYER_ADAPTIVE",
        "TURBO_AUTO_ASYMMETRIC",
    ):
        env.pop(knob, None)
    env.update(env_extra)
    return env


def _provenance_env(env: dict[str, str], env_extra: dict[str, str]) -> dict[str, str]:
    """Allowlisted view of an effective env for provenance recording.

    The full process environment is never fit to commit: even after denylisting
    known secret-name markers, it still exposes workstation/session metadata
    (home paths, hostnames, session/socket/PID identifiers, cloud project
    names, ...) that has nothing to do with reproducing a benchmark, and a
    denylist only catches variable names it happens to recognize. Record only
    (a) variables whose name matches a known benchmark-relevant prefix, and
    (b) whatever the caller explicitly requested for this arm via
    ``env_extra`` - the actual experimental input under investigator control,
    regardless of prefix.
    """
    relevant_prefixes = ("GGML_", "TURBO_", "LLAMA_", "ONEAPI_", "UR_", "SYCL_")
    allowed_keys = {key for key in env if key.startswith(relevant_prefixes)}
    allowed_keys.update(env_extra)
    return {key: env[key] for key in sorted(allowed_keys) if key in env}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_command(argv: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": argv, "returncode": -1, "stdout": "", "stderr": str(exc)}


def _cmake_cache_values(cache_path: Path) -> dict[str, str]:
    prefixes = ("CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "GGML_SYCL", "LLAMA_")
    values: dict[str, str] = {}
    if not cache_path.is_file():
        return values
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("//", "#")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        key_with_type, value = line.split("=", 1)
        key = key_with_type.split(":", 1)[0]
        if key.startswith(prefixes):
            values[key] = value
    return values


def _runtime_package_versions() -> dict[str, Any]:
    captured = _capture_command(["pacman", "-Q"])
    wanted = {
        name + suffix
        for name in (
            "intel-compute-runtime",
            "intel-graphics-compiler",
            "intel-gmmlib",
            "level-zero-loader",
        )
        for suffix in ("", "-git")
    }
    return {
        **captured,
        "stdout": "".join(
            line for line in captured["stdout"].splitlines(keepends=True)
            if line.split() and line.split()[0] in wanted
        ),
    }


def _detect_gpu_driver(render_node: str = "/sys/class/drm/renderD128") -> str:
    driver_link = Path(render_node) / "device" / "driver"
    try:
        if driver_link.is_symlink():
            return Path(os.readlink(driver_link)).name
        if driver_link.exists():
            return driver_link.resolve().name
    except OSError:
        pass
    return "unknown"


def _file_content_identity(
    path: Path,
    full_hash_max_bytes: int = 256 * 1024 * 1024,
    sample_chunk_bytes: int = 4 * 1024 * 1024,
) -> dict[str, Any]:
    """Return content identity for a model or corpus file.

    Files up to full_hash_max_bytes get a full SHA-256. Larger multi-GB files
    get a fast deterministic size + head/mid/tail SHA-256 fingerprint so
    provenance stays content-addressed without stalling campaign startup.
    """
    if not path.is_file():
        return {"path": str(path), "exists": False, "size_bytes": 0, "sha256": None, "mode": "missing"}
    size = path.stat().st_size
    if size <= full_hash_max_bytes:
        return {
            "path": str(path),
            "exists": True,
            "size_bytes": size,
            "sha256": _sha256_file(path),
            "mode": "full_sha256",
        }
    digest = hashlib.sha256()
    digest.update(f"size:{size}\n".encode("ascii"))
    offsets = (0, max(0, (size - sample_chunk_bytes) // 2), max(0, size - sample_chunk_bytes))
    with path.open("rb") as handle:
        for off in offsets:
            handle.seek(off)
            digest.update(handle.read(sample_chunk_bytes))
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "mode": "sampled_head_mid_tail_4mib",
    }


def collect_product_provenance(
    bin_dir: Path,
    candidate_bin_dir: Path,
    baseline_env: dict[str, str],
    candidate_env: dict[str, str] | None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    bench_path = bin_dir / "llama-bench"
    sycl_lib = bin_dir / "libggml-sycl.so"
    candidate_bench_path = candidate_bin_dir / "llama-bench"
    candidate_sycl_lib = candidate_bin_dir / "libggml-sycl.so"
    baseline_effective = _effective_env(baseline_env)
    candidate_effective = _effective_env(candidate_env or {})
    provenance: dict[str, Any] = {
        "repository_commit": _capture_command(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"]
        ),
        "tracked_changes": _capture_command(
            ["git", "-C", str(repo_root), "diff", "--stat", "--no-ext-diff", "HEAD", "--"]
        ),
        "icpx_version": _capture_command(["icpx", "--version"], baseline_effective),
        "llama_cli_version": _capture_command(
            [str(bin_dir / "llama-cli"), "--version"], baseline_effective
        ),
        "sha256": {
            str(bench_path): _sha256_file(bench_path),
            str(sycl_lib): _sha256_file(sycl_lib) if sycl_lib.is_file() else None,
            str(candidate_bench_path): _sha256_file(candidate_bench_path),
            str(candidate_sycl_lib): (
                _sha256_file(candidate_sycl_lib)
                if candidate_sycl_lib.is_file()
                else None
            ),
        },
        "cmake_cache": _cmake_cache_values(
            bin_dir.parent / "CMakeCache.txt"
        ),
        "candidate_cmake_cache": _cmake_cache_values(
            candidate_bin_dir.parent / "CMakeCache.txt"
        ),
        "sycl_ls": _capture_command(["sycl-ls"], baseline_effective),
        "kernel": _capture_command(["uname", "-a"]),
        "driver": _detect_gpu_driver(),
        "compute_runtime": _runtime_package_versions(),
        "baseline_effective_env": _provenance_env(baseline_effective, baseline_env),
        "candidate_effective_env": _provenance_env(candidate_effective, candidate_env or {}),
    }
    if model_path is not None:
        provenance["model_identity"] = _file_content_identity(model_path)
    return provenance


def run(argv: list[str], env_extra: dict[str, str], timeout_s: int, cwd: Path | None = None) -> dict[str, Any]:
    env = _effective_env(env_extra)
    t0 = time.time()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout": (exc.stdout or b"").decode(errors="replace"),
            "stderr": (exc.stderr or b"").decode(errors="replace"),
            "timeout_s": timeout_s,
        }
    except OSError as exc:
        return {
            "ok": False,
            "returncode": -1,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout": "",
            "stderr": str(exc),
        }


def parse_bench(stdout: str) -> list[dict[str, Any]]:
    try:
        start = stdout.find("[")
        end = stdout.rfind("]")
        if start != -1 and end != -1:
            data = json.loads(stdout[start:end + 1])
        else:
            data = json.loads(stdout)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    rows: list[dict[str, Any]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        rows.append({
            "build_commit": row.get("build_commit"),
            "model_type": row.get("model_type"),
            "type_k": row.get("type_k"),
            "type_v": row.get("type_v"),
            "flash_attn": row.get("flash_attn"),
            "devices": row.get("devices"),
            "n_depth": row.get("n_depth"),
            "n_gpu_layers": row.get("n_gpu_layers"),
            "tensor_buft_overrides": row.get("tensor_buft_overrides"),
            "n_threads": row.get("n_threads"),
            "moe_cache": row.get("moe_cache"),
            "n_prompt": row.get("n_prompt"),
            "n_gen": row.get("n_gen"),
            "avg_ts": row.get("avg_ts"),
            "stddev_ts": row.get("stddev_ts"),
            "samples_ts": row.get("samples_ts"),
        })
    return rows


def bench_case(bin_dir: Path, model: str, kv: tuple[str, str], fa: str, p: int, n: int, reps: int) -> list[str]:
    return [
        str(bin_dir / "llama-bench"),
        "-m", model,
        "-ngl", "99",
        "-fa", fa,
        "-ctk", kv[0],
        "-ctv", kv[1],
        "-p", str(p),
        "-n", str(n),
        "-r", str(reps),
        "-o", "json",
    ]


# ---------------------------------------------------------------------------
# --campaign product: sole-tenancy product/depth harness
# ---------------------------------------------------------------------------

DEFAULT_PRODUCT_DEPTHS: tuple[int, ...] = (0, 2048, 4096, 8192, 16384)
DEFAULT_PRODUCT_KV_TYPES: tuple[tuple[str, str], ...] = (("f16", "f16"), ("q8_0", "q8_0"))
DEFAULT_PRODUCT_REPETITIONS: int = 6
# A noisy valid paired cell grows to 10 retained pairs before it is judged: on a
# shared desktop the paired SD can reach 2.5-3.0%, where few pairs lose power for a 3% gate.
ADAPTIVE_PAIRED_SD_THRESHOLD_PCT: float = 1.5
ADAPTIVE_EXPANDED_REPETITIONS: int = 11

SOLE_TENANCY_EXIT = 70
QK8_0 = 32
Q8_0_BLOCK_BYTES = 34


class SoleTenancyViolation(Exception):
    """Raised when the A770 has any DRM client, or its client list is unreadable.

    The campaign reports the holder text on stderr and exits 70.
    """

    def __init__(self, holder_lines: list[str], probe_error: str | None = None):
        self.holder_lines = holder_lines
        self.probe_error = probe_error
        if probe_error:
            head = f"Sole tenancy unproven: {probe_error}"
        else:
            head = "Sole tenancy violated: the A770 has DRM clients."
        head += " Aborting leg. Retry when the client list is empty; never kill a holder."
        super().__init__(head + "\n" + "\n".join(holder_lines))


def check_sole_tenancy(node: str = DEFAULT_NODE, **probe_options: Any) -> None:
    """Non-mutating probe: raise SoleTenancyViolation if any DRM client holds the device."""
    try:
        holders = probe_holders(node, **probe_options)
    except TenancyProbeError as exc:
        raise SoleTenancyViolation([], probe_error=str(exc)) from exc
    if holders:
        raise SoleTenancyViolation(describe_holders(holders))


def _journalctl_since(since: str) -> str:
    """Convert dmesg relative --since shorthand (e.g. -1h, -30m) for journalctl."""
    m = re.fullmatch(r"-(\d+)([smhd])", since.strip())
    if not m:
        return since
    amount = int(m.group(1))
    unit_map = {
        "s": ("second", "seconds"),
        "m": ("minute", "minutes"),
        "h": ("hour", "hours"),
        "d": ("day", "days"),
    }
    singular, plural = unit_map[m.group(2)]
    return f"{amount} {singular if amount == 1 else plural} ago"


_JOURNALCTL_UNAVAILABLE_RE = re.compile(
    r"no journal files were found|"
    r"not seeing messages from other users and the system|"
    r"permission denied|"
    r"insufficient permissions|"
    r"access denied|"
    r"failed to open|"
    r"not running",
    re.IGNORECASE,
)


def _journalctl_real_lines(stdout: str) -> list[str]:
    """Return kernel log lines excluding blank lines and journalctl status headers."""
    lines: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("-- ") and line.endswith(" --"):
            continue
        lines.append(line)
    return lines


def _journalctl_is_usable(proc: Any, runner=subprocess.run) -> tuple[bool, str]:
    """Verify journalctl -k actually has readable kernel log coverage.

    journalctl can exit 0 with 'No journal files were found.' on stderr and
    '-- No entries --' on stdout when no journal is accessible; accepting that
    would silently skip kernel fault gating. Reject access diagnostics on stderr
    and, when the requested time window has no log lines, require a current-boot
    probe (`journalctl -k -b -n 1 --no-pager`) to return at least one real entry.
    """
    stderr = (proc.stderr or "").strip()
    if stderr and _JOURNALCTL_UNAVAILABLE_RE.search(stderr):
        return False, f"journalctl: {stderr}"
    if _journalctl_real_lines(proc.stdout or ""):
        return True, ""
    try:
        probe = runner(
            ["journalctl", "-k", "-b", "-n", "1", "--no-pager"],
            check=False, capture_output=True, text=True, timeout=30,
        )
    except Exception as exc:
        return False, f"journalctl probe failed: {exc}"
    probe_err = (probe.stderr or "").strip()
    if probe.returncode != 0:
        detail = probe_err or (probe.stdout or "").strip() or f"exited {probe.returncode}"
        return False, f"journalctl probe: {detail}"
    if probe_err and _JOURNALCTL_UNAVAILABLE_RE.search(probe_err):
        return False, f"journalctl probe: {probe_err}"
    if not _journalctl_real_lines(probe.stdout or ""):
        return False, "journalctl: no readable kernel journal entries available"
    return True, ""


def capture_dmesg(
    out_path: Path,
    since: str = "-1h",
    runner=subprocess.run,
) -> int:
    """Capture i915/xe reset, hang, timeout, or device-loss lines.

    Tries dmesg, sudo -n dmesg, and journalctl -k in order, failing closed
    (-1) if all three sources are unavailable or lack readable kernel log coverage.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    commands = (
        ["dmesg", "-T", "--since", since],
        ["sudo", "-n", "dmesg", "-T", "--since", since],
        ["journalctl", "-k", "--since", _journalctl_since(since), "--no-pager"],
    )
    proc = None
    last_error = "unknown dmesg error"
    for cmd in commands:
        try:
            proc = runner(
                cmd,
                check=False, capture_output=True, text=True, timeout=30,
            )
        except Exception as exc:
            last_error = f"{cmd[0]}: {exc}"
            proc = None
            continue
        if proc.returncode == 0:
            if cmd[0] == "journalctl":
                usable, reason = _journalctl_is_usable(proc, runner=runner)
                if not usable:
                    last_error = reason
                    proc = None
                    continue
            break
        err = (proc.stderr or proc.stdout or f"{cmd[0]} exited {proc.returncode}").strip()
        last_error = f"{cmd[0]}: {err}"
    if proc is None or proc.returncode != 0:
        out_path.write_text(f"dmesg failed: {last_error}\n", encoding="utf-8")
        return -1
    matches = [
        line for line in (proc.stdout or "").splitlines() if DMESG_RE.search(line)
    ]
    out_path.write_text(
        "\n".join(matches) + ("\n" if matches else ""), encoding="utf-8"
    )
    return len(matches)


def _new_dmesg_lines(before_path: Path, after_path: Path) -> list[str]:
    """Lines in the after capture with no unmatched counterpart in the before capture.

    The capture window is rolling, so a line that merely aged out of it is not a new fault.
    """
    unmatched_before = before_path.read_text(encoding="utf-8").splitlines()
    new_lines: list[str] = []
    for line in after_path.read_text(encoding="utf-8").splitlines():
        if line in unmatched_before:
            unmatched_before.remove(line)
        else:
            new_lines.append(line)
    return new_lines


def _t_critical_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    if df <= 0:
        return float("inf")
    if df in table:
        return table[df]
    return 1.960


def _sample_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0, "stddev": 0.0, "ci95": 0.0, "n": 0}
    n = len(values)
    median = statistics.median(values)
    mean = statistics.fmean(values)
    stddev = statistics.stdev(values) if n > 1 else 0.0
    ci = (stddev / math.sqrt(n)) * _t_critical_95(n - 1) if n > 1 else 0.0
    return {"median": median, "mean": mean, "stddev": stddev, "ci95": ci, "n": n}


def _paired_percent(candidate: list[float], baseline: list[float]) -> dict[str, float]:
    if not candidate or not baseline or len(candidate) != len(baseline):
        return {"pct_median": 0.0, "pct_mean": 0.0, "pct_stddev": 0.0, "pct_ci95": 0.0, "n": 0}
    pairs = [(c / b - 1.0) * 100.0 for c, b in zip(candidate, baseline) if b > 0]
    if not pairs:
        return {"pct_median": 0.0, "pct_mean": 0.0, "pct_stddev": 0.0, "pct_ci95": 0.0, "n": 0}
    base = _sample_stats(pairs)
    return {
        "pct_median": base["median"],
        "pct_mean": base["mean"],
        "pct_stddev": base["stddev"],
        "pct_ci95": base["ci95"],
        "n": base["n"],
    }


def _parse_depths(arg: str | None) -> tuple[int, ...]:
    if arg is None:
        return DEFAULT_PRODUCT_DEPTHS
    if not arg.strip():
        raise ValueError("depth list cannot be empty")
    out: list[int] = []
    for tok in arg.split(","):
        tok = tok.strip()
        if not tok:
            raise ValueError("depth list contains an empty entry")
        depth = int(tok)
        if depth < 0:
            raise ValueError(f"depth cannot be negative: {depth}")
        out.append(depth)
    return tuple(out)


def _parse_kv_types(arg: str | None) -> tuple[tuple[str, str], ...]:
    if arg is None:
        return DEFAULT_PRODUCT_KV_TYPES
    if not arg.strip():
        raise ValueError("KV type list cannot be empty")
    out: list[tuple[str, str]] = []
    for tok in arg.split(","):
        tok = tok.strip()
        if not tok:
            raise ValueError("KV type list contains an empty entry")
        parts = tok.split("/")
        if len(parts) != 2:
            raise ValueError(f"KV type must be K/V, got {tok!r}")
        k, v = (part.strip() for part in parts)
        if not k or not v:
            raise ValueError(f"KV type names cannot be empty, got {tok!r}")
        out.append((k, v))
    return tuple(out)


def _parse_env_list(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not items:
        return out
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--env expects NAME=VALUE, got {raw!r}")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"--env has empty name in {raw!r}")
        if k in out:
            raise ValueError(f"--env has duplicate name {k!r}")
        out[k] = v
    return out


def _product_bench_argv(
    bin_dir: Path, model: str, kv: tuple[str, str], depth: int, ngl: int = 99
) -> list[str]:
    """Canonical per-sample llama-bench command for the product campaign."""
    argv = [
        str(bin_dir / "llama-bench"),
        "-m", model,
        "-ngl", str(ngl),
        "-fa", "on",
        "-ctk", kv[0],
        "-ctv", kv[1],
        "-p", "512",
        "-n", "128",
        "-b", "512",
        "-ub", "512",
        "--no-warmup",
        "-r", "1",
        "-o", "json",
        # -v surfaces the SYCL backend's "Running with Environment Variables"
        # report on stderr; without it the env-log assertions can never bind a
        # sample to the env the arm requested (backend_logs_key stays False).
        "-v",
    ]
    if depth > 0:
        argv += ["-d", str(depth)]
    return argv


def _select_prompt_row(
    bench: list[dict[str, Any]], n_prompt: int, n_gen: int
) -> dict[str, Any] | None:
    """Select one exact llama-bench row and reject non-positive throughput."""
    for row in bench:
        try:
            row_prompt = int(row.get("n_prompt", 0) or 0)
            row_gen = int(row.get("n_gen", 0) or 0)
            avg_ts = float(row.get("avg_ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if row_prompt == n_prompt and row_gen == n_gen and math.isfinite(avg_ts) and avg_ts > 0:
            return row
    return None


def _select_product_rows(
    bench: list[dict[str, Any]],
) -> dict[str, dict[str, Any] | None]:
    """Select the exact pp512 and tg128 rows from llama-bench JSON."""
    return {
        "pp512": _select_prompt_row(bench, n_prompt=512, n_gen=0),
        "tg128": _select_prompt_row(bench, n_prompt=0, n_gen=128),
    }


def _parse_fa_route_records(logs: str) -> list[dict[str, Any]]:
    """Parse SYCL FlashAttention route records, including prefill shape changes."""
    records: list[dict[str, Any]] = []
    for match in FA_ROUTE_RE.finditer(logs):
        groups = match.groupdict()
        records.append(
            {
                "route": groups["route"],
                "phase": groups["phase"],
                "q_tokens": int(groups["q_tokens"]),
                "head_dim": int(groups["head_dim"]),
                "gqa": int(groups["gqa"]),
                "type_k": groups["type_k"],
                "type_v": groups["type_v"],
                "k_quants_first": groups["k_quants_first"] == "1",
                "v_quants_first": groups["v_quants_first"] == "1",
                **({"kv_tokens": int(groups["kv_tokens"])} if groups["kv_tokens"] else {}),
            }
        )
    return records


def _parse_fa_profile_records(logs: str) -> list[dict[str, Any]]:
    """Parse aggregate SYCL q8 FlashAttention profile records."""
    records: list[dict[str, Any]] = []
    for match in FA_PROFILE_RE.finditer(logs):
        groups = match.groupdict()
        records.append(
            {
                "route": groups["route"],
                "layout": groups["layout"],
                "launches": int(groups["launches"]),
                "conversion_us": int(groups["conversion_us"]),
                "conversion_bytes": int(groups["conversion_bytes"]),
                "stage1_us": int(groups["stage1_us"]),
                "combine_us": int(groups["combine_us"]),
                "gqa": int(groups["gqa"]),
                "repeated_packed_kv_bytes": int(groups["repeated_packed_kv_bytes"]),
            }
        )
    return records


def _kv_bytes_per_element(kv_type: str) -> float:
    if kv_type == "f16":
        return 2.0
    if kv_type == "q8_0":
        return Q8_0_BLOCK_BYTES / QK8_0
    raise ValueError(f"effective KV bandwidth does not support {kv_type!r}")


def _effective_kv_read_bytes_per_step(
    kv: tuple[str, str], depth: int, layers: int, query_heads: int, head_dim: int
) -> float:
    """Requested K+V bytes read per generated token, without cache effects."""
    return (
        layers
        * query_heads
        * depth
        * head_dim
        * (_kv_bytes_per_element(kv[0]) + _kv_bytes_per_element(kv[1]))
    )


def _annotate_effective_kv_bandwidth(
    cell: dict[str, Any], model_shape: tuple[int, int, int] | None
) -> None:
    cell["effective_kv_read_bytes_per_step"] = None
    cell["effective_kv_gbps"] = {"baseline": None, "candidate": None}
    if model_shape is None:
        return
    layers, query_heads, head_dim = model_shape
    read_bytes = _effective_kv_read_bytes_per_step(
        tuple(cell["kv"]), cell["depth"], layers, query_heads, head_dim
    )
    tg128 = cell["metrics"]["tg128"]
    cell["effective_kv_read_bytes_per_step"] = read_bytes
    cell["effective_kv_gbps"] = {
        "baseline": read_bytes * tg128["baseline_stats"]["median"] / 1e9,
        "candidate": (
            read_bytes * tg128["candidate_stats"]["median"] / 1e9
            if tg128["candidate_stats"]["n"] > 0
            else None
        ),
    }


def _candidate_env_log_assertions(
    cells: list[dict[str, Any]], candidate_env: dict[str, str] | None
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Require requested candidate values when the backend logs that key."""
    if candidate_env is None:
        return {}, True
    all_samples: list[dict[str, Any]] = []
    candidate_samples: list[dict[str, Any]] = []
    for cell in cells:
        for arm_name, samples in cell["samples"].items():
            all_samples.extend(samples)
            if arm_name == "candidate":
                candidate_samples.extend(samples)
    assertions: dict[str, dict[str, Any]] = {}
    all_valid = True
    for key, value in candidate_env.items():
        key_re = re.compile(rf"(?m)^\s*{re.escape(key)}\s*:")
        value_re = re.compile(
            rf"(?m)^\s*{re.escape(key)}\s*:\s*{re.escape(value)}(?:\s|$)"
        )
        backend_logs_key = any(
            key_re.search(
                sample.get("stdout", "") + "\n" + sample.get("stderr", "")
            )
            for sample in all_samples
        )
        matched_samples = sum(
            bool(
                value_re.search(
                    sample.get("stdout", "") + "\n" + sample.get("stderr", "")
                )
            )
            for sample in candidate_samples
        )
        valid = not backend_logs_key or matched_samples == len(candidate_samples)
        assertions[key] = {
            "requested_value": value,
            "backend_logs_key": backend_logs_key,
            "candidate_samples": len(candidate_samples),
            "candidate_samples_with_requested_value": matched_samples,
            "valid": valid,
        }
        all_valid = all_valid and valid
    return assertions, all_valid


def _format_candidate_env_log_assertions(
    assertions: dict[str, dict[str, Any]],
) -> str:
    if not assertions:
        return "none"
    rendered: list[str] = []
    for key in sorted(assertions):
        assertion = assertions[key]
        requested_value = assertion["requested_value"]
        if not assertion["backend_logs_key"]:
            status = "not validated from backend logs; key not emitted"
        else:
            status = (
                "validated in "
                f"{assertion['candidate_samples_with_requested_value']}/"
                f"{assertion['candidate_samples']} candidate samples; "
                f"valid={assertion['valid']}"
            )
        rendered.append(f"{key}={requested_value} ({status})")
    return "; ".join(rendered)


def _build_commit_diagnostics(
    cells: list[dict[str, Any]],
    provenance: dict[str, Any],
    *,
    require_repository_match: bool,
) -> list[str]:
    sample_commits_by_arm: dict[str, set[str]] = {}
    for cell in cells:
        for arm, samples in cell["samples"].items():
            if not samples:
                continue
            commits = sample_commits_by_arm.setdefault(arm, set())
            for sample in samples:
                for row in sample.get("selected_rows", {}).values():
                    if row is None:
                        continue
                    build_commit = row.get("build_commit")
                    if build_commit:
                        commits.add(str(build_commit))

    diagnostics: list[str] = []
    consistent_commits: set[str] = set()
    for arm, commits in sorted(sample_commits_by_arm.items()):
        if not commits:
            diagnostics.append(f"{arm} samples do not report build_commit")
        elif len(commits) > 1:
            diagnostics.append(
                f"{arm} samples report multiple build_commit values: "
                + ", ".join(sorted(commits))
            )
        else:
            consistent_commits.update(commits)

    if require_repository_match:
        repository = provenance.get("repository_commit", {})
        repository_commit = (
            repository.get("stdout", "").strip()
            if repository.get("returncode") == 0
            else ""
        )
        if not repository_commit:
            diagnostics.append("unable to determine repository commit")
        else:
            for build_commit in sorted(consistent_commits):
                if not repository_commit.startswith(build_commit):
                    diagnostics.append(
                        f"sample build_commit {build_commit} does not match "
                        f"repository commit {repository_commit}"
                    )
    return diagnostics


def _write_product_summary_md(summary: dict[str, Any], md_path: Path) -> None:
    lines = [
        f"# Product campaign: {summary['model_name']}",
        "",
        f"- bin-dir: {summary['bin_dir']}",
        f"- baseline label: {summary['baseline_label']}",
        f"- candidate label: {summary['candidate_label']}",
        f"- baseline env: {summary['baseline_env']}",
        f"- candidate env: {summary['candidate_env']}",
        f"- candidate_enabled: {summary['candidate_enabled']}",
        f"- model shape: {summary['model_shape']}",
        f"- campaign valid: {summary['all_cells_valid']}",
        f"- invalid diagnostics: {summary['invalid_diagnostics'] or 'none'}",
        f"- candidate env log assertions: {_format_candidate_env_log_assertions(summary['candidate_env_log_assertions'])}",
        f"- dmesg fault hits before={summary['dmesg_before_hits']} after={summary['dmesg_after_hits']} new={len(summary['dmesg_new_matches'])}",
        "",
        "| depth | kv | metric | valid | baseline median tok/s | baseline mean | baseline stddev | baseline 95% CI | candidate median tok/s | candidate mean | candidate stddev | candidate 95% CI | paired median % | paired mean % | paired stddev | paired 95% CI | effective KV B/step | baseline effective GB/s | candidate effective GB/s | n |",
        "|---:|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in summary["cells"]:
        read_bytes = cell["effective_kv_read_bytes_per_step"]
        gbps = cell["effective_kv_gbps"]
        read_bytes_text = f"{read_bytes:.0f}" if read_bytes is not None else "n/a"
        baseline_gbps_text = (
            f"{gbps['baseline']:.3f}" if gbps["baseline"] is not None else "n/a"
        )
        candidate_gbps_text = (
            f"{gbps['candidate']:.3f}" if gbps["candidate"] is not None else "n/a"
        )
        for metric_name in ("pp512", "tg128"):
            metric = cell["metrics"][metric_name]
            b = metric["baseline_stats"]
            c = metric["candidate_stats"]
            p = metric["paired"]
            valid = "Y" if cell["valid"] else "N"
            lines.append(
                "| {d} | {kt}/{vt} | {metric} | {v} | {bm:.2f} | {bmean:.2f} | {bsd:.2f} | +/- {bc:.2f} | {cm:.2f} | {cmean:.2f} | {csd:.2f} | +/- {cc:.2f} | {pm:+.2f} | {pmean:+.2f} | {psd:.2f} | +/- {pc:.2f} | {read_bytes} | {bgbps} | {cgbps} | {n} |".format(
                    d=cell["depth"], kt=cell["kv"][0], vt=cell["kv"][1],
                    metric=metric_name, v=valid, bm=b["median"], bmean=b["mean"],
                    bsd=b["stddev"], bc=b["ci95"], cm=c["median"],
                    cmean=c["mean"], csd=c["stddev"], cc=c["ci95"],
                    pm=p["pct_median"], pmean=p["pct_mean"], psd=p["pct_stddev"],
                    pc=p["pct_ci95"], read_bytes=read_bytes_text,
                    bgbps=baseline_gbps_text, cgbps=candidate_gbps_text, n=p["n"],
                )
            )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _align_cell_samples_by_rep(
    cell_samples: dict[str, list[dict[str, Any]]],
    retained_reps: list[int],
    metric_name: str,
) -> tuple[dict[str, list[float]], list[str]]:
    """Pair one metric across arms by repetition index."""
    value_key = f"{metric_name}_ts"
    by_arm_rep: dict[str, dict[int, dict[str, Any]]] = {}
    for arm_name, samples in cell_samples.items():
        by_arm_rep[arm_name] = {entry["rep"]: entry for entry in samples if "rep" in entry}
    failures: list[str] = []
    aligned: dict[str, list[float]] = {arm: [] for arm in cell_samples}
    for rep in retained_reps:
        for arm_name in cell_samples:
            entry = by_arm_rep[arm_name].get(rep)
            if entry is None:
                failures.append(f"{metric_name} {arm_name} rep={rep} (no record)")
                continue
            ts = float(entry.get(value_key, 0.0))
            if not math.isfinite(ts) or ts <= 0:
                failures.append(f"{metric_name} {arm_name} rep={rep} (missing, non-finite, or non-positive avg_ts)")
            aligned[arm_name].append(ts)
    return aligned, failures


def _graph_replay_summary(
    cell_samples: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Per-arm graph reuse: replay_calls / (graph_calls + replay_calls + direct_calls).

    A high replay share with little end-to-end gain points at GPU kernels rather
    than host submission. Legacy records carry no replay counter; an arm with no
    current-format record reports replay_share None (unmeasured, not zero reuse).
    """
    out: dict[str, dict[str, Any]] = {}
    for arm, samples in cell_samples.items():
        totals = {"graph_calls": 0, "replay_calls": 0, "direct_calls": 0}
        measured = False
        for sample in samples:
            for record in sample.get("graph_profile_records", []):
                measured = measured or "replay_calls" in record
                for key in totals:
                    totals[key] += int(record.get(key, 0))
        denom = sum(totals.values())
        out[arm] = {
            **totals,
            "replay_share": totals["replay_calls"] / denom if measured and denom else None,
        }
    return out


def run_product_cell(
    bin_dir: Path,
    model_path: str,
    kv: tuple[str, str],
    depth: int,
    baseline_env: dict[str, str],
    candidate_env: dict[str, str] | None,
    repetitions: int,
    timeout_s: int,
    samples_dir: Path,
    cell_idx: int,
    candidate_bin_dir: Path | None = None,
    ngl: int = 99,
    adaptive_expansion: bool = False,
) -> dict[str, Any]:
    """Run one paired product cell and retain both pp512 and tg128.

    With adaptive_expansion, a valid paired cell whose paired SD exceeds
    ADAPTIVE_PAIRED_SD_THRESHOLD_PCT grows to ADAPTIVE_EXPANDED_REPETITIONS
    launches before it is judged.
    """
    if repetitions < 3:
        raise ValueError(
            "repetitions must be >= 3 (sample 0 is always discarded, need at least 2 for CI)"
        )
    samples_dir.mkdir(parents=True, exist_ok=True)
    candidate_bin_dir = candidate_bin_dir or bin_dir
    has_candidate = candidate_env is not None
    arms: list[tuple[str, dict[str, str], Path]] = [
        ("baseline", baseline_env, bin_dir)
    ]
    if has_candidate:
        arms.append(("candidate", candidate_env, candidate_bin_dir))
    cell_samples: dict[str, list[dict[str, Any]]] = {
        name: [] for name, _, _ in arms
    }
    def run_rep(rep: int) -> None:
        order = list(arms) if rep % 2 == 0 else list(reversed(arms))
        for arm_name, arm_env, arm_bin_dir in order:
            check_sole_tenancy()
            argv = _product_bench_argv(arm_bin_dir, model_path, kv, depth, ngl)
            label = (
                f"[cell {cell_idx} d={depth} kv={kv[0]}/{kv[1]} rep={rep}] "
                f"arm={arm_name}"
            )
            print(label, flush=True)
            result = run(argv, arm_env, timeout_s)
            rows = _select_product_rows(parse_bench(result.get("stdout", "")))
            route_records = _parse_fa_route_records(
                result.get("stdout", "") + "\n" + result.get("stderr", "")
            )
            profile_records = _parse_fa_profile_records(
                result.get("stdout", "") + "\n" + result.get("stderr", "")
            )
            graph_profile_records = _parse_graph_profile_records(
                result.get("stdout", "") + "\n" + result.get("stderr", "")
            )
            sample_values: dict[str, float] = {}
            for metric_name, row in rows.items():
                sample_values[f"{metric_name}_ts"] = (
                    float(row["avg_ts"])
                    if result["ok"] and row is not None and row.get("avg_ts")
                    else 0.0
                )
            sample_record = {
                "rep": rep,
                "ok": result["ok"],
                "returncode": result["returncode"],
                "pp512_ts": sample_values["pp512_ts"],
                "tg128_ts": sample_values["tg128_ts"],
                "stdout": result.get("stdout", ""),
                "stderr": result.get("stderr", ""),
                "fa_route_records": route_records,
                "fa_profile_records": profile_records,
                "graph_profile_records": graph_profile_records,
                "selected_rows": rows,
            }
            sample_path = samples_dir / (
                f"cell{cell_idx:02d}_{kv[0]}_{kv[1]}_d{depth}"
                f"_{arm_name}_rep{rep}.json"
            )
            sample_path.write_text(
                json.dumps(
                    {
                        "argv": argv,
                        "baseline_env": baseline_env,
                        "candidate_env": candidate_env,
                        "active_arm": arm_name,
                        "active_env": arm_env,
                        "active_bin_dir": str(arm_bin_dir),
                        "result_ok": result["ok"],
                        "returncode": result["returncode"],
                        "elapsed_s": result["elapsed_s"],
                        "selected_rows": rows,
                        "stdout": result.get("stdout", ""),
                        "stderr": result.get("stderr", ""),
                        "fa_route_records": route_records,
                        "fa_profile_records": profile_records,
                        "graph_profile_records": graph_profile_records,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            cell_samples[arm_name].append(sample_record)

    for rep in range(repetitions):
        run_rep(rep)

    def compute_metrics(
        retained_reps: list[int],
    ) -> tuple[dict[str, dict[str, Any]], list[str], bool]:
        expected = len(retained_reps)
        failures: list[str] = []
        metrics: dict[str, dict[str, Any]] = {}
        cell_valid = True
        zero_stats = {"median": 0.0, "mean": 0.0, "stddev": 0.0, "ci95": 0.0, "n": 0}
        zero_paired = {
            "pct_median": 0.0,
            "pct_mean": 0.0,
            "pct_stddev": 0.0,
            "pct_ci95": 0.0,
            "n": 0,
        }
        for metric_name in ("pp512", "tg128"):
            aligned, metric_failures = _align_cell_samples_by_rep(
                cell_samples, retained_reps, metric_name
            )
            failures.extend(metric_failures)
            baseline = aligned["baseline"]
            candidate = aligned.get("candidate", [])
            metric_valid = len(baseline) == expected and all(ts > 0 for ts in baseline)
            if has_candidate:
                metric_valid = (
                    metric_valid
                    and len(candidate) == expected
                    and all(ts > 0 for ts in candidate)
                )
            cell_valid = cell_valid and metric_valid
            metrics[metric_name] = {
                "retained_baseline_ts": baseline,
                "retained_candidate_ts": candidate if has_candidate else [],
                "baseline_stats": _sample_stats(baseline),
                "candidate_stats": _sample_stats(candidate) if has_candidate else dict(zero_stats),
                "paired": (
                    _paired_percent(candidate, baseline)
                    if has_candidate and metric_valid
                    else dict(zero_paired)
                ),
            }

        if not cell_valid:
            for metric in metrics.values():
                metric["retained_baseline_ts"] = []
                metric["retained_candidate_ts"] = []
                metric["baseline_stats"] = dict(zero_stats)
                metric["candidate_stats"] = dict(zero_stats)
                metric["paired"] = dict(zero_paired)
        return metrics, failures, cell_valid

    metrics, failures, cell_valid = compute_metrics(list(range(1, repetitions)))

    expansion: dict[str, Any] | None = None
    if adaptive_expansion and has_candidate and cell_valid and repetitions < ADAPTIVE_EXPANDED_REPETITIONS:
        for metric_name in ("pp512", "tg128"):
            paired_sd = metrics[metric_name]["paired"]["pct_stddev"]
            if paired_sd > ADAPTIVE_PAIRED_SD_THRESHOLD_PCT:
                initial_repetitions = repetitions
                for rep in range(repetitions, ADAPTIVE_EXPANDED_REPETITIONS):
                    run_rep(rep)
                repetitions = ADAPTIVE_EXPANDED_REPETITIONS
                metrics, failures, cell_valid = compute_metrics(list(range(1, repetitions)))
                expansion = {
                    "initial_repetitions": initial_repetitions,
                    "final_repetitions": repetitions,
                    "trigger_metric": metric_name,
                    "trigger_paired_stddev_pct": paired_sd,
                }
                break

    return {
        "cell": cell_idx,
        "depth": depth,
        "kv": list(kv),
        "samples": cell_samples,
        "metrics": metrics,
        "failures": failures,
        "valid": cell_valid,
        "repetitions": repetitions,
        "adaptive_expansion": expansion,
        "graph_replay": _graph_replay_summary(cell_samples),
    }


# One timed shape per process. The first arm of each experiment is its control.
EXPERIMENTS = {
    "fa": (
        512,
        0,
        {
            "serial": {"MKL_FA_PARALLEL": "0", "MKL_FA_ACCUMULATE": "0", "MKL_FA_COMBINE_HEADS": "0"},
            "parallel": {"MKL_FA_PARALLEL": "1", "MKL_FA_ACCUMULATE": "0", "MKL_FA_COMBINE_HEADS": "0"},
            "tile": {"ENABLE_MKL_FA": "0"},
        },
    ),
    "accumulate": (
        512,
        0,
        {
            "serial": {"MKL_FA_PARALLEL": "0", "MKL_FA_ACCUMULATE": "0", "MKL_FA_COMBINE_HEADS": "0"},
            "accumulate": {"MKL_FA_PARALLEL": "0", "MKL_FA_ACCUMULATE": "1", "MKL_FA_COMBINE_HEADS": "0"},
        },
    ),
    "combine": (
        512,
        0,
        {
            "serial": {"MKL_FA_PARALLEL": "0", "MKL_FA_ACCUMULATE": "0", "MKL_FA_COMBINE_HEADS": "0"},
            "combine": {"MKL_FA_PARALLEL": "0", "MKL_FA_ACCUMULATE": "0", "MKL_FA_COMBINE_HEADS": "1"},
        },
    ),
    "graph": (0, 128, {"eager": {}, "graph": {"ENABLE_GRAPH": "1"}}),
    "grf": (512, 0, {"small": {"FA_LARGE_GRF": "0"}, "large": {"FA_LARGE_GRF": "1"}}),
    "wg": (0, 64, {cap: {"MAX_WG_PER_CU": cap} for cap in ("16", "24", "32")}),
    "kv": (0, 512, {"quants": {}, "canonical": {"Q8_KV_QUANTS_FIRST": "0"}, "mixed": {}}),
    "turbo3": (0, 512, {"scalar": {"TURBO3_V4": "0"}, "packed": {"TURBO3_V4": "1"}}),
    **{
        f"moe{n}": (n, 0, {"stock": {"MOE_MMVQ_BATCH": "0"}, "fused": {"MOE_MMVQ_BATCH": "1"}})
        for n in (2, 4, 8)
    },
    "mmid": (512, 0, {"device": {}, "host": {"MMID_SCHED": "0"}}),
    "n4": (4, 0, {"two": {"Q4_K_ROWS_N4": "2"}, "one": {"Q4_K_ROWS_N4": "1"}}),
    "n8": (8, 0, {"one": {}, "two": {"Q4_K_ROWS_N8": "2"}}),
    "unshared": (8, 0, {"shared": {}, "unshared": {"Q4_K_N8_UNSHARED": "1"}}),
    "ffn": (0, 128, {"mmvq": {"Q4_K_ESIMD_FIRST": "0"}, "esimd": {"Q4_K_ESIMD_FIRST": "1"}}),
}


def _confirmed_dispatch(experiment: str, arm: str, depth: int, sample: dict[str, Any]) -> bool:
    log = sample["stderr"]
    if experiment == "graph":
        records = sample["graph_profile_records"]
        if len(records) != 1 or records[0].get("replay_share") is None:
            return False
        graph = records[0]
        return graph["replay_calls"] > 0 if arm == "graph" else graph["graph_calls"] == graph["replay_calls"] == 0
    if experiment == "ffn":
        # The first call can install the reorder with ESIMD even in the MMVQ arm.
        paths = re.findall(r"GGML_SYCL_Q4_K_GLU: path=(\w+)", log)
        return bool(paths) and paths[-1] == arm
    prompt = EXPERIMENTS[experiment][0]
    if experiment.startswith("moe") or experiment == "mmid":
        routes = re.findall(rf"MUL_MAT_ID route=([a-z-]+) type=\S+ tokens={prompt}\b", log)
        if experiment == "mmid":
            if arm == "host":
                return "device-grouped" not in routes and "MUL_MAT_ID ids_readback=" in log and bool(routes)
            return "device-grouped" in routes
        return bool(routes) and ("mmvq" in routes) == (arm == "fused")
    if experiment in ("n4", "n8", "unshared"):
        rows = 2 if arm == "two" else 1
        return bool(re.search(
            rf"GGML_SYCL_Q4_K_ROWS: n={prompt} rows={rows} path=(?:mmvq|glu) unshared={int(arm == 'unshared')}\b", log
        ))
    # The prefix fill can take a different route from the timed turn.
    routes = [r for r in sample["fa_route_records"]
              if r["q_tokens"] == (prompt or 1) and r.get("kv_tokens", 0) >= depth + (prompt or 1)]
    if not routes:
        return False
    route = routes[-1]
    if experiment == "kv":
        return (route["type_k"], route["type_v"]) == ("q8_0", "turbo3" if arm == "mixed" else "q8_0") and (
            route["k_quants_first"] == route["v_quants_first"] == (arm == "quants")
        )
    if experiment == "turbo3":
        marker = f"GGML_SYCL_TURBO3_V4: head_dim={route['head_dim']}"
        return route["route"] == "VEC" and route["type_v"] == "turbo3" and (marker in log) == (arm == "packed")
    if experiment == "wg":
        return bool(re.search(rf"GGML_SYCL_FA_GEOMETRY: route=\w+ phase=decode .* max_wg_per_cu={arm}\b", log))
    if experiment == "grf":
        grf = 256 if arm == "large" else 128
        return route["route"] == "TILE" and bool(re.search(
            rf"GGML_SYCL_FA_GEOMETRY: route=TILE phase=prefill .* grf={grf}\b", log
        ))
    if arm == "tile":
        return route["route"] == "TILE"
    return route["route"] == "MKL" and (
        f"GGML_SYCL_MKL_FA: parallel={int(arm == 'parallel')} accumulate={int(arm == 'accumulate')} "
        f"combine_heads={int(arm == 'combine')} q_tokens={prompt} kv_tokens={route['kv_tokens']} "
    ) in log


def run_compare_campaign(ns: argparse.Namespace, bin_dir: Path, model: Path, depths: tuple[int, ...]) -> int:
    """Rotate fresh processes, discarding diagnostic rep 0 before pairing by index."""
    prompt, gen, arms = EXPERIMENTS[ns.experiment]
    common = {
        "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
        "SYCL_CACHE_PERSISTENT": os.environ.get("SYCL_CACHE_PERSISTENT", "1"),
        "GGML_SYCL_ENABLE_GRAPH": "0", "GGML_SYCL_ENABLE_MKL_FA": "1",
        "GGML_SYCL_FA_ONEDNN": "0", "GGML_SYCL_FA_LARGE_GRF": "1",
    }
    if ns.fit_target:
        placement = ["-fitt", str(ns.fit_target), "-fitc", str(ns.fit_ctx), "--load-mode", "none"]
    else:
        placement = ["-ngl", str(ns.ngl)]
    out = Path(ns.out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print("comparison requires an empty --out-dir", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    driver = Path(_capture_command(["readlink", "/sys/class/drm/renderD128/device/driver"])["stdout"].strip()).name
    if driver not in ("xe", "i915"):
        print("cannot determine renderD128 driver", file=sys.stderr)
        return 1
    overrides = ("UR_L0_USE_COPY_ENGINE", "SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE",
                 "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "GGML_SYCL_XE_COPY_ENGINE_DEFAULT")
    if any(key.startswith(overrides) for key in os.environ):
        print("unset copy-engine overrides for the A770 comparison", file=sys.stderr)
        return 2
    check_sole_tenancy()
    before = out / "dmesg.before.txt"
    if capture_dmesg(before) < 0:
        print("cannot read kernel log", file=sys.stderr)
        return 1
    provenance = collect_product_provenance(bin_dir, bin_dir, common, None)
    for name in ("libllama-bench-impl.so", "libllama-common.so", "libllama.so", "libggml-base.so", "libggml-cpu.so"):
        if (bin_dir / name).is_file():
            provenance["sha256"][str(bin_dir / name)] = _sha256_file(bin_dir / name)
    provenance.update(driver=driver, model=str(model), model_sha256=_sha256_file(model),
                      load_average=os.getloadavg(), experiment=ns.experiment)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if provenance["sycl_ls"]["returncode"] or "A770" not in provenance["sycl_ls"]["stdout"]:
        print("sycl-ls did not confirm A770 under level_zero:0", file=sys.stderr)
        return 1
    head = provenance["repository_commit"]["stdout"].strip()
    if provenance["repository_commit"]["returncode"] != 0 or not re.fullmatch(r"[0-9a-f]{40}", head):
        print("cannot determine source revision", file=sys.stderr)
        return 1
    control = next(iter(arms))
    cells = []
    profile = "FA_PROFILE"
    if ns.experiment == "graph":
        profile = "GRAPH_PROFILE"
    elif ns.experiment in ("n4", "n8", "unshared", "ffn"):
        profile = "FFN_FUSION_PROFILE"
    elif ns.experiment.startswith("moe") or ns.experiment == "mmid":
        profile = "DEBUG"
    for depth in depths:
        values: dict[str, list[float]] = {arm: [] for arm in arms}
        layout = None
        for rep in range(ns.repetitions):
            names = list(arms)
            offset = rep % len(names)
            for arm in names[offset:] + names[:offset]:
                env = {**common, **{"GGML_SYCL_" + k: v for k, v in arms[arm].items()}}
                if rep == 0:
                    env[f"GGML_SYCL_{profile}"] = "1"
                    if ns.fit_target:
                        env.update(GGML_SYCL_MEMTRACE="1", GGML_SYCL_MEMTRACE_STEP="1")
                v = "turbo3" if arm == "mixed" or ns.experiment == "turbo3" else "q8_0"
                argv = [str(bin_dir / "llama-bench"), "-m", str(model), "-dev", "SYCL0", *placement,
                        "--moe-cache", "off", "-fa", "on", "-ctk", "q8_0", "-ctv", v,
                        "-p", str(prompt), "-n", str(gen), "-b", "2048", "-ub", "512",
                        "-d", str(depth), "-r", "1", "-o", "json"]
                if rep == 0:
                    argv.append("-v")
                tag = f"d{depth}-{arm}-rep{rep}"
                print(tag, flush=True)
                check_sole_tenancy()
                sample = run(argv, env, ns.timeout)
                sample.update(argv=argv, env=env, rep=rep, arm=arm, depth=depth,
                              graph_profile_records=_parse_graph_profile_records(sample["stderr"]),
                              fa_route_records=_parse_fa_route_records(sample["stderr"]))
                if rep == 0 and ns.fit_target:
                    peaks = re.findall(r"\[SYCL-MEMTRACE\].*? peak +(\d+) MiB", sample["stderr"])
                    sample["sycl_tracked_peak_mib"] = max(map(int, peaks), default=None)
                path = out / f"{tag}.json"
                path.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
                after = out / "dmesg.after.txt"
                if capture_dmesg(after) < 0 or _new_dmesg_lines(before, after):
                    print(f"kernel fault log changed or unavailable after {tag}", file=sys.stderr)
                    return 1
                check_sole_tenancy()
                rows = parse_bench(sample["stdout"])
                row = _select_prompt_row(rows, prompt, gen)
                if (not sample["ok"] or len(rows) != 1 or not row or not isinstance(row["build_commit"], str)
                        or len(row["build_commit"]) < 7 or not head.startswith(row["build_commit"]) or row["n_depth"] != depth
                        or row["type_k"] != "q8_0" or row["type_v"] != v or row["flash_attn"] != 1
                        or row["devices"] != "SYCL0" or row["moe_cache"] != "off"
                        or not row["n_gpu_layers"] or not row["n_threads"] or row["tensor_buft_overrides"] is None):
                    print(f"failed launch, missing or mismatched result in {path}", file=sys.stderr)
                    return 1
                actual = (row["n_gpu_layers"], row["tensor_buft_overrides"], row["n_threads"])
                if layout is not None and layout != actual:
                    print(f"placement or thread count changed in {path}", file=sys.stderr)
                    return 1
                layout = actual
                if rep == 0:
                    if not _confirmed_dispatch(ns.experiment, arm, depth, sample):
                        print(f"dispatch not confirmed in {path}", file=sys.stderr)
                        return 1
                else:
                    values[arm].append(float(row["avg_ts"]))
        cells.append({
            "depth": depth, "n_prompt": prompt, "n_gen": gen, "control": control,
            "tokens_per_second": values, "stats": {arm: _sample_stats(ts) for arm, ts in values.items()},
            "paired": {arm: _paired_percent(ts, values[control]) for arm, ts in values.items() if arm != control},
        })
    summary = {
        "experiment": ns.experiment,
        "discarded_diagnostic_rep": 0,
        "provenance": {
            "repository_commit": head,
            "driver": driver,
            "model": str(model),
            "model_sha256": provenance.get("model_sha256") or provenance.get("model_identity", {}).get("sha256"),
            "sha256": provenance.get("sha256", {}),
        },
        "cells": cells,
    }
    (out / "compare.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'compare.json'}")
    return 0


def run_product_campaign_main(ns: argparse.Namespace) -> int:
    bin_dir = Path(ns.bin_dir).resolve()
    candidate_bin_dir = Path(
        getattr(ns, "candidate_bin_dir", None) or ns.bin_dir
    ).resolve()
    bench_path = bin_dir / "llama-bench"
    candidate_bench_path = candidate_bin_dir / "llama-bench"
    if not bench_path.is_file() or not os.access(bench_path, os.X_OK):
        print(f"--bin-dir must contain an executable regular llama-bench: {bench_path}", file=sys.stderr, flush=True)
        return 2
    if not candidate_bench_path.is_file() or not os.access(candidate_bench_path, os.X_OK):
        print(
            "--candidate-bin-dir must contain an executable regular "
            f"llama-bench: {candidate_bench_path}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    model = Path(ns.model).resolve()
    if not model.is_file() or model.stat().st_size <= 0:
        print(f"--model must be a non-empty regular file: {model}", file=sys.stderr, flush=True)
        return 2

    try:
        baseline_env = _parse_env_list(getattr(ns, "baseline_env", []) or [])
        candidate_env = _parse_env_list(getattr(ns, "env", []) or []) or None
        depths = _parse_depths(ns.depths)
        kv_types = _parse_kv_types(ns.kv_types)
    except (TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2

    shape_values = (getattr(ns, "model_layers", None), getattr(ns, "query_heads", None), getattr(ns, "head_dim", None))
    if any(value is not None for value in shape_values) and not all(value is not None for value in shape_values):
        print("--model-layers, --query-heads, and --head-dim must be all present or all absent", file=sys.stderr, flush=True)
        return 2
    model_shape: tuple[int, int, int] | None = None
    if all(value is not None for value in shape_values):
        model_shape = tuple(int(value) for value in shape_values)
        if any(value <= 0 for value in model_shape):
            print("model shape values must be positive", file=sys.stderr, flush=True)
            return 2
        if any("q8_0" in kv for kv in kv_types) and model_shape[2] % QK8_0 != 0:
            print(f"--head-dim must be divisible by QK8_0={QK8_0} for q8_0", file=sys.stderr, flush=True)
            return 2
    timeout_s = int(ns.timeout)
    repetitions = int(getattr(ns, "repetitions", DEFAULT_PRODUCT_REPETITIONS) or DEFAULT_PRODUCT_REPETITIONS)
    if repetitions < 3:
        print(
            "--repetitions must be >= 3 (sample 0 is always discarded, need at least 2 for CI)",
            file=sys.stderr,
            flush=True,
        )
        return 2


    if getattr(ns, "campaign", None) == "compare":
        try:
            if len(set(depths)) != len(depths):
                print("compare requires distinct depths", file=sys.stderr)
                return 2
            return run_compare_campaign(ns, bin_dir, model, depths)
        except SoleTenancyViolation as exc:
            print(exc, file=sys.stderr)
            return SOLE_TENANCY_EXIT

    out_dir = Path(ns.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    dmesg_before_path = out_dir / "dmesg.before.txt"
    dmesg_after_path = out_dir / "dmesg.after.txt"
    try:
        check_sole_tenancy()
    except SoleTenancyViolation as exc:
        sys.stderr.write(str(exc) + "\n")
        (out_dir / "sole-tenancy-violation.txt").write_text("\n".join(exc.holder_lines) + "\n", encoding="utf-8")
        return SOLE_TENANCY_EXIT

    dmesg_before_n = capture_dmesg(dmesg_before_path)
    if dmesg_before_n < 0:
        print("unable to capture pre-run dmesg; campaign is not gateable", file=sys.stderr)
        return 1
    provenance = collect_product_provenance(
        bin_dir, candidate_bin_dir, baseline_env, candidate_env, model_path=model
    )
    (out_dir / "provenance.json").write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    cells: list[dict[str, Any]] = []
    cell_idx = 0
    try:
        for depth in depths:
            for kv in kv_types:
                cell_idx += 1
                cell = run_product_cell(
                    bin_dir=bin_dir,
                    candidate_bin_dir=candidate_bin_dir,
                    model_path=str(model),
                    kv=kv,
                    depth=depth,
                    baseline_env=baseline_env,
                    candidate_env=candidate_env,
                    repetitions=repetitions,
                    timeout_s=timeout_s,
                    samples_dir=samples_dir,
                    cell_idx=cell_idx,
                    ngl=getattr(ns, "ngl", 99),
                    adaptive_expansion=(repetitions == DEFAULT_PRODUCT_REPETITIONS),
                )
                _annotate_effective_kv_bandwidth(cell, model_shape)
                cells.append(cell)
    except SoleTenancyViolation as exc:
        sys.stderr.write(str(exc) + "\n")
        (out_dir / "sole-tenancy-violation.txt").write_text("\n".join(exc.holder_lines) + "\n", encoding="utf-8")
        return SOLE_TENANCY_EXIT

    dmesg_after_n = capture_dmesg(dmesg_after_path)
    expected_pairs = repetitions - 1
    invalid_cell_ids: list[int] = []
    invalid_diagnostics: list[str] = []
    for cell in cells:
        # An adaptively expanded cell retains more pairs than the initial design.
        cell_expected_pairs = int(cell.get("repetitions", repetitions)) - 1
        cell_diag = list(cell["failures"])
        for metric_name, metric in cell["metrics"].items():
            n_base = len(metric["retained_baseline_ts"])
            if n_base != cell_expected_pairs:
                cell_diag.append(f"{metric_name} baseline has {n_base} retained samples (expected {cell_expected_pairs})")
            if candidate_env is not None:
                n_candidate = len(metric["retained_candidate_ts"])
                if n_candidate != cell_expected_pairs:
                    cell_diag.append(f"{metric_name} candidate has {n_candidate} retained samples (expected {cell_expected_pairs})")
                n_pairs = metric["paired"]["n"]
                if n_pairs != cell_expected_pairs:
                    cell_diag.append(f"{metric_name} paired has {n_pairs} pairs (expected {cell_expected_pairs})")
        if cell_diag or not cell["valid"]:
            cell["valid"] = False
            invalid_cell_ids.append(cell["cell"])
            tag = f"cell {cell['cell']} d={cell['depth']} kv={cell['kv']}"
            for diagnostic in cell_diag or ["marked invalid by per-cell gate"]:
                invalid_diagnostics.append(f"{tag}: {diagnostic}")

    env_log_assertions, env_logs_valid = _candidate_env_log_assertions(cells, candidate_env)
    if not env_logs_valid:
        for key, assertion in env_log_assertions.items():
            if not assertion["valid"]:
                invalid_diagnostics.append(f"candidate env log mismatch for {key}: {assertion}")

    dmesg_new_matches: list[str] = []
    if dmesg_after_n < 0:
        invalid_diagnostics.append("unable to capture post-run dmesg")
    else:
        dmesg_new_matches = _new_dmesg_lines(dmesg_before_path, dmesg_after_path)
        if dmesg_new_matches:
            invalid_diagnostics.append(f"{len(dmesg_new_matches)} new i915/xe fault line(s) after campaign")

    build_commit_diagnostics = _build_commit_diagnostics(
        cells,
        provenance,
        require_repository_match=bin_dir == candidate_bin_dir,
    )
    invalid_diagnostics.extend(build_commit_diagnostics)

    all_valid = (
        not invalid_cell_ids
        and env_logs_valid
        and not build_commit_diagnostics
        and not dmesg_new_matches
        and dmesg_after_n >= 0
    )
    summary = {
        "model_name": model.name, "model_path": str(model), "bin_dir": str(bin_dir),
        "candidate_bin_dir": str(candidate_bin_dir),
        "baseline_label": ns.baseline_label, "candidate_label": ns.candidate_label,
        "baseline_env": baseline_env, "candidate_env": candidate_env or {},
        "candidate_enabled": candidate_env is not None,
        "candidate_env_log_assertions": env_log_assertions,
        "model_shape": ({"model_layers": model_shape[0], "query_heads": model_shape[1], "head_dim": model_shape[2]} if model_shape is not None else None),
        "provenance": provenance,
        "dmesg_before_hits": dmesg_before_n, "dmesg_after_hits": dmesg_after_n,
        "dmesg_before_path": str(dmesg_before_path), "dmesg_after_path": str(dmesg_after_path),
        "dmesg_new_matches": dmesg_new_matches,
        "depths": list(depths), "kv_types": [list(kv) for kv in kv_types],
        "repetitions": repetitions, "expected_retained_per_arm": expected_pairs,
        "all_cells_valid": all_valid, "invalid_cell_ids": invalid_cell_ids,
        "invalid_cell_count": len(invalid_cell_ids), "invalid_diagnostics": invalid_diagnostics,
        "cells": cells,
    }
    json_path = out_dir / "product.json"
    json_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    _write_product_summary_md(summary, out_dir / "product.md")
    print(f"wrote {json_path}")
    print(f"wrote {out_dir / 'product.md'}")
    if not all_valid:
        sys.stderr.write(f"product campaign is not gateable; {len(invalid_diagnostics)} diagnostic(s), invalid cells={invalid_cell_ids}\n")
        for line in invalid_diagnostics:
            sys.stderr.write(f"  {line}\n")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fork-bin", default="build-port/bin")
    ap.add_argument("--upstream-bin", default=os.environ.get("UPSTREAM_BIN", "/mnt/mrgr/llama-cpp-sycl-turbo/compare/llama.cpp/build-sycl-a770/bin"))
    ap.add_argument("--out-dir", default="bench-a770-fork-unique")
    ap.add_argument("--quick", action="store_true", help="Use p64/n16/r1 for all models")
    ap.add_argument("--models", nargs="*", choices=[m[0] for m in DEFAULT_MODELS], help="Subset of models")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument(
        "--campaign", choices=["product", "compare"], default=None,
        help="Use the product sweep or a dispatch-checked comparison.",
    )
    ap.add_argument(
        "--candidate-bin-dir",
        help="[product] directory containing the candidate llama-bench; "
        "defaults to --bin-dir for environment-only comparisons",
    )
    ap.add_argument("--experiment", choices=EXPERIMENTS, help="[compare] single workload to test")
    ap.add_argument("--fit-target", type=int, help="[compare] fit margin in MiB instead of --ngl")
    ap.add_argument("--fit-ctx", type=int, default=0, help="[compare] minimum context with --fit-target")
    # Product-campaign subcommand flags. Ignored by the legacy matrix path.
    ap.add_argument("--bin-dir", help="Build directory containing llama-bench.")
    ap.add_argument("--model", help="Path to a GGUF model.")
    ap.add_argument("--depths", help="Comma-separated depths (required for compare).")
    ap.add_argument("--kv-types", help="[product] comma-separated K/V pairs (default: f16/f16,q8_0/q8_0).")
    ap.add_argument("--model-layers", type=int,
                    help="[product] model layer count for requested-KV bandwidth.")
    ap.add_argument("--query-heads", type=int,
                    help="[product] query head count for requested-KV bandwidth.")
    ap.add_argument("--head-dim", type=int,
                    help="[product] attention head dimension for requested-KV bandwidth.")
    ap.add_argument(
        "--baseline-env", action="append", default=[],
        help="[product] repeatable NAME=VALUE env applied only to the baseline arm.",
    )
    ap.add_argument(
        "--env", action="append", default=[],
        help="[product] repeatable NAME=VALUE env applied to the candidate arm. Omit to run the canonical baseline alone (six launches per cell).",
    )
    ap.add_argument("--baseline-label", default="stock",
                    help="[product] literal label for the baseline arm.")
    ap.add_argument("--candidate-label", default="candidate",
                    help="[product] literal label for the candidate arm.")
    ap.add_argument("--repetitions", type=int,
                    help="Launches per arm including discarded rep 0 (product 6, compare 7).")
    ap.add_argument("--ngl", type=int, default=99,
                    help="[product] -ngl value passed to llama-bench (default 99, full "
                         "offload). Lower this for a model too large to fully offload on "
                         "the target device, e.g. Qwen3-Coder-30B (~18.6 GB) on a 16 GB "
                         "A770, which fails with UR_RESULT_ERROR_OUT_OF_HOST_MEMORY at "
                         "-ngl 99.")
    ns = ap.parse_args()

    if ns.campaign == "compare":
        if not ns.experiment or not ns.bin_dir or not ns.model or not ns.out_dir or not ns.depths:
            ap.error("compare requires --experiment, --bin-dir, --model, --depths, --out-dir")
        if ns.env or ns.baseline_env or ns.candidate_bin_dir or ns.kv_types:
            ap.error("compare selects both environments, one binary and the KV types")
        if (ns.fit_target is not None and ns.fit_target <= 0) or ns.fit_ctx < 0 or (ns.fit_ctx and not ns.fit_target):
            ap.error("invalid fit margin or context")
        if ns.repetitions is None:
            ns.repetitions = 7
        if ns.repetitions < 3 or ns.timeout <= 0:
            ap.error("compare requires >=3 launches and a positive timeout")
        return run_product_campaign_main(ns)
    if ns.experiment or ns.fit_target is not None or ns.fit_ctx:
        ap.error("--experiment, --fit-target and --fit-ctx require --campaign compare")
    if ns.campaign == "product":
        if not ns.bin_dir or not ns.model or not ns.out_dir:
            ap.error("--campaign product requires --bin-dir, --model, --out-dir")
        if ns.candidate_bin_dir and not ns.env:
            ap.error("--candidate-bin-dir requires --env to enable the candidate arm")
        return run_product_campaign_main(ns)

    # Legacy matrix path: unchanged from the original runner.
    fork_bin = Path(ns.fork_bin).resolve()
    upstream_bin = Path(ns.upstream_bin).resolve()
    out_dir = Path(ns.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    md_path = out_dir / "summary.md"

    selected = set(ns.models or [m[0] for m in DEFAULT_MODELS])
    models = [(name, str((Path(MODELS_ROOT) / rel).resolve())) for name, rel in DEFAULT_MODELS if name in selected]

    cases: list[dict[str, Any]] = []
    for name, model in models:
        p, n, reps = (64, 16, 1) if ns.quick else (512, 64, 2)
        base = {"model_name": name, "model_path": model, "p": p, "n": n, "reps": reps}
        for kv in [("f16", "f16"), ("q8_0", "q8_0")]:
            cases.append({**base, "repo": "upstream", "label": f"upstream-{kv[0]}-{kv[1]}", "bin": upstream_bin, "kv": kv, "fa": "on", "env": {}})
            cases.append({**base, "repo": "fork", "label": f"fork-{kv[0]}-{kv[1]}", "bin": fork_bin, "kv": kv, "fa": "on", "env": {}})
        for kv in [("f16", "f16"), ("q8_0", "q8_0"), ("turbo3", "turbo3")]:
            cases.append({**base, "repo": "fork", "label": f"fork-xmx-default-{kv[0]}-{kv[1]}", "bin": fork_bin, "kv": kv, "fa": "on", "env": {"GGML_SYCL_FA_XMX": "1"}})
        for kv in [("turbo2", "turbo2"), ("turbo3", "turbo3"), ("turbo4", "turbo4"), ("q8_0", "turbo3")]:
            pure_env = {"TURBO_LAYER_ADAPTIVE": "0", "TURBO_AUTO_ASYMMETRIC": "0"}
            cases.append({**base, "repo": "fork", "label": f"fork-default-{kv[0]}-{kv[1]}", "bin": fork_bin, "kv": kv, "fa": "on", "env": {}})
            cases.append({**base, "repo": "fork", "label": f"fork-pure-{kv[0]}-{kv[1]}", "bin": fork_bin, "kv": kv, "fa": "on", "env": pure_env})
            cases.append({**base, "repo": "fork", "label": f"fork-xmx-pure-{kv[0]}-{kv[1]}", "bin": fork_bin, "kv": kv, "fa": "on", "env": {"GGML_SYCL_FA_XMX": "1", **pure_env}})
        cases.append({**base, "repo": "fork", "label": "fork-nonfa-turbo3-turbo3", "bin": fork_bin, "kv": ("turbo3", "turbo3"), "fa": "off", "env": {"TURBO_LAYER_ADAPTIVE": "0", "TURBO_AUTO_ASYMMETRIC": "0"}})

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for i, case in enumerate(cases, 1):
            argv = bench_case(case["bin"], case["model_path"], case["kv"], case["fa"], case["p"], case["n"], case["reps"])
            print(f"[{i}/{len(cases)}] {case['model_name']} {case['label']}", flush=True)
            result = run(argv, case["env"], ns.timeout)
            record = {k: v for k, v in case.items() if k != "bin"}
            record["bin"] = str(case["bin"])
            record["argv"] = argv
            record["result"] = {k: v for k, v in result.items() if k not in {"stdout", "stderr"}}
            record["bench"] = parse_bench(result.get("stdout", ""))
            record["stderr_tail"] = result.get("stderr", "")[-4000:]
            record["stdout_tail"] = result.get("stdout", "")[-4000:] if not record["bench"] else ""
            jf.write(json.dumps(record, sort_keys=True) + "\n")
            jf.flush()

    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = ["# Arc A770 fork-unique benchmark summary", "", f"JSONL: `{os.path.relpath(jsonl_path)}`", "", "| model | case | status | pp tok/s | tg tok/s |", "|---|---|---:|---:|---:|"]
    for rec in records:
        pp = tg = ""
        for row in rec.get("bench", []):
            if row.get("n_prompt", 0):
                pp = f"{row.get('avg_ts', 0):.2f}"
            if row.get("n_gen", 0):
                tg = f"{row.get('avg_ts', 0):.2f}"
        status = "ok" if rec["result"].get("ok") else f"fail({rec['result'].get('returncode')})"
        lines.append(f"| {rec['model_name']} | {rec['label']} | {status} | {pp} | {tg} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {jsonl_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
