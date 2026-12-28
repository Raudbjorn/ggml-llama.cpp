#!/usr/bin/env python3
"""Measure and compare Arc A770 xe ccs_mode (1 vs 2/4) for llama-server (#92).

Why this harness exists:
  Changing xe's sysfs ccs_mode requires root and zero open DRM clients, so the
  operator toggles ccs_mode between runs rather than letting a benchmark script
  escalate privileges. This tool handles both halves of the #92 experiment:

    measure  Run either one llama-server (--scenario single) or two concurrent
             llama-server processes (--scenario dual) at the currently active
             sysfs ccs_mode. Enforces fail-closed preconditions: xe driver on
             the render node, empty kernel DRM client list (gpu_tenancy.py),
             optional --expect-ccs-mode check, and a clean xe/i915 kernel log fault
             delta before/after. Records per-server decode/prefill rates,
             streaming first-token latency (TTFT), concurrent overlap ratio,
             and aggregate wall-clock throughput.

    compare  Validate two measure runs (same boot_id, same scenario, clean
             fault gates, distinct ccs_mode values) and emit a Markdown + JSON
             comparison for #92's kill criterion.

stdlib only. Reuses scripts/perf/gpu_tenancy.py and scripts/perf/harness_common.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

try:
    import gpu_faults as gf
    from gpu_tenancy import (
        DEFAULT_NODE,
        EXIT_GPU_BUSY,
        TenancyProbeError,
        device_of,
        probe_holders,
    )
    from harness_common import (
        finish_fault_window,
        library_path,
        require_sole_tenancy as _require_sole_tenancy,
        sha256_file_optional as file_sha256,
        start_fault_window,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_faults as gf
    from gpu_tenancy import (
        DEFAULT_NODE,
        EXIT_GPU_BUSY,
        TenancyProbeError,
        device_of,
        probe_holders,
    )
    from harness_common import (
        finish_fault_window,
        library_path,
        require_sole_tenancy as _require_sole_tenancy,
        sha256_file_optional as file_sha256,
        start_fault_window,
    )

HERE = Path(__file__).resolve().parent

EXIT_USAGE = 2
DEFAULT_PROMPTS = HERE / "prompts.jsonl"
DEFAULT_SETVARS = "/opt/intel/oneapi/setvars.sh"
DEFAULT_SERVER_BIN = "/usr/bin/llama-server"
DEFAULT_PORT_A = 8771
DEFAULT_PORT_B = 8772


class HarnessError(RuntimeError):
    """Fail-closed configuration, precondition, or measurement error."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def read_boot_id(path: Path = Path("/proc/sys/kernel/random/boot_id")) -> str:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise HarnessError(f"cannot read boot_id from {path}: {exc}", EXIT_USAGE) from exc
    if not value:
        raise HarnessError(f"empty boot_id in {path}", EXIT_USAGE)
    return value


def read_xe_ccs_state(
    node: str = DEFAULT_NODE,
    *,
    sysfs_root: Path = Path("/sys"),
    stat_node: Callable[[str], os.stat_result] = os.stat,
) -> dict[str, Any]:
    """Read driver, PCI BDF, ccs_mode and num_cslices for the device behind node."""
    try:
        pdev, _ = device_of(node, sysfs_root=sysfs_root, stat_node=stat_node)
    except TenancyProbeError as exc:
        raise HarnessError(str(exc), EXIT_USAGE) from exc

    dev_dir = sysfs_root / "bus" / "pci" / "devices" / pdev
    driver_link = dev_dir / "driver"
    if not driver_link.exists():
        raise HarnessError(f"cannot determine driver for {pdev}: missing {driver_link}", EXIT_USAGE)
    driver = driver_link.resolve().name
    if driver != "xe":
        raise HarnessError(f"{node} ({pdev}) is bound to {driver!r}, expected 'xe'", EXIT_USAGE)

    gt0 = dev_dir / "tile0" / "gt0"
    try:
        ccs_mode = int((gt0 / "ccs_mode").read_text(encoding="utf-8").strip())
        num_cslices = int((gt0 / "num_cslices").read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise HarnessError(f"cannot read xe ccs_mode/num_cslices under {gt0}: {exc}", EXIT_USAGE) from exc
    if ccs_mode <= 0 or num_cslices <= 0 or ccs_mode > num_cslices or num_cslices % ccs_mode != 0:
        raise HarnessError(
            f"unexpected xe ccs_mode={ccs_mode} for num_cslices={num_cslices} under {gt0}",
            EXIT_USAGE,
        )
    return {
        "node": node,
        "pdev": pdev,
        "driver": driver,
        "ccs_mode": ccs_mode,
        "num_cslices": num_cslices,
    }


def require_sole_tenancy(
    node: str = DEFAULT_NODE,
    *,
    probe: Callable[..., list[Any]] = probe_holders,
    sample_activity: bool = True,
) -> None:
    _require_sole_tenancy(
        node,
        on_probe_error=lambda exc: HarnessError(f"Sole tenancy unproven: {exc}", EXIT_GPU_BUSY),
        on_held=lambda holders: HarnessError(
            f"Sole tenancy violated: {'; '.join(holders)}", EXIT_GPU_BUSY
        ),
        probe=probe,
        sample_activity=sample_activity,
    )


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise HarnessError(f"cannot read prompts file {path}: {exc}", EXIT_USAGE) from exc
    for index, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"invalid JSON in {path}:{index}: {exc}", EXIT_USAGE) from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise HarnessError(f"prompt row {index} missing string 'id'", EXIT_USAGE)
        pid = row["id"]
        if pid in seen_ids:
            raise HarnessError(f"duplicate prompt id {pid!r} in {path}:{index}", EXIT_USAGE)
        seen_ids.add(pid)
        if "messages" not in row and "prompt" not in row:
            raise HarnessError(f"prompt {pid!r} must define 'messages' or 'prompt'", EXIT_USAGE)
        n_predict = row.get("n_predict", 256)
        if type(n_predict) is not int or n_predict <= 0:
            raise HarnessError(f"prompt {pid!r} has invalid n_predict={n_predict!r}", EXIT_USAGE)
        prompts.append(row)
    if not prompts:
        raise HarnessError(f"no prompts found in {path}", EXIT_USAGE)
    return prompts


def build_server_args(
    *,
    server_bin: str,
    model: str,
    port: int,
    ctx: int,
    threads: int,
    kv: str,
    placement: str,
    fit_target: int,
    flash_attn: str,
    extra: Sequence[str],
) -> list[str]:
    if placement == "fit":
        place_args = ["--fit", "on", "--fit-target", str(fit_target)]
    elif placement == "full":
        place_args = ["--device", "SYCL0", "--n-gpu-layers", "999", "--no-mmap"]
    else:
        raise HarnessError(f"unknown placement {placement!r}; expected 'full' or 'fit'", EXIT_USAGE)
    return [
        server_bin,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx),
        *place_args,
        "--flash-attn", flash_attn,
        "--parallel", "1",
        "--threads", str(threads),
        "--cache-type-k", kv,
        "--cache-type-v", kv,
        *extra,
    ]


def build_server_shell_command(args: Sequence[str], setvars: str) -> str:
    quoted = " ".join(shlex.quote(a) for a in args)
    if setvars:
        return f"source {shlex.quote(setvars)} >/dev/null && exec {quoted}"
    return f"exec {quoted}"


def require_port_available(host: str, port: int) -> None:
    """Fail closed if anything is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex((host, port)) == 0:
            raise HarnessError(
                f"port {host}:{port} is already occupied before launching llama-server",
                EXIT_USAGE,
            )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((host, port))
        except OSError as exc:
            raise HarnessError(
                f"port {host}:{port} is unavailable before launching llama-server: {exc}",
                EXIT_USAGE,
            ) from exc


def _listening_inodes_for_port(port: int, proc_root: Path = Path("/proc")) -> set[str]:
    """Return socket inode strings for LISTEN sockets bound to port on loopback or wildcard."""
    inodes: set[str] = set()
    port_hex = f"{port:04X}"
    loopback_v4 = {"0100007F", "00000000"}
    loopback_v6 = {
        "00000000000000000000000001000000",
        "00000000000000000000000000000000",
        "0000000000000000FFFF00000100007F",
    }
    for fname, allowed_addrs in (("net/tcp", loopback_v4), ("net/tcp6", loopback_v6)):
        table = proc_root / fname
        try:
            lines = table.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            cols = line.split()
            if len(cols) < 10 or cols[3] != "0A":
                continue
            local = cols[1]
            if ":" not in local:
                continue
            addr_hex, p_hex = local.rsplit(":", 1)
            if p_hex.upper() == port_hex and addr_hex.upper() in allowed_addrs:
                inodes.add(cols[9])
    return inodes


def _process_tree_socket_inodes(root_pid: int, proc_root: Path = Path("/proc")) -> set[str]:
    """Collect socket inodes held by root_pid and its descendant processes only."""
    children_by_ppid: dict[int, list[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            status_text = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in status_text.splitlines():
            if line.startswith("PPid:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    children_by_ppid.setdefault(int(parts[1]), []).append(pid)
                break

    pids: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in pids:
            continue
        pids.add(cur)
        stack.extend(children_by_ppid.get(cur, ()))

    inodes: set[str] = set()
    for pid in pids:
        fd_dir = proc_root / str(pid) / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(target[8:-1])
    return inodes


def process_owns_listening_port(
    pid: int,
    port: int,
    *,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Verify via /proc that pid (or a descendant) owns a LISTEN socket on port."""
    listening = _listening_inodes_for_port(port, proc_root=proc_root)
    if not listening:
        return False
    owned = _process_tree_socket_inodes(pid, proc_root=proc_root)
    return bool(listening & owned)


def wait_health(
    base_url: str,
    timeout_s: float,
    proc: subprocess.Popen[Any] | None = None,
    *,
    owns_port_fn: Callable[[int, int], bool] = process_owns_listening_port,
) -> None:
    parsed = urllib.parse.urlparse(base_url)
    port = parsed.port
    deadline = time.monotonic() + timeout_s
    url = f"{base_url}/health"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise HarnessError(f"llama-server at {base_url} exited early with code {proc.returncode}")
        if proc is not None and port is not None and not owns_port_fn(proc.pid, port):
            time.sleep(0.2)
            continue
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    if proc is not None and proc.poll() is not None:
                        raise HarnessError(
                            f"llama-server at {base_url} exited with code {proc.returncode} while answering /health"
                        )
                    if proc is not None and port is not None and not owns_port_fn(proc.pid, port):
                        time.sleep(0.2)
                        continue
                    return
        except (urllib.error.URLError, urllib.error.HTTPError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    raise HarnessError(f"llama-server at {base_url} did not become healthy within {timeout_s:.1f}s")


def terminate_process(proc: subprocess.Popen[Any], grace_s: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        pass


def resolve_prompt_text(base_url: str, prompt_row: dict[str, Any], timeout_s: float) -> str:
    if isinstance(prompt_row.get("prompt"), str):
        return prompt_row["prompt"]
    body = json.dumps({"messages": prompt_row["messages"]}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/apply-template",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    prompt = data.get("prompt")
    if not isinstance(prompt, str):
        raise HarnessError(f"{base_url}/apply-template did not return a string prompt")
    return prompt


def parse_sse_completion_stream(
    lines: Any,
    *,
    t_send_ns: int,
    clock_ns: Callable[[], int] = time.monotonic_ns,
) -> dict[str, Any]:
    """Consume /completion SSE lines and return validated timings + client TTFT."""
    first_token_ns: int | None = None
    last_event: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    chunks = 0

    for raw in lines:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        line = text.strip()
        if not line or not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            event = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"malformed SSE JSON chunk: {exc}") from exc
        if not isinstance(event, dict):
            raise HarnessError("SSE chunk is not a JSON object")
        chunks += 1
        last_event = event
        has_token = bool(event.get("content")) or bool(event.get("tokens"))
        if first_token_ns is None and (has_token or event.get("stop") is True):
            first_token_ns = clock_ns()
        if isinstance(event.get("timings"), dict):
            timings = event["timings"]
        if event.get("stop") is True:
            break

    t_end_ns = clock_ns()
    if last_event is None or timings is None:
        raise HarnessError("streaming /completion response ended without a timings object")

    required_num = (
        "prompt_n",
        "prompt_ms",
        "prompt_per_second",
        "predicted_n",
        "predicted_ms",
        "predicted_per_second",
    )
    parsed: dict[str, Any] = {}
    for key in required_num:
        val = timings.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise HarnessError(f"missing or non-finite timings.{key}: {val!r}")
        parsed[key] = val
    if parsed["predicted_n"] <= 0 or parsed["predicted_per_second"] <= 0:
        raise HarnessError(
            f"invalid generation stats: predicted_n={parsed['predicted_n']}, "
            f"predicted_per_second={parsed['predicted_per_second']}"
        )

    wall_ms = (t_end_ns - t_send_ns) / 1e6
    first_token_ms = (first_token_ns - t_send_ns) / 1e6 if first_token_ns is not None else wall_ms
    return {
        "chunks": chunks,
        "t_start_ns": t_send_ns,
        "t_end_ns": t_end_ns,
        "wall_ms": wall_ms,
        "first_token_ms": first_token_ms,
        "stop_type": last_event.get("stop_type"),
        "truncated": bool(last_event.get("truncated", False)),
        "timings": parsed,
    }


def run_streaming_completion(
    base_url: str,
    prompt_text: str,
    n_predict: int,
    *,
    timeout_s: float,
    ignore_eos: bool = True,
    seed: int = 123,
) -> dict[str, Any]:
    payload = {
        "prompt": prompt_text,
        "n_predict": n_predict,
        "temperature": 0,
        "seed": seed,
        "stream": True,
        "cache_prompt": False,
        "ignore_eos": ignore_eos,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_send_ns = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return parse_sse_completion_stream(resp, t_send_ns=t_send_ns)


def compute_dual_round_metrics(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    """Compute overlap and concurrent aggregate throughput for one dual-server round."""
    start_a, end_a = res_a["t_start_ns"], res_a["t_end_ns"]
    start_b, end_b = res_b["t_start_ns"], res_b["t_end_ns"]
    union_start = min(start_a, start_b)
    union_end = max(end_a, end_b)
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)

    union_s = (union_end - union_start) / 1e9
    if union_s <= 0:
        raise HarnessError("non-positive dual-round union wall time")
    overlap_s = max(0.0, (overlap_end - overlap_start) / 1e9)
    total_predicted = int(res_a["timings"]["predicted_n"]) + int(res_b["timings"]["predicted_n"])
    sum_server_tps = (
        float(res_a["timings"]["predicted_per_second"])
        + float(res_b["timings"]["predicted_per_second"])
    )
    return {
        "union_wall_ms": union_s * 1e3,
        "overlap_ms": overlap_s * 1e3,
        "overlap_ratio": overlap_s / union_s,
        "total_predicted_n": total_predicted,
        "aggregate_wall_tps": total_predicted / union_s,
        "sum_server_tps": sum_server_tps,
    }


def summarize_server_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise HarnessError("no measured samples to summarize")
    tg = [float(s["timings"]["predicted_per_second"]) for s in samples]
    pp = [float(s["timings"]["prompt_per_second"]) for s in samples]
    ttft = [float(s["first_token_ms"]) for s in samples]
    prompt_ms = [float(s["timings"]["prompt_ms"]) for s in samples]
    wall_ms = [float(s["wall_ms"]) for s in samples]
    return {
        "n": len(samples),
        "tg_tps_median": statistics.median(tg),
        "pp_tps_median": statistics.median(pp),
        "first_token_ms_median": statistics.median(ttft),
        "prompt_ms_median": statistics.median(prompt_ms),
        "wall_ms_median": statistics.median(wall_ms),
    }


def summarize_dual_rounds(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    if not rounds:
        raise HarnessError("no dual rounds to summarize")
    agg = [float(r["dual"]["aggregate_wall_tps"]) for r in rounds]
    sum_tps = [float(r["dual"]["sum_server_tps"]) for r in rounds]
    overlap = [float(r["dual"]["overlap_ratio"]) for r in rounds]
    return {
        "n": len(rounds),
        "aggregate_wall_tps_median": statistics.median(agg),
        "sum_server_tps_median": statistics.median(sum_tps),
        "overlap_ratio_median": statistics.median(overlap),
        "overlap_ratio_min": min(overlap),
    }


def validate_server_names(names: Sequence[str]) -> None:
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise HarnessError("server names must be non-empty strings", EXIT_USAGE)
        if "/" in name or "\\" in name or name in (".", ".."):
            raise HarnessError(f"invalid server name {name!r}", EXIT_USAGE)
        if name in seen:
            raise HarnessError(f"duplicate server name {name!r}; server names must be distinct", EXIT_USAGE)
        seen.add(name)


def execute_rounds(
    scenario: str,
    servers: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    *,
    repeats: int,
    timeout_s: float,
    ignore_eos: bool,
    resolve_fn: Callable[[str, dict[str, Any], float], str] = resolve_prompt_text,
    complete_fn: Callable[..., dict[str, Any]] = run_streaming_completion,
) -> dict[str, Any]:
    """Run 1 discarded warmup round followed by `repeats` measured rounds per prompt."""
    expected_count = 2 if scenario == "dual" else 1
    if len(servers) != expected_count:
        raise HarnessError(
            f"scenario {scenario!r} requires {expected_count} server(s), got {len(servers)}",
            EXIT_USAGE,
        )
    validate_server_names([srv["name"] for srv in servers])
    seen_prompt_ids: set[str] = set()
    for prompt_row in prompts:
        pid = prompt_row.get("id")
        if not isinstance(pid, str) or not pid:
            raise HarnessError("prompt row missing non-empty string 'id'", EXIT_USAGE)
        if pid in seen_prompt_ids:
            raise HarnessError(f"duplicate prompt id {pid!r}", EXIT_USAGE)
        seen_prompt_ids.add(pid)

    resolved_by_server: dict[str, dict[str, str]] = {}
    for srv in servers:
        resolved_by_server[srv["name"]] = {
            p["id"]: resolve_fn(srv["base_url"], p, timeout_s) for p in prompts
        }

    def run_one_round(prompt_row: dict[str, Any]) -> dict[str, Any]:
        pid = prompt_row["id"]
        n_predict = prompt_row.get("n_predict", 256)
        if scenario == "single":
            srv = servers[0]
            res = complete_fn(
                srv["base_url"],
                resolved_by_server[srv["name"]][pid],
                n_predict,
                timeout_s=timeout_s,
                ignore_eos=ignore_eos,
            )
            return {"prompt_id": pid, "n_predict": n_predict, "servers": {srv["name"]: res}}

        barrier = threading.Barrier(len(servers))
        results: dict[str, dict[str, Any]] = {}
        errors: dict[str, BaseException] = {}

        def worker(srv: dict[str, Any]) -> None:
            try:
                barrier.wait(timeout=30.0)
                results[srv["name"]] = complete_fn(
                    srv["base_url"],
                    resolved_by_server[srv["name"]][pid],
                    n_predict,
                    timeout_s=timeout_s,
                    ignore_eos=ignore_eos,
                )
            except BaseException as exc:
                errors[srv["name"]] = exc

        threads = [threading.Thread(target=worker, args=(srv,), daemon=True) for srv in servers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            detail = "; ".join(f"{name}: {exc}" for name, exc in errors.items())
            raise HarnessError(f"concurrent request failed on prompt {pid!r}: {detail}")
        dual = compute_dual_round_metrics(results[servers[0]["name"]], results[servers[1]["name"]])
        return {"prompt_id": pid, "n_predict": n_predict, "servers": results, "dual": dual}

    warmup = run_one_round(prompts[0])
    measured: list[dict[str, Any]] = []
    for rep in range(repeats):
        for prompt_row in prompts:
            row = run_one_round(prompt_row)
            row["repeat"] = rep
            measured.append(row)

    per_server_summary = {
        srv["name"]: summarize_server_samples([r["servers"][srv["name"]] for r in measured])
        for srv in servers
    }
    summary: dict[str, Any] = {"servers": per_server_summary}
    if scenario == "dual":
        summary["dual"] = summarize_dual_rounds(measured)
    return {"warmup": warmup, "rounds": measured, "summary": summary}


def pct_delta(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return float("nan")
    return 100.0 * (candidate / baseline - 1.0)


def _normalize_server_args_for_compare(args: Any) -> list[str]:
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise HarnessError("servers_config entry missing string list 'args'", EXIT_USAGE)
    norm: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--port":
            i += 2
            continue
        if tok.startswith("--port="):
            i += 1
            continue
        norm.append(tok)
        i += 1
    return norm


def _extract_workload_signature(run: dict[str, Any], label: str) -> dict[str, Any]:
    raw_cfg = run.get("servers_config")
    if not isinstance(raw_cfg, list) or not raw_cfg:
        raise HarnessError(f"{label} is missing non-empty 'servers_config'", EXIT_USAGE)
    cfg_by_name: dict[str, dict[str, Any]] = {}
    for entry in raw_cfg:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise HarnessError(f"{label} has malformed servers_config entry", EXIT_USAGE)
        name = entry["name"]
        if name in cfg_by_name:
            raise HarnessError(f"{label} has duplicate servers_config name {name!r}", EXIT_USAGE)
        server_sha = entry.get("server_sha256")
        model = entry.get("model")
        if not isinstance(server_sha, str) or not server_sha:
            raise HarnessError(f"{label} servers_config[{name!r}] missing 'server_sha256'", EXIT_USAGE)
        if not isinstance(model, str) or not model:
            raise HarnessError(f"{label} servers_config[{name!r}] missing 'model'", EXIT_USAGE)
        cfg_by_name[name] = {
            "server_sha256": server_sha,
            "model": model,
            "args_no_port": _normalize_server_args_for_compare(entry.get("args")),
        }

    repeats = run.get("repeats")
    if type(repeats) is not int or repeats < 1:
        raise HarnessError(f"{label} is missing valid positive integer 'repeats'", EXIT_USAGE)
    ignore_eos = run.get("ignore_eos")
    if type(ignore_eos) is not bool:
        raise HarnessError(f"{label} is missing boolean 'ignore_eos'", EXIT_USAGE)

    rounds = run.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise HarnessError(f"{label} is missing non-empty 'rounds' workload trace", EXIT_USAGE)
    round_workload: list[tuple[str, int, Any]] = []
    for idx, row in enumerate(rounds):
        if not isinstance(row, dict):
            raise HarnessError(f"{label} rounds[{idx}] is not an object", EXIT_USAGE)
        pid = row.get("prompt_id")
        n_pred = row.get("n_predict")
        rep = row.get("repeat")
        if not isinstance(pid, str) or not pid or type(n_pred) is not int or n_pred <= 0:
            raise HarnessError(f"{label} rounds[{idx}] missing valid prompt_id/n_predict", EXIT_USAGE)
        round_workload.append((pid, n_pred, rep))

    prompts_sha = run.get("prompts_sha256")
    if prompts_sha is not None and (not isinstance(prompts_sha, str) or not prompts_sha):
        raise HarnessError(f"{label} has invalid 'prompts_sha256'", EXIT_USAGE)

    return {
        "servers_config": cfg_by_name,
        "repeats": repeats,
        "ignore_eos": ignore_eos,
        "prompts_sha256": prompts_sha,
        "round_workload": round_workload,
    }


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    allow_different_boot: bool = False,
) -> dict[str, Any]:
    """Compare a ccs_mode baseline run against a candidate run (fail-closed)."""
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        if run.get("dmesg_faults") != [] or run.get("kernel_gpu_fault_status", "clean") != "clean":
            raise HarnessError(f"{label} did not pass the kernel fault gate: {run.get('dmesg_faults')!r}")
        if run.get("post_teardown_clean") is not True:
            raise HarnessError(f"{label} did not confirm clean post-teardown GPU tenancy")

    if baseline.get("scenario") != candidate.get("scenario"):
        raise HarnessError(
            f"scenario mismatch: baseline={baseline.get('scenario')!r}, "
            f"candidate={candidate.get('scenario')!r}",
            EXIT_USAGE,
        )
    b_xe, c_xe = baseline.get("xe", {}), candidate.get("xe", {})
    if b_xe.get("driver") != "xe" or c_xe.get("driver") != "xe":
        raise HarnessError("both runs must be measured on the xe driver", EXIT_USAGE)
    if b_xe.get("pdev") != c_xe.get("pdev"):
        raise HarnessError(f"PCI device mismatch: {b_xe.get('pdev')} vs {c_xe.get('pdev')}", EXIT_USAGE)
    b_mode = b_xe.get("ccs_mode")
    c_mode = c_xe.get("ccs_mode")
    if type(b_mode) is not int or type(c_mode) is not int or b_mode <= 0 or c_mode <= 0:
        raise HarnessError(f"invalid ccs_mode values: baseline={b_mode!r}, candidate={c_mode!r}", EXIT_USAGE)
    if b_mode >= c_mode:
        raise HarnessError(
            f"baseline ccs_mode ({b_mode}) must be lower than candidate ccs_mode ({c_mode}); "
            "pass --baseline <mode 1> --candidate <mode 2|4>",
            EXIT_USAGE,
        )
    same_boot = baseline.get("boot_id") == candidate.get("boot_id")
    if not same_boot and not allow_different_boot:
        raise HarnessError(
            f"boot_id mismatch ({baseline.get('boot_id')} vs {candidate.get('boot_id')}): "
            "#92 requires same-boot comparison (pass --allow-different-boot to override)",
            EXIT_USAGE,
        )

    scenario = baseline["scenario"]
    b_servers = baseline["summary"]["servers"]
    c_servers = candidate["summary"]["servers"]
    if list(b_servers.keys()) != list(c_servers.keys()):
        raise HarnessError(
            f"server set mismatch: {list(b_servers.keys())} vs {list(c_servers.keys())}",
            EXIT_USAGE,
        )

    b_sig = _extract_workload_signature(baseline, "baseline")
    c_sig = _extract_workload_signature(candidate, "candidate")
    if set(b_sig["servers_config"].keys()) != set(b_servers.keys()):
        raise HarnessError("baseline servers_config does not match summary servers", EXIT_USAGE)
    if set(c_sig["servers_config"].keys()) != set(c_servers.keys()):
        raise HarnessError("candidate servers_config does not match summary servers", EXIT_USAGE)
    for name in b_servers:
        bc = b_sig["servers_config"][name]
        cc = c_sig["servers_config"][name]
        if bc["server_sha256"] != cc["server_sha256"]:
            raise HarnessError(
                f"server binary hash mismatch for {name!r}: "
                f"{bc['server_sha256']} vs {cc['server_sha256']}",
                EXIT_USAGE,
            )
        if bc["model"] != cc["model"]:
            raise HarnessError(
                f"model mismatch for {name!r}: {bc['model']!r} vs {cc['model']!r}",
                EXIT_USAGE,
            )
        if bc["args_no_port"] != cc["args_no_port"]:
            raise HarnessError(
                f"server args mismatch for {name!r}: "
                f"{bc['args_no_port']!r} vs {cc['args_no_port']!r}",
                EXIT_USAGE,
            )
    if b_sig["repeats"] != c_sig["repeats"]:
        raise HarnessError(
            f"repeats mismatch: baseline={b_sig['repeats']} vs candidate={c_sig['repeats']}",
            EXIT_USAGE,
        )
    if b_sig["ignore_eos"] != c_sig["ignore_eos"]:
        raise HarnessError(
            f"ignore_eos mismatch: baseline={b_sig['ignore_eos']} vs candidate={c_sig['ignore_eos']}",
            EXIT_USAGE,
        )
    if (b_sig["prompts_sha256"] is not None or c_sig["prompts_sha256"] is not None) and (
        b_sig["prompts_sha256"] != c_sig["prompts_sha256"]
    ):
        raise HarnessError(
            f"prompts_sha256 mismatch: baseline={b_sig['prompts_sha256']!r} "
            f"vs candidate={c_sig['prompts_sha256']!r}",
            EXIT_USAGE,
        )
    if b_sig["round_workload"] != c_sig["round_workload"]:
        raise HarnessError(
            "round workload mismatch (prompt_id / n_predict / repeat sequence differs between runs)",
            EXIT_USAGE,
        )

    server_deltas: dict[str, dict[str, Any]] = {}
    for name in b_servers:
        bs, cs = b_servers[name], c_servers[name]
        server_deltas[name] = {
            "tg_tps": {
                "baseline": bs["tg_tps_median"],
                "candidate": cs["tg_tps_median"],
                "delta_pct": pct_delta(bs["tg_tps_median"], cs["tg_tps_median"]),
            },
            "pp_tps": {
                "baseline": bs["pp_tps_median"],
                "candidate": cs["pp_tps_median"],
                "delta_pct": pct_delta(bs["pp_tps_median"], cs["pp_tps_median"]),
            },
            "first_token_ms": {
                "baseline": bs["first_token_ms_median"],
                "candidate": cs["first_token_ms_median"],
                "delta_pct": pct_delta(bs["first_token_ms_median"], cs["first_token_ms_median"]),
            },
        }

    dual_delta: dict[str, Any] | None = None
    verdict: str
    if scenario == "dual":
        bd, cd = baseline["summary"]["dual"], candidate["summary"]["dual"]
        agg_delta = pct_delta(bd["aggregate_wall_tps_median"], cd["aggregate_wall_tps_median"])
        sum_delta = pct_delta(bd["sum_server_tps_median"], cd["sum_server_tps_median"])
        dual_delta = {
            "aggregate_wall_tps": {
                "baseline": bd["aggregate_wall_tps_median"],
                "candidate": cd["aggregate_wall_tps_median"],
                "delta_pct": agg_delta,
            },
            "sum_server_tps": {
                "baseline": bd["sum_server_tps_median"],
                "candidate": cd["sum_server_tps_median"],
                "delta_pct": sum_delta,
            },
            "overlap_ratio": {
                "baseline": bd["overlap_ratio_median"],
                "candidate": cd["overlap_ratio_median"],
            },
        }
        if agg_delta > 0:
            verdict = (
                f"GAIN: dual-server aggregate wall t/s changed by {agg_delta:+.2f}% "
                f"(ccs_mode {b_xe['ccs_mode']} -> {c_xe['ccs_mode']})."
            )
        else:
            verdict = (
                f"NO GAIN (KILL per #92): dual-server aggregate wall t/s changed by {agg_delta:+.2f}% "
                f"(ccs_mode {b_xe['ccs_mode']} -> {c_xe['ccs_mode']}); list multi-CCS under Killed in AGENTS.md."
            )
    else:
        only = next(iter(server_deltas.values()))
        tg_delta = only["tg_tps"]["delta_pct"]
        verdict = (
            f"SINGLE-SERVER: decode t/s changed by {tg_delta:+.2f}% "
            f"(ccs_mode {b_xe['ccs_mode']} -> {c_xe['ccs_mode']}; #92 expects mode > 1 to lose here)."
        )

    return {
        "scenario": scenario,
        "pdev": b_xe["pdev"],
        "driver": b_xe["driver"],
        "same_boot": same_boot,
        "baseline_ccs_mode": b_xe["ccs_mode"],
        "candidate_ccs_mode": c_xe["ccs_mode"],
        "servers": server_deltas,
        "dual": dual_delta,
        "verdict": verdict,
    }


def format_comparison_md(comp: dict[str, Any]) -> str:
    b_mode = comp["baseline_ccs_mode"]
    c_mode = comp["candidate_ccs_mode"]
    lines = [
        f"# Arc A770 xe ccs_mode comparison ({comp['scenario']}: mode {b_mode} vs mode {c_mode})",
        "",
        f"- Device: `{comp['pdev']}` (`{comp['driver']}`)",
        f"- Same boot: `{comp['same_boot']}`",
        f"- Verdict: {comp['verdict']}",
        "",
        f"| Server | Metric | mode {b_mode} | mode {c_mode} | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for name, metrics in comp["servers"].items():
        for label, key, unit in (
            ("Decode (tg)", "tg_tps", "t/s"),
            ("Prefill (pp)", "pp_tps", "t/s"),
            ("First-token latency (TTFT)", "first_token_ms", "ms"),
        ):
            m = metrics[key]
            lines.append(
                f"| `{name}` | {label} | {m['baseline']:.2f} {unit} | "
                f"{m['candidate']:.2f} {unit} | {m['delta_pct']:+.2f}% |"
            )
    if comp["dual"] is not None:
        d = comp["dual"]
        lines.extend([
            "",
            f"| Dual aggregate | mode {b_mode} | mode {c_mode} | Delta |",
            "|---|---:|---:|---:|",
            (
                f"| Aggregate wall t/s | {d['aggregate_wall_tps']['baseline']:.2f} t/s | "
                f"{d['aggregate_wall_tps']['candidate']:.2f} t/s | "
                f"{d['aggregate_wall_tps']['delta_pct']:+.2f}% |"
            ),
            (
                f"| Sum of per-server tg t/s | {d['sum_server_tps']['baseline']:.2f} t/s | "
                f"{d['sum_server_tps']['candidate']:.2f} t/s | "
                f"{d['sum_server_tps']['delta_pct']:+.2f}% |"
            ),
            (
                f"| Overlap ratio (median) | {d['overlap_ratio']['baseline']:.3f} | "
                f"{d['overlap_ratio']['candidate']:.3f} | - |"
            ),
        ])
    return "\n".join(lines) + "\n"


def cmd_measure(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    result_path = out_dir / "result.json"
    if result_path.exists():
        raise HarnessError(f"refusing to overwrite existing {result_path}; use a fresh --out-dir", EXIT_USAGE)

    if args.scenario == "dual":
        validate_server_names([args.name_a, args.name_b])
        if args.port_a == args.port_b:
            raise HarnessError("--port-a and --port-b must differ for --scenario dual", EXIT_USAGE)
    else:
        validate_server_names([args.name_a])
    if args.repeats < 1:
        raise HarnessError("--repeats must be >= 1", EXIT_USAGE)

    server_bin_a = Path(args.server_bin_a)
    server_bin_b = Path(args.server_bin_b or args.server_bin_a)
    if not server_bin_a.is_file() or not os.access(server_bin_a, os.X_OK):
        raise HarnessError(f"server binary A is not executable: {server_bin_a}", EXIT_USAGE)
    if args.scenario == "dual" and (not server_bin_b.is_file() or not os.access(server_bin_b, os.X_OK)):
        raise HarnessError(f"server binary B is not executable: {server_bin_b}", EXIT_USAGE)

    model_a = Path(args.model_a)
    model_b = Path(args.model_b or args.model_a)
    if not model_a.is_file():
        raise HarnessError(f"model A not found: {model_a}", EXIT_USAGE)
    if args.scenario == "dual" and not model_b.is_file():
        raise HarnessError(f"model B not found: {model_b}", EXIT_USAGE)

    prompts_path = Path(args.prompts).resolve()
    prompts = load_prompts(prompts_path)
    prompts_sha256 = file_sha256(prompts_path)
    xe_state = read_xe_ccs_state(args.node)
    if args.expect_ccs_mode is not None and xe_state["ccs_mode"] != args.expect_ccs_mode:
        raise HarnessError(
            f"live ccs_mode is {xe_state['ccs_mode']}, expected {args.expect_ccs_mode}; "
            "write sysfs ccs_mode as root while no DRM client is open",
            EXIT_USAGE,
        )

    require_sole_tenancy(args.node)
    before = start_fault_window(fault_mod=gf)
    if before.error:
        raise HarnessError(f"kernel log unreadable before launch: {before.error}")
    boot_id = read_boot_id()

    require_port_available("127.0.0.1", args.port_a)
    if args.scenario == "dual":
        require_port_available("127.0.0.1", args.port_b)

    out_dir.mkdir(parents=True, exist_ok=True)

    server_specs: list[dict[str, Any]] = [
        {
            "name": args.name_a,
            "server_bin": str(server_bin_a),
            "server_sha256": file_sha256(server_bin_a),
            "model": str(model_a),
            "port": args.port_a,
            "base_url": f"http://127.0.0.1:{args.port_a}",
            "args": build_server_args(
                server_bin=str(server_bin_a),
                model=str(model_a),
                port=args.port_a,
                ctx=args.ctx_a,
                threads=args.threads,
                kv=args.kv_a,
                placement=args.placement_a,
                fit_target=args.fit_target_a,
                flash_attn=args.flash_attn,
                extra=shlex.split(args.extra_a),
            ),
        }
    ]
    if args.scenario == "dual":
        server_specs.append({
            "name": args.name_b,
            "server_bin": str(server_bin_b),
            "server_sha256": file_sha256(server_bin_b),
            "model": str(model_b),
            "port": args.port_b,
            "base_url": f"http://127.0.0.1:{args.port_b}",
            "args": build_server_args(
                server_bin=str(server_bin_b),
                model=str(model_b),
                port=args.port_b,
                ctx=args.ctx_b or args.ctx_a,
                threads=args.threads,
                kv=args.kv_b or args.kv_a,
                placement=args.placement_b or args.placement_a,
                fit_target=args.fit_target_b if args.fit_target_b is not None else args.fit_target_a,
                flash_attn=args.flash_attn,
                extra=shlex.split(args.extra_b),
            ),
        })

    base_env = os.environ.copy()
    base_env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    base_env.setdefault("SYCL_CACHE_PERSISTENT", "1")
    base_env["ZES_ENABLE_SYSMAN"] = "1"
    base_env["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = "1"

    procs: list[tuple[dict[str, Any], subprocess.Popen[Any], Any]] = []
    prev_handlers: dict[int, Any] = {}

    def _on_termination_signal(signum: int, _frame: Any) -> None:
        raise HarnessError(f"interrupted by signal {signum}; terminating launched servers", 128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_termination_signal)
        except (OSError, ValueError):
            pass

    try:
        for spec in server_specs:
            log_path = out_dir / f"server-{spec['name']}.log"
            log_fh = log_path.open("w", encoding="utf-8")
            proc_env = base_env.copy()
            exe_dir = Path(spec["server_bin"]).resolve().parent
            if exe_dir != Path("/usr/bin"):
                proc_env["LD_LIBRARY_PATH"] = library_path(
                    str(exe_dir), proc_env.get("LD_LIBRARY_PATH", "")
                )
            shell_cmd = build_server_shell_command(spec["args"], args.setvars)
            proc = subprocess.Popen(
                ["bash", "-lc", shell_cmd],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=proc_env,
                start_new_session=True,
            )
            procs.append((spec, proc, log_fh))
            # Wait for each server to finish loading and claim VRAM before launching
            # the next one, preventing --fit allocation races in dual runs.
            wait_health(spec["base_url"], args.health_timeout, proc)

        run_data = execute_rounds(
            args.scenario,
            server_specs,
            prompts,
            repeats=args.repeats,
            timeout_s=args.req_timeout,
            ignore_eos=not args.allow_eos,
        )
        for spec, proc, _ in procs:
            if proc.poll() is not None:
                raise HarnessError(
                    f"launched llama-server {spec['name']!r} exited unexpectedly during measurement "
                    f"with code {proc.returncode}"
                )
    finally:
        for _, proc, log_fh in reversed(procs):
            terminate_process(proc)
            log_fh.close()
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass

    post_teardown_clean = False
    post_teardown_error: str | None = None
    try:
        require_sole_tenancy(args.node, sample_activity=False)
        post_teardown_clean = True
    except HarnessError as exc:
        post_teardown_error = str(exc)

    report = finish_fault_window(before, pci_bdf=xe_state["pdev"], fault_mod=gf)

    payload = {
        "schema": "a770-xe-ccs-mode-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenario": args.scenario,
        "kernel": platform.release(),
        "boot_id": boot_id,
        "xe": xe_state,
        "prompts_path": str(prompts_path),
        "prompts_sha256": prompts_sha256,
        "repeats": args.repeats,
        "ignore_eos": not args.allow_eos,
        "servers_config": [
            {k: v for k, v in spec.items() if k != "base_url"} for spec in server_specs
        ],
        "warmup": run_data["warmup"],
        "rounds": run_data["rounds"],
        "summary": run_data["summary"],
        "dmesg_faults": report.saved_faults(),
        **report.metadata(),
        "post_teardown_clean": post_teardown_clean,
        "post_teardown_error": post_teardown_error,
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {result_path} (scenario={args.scenario}, ccs_mode={xe_state['ccs_mode']})")
    for name, s in run_data["summary"]["servers"].items():
        print(
            f"  {name}: tg={s['tg_tps_median']:.2f} t/s, pp={s['pp_tps_median']:.2f} t/s, "
            f"TTFT={s['first_token_ms_median']:.1f} ms (n={s['n']})"
        )
    if args.scenario == "dual":
        d = run_data["summary"]["dual"]
        print(
            f"  dual: aggregate_wall={d['aggregate_wall_tps_median']:.2f} t/s, "
            f"sum_tg={d['sum_server_tps_median']:.2f} t/s, "
            f"overlap={d['overlap_ratio_median']:.3f} (min {d['overlap_ratio_min']:.3f})"
        )

    if not report.is_clean:
        raise HarnessError(f"GPU fault gate failed: {report.reason or report.saved_faults()}")
    if not post_teardown_clean:
        raise HarnessError(f"GPU not released cleanly after teardown: {post_teardown_error}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError(f"cannot read comparison input: {exc}", EXIT_USAGE) from exc

    comp = compare_results(baseline, candidate, allow_different_boot=args.allow_different_boot)
    md = format_comparison_md(comp)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(md, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Arc A770 xe ccs_mode single-server and dual-server benchmark harness (#92)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("measure", help="Run one single- or dual-server measurement at the active ccs_mode")
    m.add_argument("--scenario", choices=("single", "dual"), required=True)
    m.add_argument("--out-dir", required=True, help="Output directory (must not already contain result.json)")
    m.add_argument("--model-a", required=True, help="GGUF model path for server A")
    m.add_argument("--model-b", default="", help="GGUF model path for server B (dual; defaults to --model-a)")
    m.add_argument("--name-a", default="server-a", help="Label for server A")
    m.add_argument("--name-b", default="server-b", help="Label for server B")
    m.add_argument("--server-bin-a", default=DEFAULT_SERVER_BIN, help="llama-server binary for server A")
    m.add_argument("--server-bin-b", default="", help="llama-server binary for server B (defaults to A)")
    m.add_argument("--port-a", type=int, default=DEFAULT_PORT_A)
    m.add_argument("--port-b", type=int, default=DEFAULT_PORT_B)
    m.add_argument("--ctx-a", type=int, default=4096)
    m.add_argument("--ctx-b", type=int, default=0, help="Context size for server B (0 = match A)")
    m.add_argument("--kv-a", default="q8_0", help="KV cache type for server A (applied to K and V)")
    m.add_argument("--kv-b", default="", help="KV cache type for server B (empty = match A)")
    m.add_argument("--placement-a", choices=("full", "fit"), default="full")
    m.add_argument("--placement-b", choices=("", "full", "fit"), default="")
    m.add_argument("--fit-target-a", type=int, default=1024)
    m.add_argument("--fit-target-b", type=int, default=None)
    m.add_argument("--flash-attn", choices=("on", "off", "auto"), default="on")
    m.add_argument("--threads", type=int, default=6, help="CPU threads per server")
    m.add_argument("--extra-a", default="", help="Extra shell-split llama-server flags for server A")
    m.add_argument("--extra-b", default="", help="Extra shell-split llama-server flags for server B")
    m.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="JSONL prompts file")
    m.add_argument("--repeats", type=int, default=3, help="Measured repeats per prompt (after 1 warmup)")
    m.add_argument("--allow-eos", action="store_true", help="Do not pass ignore_eos=true")
    m.add_argument("--node", default=DEFAULT_NODE, help="DRM device node (default: /dev/dri/renderD128)")
    m.add_argument("--expect-ccs-mode", type=int, default=None, help="Fail unless live ccs_mode matches N")
    m.add_argument("--setvars", default=DEFAULT_SETVARS, help="oneAPI setvars.sh (empty to inherit env)")
    m.add_argument("--health-timeout", type=float, default=180.0)
    m.add_argument("--req-timeout", type=float, default=300.0)
    m.set_defaults(func=cmd_measure)

    c = sub.add_parser("compare", help="Compare baseline (mode 1) and candidate (mode 2/4) result.json files")
    c.add_argument("--baseline", required=True, help="Baseline result.json (e.g. ccs_mode=1)")
    c.add_argument("--candidate", required=True, help="Candidate result.json (e.g. ccs_mode=2)")
    c.add_argument("--out-md", default="", help="Optional path to write Markdown report")
    c.add_argument("--out-json", default="", help="Optional path to write JSON comparison")
    c.add_argument("--allow-different-boot", action="store_true", help="Allow comparing runs across reboots")
    c.set_defaults(func=cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except HarnessError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
