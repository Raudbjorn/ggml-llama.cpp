"""Shared stdlib utilities for A770 / SYCL benchmark and verification harnesses.

Centralizes file hashing, LD_LIBRARY_PATH composition, HTTP JSON requests,
server health polling and bounded shutdown, completion payload construction,
sole-tenancy wrappers, and kernel fault-window recording so benchmark scripts
do not duplicate boilerplate or import executable scripts at module load.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import gpu_faults as gf
    from gpu_tenancy import DEFAULT_NODE, TenancyProbeError, describe_holders, probe_holders
except ImportError:  # pragma: no cover - package import without scripts/perf on sys.path
    from . import gpu_faults as gf
    from .gpu_tenancy import DEFAULT_NODE, TenancyProbeError, describe_holders, probe_holders


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the hex SHA-256 digest of a file streamed in fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file_optional(path: Path, *, chunk_size: int = 1024 * 1024) -> str | None:
    """Return the hex SHA-256 digest of a file, or None if unreadable."""
    try:
        return sha256_file(path, chunk_size=chunk_size)
    except OSError:
        return None


def library_path(bin_dir: str, inherited: str) -> str:
    """LD_LIBRARY_PATH with bin_dir first and no empty path entries."""
    return os.pathsep.join(part for part in [bin_dir, *inherited.split(os.pathsep)] if part)


def request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    """Send an HTTP JSON request and require a JSON object response."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"expected object response from {path}")
    return result


def wait_for_health(
    base_url: str,
    timeout: float,
    *,
    require_status_ok: bool = False,
    poll_interval: float = 0.2,
    request_timeout: float = 2.0,
) -> bool:
    """Poll /health until ready or deadline expires."""
    deadline = time.monotonic() + timeout
    url = f"{base_url}/health"
    while time.monotonic() < deadline:
        try:
            if require_status_ok:
                if request_json(base_url, "GET", "/health", None, request_timeout).get("status") == "ok":
                    return True
            else:
                with urllib.request.urlopen(url, timeout=request_timeout) as response:
                    if response.status == 200:
                        return True
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(poll_interval)
    return False


def stop_server(
    process: subprocess.Popen[Any],
    *,
    terminate_timeout: float = 10.0,
    kill_timeout: float = 5.0,
) -> None:
    """Terminate a launched llama-server process with bounded SIGKILL escalation."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=terminate_timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=kill_timeout)


def completion_payload(
    prompt: str | list[int],
    id_slot: int,
    *,
    n_predict: int = 8,
    temperature: float = 0,
    seed: int = 123,
    cache_prompt: bool = True,
) -> dict[str, Any]:
    """Build a deterministic llama-server /completion request payload."""
    return {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "id_slot": id_slot,
    }


def require_sole_tenancy(
    node: str = DEFAULT_NODE,
    *,
    on_probe_error: Callable[[TenancyProbeError], Exception],
    on_held: Callable[[list[str]], Exception],
    probe: Callable[..., list[Any]] = probe_holders,
    **probe_options: Any,
) -> None:
    """Fail-closed sole-tenancy gate delegating error construction to caller."""
    try:
        holders = probe(node, **probe_options)
    except TenancyProbeError as exc:
        raise on_probe_error(exc) from exc
    if holders:
        raise on_held(describe_holders(holders))


def check_sole_tenancy(
    render_node: str = DEFAULT_NODE,
    *,
    probe: Callable[..., list[Any]] = probe_holders,
    **probe_options: Any,
) -> None:
    """Fail-closed sole-tenancy gate raising RuntimeError on probe failure or holders."""
    require_sole_tenancy(
        render_node,
        on_probe_error=lambda exc: RuntimeError(f"sole tenancy unproven for {render_node}: {exc}"),
        on_held=lambda holders: RuntimeError(
            f"sole tenancy violated for {render_node}: " + "; ".join(holders)
        ),
        probe=probe,
        **probe_options,
    )


def start_fault_window(log: Path | None = None, *, fault_mod: Any = gf) -> gf.LogSnapshot:
    """Capture a kernel-log baseline snapshot and optional redacted diagnostic file."""
    before = fault_mod.snapshot_kernel_log()
    if log is not None:
        # Keep the evidence filenames without disclosing unrelated kernel messages.
        log.with_suffix(".dmesg-before.txt").write_text(
            json.dumps({
                "backend": before.backend,
                "error": before.error,
                "records": len(before.lines),
            }) + "\n"
        )
    return before


def finish_fault_window(
    before: gf.LogSnapshot | None,
    log: Path | None = None,
    *,
    render_node: str = DEFAULT_NODE,
    pci_bdf: str | None = None,
    fault_mod: Any = gf,
) -> gf.FaultReport:
    """Evaluate kernel GPU faults since `before` and write optional redacted diagnostics."""
    if before is None:  # Preflight failed before a baseline was captured.
        before = fault_mod.LogSnapshot("unavailable", error="no_baseline")
    if pci_bdf is None:
        pci_bdf = fault_mod.render_bdf(render_node)
    report = fault_mod.check_faults_since(before, pci_bdf=pci_bdf)
    if log is not None:
        log.with_suffix(".dmesg-after.txt").write_text(
            json.dumps({
                **report.metadata(),
                "faults": report.saved_faults(),
            }) + "\n"
        )
    return report
