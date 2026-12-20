"""Who holds an Intel GPU, read from the kernel's DRM client list.

Unprivileged `fuser` cannot prove a GPU idle: it cannot read `/proc/<pid>/fd` of a process with
file capabilities (`kwin_wayland` carries `cap_sys_nice=ep`), and a check on the render node
misses holders of the card node. The kernel lists every open DRM file of a device, card and render
nodes alike, in `/sys/kernel/debug/dri/<device>/clients`. It is the same list that makes an xe
`ccs_mode` write fail with EBUSY. Reading it needs root, so this probe runs `sudo -n` and fails
closed when that does not work. It never closes or signals a holder.
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT_NODE = "/dev/dri/renderD128"
DEBUGFS_DRI = "/sys/kernel/debug/dri"
PROBE_TIMEOUT_S = 30
ACTIVITY_INTERVAL_S = 1.0
RENDER_MINOR_BASE = 128
EXIT_GPU_BUSY = 70
EXIT_PROBE_ERROR = 2
# Columns after the command name: tgid dev master a uid magic name id. The command is a task
# name and may contain spaces; the client name must be printable without whitespace.
CLIENT_COLUMNS_AFTER_COMMAND = 8


class TenancyProbeError(RuntimeError):
    """The client list could not be read, so tenancy is unproven."""


@dataclass(frozen=True, slots=True)
class DrmClient:
    """One open DRM file on the device. `active` is None when activity was not sampled."""

    command: str
    tgid: int
    minor: int
    uid: int
    client_id: int
    active: bool | None = None

    def describe(self) -> str:
        node = f"renderD{self.minor}" if self.minor >= RENDER_MINOR_BASE else f"card{self.minor}"
        state = {True: "active", False: "idle", None: "activity not sampled"}[self.active]
        return f"pid {self.tgid} {self.command} on {node} (uid {self.uid}, client {self.client_id}): {state}"


def device_of(node: str, sysfs_root: Path = Path("/sys"),
              stat_node: Callable[[str], os.stat_result] = os.stat) -> tuple[str, list[str]]:
    """PCI address of a DRM node, and the debugfs directory names to try for it.

    The node must be a character device (symlinks are followed); its sysfs entry is found by
    device number, so a regular file named like a DRM node fails closed.
    """
    try:
        info = stat_node(node)
    except OSError as exc:
        raise TenancyProbeError(f"{node} is not a DRM node: {exc}") from exc
    if not stat.S_ISCHR(info.st_mode):
        raise TenancyProbeError(f"{node} is not a DRM node (not a character device)")
    char_dev = sysfs_root / "dev" / "char" / f"{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}"
    entry = char_dev.resolve()
    if entry.parent.name != "drm" or not (entry / "device").exists():
        raise TenancyProbeError(f"{node} is not a DRM node ({char_dev} is not a DRM class device)")
    drm = sysfs_root / "class" / "drm"
    device = (entry / "device").resolve()
    candidates = [device.name]
    for entry in sorted(drm.glob("card[0-9]*")):
        if entry.name[4:].isdigit() and (entry / "device").resolve() == device:
            candidates.append(entry.name[4:])
    return device.name, candidates


def parse_clients(text: str) -> list[DrmClient]:
    lines = text.splitlines()
    if not lines or lines[0].split()[:2] != ["command", "tgid"]:
        raise TenancyProbeError(f"unexpected client list header: {lines[0] if lines else '<empty>'!r}")
    clients = []
    for line in lines[1:]:
        fields = line.split()
        if not fields:
            continue
        if len(fields) <= CLIENT_COLUMNS_AFTER_COMMAND:
            raise TenancyProbeError(f"unparsed client line: {line!r}")
        tgid, dev, _master, _auth, uid, _magic, _name, client_id = fields[-CLIENT_COLUMNS_AFTER_COMMAND:]
        try:
            clients.append(DrmClient(" ".join(fields[:-CLIENT_COLUMNS_AFTER_COMMAND]),
                                     int(tgid), int(dev), int(uid), int(client_id)))
        except ValueError as exc:
            raise TenancyProbeError(f"unparsed client line: {line!r}") from exc
    return clients


def read_clients(candidates: list[str], runner: Callable[..., subprocess.CompletedProcess],
                 timeout: float) -> list[DrmClient]:
    errors = []
    for name in candidates:
        command = ["sudo", "-n", "cat", f"{DEBUGFS_DRI}/{name}/clients"]
        try:
            proc = runner(command, check=False, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{' '.join(command)}: {exc}")
            continue
        if proc.returncode == 0:
            return parse_clients(proc.stdout)
        detail = (proc.stderr or "").strip() or f"exit {proc.returncode}"
        errors.append(f"{' '.join(command)}: {detail}")
    raise TenancyProbeError("cannot read the DRM client list: " + "; ".join(errors))


def parse_fdinfo_cycles(text: str, pdev: str) -> dict[tuple[int, int], int]:
    """Sum drm-cycles-* per (pid, client id) from `grep -r -H ^drm- /proc/<pid>/fdinfo` output."""
    files: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        path, sep, rest = line.partition(":")
        key, sep2, value = rest.partition(":")
        if sep and sep2:
            files.setdefault(path, {})[key.strip()] = value.strip()
    cycles: dict[tuple[int, int], int] = {}
    for path, keys in files.items():
        parts = path.split("/")
        if len(parts) < 3 or not parts[2].isdigit() or keys.get("drm-pdev") != pdev:
            continue
        counters = [v for k, v in keys.items() if k.startswith("drm-cycles-")]
        if not counters:
            continue  # no cycle counters: activity stays unknown rather than reading as idle
        try:
            client = (int(parts[2]), int(keys["drm-client-id"]))
            total = sum(int(v) for v in counters)
        except (KeyError, ValueError):
            continue
        cycles[client] = max(cycles.get(client, 0), total)
    return cycles


def sample_cycles(pids: list[int], pdev: str, runner: Callable[..., subprocess.CompletedProcess],
                  timeout: float) -> dict[tuple[int, int], int] | None:
    if not pids:
        return {}  # grep -r with no path would search the working directory, as root
    # grep -r reads the fdinfo directories as root without a shell; exit 2 only means a holder
    # exited between the client list and this read. Unreadable output leaves activity unknown.
    command = ["sudo", "-n", "grep", "-r", "-s", "-H", "^drm-", *(f"/proc/{pid}/fdinfo" for pid in pids)]
    try:
        proc = runner(command, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode not in (0, 1, 2):
        return None
    # grep's exit 1 covers both "no match" and a refused sudo; with no counters either way,
    # activity is unknown.
    return parse_fdinfo_cycles(proc.stdout, pdev) or None


def probe_holders(node: str = DEFAULT_NODE, *, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                  sleep: Callable[[float], None] = time.sleep, sysfs_root: Path = Path("/sys"),
                  stat_node: Callable[[str], os.stat_result] = os.stat,
                  timeout: float = PROBE_TIMEOUT_S, sample_activity: bool = True,
                  activity_interval_s: float = ACTIVITY_INTERVAL_S) -> list[DrmClient]:
    """Every DRM client of the device behind `node`; empty only when the kernel lists none.

    With holders present and `sample_activity`, fdinfo is read twice `activity_interval_s` apart:
    a holder whose drm-cycles did not grow is idle (for example an idle desktop), otherwise active.
    Activity is informational; a holder is a holder either way.
    """
    pdev, candidates = device_of(node, sysfs_root, stat_node)
    clients = read_clients(candidates, runner, timeout)
    if not clients or not sample_activity:
        return clients
    pids = sorted({client.tgid for client in clients})
    first = sample_cycles(pids, pdev, runner, timeout)
    if first is None:
        return clients  # activity cannot be decided; skip the second sample and its wait
    sleep(activity_interval_s)
    second = sample_cycles(pids, pdev, runner, timeout)
    result = []
    for client in clients:
        key = (client.tgid, client.client_id)
        before = first.get(key) if first is not None else None
        after = second.get(key) if second is not None else None
        result.append(replace(client, active=None if before is None or after is None else after > before))
    return result


def describe_holders(clients: list[DrmClient]) -> list[str]:
    return [client.describe() for client in clients]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed DRM client-list sole-tenancy probe (exit 0 idle, 70 held, 2 probe error)."
    )
    parser.add_argument("--node", default=DEFAULT_NODE, help="DRM device node (default: /dev/dri/renderD128)")
    parser.add_argument("--timeout", type=float, default=PROBE_TIMEOUT_S, help="Per-command timeout in seconds")
    parser.add_argument("--no-sample-activity", action="store_true", help="Skip 1 s fdinfo activity sampling")
    args = parser.parse_args(argv)
    try:
        holders = probe_holders(args.node, timeout=args.timeout, sample_activity=not args.no_sample_activity)
    except TenancyProbeError as exc:
        print(f"Sole tenancy unproven: {exc}", file=sys.stderr)
        return EXIT_PROBE_ERROR
    if holders:
        for line in describe_holders(holders):
            print(line)
        return EXIT_GPU_BUSY
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
