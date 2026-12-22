"""Read-only Intel GPU kernel fault checks for benchmark windows.

CLEAN describes the records observed, and cannot rule out silent xe LR-mode
stalls. Keep timeouts on the workloads themselves. Never persist the raw log.
"""

from __future__ import annotations

import errno
import json
import os
import re
import selectors
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from gpu_tenancy import TenancyProbeError, device_of

MAX_FAULT_LINES = 20
MAX_LOG_BYTES = 32 * 1024 * 1024
MAX_RECORDS = 200_000
READ_BYTES = 64 * 1024
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
BDF_RE = re.compile(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b", re.IGNORECASE)
GPU_DRIVER_RE = re.compile(r"\b(?:i915|xe)\b", re.IGNORECASE)
GPU_FAULT_TERM_RE = re.compile(
    r"reset|\bhang|hung|timed?[ _-]?out|GuC|wedged|banned|CAT[ _]error|"
    r"\b(?:page.?)?fault|device.?lost|\bSIGID=|Schedule disable failed to respond|"
    r"DEREGISTER_DONE:\s*Unexpected engine state", re.IGNORECASE)
# Remove only the benign phrase, so another event on the same line still counts.
_BENIGN = re.compile(
    r"Using GuC firmware from(?:\s+\S+\.bin)?|GuC firmware\s+\S+\.bin\s+version\s+\d+(?:\.\d+)*\b|"
    r"GuC:?\s+(?:submission|communication|SLPC|RC) enabled\b|"
    r"reset queued from ccs_mode_store|wedged_mode:\s*setting mode|GPU reset disabled", re.IGNORECASE)


class FaultStatus(str, Enum):
    CLEAN = "clean"
    FAULT = "fault"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class _Anchor:
    cursor: str
    seq: tuple[str, str] | None
    monotonic_us: int
    message: str


@dataclass(frozen=True)
class LogSnapshot:
    backend: str
    lines: tuple[str, ...] = ()
    error: str | None = None
    boot_id: str | None = None
    command: tuple[str, ...] = ()
    sequences: tuple[int, ...] = ()
    monotonic_us: tuple[int, ...] = ()
    first: _Anchor | None = None
    last: _Anchor | None = None
    lost_records: int = 0


@dataclass(frozen=True)
class FaultReport:
    status: FaultStatus
    faults: tuple[str, ...] = ()
    backend: str = "unavailable"
    reason: str | None = None
    new_line_count: int | None = None
    lost_records: int = 0
    devcoredump_present: bool | None = None
    notes: tuple[str, ...] = ()

    @property
    def is_clean(self) -> bool:
        return self.status is FaultStatus.CLEAN

    def legacy_faults(self) -> list[str] | None:
        return None if self.status is FaultStatus.UNKNOWN else list(self.faults)

    def saved_faults(self) -> list[str] | None:
        return None if self.status is FaultStatus.UNKNOWN else list(self.faults[:MAX_FAULT_LINES])

    def metadata(self) -> dict:
        fields = {
            "kernel_gpu_fault_status": self.status.value,
            "kernel_gpu_fault_backend": self.backend,
            "kernel_gpu_fault_reason": self.reason,
            "kernel_gpu_fault_notes": list(self.notes),
            "kernel_gpu_fault_lost_records": self.lost_records,
            "kernel_gpu_fault_observed_count": len(self.faults) if not self.reason or self.faults else None,
            "kernel_gpu_devcoredump_present": self.devcoredump_present,
        }
        if self.status is FaultStatus.UNKNOWN and self.faults:
            fields["kernel_gpu_fault_observed_lines"] = list(self.faults[:MAX_FAULT_LINES])
        return fields


def render_bdf(node: str) -> str | None:
    """Without a verified PCI address keep all Intel driver records in scope."""
    try:
        address, _ = device_of(node)
    except TenancyProbeError:
        return None
    return address if BDF_RE.fullmatch(address) else None


def is_gpu_fault(line: str, *, pci_bdf: str | None = None, ignore_benign: bool = True) -> bool:
    if not GPU_DRIVER_RE.search(line):
        return False
    if pci_bdf:
        addresses = BDF_RE.findall(line.lower())
        if addresses and pci_bdf.lower() not in addresses:
            return False
    return bool(GPU_FAULT_TERM_RE.search(_BENIGN.sub("", line) if ignore_benign else line))


def extract_gpu_faults(lines: Iterable[str], *, pci_bdf: str | None = None,
                       ignore_benign: bool = True) -> list[str]:
    return [line for line in lines if is_gpu_fault(line, pci_bdf=pci_bdf, ignore_benign=ignore_benign)]


def kmsg_lines_since(before: Sequence[str], after: Sequence[str]) -> list[str] | None:
    """Anchor on the longest surviving suffix of the unfiltered, timestamped log."""
    before, after = tuple(before), tuple(after)
    if not before or not after:
        return None
    for start in range(max(0, len(before) - len(after)), len(before)):
        if before[start] == after[0] and before[start:] == after[:len(before) - start]:
            return list(after[len(before) - start:])
    return None


def probe_devcoredump(pci_bdf: str, *, sysfs_root: Path = Path("/sys/class/drm")) -> bool | None:
    """Inspect dump presence only. Never consume the xe data file or clear either driver."""
    try:
        for card in sysfs_root.glob("card[0-9]*"):
            device = card / "device"
            if not card.name[4:].isdigit() or device.resolve().name.lower() != pci_bdf.lower():
                continue
            try:
                (device / "devcoredump" / "data").stat()
                return True
            except FileNotFoundError:
                pass
            try:
                with (card / "error").open("rb") as stream:
                    prefix = stream.read(64).strip()
                return bool(prefix) and prefix != b"No error state collected"
            except FileNotFoundError:
                return False
    except OSError:
        return None
    return None


def _run(cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess:
    """Bound both pipes during capture, including a verbose or stuck journalctl."""
    deadline = time.monotonic() + timeout
    out, err = bytearray(), bytearray()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "LC_ALL": "C"}) as proc, selectors.DefaultSelector() as sel:
        try:
            sel.register(proc.stdout, selectors.EVENT_READ, out)
            sel.register(proc.stderr, selectors.EVENT_READ, err)
            while sel.get_map():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                for key, _ in sel.select(left):
                    chunk = os.read(key.fd, READ_BYTES)
                    if not chunk:
                        sel.unregister(key.fd)
                    key.data.extend(chunk)
                    if len(out) + len(err) > MAX_LOG_BYTES:
                        raise OSError(errno.EFBIG, "kernel log too large")
            rc = proc.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                proc.kill()
    # Keep different invalid bytes distinguishable when matching timestamped records.
    return subprocess.CompletedProcess(cmd, rc, out.decode(errors="backslashreplace"), err.decode(errors="backslashreplace"))


def read_dev_kmsg() -> Iterable[bytes]:
    fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
    try:
        while True:
            try:
                record = os.read(fd, READ_BYTES)
            except BlockingIOError:
                return
            if not record:
                return
            yield record
    finally:
        os.close(fd)


def _kmsg(reader: Callable, timeout: float) -> LogSnapshot:
    lines, seqs, stamps = [], [], []
    deadline = time.monotonic() + timeout
    size = lost = 0
    error = None
    try:
        for record in reader():
            size += len(record)
            if size > MAX_LOG_BYTES or len(lines) >= MAX_RECORDS or time.monotonic() >= deadline:
                error = "kmsg_capture_limit"
                break
            header, message = record.split(b";", 1)
            priority, sequence, stamp, flags, *_ = header.split(b",")
            if not (priority.isdigit() and sequence.isdigit() and stamp.isdigit() and flags):
                error = "malformed_kmsg"
                break
            seq = int(sequence)
            if seqs and seq != seqs[-1] + 1:
                error = "kmsg_overrun"
                lost += max(0, seq - seqs[-1] - 1)
            lines.append(message.partition(b"\n")[0].decode(errors="backslashreplace"))
            seqs.append(seq)
            stamps.append(int(stamp))
    except OSError as exc:
        if exc.errno == errno.EPIPE:
            error = "kmsg_overrun"
        elif lines:
            error = "kmsg_read_failed"
        else:
            raise
    except ValueError:
        error = "malformed_kmsg"
    return LogSnapshot("kmsg", tuple(lines), error, sequences=tuple(seqs),
                       monotonic_us=tuple(stamps), lost_records=lost)


def _message(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        if all(type(b) is int for b in value):
            return bytes(value).decode(errors="backslashreplace")
        if all(isinstance(s, str) for s in value):
            return "\n".join(value)
    raise ValueError("unreadable journal message")


_JOURNAL = ("journalctl", "-k", "-b", "-o", "json", "--all", "--no-pager",
            "--output-fields=MESSAGE,_BOOT_ID,__SEQNUM_ID,__SEQNUM")


def _journal(text: str, boot_id: str) -> LogSnapshot:
    lines = []
    first = last = None
    error = None
    if text.count("\n") > MAX_RECORDS:
        return LogSnapshot("journalctl", error="journal_capture_limit")
    for raw in text.split("\n"):
        if not raw.strip():
            continue
        if len(lines) >= MAX_RECORDS:
            error = "journal_capture_limit"
            break
        try:
            item = json.loads(raw)
            if not isinstance(item, dict) or item.get("_BOOT_ID") != boot_id:
                raise ValueError
            message = _message(item["MESSAGE"])
            cursor = item["__CURSOR"]
            if not isinstance(cursor, str) or not cursor or "\0" in cursor:
                raise ValueError
            mono = item["__MONOTONIC_TIMESTAMP"]
            if not str(mono).isdigit():
                raise ValueError
            seq = None
            if "__SEQNUM_ID" in item and "__SEQNUM" in item:
                seq = (item["__SEQNUM_ID"], str(item["__SEQNUM"]))
                if not isinstance(seq[0], str) or not seq[0] or not seq[1].isdigit():
                    raise ValueError
            last = _Anchor(cursor, seq, int(mono), message)
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            error = "malformed_journal_record"
            continue
        first = first or last
        lines.append(message)
    return LogSnapshot("journalctl", tuple(lines), error, first=first, last=last)


def snapshot_kernel_log(*, before: LogSnapshot | None = None, runner: Callable = _run,
                        kmsg_reader: Callable = read_dev_kmsg, allow_sudo: bool = True,
                        allow_journalctl: bool = True, timeout: float = 30,
                        boot_id: str | None = None, boot_scan: bool = False) -> LogSnapshot:
    """Pick a readable baseline, then pin both its source and format for the endpoint."""
    if before is not None and before.error:
        return before
    try:
        boot = (BOOT_ID.read_text() if boot_id is None else boot_id).strip().replace("-", "").lower()
    except OSError:
        return LogSnapshot("unavailable", error="boot_id_unreadable")
    if not boot:
        return LogSnapshot("unavailable", error="boot_id_unreadable")
    if before is not None and before.boot_id != boot:
        return LogSnapshot(before.backend, error="boot_changed", boot_id=boot)

    sources = [("kmsg", ())]
    for prefix in ((), ("sudo", "-n")) if allow_sudo else ((),):
        for flags in (("--time-format=raw",), ()):
            sources.append(("dmesg", (*prefix, "dmesg", *flags)))
    if allow_journalctl:
        # Only a boot inventory needs early firmware messages already evicted from dmesg.
        sources.insert(0 if boot_scan else len(sources), ("journalctl", _JOURNAL))
    if before is not None:
        if (before.backend, before.command) not in sources:
            return LogSnapshot(before.backend, error="source_not_permitted", boot_id=boot)
        sources = [(before.backend, before.command)]
    failures = []
    for backend, command in sources:
        try:
            if backend == "kmsg":
                snap = _kmsg(kmsg_reader, timeout)
            else:
                cmd = command
                if backend == "journalctl" and before is not None:
                    if not before.last:
                        return LogSnapshot(backend, error="missing_journal_anchor")
                    cmd = (*cmd, "--cursor=" + before.last.cursor)
                elif backend == "journalctl" and not boot_scan:
                    cmd = (*cmd, "-n", "1")
                result = runner(cmd, timeout=timeout)
                # journalctl may exit successfully with only a restricted-access warning.
                if result.returncode or result.stderr.strip() or result.stdout.strip() == "-- No entries --":
                    failures.append(backend + "_unreadable")
                    continue
                if backend == "journalctl":
                    snap = _journal(result.stdout, boot)
                else:
                    if result.stdout.count("\n") > MAX_RECORDS:
                        return LogSnapshot(backend, error="dmesg_capture_limit")
                    lines = tuple(result.stdout.rstrip("\n").split("\n")) if result.stdout else ()
                    # util-linux indents continuation lines of multiline records.
                    malformed = any(not (re.match(r"^\[\s*\d+\.\d+\]", line) or
                                         (i and line.startswith(" "))) for i, line in enumerate(lines))
                    snap = LogSnapshot(backend, lines, "malformed_dmesg" if malformed else None)
        except UnicodeError:
            return LogSnapshot(backend, error="invalid_log_encoding")
        except (OSError, subprocess.TimeoutExpired) as exc:
            if isinstance(exc, OSError) and exc.errno == errno.EFBIG:
                return LogSnapshot(backend, error="capture_limit")
            failures.append(backend + "_" + type(exc).__name__)
            continue
        if snap.error or snap.lines:
            return replace(snap, boot_id=boot, command=command)
        failures.append(backend + "_empty")
    return LogSnapshot(before.backend if before else "unavailable", error="unreadable_log: " +
                       ", ".join(dict.fromkeys(failures)), boot_id=boot)


def _report(snap: LogSnapshot, lines: Sequence[str], pci_bdf: str | None, reason: str | None,
            lost: int = 0, *, boot: bool = False) -> FaultReport:
    faults = tuple(extract_gpu_faults(lines, pci_bdf=pci_bdf))
    status = FaultStatus.FAULT if faults else FaultStatus.CLEAN
    notes = ["A clean log cannot rule out a silent xe LR-mode stall."]
    if boot:
        notes.append("Only retained records from the current boot are covered.")
    if snap.backend == "journalctl":
        notes.append("Journal ingestion may lag behind kernel events.")
    dump = probe_devcoredump(pci_bdf) if pci_bdf else None
    if dump:
        notes.append("A driver error dump exists and may predate this run.")
    return FaultReport(FaultStatus.UNKNOWN if reason else status, faults, snap.backend,
                       reason, None if reason else len(lines), lost, dump, tuple(notes))


def scan_boot_faults(snapshot: LogSnapshot | None = None, *, pci_bdf: str | None = None,
                     **options) -> FaultReport:
    snap = snapshot or snapshot_kernel_log(boot_scan=True, **options)
    reason = snap.error or (None if snap.lines else "empty_baseline")
    return _report(snap, snap.lines, pci_bdf, reason, snap.lost_records, boot=True)


def check_faults_since(before: LogSnapshot, after: LogSnapshot | None = None, *,
                       pci_bdf: str | None = None, **options) -> FaultReport:
    """Never infer success from missing evidence, including a lost window anchor."""
    if before.error or not before.lines:
        return _report(before, (), pci_bdf, before.error or "empty_baseline", before.lost_records)
    if after is None:
        after = snapshot_kernel_log(before=before, **options)
    reason = after.error
    lost = after.lost_records
    gained = ()
    if before.backend != after.backend or before.command != after.command:
        reason = reason or "source_mismatch"
    elif before.boot_id != after.boot_id:
        reason = reason or "boot_changed"
    elif not after.lines:
        reason = reason or "empty_endpoint"
    elif before.backend == "kmsg":
        if len(before.sequences) != len(before.lines) or len(after.sequences) != len(after.lines):
            reason = reason or "missing_kmsg_sequence"
        else:
            anchor = before.sequences[-1]
            lost += max(0, after.sequences[0] - anchor - 1)
            if lost or after.sequences[-1] < anchor:
                reason = reason or "kmsg_overrun"
            gained = tuple(line for seq, line in zip(after.sequences, after.lines) if seq > anchor)
    elif before.backend == "journalctl":
        # An evicted cursor can seek to a nearby entry. Check the inclusive anchor.
        a, b = before.last, after.first
        if a and b and (a.seq == b.seq if a.seq and b.seq else
                        (a.monotonic_us, a.message) == (b.monotonic_us, b.message)):
            gained = after.lines[1:]
        else:
            reason = reason or "journal_cursor_evicted"
            gained = after.lines
    elif before.backend == "dmesg":
        delta = kmsg_lines_since(before.lines, after.lines)
        if delta is None:
            reason = reason or "buffer_wrapped_or_cleared"
            gained = after.lines
        else:
            gained = delta
    else:
        reason = reason or "unreadable_log"
    return _report(after, gained, pci_bdf, reason, lost)
