"""Offline kernel log tests. No device, kernel log access or sudo required."""

from __future__ import annotations

import errno
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf"))
import gpu_faults as gf

GPU = "0000:03:00.0"
RESET = f"xe {GPU}: Engine reset: engine_class=ccs"
CTX = "unrelated record"
BOOT = "a" * 32


def done(text="", err="", rc=0):
    return subprocess.CompletedProcess([], rc, text, err)


def journal(seq, message=CTX, cursor=None, *, numbered=True):
    obj = {"_BOOT_ID": BOOT, "__CURSOR": cursor or f"cursor-{seq}",
           "__MONOTONIC_TIMESTAMP": str(seq * 100), "MESSAGE": message}
    if numbered:
        obj.update(__SEQNUM_ID="test", __SEQNUM=str(seq))
    return json.dumps(obj) + "\n"


def snapshot(*results, before=None, reader=None, boot_id=BOOT, **opts):
    runner = mock.Mock(side_effect=results)
    snap = gf.snapshot_kernel_log(before=before, boot_id=boot_id, runner=runner,
                                  kmsg_reader=reader or mock.Mock(side_effect=PermissionError()), **opts)
    return snap, runner


def kmsg(*items):
    def read():
        for seq, msg in items:
            yield f"6,{seq},{seq * 100},-,extra;{msg}\n DEVICE=+pci:{GPU}\n".encode()
    return snapshot(reader=read)[0]


class FaultTests(unittest.TestCase):
    def test_signatures_and_pci_scope(self):
        for msg in ("xe: SIGID=9", "xe: Engine memory CAT error [18]: class=ccs",
                    "xe Schedule disable failed to respond", "xe: Device declared wedged!",
                    "Asynchronous wait on fence i915-foo timed out", "xe: DEREGISTER_DONE: Unexpected engine state",
                    "xe: GuC submission enabled, engine reset", "xe: reset queued from ccs_mode_store, hung",
                    "xe: reset started", "xe: reset done", RESET):
            self.assertTrue(gf.is_gpu_fault(msg, pci_bdf=GPU), msg)
        for msg in ("i915 0000:00:02.0: GPU HANG", "usb: device lost", "xe: changed mode",
                    "xe: Using GuC firmware from i915/dg2_guc_70.bin version 70.83.0",
                    "xe: GuC submission enabled", "xe: GuC communication enabled",
                    "xe: Finished loading DMC firmware", "xe: reset queued from ccs_mode_store",
                    "Xe device coredump has been deleted.", "xe: wedged_mode: setting mode",
                    "xe: GPU reset disabled"):
            self.assertFalse(gf.is_gpu_fault(msg, pci_bdf=GPU), msg)
        self.assertTrue(gf.is_gpu_fault("i915 0000:00:02.0: GPU HANG"))
        self.assertTrue(gf.is_gpu_fault("xe: GuC submission enabled", ignore_benign=False))

    def test_i915_guc_boot_messages_leave_failures_visible(self):
        lines = tuple(f"i915 {GPU}: [drm] GT0: {msg}" for msg in (
            "GuC firmware i915/dg2_guc_70.bin version 70.5.1",
            "GUC: submission enabled", "GUC: SLPC enabled", "GUC: RC enabled",
        ))
        self.assertTrue(gf.scan_boot_faults(gf.LogSnapshot("dmesg", lines)).is_clean)
        for line in lines:
            self.assertTrue(gf.is_gpu_fault(line + ", engine reset"), line)
        self.assertTrue(gf.is_gpu_fault("i915: GuC firmware i915/dg2_guc_70.bin version mismatch"))
        self.assertTrue(gf.is_gpu_fault("i915: GUC: submission failed"))

    def test_text_overlap_before_matching(self):
        before = gf.LogSnapshot("dmesg", (RESET, CTX))
        self.assertEqual(gf.kmsg_lines_since(before.lines, [CTX, RESET]), [RESET])
        self.assertEqual(gf.kmsg_lines_since([CTX], (CTX, RESET)), [RESET])
        for lines, want in [((RESET, CTX), []), ((CTX, RESET), [RESET]), ((CTX, RESET, RESET), [RESET, RESET]),
                            ((RESET,), None), ((), None)]:
            report = gf.check_faults_since(before, gf.LogSnapshot("dmesg", lines))
            self.assertEqual(report.legacy_faults(), want)
            self.assertEqual(report.is_clean, want == [])
        self.assertEqual(gf.check_faults_since(gf.LogSnapshot("dmesg")).reason, "empty_baseline")
        self.assertEqual(gf.check_faults_since(before, gf.LogSnapshot("kmsg", (CTX,))).reason, "source_mismatch")
        self.assertEqual(gf.check_faults_since(before, gf.LogSnapshot("dmesg", (CTX,), boot_id="b")).reason,
                         "boot_changed")

    def test_kmsg_sequences_disambiguate_identical_messages(self):
        before = kmsg((10, RESET), (11, CTX))
        self.assertEqual(before.monotonic_us, (1000, 1100))
        self.assertEqual(gf.check_faults_since(before, kmsg((11, CTX), (12, RESET))).faults, (RESET,))
        self.assertEqual(gf.check_faults_since(kmsg((10, RESET)), kmsg((11, RESET))).faults, (RESET,))
        self.assertTrue(gf.check_faults_since(before, before).is_clean)
        for after in [kmsg((14, RESET)), kmsg((11, CTX), (14, RESET))]:
            report = gf.check_faults_since(before, after)
            self.assertEqual(report.reason, "kmsg_overrun")
            self.assertEqual(report.lost_records, 2)
            self.assertEqual(report.faults, (RESET,))
            self.assertIsNone(report.legacy_faults())

    def test_partial_kmsg_read_keeps_the_capture_error(self):
        # A short read before the anchor cannot establish an overrun.
        after, _ = snapshot(reader=lambda: [b"6,10,1000,-;context\n", b"malformed"])
        report = gf.check_faults_since(kmsg((11, CTX)), after)
        self.assertEqual(report.status, gf.FaultStatus.UNKNOWN)
        self.assertEqual(report.reason, "malformed_kmsg")

    def test_kmsg_unusable(self):
        for reader, error in [(mock.Mock(side_effect=BrokenPipeError(errno.EPIPE, "overrun")), "kmsg_overrun"),
                              (lambda: [b"invalid record"], "malformed_kmsg")]:
            snap, runner = snapshot(reader=reader)
            self.assertEqual(snap.error, error)
            self.assertFalse(gf.scan_boot_faults(snap).is_clean)
            runner.assert_not_called()

    def test_non_utf8_kmsg_keeps_sequence_and_fault(self):
        after, _ = snapshot(reader=lambda: [b"6,11,1100,-;xe reset \xff\n"])
        report = gf.check_faults_since(kmsg((10, CTX)), after)
        self.assertEqual(report.legacy_faults(), [r"xe reset \xff"])

    def test_nonblocking_reader_closes_on_error(self):
        with mock.patch.object(gf.os, "open", return_value=123), \
             mock.patch.object(gf.os, "read", side_effect=BrokenPipeError(errno.EPIPE, "overrun")), \
             mock.patch.object(gf.os, "close") as close:
            snap, _ = snapshot(reader=gf.read_dev_kmsg)
            self.assertEqual(snap.error, "kmsg_overrun")
            close.assert_called_once_with(123)

    def test_dmesg_pins_source_and_format(self):
        raw = "[   1.003] context\n"
        denied = done(err="denied", rc=1)
        before, runner = snapshot(denied, denied, done(raw))
        self.assertEqual(before.command, ("sudo", "-n", "dmesg", "--time-format=raw"))
        self.assertEqual(runner.call_count, 3)
        blocked, runner = snapshot(before=before, allow_sudo=False)
        runner.assert_not_called()
        self.assertEqual(blocked.error, "source_not_permitted")
        after, runner = snapshot(done(raw + "[   1.004] " + RESET), before=before)
        self.assertEqual(runner.call_args.args[0], before.command)
        self.assertEqual(gf.check_faults_since(before, after).status, gf.FaultStatus.FAULT)
        for failure in [denied, done(), subprocess.TimeoutExpired("dmesg", 1), done(raw + "malformed")]:
            after, runner = snapshot(failure, before=before)
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(gf.check_faults_since(before, after).status, gf.FaultStatus.UNKNOWN)

    def test_boot_inventory_prefers_retained_journal_and_preserves_partial_evidence(self):
        # Early firmware records can disappear from the ring before the inventory runs.
        snap, runner = snapshot(done(journal(1, RESET)), boot_scan=True)
        self.assertEqual(runner.call_args.args[0][0], "journalctl")
        self.assertNotIn("-n", runner.call_args.args[0])
        self.assertEqual(gf.scan_boot_faults(snap).faults, (RESET,))
        for failure in [done(err="permission denied"), done("-- No entries --\n")]:
            snap, _ = snapshot(failure, done("[ 1.23] ok"), boot_scan=True)
            self.assertEqual(snap.backend, "dmesg")
        partial = gf.check_faults_since(snap, gf.LogSnapshot("dmesg", (RESET,) * 30,
                                                           command=snap.command, boot_id=BOOT))
        self.assertEqual(partial.status, gf.FaultStatus.UNKNOWN)
        self.assertIsNone(partial.saved_faults())
        self.assertEqual(partial.metadata()["kernel_gpu_fault_observed_count"], 30)
        self.assertEqual(len(partial.metadata()["kernel_gpu_fault_observed_lines"]), gf.MAX_FAULT_LINES)

    def test_journal_fallback_and_inclusive_cursor(self):
        for numbered in (True, False):
            anchor = journal(5, numbered=numbered)
            before, runner = snapshot(PermissionError(), PermissionError(), FileNotFoundError(), FileNotFoundError(),
                                      done(anchor))
            self.assertEqual(before.backend, "journalctl")
            # Old boot history must not consume the measurement's capture budget.
            self.assertEqual(runner.call_args.args[0][-2:], ("-n", "1"))
            blocked, runner = snapshot(before=before, allow_journalctl=False)
            runner.assert_not_called()
            self.assertEqual(blocked.error, "source_not_permitted")
            for delta, expected in [("", []), (journal(6, RESET), [RESET])]:
                # A different cursor string may point at the same record.
                text = journal(5, cursor="alias", numbered=numbered) + delta
                after, runner = snapshot(done(text), before=before)
                self.assertIn("--cursor=cursor-5", runner.call_args.args[0])
                self.assertNotIn("-n", runner.call_args.args[0])
                self.assertEqual(gf.check_faults_since(before, after).legacy_faults(), expected)
            evicted, _ = snapshot(done(journal(7)), before=before)
            self.assertEqual(gf.check_faults_since(before, evicted).reason, "journal_cursor_evicted")

    def test_empty_journal_message_is_a_valid_anchor(self):
        anchor = journal(1, "", numbered=False)
        before, _ = snapshot(PermissionError(), PermissionError(), done(anchor), allow_sudo=False)
        self.assertIsNone(before.error)
        after, _ = snapshot(done(anchor + journal(2, RESET)), before=before)
        self.assertEqual(gf.check_faults_since(before, after).legacy_faults(), [RESET])

    def test_explicit_boot_uuid_matches_the_journal(self):
        uuid = "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA\n"
        before, _ = snapshot(done(journal(1)), boot_id=uuid, boot_scan=True)
        self.assertEqual(before.boot_id, BOOT)
        after, _ = snapshot(done(journal(1)), before=before)
        self.assertTrue(gf.check_faults_since(before, after).is_clean)

    def test_zero_exit_does_not_prove_access(self):
        for result in [PermissionError(), done("-- No entries --"), done(), done(err="No journal files were found."),
                       done(journal(4), "Hint: You are currently not seeing messages from other users")]:
            baseline, _ = snapshot(PermissionError(), PermissionError(), result, allow_sudo=False)
            self.assertIsNotNone(baseline.error)
            self.assertEqual(gf.scan_boot_faults(baseline).status, gf.FaultStatus.UNKNOWN)
            self.assertIsNone(gf.check_faults_since(baseline).saved_faults())

    def test_journal_field_encodings_and_incomplete_evidence(self):
        for message in (list(RESET.encode()), list(RESET.encode() + b"\xff"), [CTX, RESET]):
            snap, _ = snapshot(PermissionError(), PermissionError(), done(journal(1, message)), allow_sudo=False)
            self.assertEqual(gf.scan_boot_faults(snap).status, gf.FaultStatus.FAULT)
        for bad in [journal(2, None), journal(2, [256]), "bad json", journal(2).replace(BOOT, "b" * 32)]:
            snap, _ = snapshot(PermissionError(), PermissionError(), done(journal(1, RESET) + bad), allow_sudo=False)
            report = gf.scan_boot_faults(snap)
            self.assertEqual(report.status, gf.FaultStatus.UNKNOWN)
            self.assertEqual(report.faults, (RESET,))

    def test_non_utf8_command_output_preserves_distinct_records(self):
        source = r"import os; os.write(1, b'[1.0] xe reset \xff\n[1.0] xe reset \xfe\n'); os.write(2, b'\xff')"
        result = gf._run([sys.executable, "-c", source], timeout=5)
        first, second = result.stdout.splitlines()
        self.assertTrue(gf.is_gpu_fault(first))
        # Lossy replacement can manufacture a timestamped overlap.
        self.assertIsNone(gf.kmsg_lines_since([first], [second]))
        self.assertTrue(result.stderr)

    def test_resource_limits(self):
        with mock.patch.object(gf, "MAX_LOG_BYTES", 32):
            with self.assertRaises(OSError):
                gf._run([sys.executable, "-c", "print('x'*100)"], timeout=5)
            self.assertEqual(kmsg((1, RESET)).error, "kmsg_capture_limit")
        with self.assertRaises(subprocess.TimeoutExpired):
            gf._run([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.05)

    def test_advisory_dump_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device = root / GPU
            device.mkdir()
            card = root / "card1"
            card.mkdir()
            (card / "device").symlink_to(device)
            def present():
                return gf.probe_devcoredump(GPU, sysfs_root=root)
            self.assertFalse(present())
            dump = device / "devcoredump" / "data"
            dump.parent.mkdir()
            dump.write_bytes(b"dump")
            self.assertTrue(present())
            self.assertEqual(dump.read_bytes(), b"dump")
            dump.unlink()
            error = card / "error"
            error.write_text("No error state collected\n")
            self.assertFalse(present())
            error.write_text("captured state")
            self.assertTrue(present())
            with mock.patch.object(Path, "open", side_effect=PermissionError()):
                self.assertIsNone(present())
            with mock.patch.object(gf, "probe_devcoredump", return_value=True):
                report = gf.scan_boot_faults(gf.LogSnapshot("dmesg", (CTX,)), pci_bdf=GPU)
                self.assertTrue(report.is_clean)
                self.assertTrue(report.devcoredump_present)


if __name__ == "__main__":
    unittest.main()
