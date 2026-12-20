#!/usr/bin/env python3
"""Offline tests for scripts/perf/gpu_tenancy.py (no GPU, no sudo)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODULE_PATH = Path(__file__).with_name("perf") / "gpu_tenancy.py"
# Reuse a copy a harness already imported: a second copy would carry its own TenancyProbeError,
# which that harness does not catch.
TENANCY = sys.modules.get("gpu_tenancy")
if TENANCY is None:
    SPEC = importlib.util.spec_from_file_location("gpu_tenancy", MODULE_PATH)
    if SPEC is None or SPEC.loader is None:
        raise RuntimeError(f"cannot load {MODULE_PATH}")
    TENANCY = importlib.util.module_from_spec(SPEC)
    sys.modules[SPEC.name] = TENANCY
    SPEC.loader.exec_module(TENANCY)

HEADER = ("             command  tgid dev master a   uid      magic"
          "                                                             name                   id\n")
PDEV = "0000:03:00.0"


def client_line(command: str, tgid: int, dev: int, client_id: int, uid: int = 1000) -> str:
    return f"{command:>20} {tgid:5} {dev:3}   n    n {uid:5}          0 {'<unset>':>64} {client_id:20}\n"


def fdinfo(pid: int, fd: int, client_id: int, cycles: dict[str, int], pdev: str = PDEV) -> str:
    path = f"/proc/{pid}/fdinfo/{fd}"
    lines = [f"{path}:drm-driver:\txe", f"{path}:drm-client-id:\t{client_id}", f"{path}:drm-pdev:\t{pdev}"]
    for engine, value in cycles.items():
        lines += [f"{path}:drm-cycles-{engine}:\t{value}", f"{path}:drm-total-cycles-{engine}:\t999999"]
    return "\n".join(lines) + "\n"


class FakeRunner:
    """Answers the probe's sudo commands from canned results, in call order per command kind."""

    def __init__(self, clients: dict[str, subprocess.CompletedProcess], fdinfo_outputs: list[str] | None = None):
        self.clients = clients
        self.fdinfo_outputs = list(fdinfo_outputs or [])
        self.calls: list[list[str]] = []
        self.fdinfo_result: subprocess.CompletedProcess | None = None

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        if command[:3] == ["sudo", "-n", "cat"]:
            result = self.clients.get(command[3])
            if result is None:
                return subprocess.CompletedProcess(command, 1, "", f"cat: {command[3]}: No such file or directory")
            if isinstance(result, BaseException):
                raise result
            return result
        if command[:4] == ["sudo", "-n", "grep", "-r"]:
            if self.fdinfo_result is not None:
                return self.fdinfo_result
            return subprocess.CompletedProcess(command, 0, self.fdinfo_outputs.pop(0), "")
        raise AssertionError(f"unexpected command {command}")


DRM_MAJOR = 226
NODE_MINORS = {"card0": 0, "renderD128": 128, "card1": 1, "renderD129": 129}


def fake_stat(node: str) -> os.stat_result:
    """Device numbers of /dev/dri/<name>, and /dev/null as a non-DRM character device."""
    name = Path(node).name
    if node == "/dev/null":
        return os.stat_result((stat.S_IFCHR | 0o666, 0, 0, 1, 0, 0, 0, 0, 0, 0), {"st_rdev": os.makedev(1, 3)})
    if not node.startswith("/dev/dri/") or name not in NODE_MINORS:
        if node.startswith("/tmp/"):
            return os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        raise FileNotFoundError(2, "No such file or directory", node)
    rdev = os.makedev(DRM_MAJOR, NODE_MINORS[name])
    return os.stat_result((stat.S_IFCHR | 0o660, 0, 0, 1, 0, 0, 0, 0, 0, 0), {"st_rdev": rdev})


class SysfsCase(unittest.TestCase):
    """A sysfs tree laid out like the kernel's: class/drm and dev/char link into devices/."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.sysfs = root / "sys"
        drm = self.sysfs / "class" / "drm"
        char = self.sysfs / "dev" / "char"
        drm.mkdir(parents=True)
        char.mkdir(parents=True)
        (self.sysfs / "devices" / "virtual" / "mem" / "null").mkdir(parents=True)
        os.symlink(self.sysfs / "devices" / "virtual" / "mem" / "null", char / "1:3")
        for pdev, nodes in ((PDEV, ("card0", "renderD128")), ("0000:10:00.0", ("card1", "renderD129"))):
            device = self.sysfs / "devices" / "pci0000:00" / pdev
            for node in nodes:
                entry = device / "drm" / node
                entry.mkdir(parents=True)
                os.symlink(device, entry / "device")
                os.symlink(entry, drm / node)
                os.symlink(entry, char / f"{DRM_MAJOR}:{NODE_MINORS[node]}")
        self.clients_path = f"{TENANCY.DEBUGFS_DRI}/{PDEV}/clients"

    def probe(self, runner: FakeRunner, node: str = "/dev/dri/renderD128", **options):
        sleeps: list[float] = []
        result = TENANCY.probe_holders(node, runner=runner, sleep=sleeps.append, sysfs_root=self.sysfs,
                                       stat_node=fake_stat, **options)
        return result, sleeps


class DeviceTests(SysfsCase):
    def test_render_node_resolves_to_pci_address_and_card_minor(self) -> None:
        self.assertEqual(TENANCY.device_of("/dev/dri/renderD128", self.sysfs, fake_stat), (PDEV, [PDEV, "0"]))
        self.assertEqual(TENANCY.device_of("/dev/dri/card1", self.sysfs, fake_stat),
                         ("0000:10:00.0", ["0000:10:00.0", "1"]))

    def test_non_drm_node_fails_closed(self) -> None:
        # /dev/null is a character device but not a DRM one; the others are a regular file
        # named like a render node and a missing path.
        for node in ("/dev/null", "/tmp/renderD128", "/dev/dri/renderD200"):
            with self.subTest(node=node), self.assertRaises(TENANCY.TenancyProbeError):
                TENANCY.device_of(node, self.sysfs, fake_stat)


class ParseTests(unittest.TestCase):
    def test_header_only_means_no_clients(self) -> None:
        self.assertEqual(TENANCY.parse_clients(HEADER), [])

    def test_card_and_render_clients_and_spaced_command(self) -> None:
        text = HEADER + client_line("Xorg", 2840, 0, 7, uid=0) + client_line("Web Content", 4003, 128, 9)
        clients = TENANCY.parse_clients(text)
        self.assertEqual([(c.command, c.tgid, c.minor, c.uid, c.client_id) for c in clients],
                         [("Xorg", 2840, 0, 0, 7), ("Web Content", 4003, 128, 1000, 9)])
        self.assertIn("on card0", clients[0].describe())
        self.assertIn("on renderD128", clients[1].describe())

    def test_unexpected_format_fails_closed(self) -> None:
        for text in ("", "tgid dev\n", HEADER + "kwin 12 128\n", HEADER + client_line("kwin", 1, 128, 3).replace(" 3\n", " x\n")):
            with self.subTest(text=text), self.assertRaises(TENANCY.TenancyProbeError):
                TENANCY.parse_clients(text)

    def test_fdinfo_cycles_sum_engines_per_client_and_skip_other_devices(self) -> None:
        text = (fdinfo(10, 3, 7, {"rcs": 5, "ccs": 10}) + fdinfo(10, 4, 8, {"ccs": 1}, pdev="0000:10:00.0")
                + "/proc/10/fdinfo/5:pos:\t0\n")
        self.assertEqual(TENANCY.parse_fdinfo_cycles(text, PDEV), {(10, 7): 15})

    def test_fdinfo_without_cycle_counters_records_no_sample(self) -> None:
        self.assertEqual(TENANCY.parse_fdinfo_cycles(fdinfo(10, 3, 7, {}), PDEV), {})


class SampleTests(unittest.TestCase):
    def test_no_pids_runs_no_command(self) -> None:
        runner = FakeRunner({})
        self.assertEqual(TENANCY.sample_cycles([], PDEV, runner, 30), {})
        self.assertEqual(runner.calls, [])


class ProbeTests(SysfsCase):
    def test_empty_client_list_is_idle_without_activity_sampling(self) -> None:
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, HEADER, "")})
        holders, sleeps = self.probe(runner)
        self.assertEqual((holders, sleeps), ([], []))
        self.assertEqual(runner.calls, [["sudo", "-n", "cat", self.clients_path]])

    def test_card_node_holder_counts_when_probing_the_render_node(self) -> None:
        text = HEADER + client_line("kwin_wayland", 4003, 0, 11)
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, text, "")},
                            [fdinfo(4003, 9, 11, {"rcs": 100}), fdinfo(4003, 9, 11, {"rcs": 100})])
        holders, sleeps = self.probe(runner)
        self.assertEqual(sleeps, [TENANCY.ACTIVITY_INTERVAL_S])
        self.assertEqual([(h.tgid, h.minor, h.active) for h in holders], [(4003, 0, False)])
        self.assertIn("idle", holders[0].describe())

    def test_activity_separates_idle_from_active_and_unknown(self) -> None:
        text = (HEADER + client_line("Xorg", 2840, 0, 7) + client_line("llama-server", 5000, 128, 8)
                + client_line("gone", 6000, 128, 9))
        first = fdinfo(2840, 3, 7, {"rcs": 1482}) + fdinfo(5000, 4, 8, {"ccs": 10}) + fdinfo(6000, 5, 9, {"ccs": 1})
        second = fdinfo(2840, 3, 7, {"rcs": 1482}) + fdinfo(5000, 4, 8, {"ccs": 900})
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, text, "")}, [first, second])
        holders, _ = self.probe(runner)
        self.assertEqual([(h.tgid, h.active) for h in holders], [(2840, False), (5000, True), (6000, None)])

    def test_missing_cycle_counters_leave_activity_unknown(self) -> None:
        text = HEADER + client_line("Xorg", 2840, 0, 7) + client_line("llama-server", 5000, 128, 8)
        sample = fdinfo(2840, 3, 7, {}) + fdinfo(5000, 4, 8, {"ccs": 10})
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, text, "")}, [sample, sample])
        holders, _ = self.probe(runner)
        self.assertEqual([(h.tgid, h.active) for h in holders], [(2840, None), (5000, False)])

    def test_failed_first_sample_skips_the_wait(self) -> None:
        text = HEADER + client_line("Xorg", 2840, 0, 7)
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, text, "")})
        runner.fdinfo_result = subprocess.CompletedProcess([], 1, "", "sudo: a password is required")
        holders, sleeps = self.probe(runner)
        self.assertEqual(([(h.tgid, h.active) for h in holders], sleeps), ([(2840, None)], []))

    def test_activity_sampling_can_be_skipped(self) -> None:
        text = HEADER + client_line("llama-server", 5000, 128, 8)
        runner = FakeRunner({self.clients_path: subprocess.CompletedProcess([], 0, text, "")})
        holders, sleeps = self.probe(runner, sample_activity=False)
        self.assertEqual(([(h.tgid, h.active) for h in holders], sleeps), ([(5000, None)], []))

    def test_falls_back_to_the_card_minor_directory(self) -> None:
        minor_path = f"{TENANCY.DEBUGFS_DRI}/0/clients"
        runner = FakeRunner({minor_path: subprocess.CompletedProcess([], 0, HEADER, "")})
        holders, _ = self.probe(runner)
        self.assertEqual(holders, [])
        self.assertEqual([call[3] for call in runner.calls], [self.clients_path, minor_path])

    def test_unreadable_client_list_fails_closed(self) -> None:
        cases = (
            subprocess.CompletedProcess([], 1, "", "sudo: a password is required"),
            OSError("sudo missing"),
            subprocess.TimeoutExpired(["sudo"], 30),
        )
        for result in cases:
            with self.subTest(result=repr(result)):
                runner = FakeRunner({self.clients_path: result})
                with self.assertRaises(TENANCY.TenancyProbeError) as raised:
                    self.probe(runner)
                self.assertIn("cannot read the DRM client list", str(raised.exception))


class CliTests(unittest.TestCase):
    def test_cli_idle_exits_zero_with_empty_output(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(TENANCY, "probe_holders", return_value=[]) as probe, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = TENANCY.main(["--node", "/dev/dri/renderD128", "--no-sample-activity", "--timeout", "12"])
        self.assertEqual(rc, 0)
        self.assertEqual((stdout.getvalue(), stderr.getvalue()), ("", ""))
        probe.assert_called_once_with("/dev/dri/renderD128", timeout=12.0, sample_activity=False)

    def test_cli_holders_exit_70_and_print_descriptions(self) -> None:
        holder = TENANCY.DrmClient("kwin_wayland", 4003, 0, 1000, 11, active=False)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(TENANCY, "probe_holders", return_value=[holder]), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = TENANCY.main([])
        self.assertEqual(rc, TENANCY.EXIT_GPU_BUSY)
        self.assertIn("pid 4003 kwin_wayland on card0", stdout.getvalue())
        self.assertIn("idle", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")

    def test_cli_probe_error_exits_2_on_stderr(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(TENANCY, "probe_holders", side_effect=TENANCY.TenancyProbeError("sudo refused")), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = TENANCY.main([])
        self.assertEqual(rc, TENANCY.EXIT_PROBE_ERROR)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Sole tenancy unproven: sudo refused", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
