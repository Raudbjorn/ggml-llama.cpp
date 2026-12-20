#!/usr/bin/env python3
"""Offline tests for scripts/perf/bench_ccs_mode.py (no GPU, no sudo)."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

PERF_DIR = Path(__file__).with_name("perf")
if str(PERF_DIR) not in sys.path:
    sys.path.insert(0, str(PERF_DIR))

MODULE_PATH = PERF_DIR / "bench_ccs_mode.py"
SPEC = importlib.util.spec_from_file_location("bench_ccs_mode", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {MODULE_PATH}")
CCS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CCS
SPEC.loader.exec_module(CCS)

PDEV = "0000:03:00.0"
DRM_MAJOR = 226


def fake_stat_render(node: str) -> os.stat_result:
    if node == "/dev/dri/renderD128":
        return os.stat_result((stat.S_IFCHR | 0o660, 0, 0, 1, 0, 0, 0, 0, 0, 0),
                              {"st_rdev": os.makedev(DRM_MAJOR, 128)})
    raise FileNotFoundError(2, "No such file or directory", node)


class FakeSysfsCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.sysfs = root / "sys"
        self.make_device(driver="xe", ccs_mode="1", num_cslices="4")

    def make_device(self, *, driver: str, ccs_mode: str | None, num_cslices: str | None) -> None:
        drm = self.sysfs / "class" / "drm"
        char = self.sysfs / "dev" / "char"
        pci = self.sysfs / "bus" / "pci" / "devices"
        drv_dir = self.sysfs / "bus" / "pci" / "drivers" / driver
        device = self.sysfs / "devices" / "pci0000:00" / PDEV
        for d in (drm, char, pci, drv_dir, device / "drm" / "renderD128", device / "drm" / "card0"):
            d.mkdir(parents=True, exist_ok=True)
        for node, minor in (("card0", 0), ("renderD128", 128)):
            entry = device / "drm" / node
            if not (entry / "device").exists():
                os.symlink(device, entry / "device")
            if not (drm / node).exists():
                os.symlink(entry, drm / node)
            if not (char / f"{DRM_MAJOR}:{minor}").exists():
                os.symlink(entry, char / f"{DRM_MAJOR}:{minor}")
        if not (pci / PDEV).exists():
            os.symlink(device, pci / PDEV)
        driver_link = device / "driver"
        if driver_link.is_symlink() or driver_link.exists():
            driver_link.unlink()
        os.symlink(drv_dir, driver_link)
        gt0 = device / "tile0" / "gt0"
        gt0.mkdir(parents=True, exist_ok=True)
        if ccs_mode is not None:
            (gt0 / "ccs_mode").write_text(ccs_mode + "\n", encoding="utf-8")
        if num_cslices is not None:
            (gt0 / "num_cslices").write_text(num_cslices + "\n", encoding="utf-8")


class SysfsStateTests(FakeSysfsCase):
    def test_reads_valid_xe_ccs_mode(self) -> None:
        state = CCS.read_xe_ccs_state(sysfs_root=self.sysfs, stat_node=fake_stat_render)
        self.assertEqual(state, {
            "node": "/dev/dri/renderD128",
            "pdev": PDEV,
            "driver": "xe",
            "ccs_mode": 1,
            "num_cslices": 4,
        })

    def test_rejects_non_xe_driver(self) -> None:
        self.make_device(driver="i915", ccs_mode="1", num_cslices="4")
        with self.assertRaises(CCS.HarnessError) as raised:
            CCS.read_xe_ccs_state(sysfs_root=self.sysfs, stat_node=fake_stat_render)
        self.assertEqual(raised.exception.exit_code, CCS.EXIT_USAGE)
        self.assertIn("expected 'xe'", str(raised.exception))

    def test_rejects_invalid_ccs_mode_divisor(self) -> None:
        self.make_device(driver="xe", ccs_mode="3", num_cslices="4")
        with self.assertRaises(CCS.HarnessError) as raised:
            CCS.read_xe_ccs_state(sysfs_root=self.sysfs, stat_node=fake_stat_render)
        self.assertEqual(raised.exception.exit_code, CCS.EXIT_USAGE)


class TenancyTests(unittest.TestCase):
    def test_sole_tenancy_blocks_on_holders_and_probe_errors(self) -> None:
        holder = CCS.gpu_tenancy.DrmClient("kwin_wayland", 4003, 0, 1000, 11, active=False) if hasattr(CCS, "gpu_tenancy") else None
        if holder is None:
            import gpu_tenancy
            holder = gpu_tenancy.DrmClient("kwin_wayland", 4003, 0, 1000, 11, active=False)
        with self.assertRaises(CCS.HarnessError) as held:
            CCS.require_sole_tenancy(probe=lambda *_a, **_kw: [holder])
        self.assertEqual(held.exception.exit_code, CCS.EXIT_GPU_BUSY)
        self.assertIn("kwin_wayland", str(held.exception))

        def fail_probe(*_a, **_kw):
            raise CCS.TenancyProbeError("sudo refused")

        with self.assertRaises(CCS.HarnessError) as err:
            CCS.require_sole_tenancy(probe=fail_probe)
        self.assertEqual(err.exception.exit_code, CCS.EXIT_GPU_BUSY)
        self.assertIn("Sole tenancy unproven", str(err.exception))


class SseParsingTests(unittest.TestCase):
    def test_parses_sse_stream_and_first_token_latency(self) -> None:
        times = iter([100_000_000 + 25_000_000, 100_000_000 + 180_000_000])
        lines = [
            b'data: {"content":"","tokens":[],"stop":false}\n',
            b"\n",
            b'data: {"content":"Hello","tokens":[1],"stop":false}\n',
            (
                b'data: {"content":" world","tokens":[2],"stop":true,"stop_type":"limit","truncated":false,'
                b'"timings":{"prompt_n":16,"prompt_ms":20.0,"prompt_per_second":800.0,'
                b'"predicted_n":64,"predicted_ms":160.0,"predicted_per_second":400.0}}\n'
            ),
        ]
        parsed = CCS.parse_sse_completion_stream(lines, t_send_ns=100_000_000, clock_ns=lambda: next(times))
        self.assertAlmostEqual(parsed["first_token_ms"], 25.0)
        self.assertAlmostEqual(parsed["wall_ms"], 180.0)
        self.assertEqual(parsed["timings"]["predicted_n"], 64)
        self.assertEqual(parsed["timings"]["predicted_per_second"], 400.0)

    def test_rejects_stream_without_timings(self) -> None:
        lines = [b'data: {"content":"Hello","tokens":[1],"stop":true}\n']
        with self.assertRaises(CCS.HarnessError):
            CCS.parse_sse_completion_stream(lines, t_send_ns=0, clock_ns=lambda: 1_000_000)


class DualServerTests(unittest.TestCase):
    def test_compute_dual_round_metrics_overlap_and_aggregate(self) -> None:
        res_a = {
            "t_start_ns": 1_000_000_000,
            "t_end_ns": 3_000_000_000,
            "timings": {"predicted_n": 100, "predicted_per_second": 50.0},
        }
        res_b = {
            "t_start_ns": 1_500_000_000,
            "t_end_ns": 3_500_000_000,
            "timings": {"predicted_n": 100, "predicted_per_second": 50.0},
        }
        metrics = CCS.compute_dual_round_metrics(res_a, res_b)
        self.assertAlmostEqual(metrics["union_wall_ms"], 2500.0)
        self.assertAlmostEqual(metrics["overlap_ms"], 1500.0)
        self.assertAlmostEqual(metrics["overlap_ratio"], 0.6)
        self.assertAlmostEqual(metrics["aggregate_wall_tps"], 80.0)
        self.assertAlmostEqual(metrics["sum_server_tps"], 100.0)

    def test_execute_rounds_runs_two_local_http_servers_concurrently(self) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/apply-template":
                    body = json.dumps({"prompt": "rendered prompt"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/completion":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    time.sleep(0.03)
                    self.wfile.write(b'data: {"content":"hi","tokens":[1],"stop":false}\n\n')
                    self.wfile.flush()
                    time.sleep(0.03)
                    final = {
                        "content": "!",
                        "tokens": [2],
                        "stop": True,
                        "stop_type": "limit",
                        "truncated": False,
                        "timings": {
                            "prompt_n": 10,
                            "prompt_ms": 10.0,
                            "prompt_per_second": 1000.0,
                            "predicted_n": 32,
                            "predicted_ms": 60.0,
                            "predicted_per_second": 533.33,
                        },
                    }
                    self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.end_headers()

        srv_a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t_a = threading.Thread(target=srv_a.serve_forever, daemon=True)
        t_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
        t_a.start()
        t_b.start()
        self.addCleanup(srv_a.shutdown)
        self.addCleanup(srv_b.shutdown)
        self.addCleanup(srv_a.server_close)
        self.addCleanup(srv_b.server_close)

        servers = [
            {"name": "llama-gpu", "base_url": f"http://127.0.0.1:{srv_a.server_port}"},
            {"name": "strata", "base_url": f"http://127.0.0.1:{srv_b.server_port}"},
        ]
        prompts = [{"id": "p1", "n_predict": 32, "messages": [{"role": "user", "content": "hi"}]}]
        data = CCS.execute_rounds("dual", servers, prompts, repeats=2, timeout_s=10.0, ignore_eos=True)
        self.assertEqual(len(data["rounds"]), 2)
        self.assertGreater(data["summary"]["dual"]["overlap_ratio_min"], 0.5)
        self.assertGreater(data["summary"]["dual"]["aggregate_wall_tps_median"], 0.0)


    def test_execute_rounds_rejects_duplicate_server_names(self) -> None:
        servers = [
            {"name": "dup", "base_url": "http://127.0.0.1:8771"},
            {"name": "dup", "base_url": "http://127.0.0.1:8772"},
        ]
        prompts = [{"id": "p1", "n_predict": 16, "prompt": "hi"}]
        with self.assertRaises(CCS.HarnessError) as raised:
            CCS.execute_rounds("dual", servers, prompts, repeats=1, timeout_s=5.0, ignore_eos=True)
        self.assertEqual(raised.exception.exit_code, CCS.EXIT_USAGE)
        self.assertIn("duplicate server name", str(raised.exception))


class EndpointOwnershipTests(unittest.TestCase):
    def test_rejects_occupied_port_and_unrelated_healthy_server(self) -> None:
        class HealthHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)

        with self.assertRaises(CCS.HarnessError) as occ:
            CCS.require_port_available("127.0.0.1", srv.server_port)
        self.assertEqual(occ.exception.exit_code, CCS.EXIT_USAGE)
        self.assertIn("already occupied", str(occ.exception))

        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(lambda: CCS.terminate_process(sleeper, grace_s=2.0))
        with self.assertRaises(CCS.HarnessError):
            CCS.wait_health(f"http://127.0.0.1:{srv.server_port}", timeout_s=0.8, proc=sleeper)

    def test_accepts_healthy_endpoint_owned_by_launched_process(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        CCS.require_port_available("127.0.0.1", port)
        code = (
            "import http.server, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
        )
        child = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
        self.addCleanup(lambda: CCS.terminate_process(child, grace_s=2.0))
        CCS.wait_health(f"http://127.0.0.1:{port}", timeout_s=5.0, proc=child)


def make_run(
    *,
    scenario: str = "dual",
    ccs_mode: int = 1,
    boot_id: str = "boot-1",
    tg_a: float = 30.0,
    tg_b: float = 30.0,
    agg: float = 55.0,
    dmesg_faults: list[str] | None = None,
    post_teardown_clean: bool = True,
    model_a: str = "/models/a.gguf",
    model_b: str = "/models/b.gguf",
    sha_a: str = "sha256-server-a",
    sha_b: str = "sha256-server-b",
    ctx_a: int = 4096,
    kv_a: str = "q8_0",
    port_a: int = 8771,
    port_b: int = 8772,
    repeats: int = 3,
    ignore_eos: bool = True,
    prompts_sha256: str = "sha256-prompts",
    n_predict: int = 256,
) -> dict:
    servers = {
        "llama-gpu": {
            "n": 6,
            "tg_tps_median": tg_a,
            "pp_tps_median": 400.0,
            "first_token_ms_median": 80.0,
            "prompt_ms_median": 75.0,
            "wall_ms_median": 2000.0,
        }
    }
    servers_config = [
        {
            "name": "llama-gpu",
            "server_bin": "/usr/bin/llama-server",
            "server_sha256": sha_a,
            "model": model_a,
            "port": port_a,
            "args": [
                "/usr/bin/llama-server", "-m", model_a, "--host", "127.0.0.1",
                "--port", str(port_a), "--ctx-size", str(ctx_a),
                "--cache-type-k", kv_a, "--cache-type-v", kv_a,
            ],
        }
    ]
    summary: dict = {"servers": servers}
    if scenario == "dual":
        servers["strata"] = {
            "n": 6,
            "tg_tps_median": tg_b,
            "pp_tps_median": 380.0,
            "first_token_ms_median": 85.0,
            "prompt_ms_median": 80.0,
            "wall_ms_median": 2050.0,
        }
        servers_config.append({
            "name": "strata",
            "server_bin": "/usr/bin/llama-server",
            "server_sha256": sha_b,
            "model": model_b,
            "port": port_b,
            "args": [
                "/usr/bin/llama-server", "-m", model_b, "--host", "127.0.0.1",
                "--port", str(port_b), "--ctx-size", str(ctx_a),
                "--cache-type-k", kv_a, "--cache-type-v", kv_a,
            ],
        })
        summary["dual"] = {
            "n": 6,
            "aggregate_wall_tps_median": agg,
            "sum_server_tps_median": tg_a + tg_b,
            "overlap_ratio_median": 0.92,
            "overlap_ratio_min": 0.88,
        }
    rounds = [{"prompt_id": "p1", "n_predict": n_predict, "repeat": r} for r in range(repeats)]
    return {
        "schema": "a770-xe-ccs-mode-v1",
        "scenario": scenario,
        "boot_id": boot_id,
        "xe": {"driver": "xe", "pdev": PDEV, "ccs_mode": ccs_mode, "num_cslices": 4},
        "prompts_sha256": prompts_sha256,
        "repeats": repeats,
        "ignore_eos": ignore_eos,
        "servers_config": servers_config,
        "rounds": rounds,
        "summary": summary,
        "dmesg_faults": [] if dmesg_faults is None else dmesg_faults,
        "post_teardown_clean": post_teardown_clean,
    }


class CompareTests(unittest.TestCase):
    def test_dual_no_gain_reports_kill_verdict(self) -> None:
        base = make_run(ccs_mode=1, agg=55.0)
        cand = make_run(ccs_mode=2, agg=52.0)
        comp = CCS.compare_results(base, cand)
        self.assertIn("NO GAIN (KILL per #92)", comp["verdict"])
        md = CCS.format_comparison_md(comp)
        self.assertIn("mode 1 vs mode 2", md)
        self.assertIn("Aggregate wall t/s", md)

    def test_dual_gain_reports_gain_verdict(self) -> None:
        base = make_run(ccs_mode=1, agg=55.0)
        cand = make_run(ccs_mode=2, agg=61.0)
        comp = CCS.compare_results(base, cand)
        self.assertTrue(comp["verdict"].startswith("GAIN:"))

    def test_rejects_different_boot_without_override(self) -> None:
        base = make_run(ccs_mode=1, boot_id="boot-a")
        cand = make_run(ccs_mode=2, boot_id="boot-b")
        with self.assertRaises(CCS.HarnessError) as raised:
            CCS.compare_results(base, cand)
        self.assertEqual(raised.exception.exit_code, CCS.EXIT_USAGE)
        comp = CCS.compare_results(base, cand, allow_different_boot=True)
        self.assertFalse(comp["same_boot"])

    def test_rejects_same_or_inverted_ccs_mode(self) -> None:
        for b_mode, c_mode in ((1, 1), (2, 1)):
            with self.subTest(b_mode=b_mode, c_mode=c_mode), self.assertRaises(CCS.HarnessError):
                CCS.compare_results(make_run(ccs_mode=b_mode), make_run(ccs_mode=c_mode))

    def test_rejects_mismatched_workload_or_server_config(self) -> None:
        base = make_run(ccs_mode=1)
        mismatches = [
            ("model", make_run(ccs_mode=2, model_a="/models/other.gguf")),
            ("binary_hash", make_run(ccs_mode=2, sha_a="sha256-different")),
            ("ctx", make_run(ccs_mode=2, ctx_a=8192)),
            ("kv", make_run(ccs_mode=2, kv_a="q4_0")),
            ("repeats", make_run(ccs_mode=2, repeats=5)),
            ("ignore_eos", make_run(ccs_mode=2, ignore_eos=False)),
            ("prompts_sha256", make_run(ccs_mode=2, prompts_sha256="sha256-other-prompts")),
            ("n_predict", make_run(ccs_mode=2, n_predict=128)),
        ]
        for label, cand in mismatches:
            with self.subTest(mismatch=label), self.assertRaises(CCS.HarnessError) as raised:
                CCS.compare_results(base, cand)
            self.assertEqual(raised.exception.exit_code, CCS.EXIT_USAGE)

        # Different ports alone should remain comparable.
        same_cfg_diff_port = make_run(ccs_mode=2, port_a=9771, port_b=9772, agg=61.0)
        comp = CCS.compare_results(base, same_cfg_diff_port)
        self.assertTrue(comp["verdict"].startswith("GAIN:"))

    def test_rejects_dirty_fault_gate_or_teardown(self) -> None:
        with self.assertRaises(CCS.HarnessError):
            CCS.compare_results(make_run(ccs_mode=1, dmesg_faults=["xe Engine reset"]), make_run(ccs_mode=2))
        bad_cand = make_run(ccs_mode=2)
        bad_cand["dmesg_faults"] = None
        with self.assertRaises(CCS.HarnessError):
            CCS.compare_results(make_run(ccs_mode=1), bad_cand)
        with self.assertRaises(CCS.HarnessError):
            CCS.compare_results(make_run(ccs_mode=1), make_run(ccs_mode=2, post_teardown_clean=False))

    def test_cli_compare_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_path = root / "m1.json"
            c_path = root / "m2.json"
            out_md = root / "cmp.md"
            out_json = root / "cmp.json"
            b_path.write_text(json.dumps(make_run(scenario="single", ccs_mode=1, tg_a=60.0)), encoding="utf-8")
            c_path.write_text(json.dumps(make_run(scenario="single", ccs_mode=2, tg_a=42.0)), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = CCS.main([
                    "compare",
                    "--baseline", str(b_path),
                    "--candidate", str(c_path),
                    "--out-md", str(out_md),
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("SINGLE-SERVER", stdout.getvalue())
            self.assertTrue(out_md.is_file() and out_json.is_file())


class MeasurePreflightTests(FakeSysfsCase):
    def test_duplicate_server_names_rejected_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "llama-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_model = root / "m.gguf"
            fake_model.write_text("gguf", encoding="utf-8")
            out_dir = root / "out"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = CCS.main([
                    "measure",
                    "--scenario", "dual",
                    "--out-dir", str(out_dir),
                    "--server-bin-a", str(fake_bin),
                    "--model-a", str(fake_model),
                    "--name-a", "same",
                    "--name-b", "same",
                ])
            self.assertEqual(rc, CCS.EXIT_USAGE)
            self.assertIn("duplicate server name", stderr.getvalue())
            self.assertFalse(out_dir.exists())

    def test_expect_ccs_mode_mismatch_fails_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "llama-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_model = root / "m.gguf"
            fake_model.write_text("gguf", encoding="utf-8")
            stderr = io.StringIO()
            with mock.patch.object(
                CCS,
                "read_xe_ccs_state",
                return_value={"node": "/dev/dri/renderD128", "pdev": PDEV, "driver": "xe", "ccs_mode": 1, "num_cslices": 4},
            ), contextlib.redirect_stderr(stderr):
                rc = CCS.main([
                    "measure",
                    "--scenario", "single",
                    "--out-dir", str(root / "out"),
                    "--server-bin-a", str(fake_bin),
                    "--model-a", str(fake_model),
                    "--expect-ccs-mode", "2",
                ])
            self.assertEqual(rc, CCS.EXIT_USAGE)
            self.assertIn("live ccs_mode is 1, expected 2", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
