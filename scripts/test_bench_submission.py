"""Offline checks for the A770 submission benchmark's campaign fault gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf"))
import bench_submission as bench
import gpu_faults as gf


class SubmissionFaultTests(unittest.TestCase):
    def test_submission_requires_a_clean_window(self) -> None:
        node = "/dev/dri/renderD129"
        denied = gf.LogSnapshot("unavailable", error="unreadable_log")
        reset = "xe 0000:03:00.0: engine reset"
        start = gf.LogSnapshot("dmesg", (reset, "private context"))
        for before, after, status in (
            (denied, denied, "unknown"),
            (start, denied, "unknown"),
            (start, gf.LogSnapshot("dmesg", ("no overlap",)), "unknown"),
            (start, gf.LogSnapshot("dmesg", ("private context", reset)), "fault"),
            (start, gf.LogSnapshot("dmesg", ("private context",) + (reset,) * (gf.MAX_FAULT_LINES + 1)), "fault"),
            (start, gf.LogSnapshot("dmesg", ("private context", "usb device lost", "i915 0000:00:02.0: GPU HANG")), "clean"),
        ):
            with self.subTest(after=after, baseline=before.backend), tempfile.TemporaryDirectory() as td:
                out = Path(td)
                server = out / "llama-server"
                server.touch(mode=0o755)
                model = out / "model.gguf"
                model.write_bytes(b"gguf")
                argv = ["bench_submission.py", "--server-bin", str(server), "--model", str(model),
                        "--out-dir", td, "--depths", "0", "--parallel", "1", "--render-node", node]

                def sample(**kwargs):
                    return {**{key: kwargs[key] for key in ("depth", "parallel", "arm", "rep")},
                            "valid": True, "pp512_ts": 100.0, "tg128_ts": 20.0}

                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(gf, "render_bdf", return_value="0000:03:00.0") as bdf, \
                     mock.patch.object(gf, "probe_devcoredump", return_value=False), \
                     mock.patch.object(gf, "snapshot_kernel_log", side_effect=[before, after]) as reader, \
                     mock.patch.object(bench, "prepare_state") as prepare, \
                     mock.patch.object(bench, "run_sample", side_effect=sample) as run, \
                     mock.patch.object(bench.subprocess, "run", return_value=mock.Mock(stdout="a" * 40)):
                    self.assertEqual(bench.main(), 0 if status == "clean" else 1)

                bdf.assert_called_once_with(node)
                if before.error:
                    # Two identical reader failures used to subtract to an empty fault list.
                    prepare.assert_not_called()
                    run.assert_not_called()
                else:
                    self.assertEqual(run.call_count, 6 * len(bench.ARMS))
                    reader.assert_called_with(before=before)
                raw = (out / "submission.json").read_text()
                self.assertNotIn("private context", raw)
                result = json.loads(raw)
                self.assertEqual(result["kernel_gpu_fault_status"], status)
                self.assertEqual(result["all_samples_valid"], status == "clean")
                if status == "fault":
                    # Do not lose duplicate resets or truncate their count with the saved evidence.
                    count = len(after.lines) - 1
                    self.assertEqual(result["after_fault_count"], count)
                    self.assertEqual(result["new_faults"], [reset] * min(count, gf.MAX_FAULT_LINES))
                if status == "unknown":
                    self.assertIsNone(result["new_faults"])
                    self.assertTrue(result["kernel_gpu_fault_reason"])


if __name__ == "__main__":
    unittest.main()
