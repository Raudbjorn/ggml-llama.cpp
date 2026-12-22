#!/usr/bin/env python3

import contextlib
import importlib.util
import io
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock


MODULE_PATH = Path(__file__).parent / "perf" / "bench_spec.py"
SPEC = importlib.util.spec_from_file_location("bench_spec", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load bench_spec harness: {MODULE_PATH}")
BENCH_SPEC = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BENCH_SPEC
SPEC.loader.exec_module(BENCH_SPEC)
gf = BENCH_SPEC.gf


class BenchSpecEvidenceTests(unittest.TestCase):
    def test_analyze_native_response_accepts_target_argmax_tokens(self) -> None:
        response = {
            "content": "ok",
            "tokens": [11, 12],
            "timings": {"predicted_n": 2},
            "completion_probabilities": [
                {"id": 11, "logprob": -0.1, "top_logprobs": [{"id": 11, "logprob": -0.1}]},
                {"id": 12, "logprob": -0.2, "top_logprobs": [{"id": 12, "logprob": -0.2}]},
            ],
        }

        evidence = BENCH_SPEC.analyze_native_response(response)

        self.assertTrue(evidence["verifier_invariant_ok"])
        self.assertEqual(evidence["token_ids"], [11, 12])
        self.assertEqual(evidence["verifier_rows"], 2)
        self.assertEqual(evidence["verifier_rows_with_argmax"], 2)
        self.assertEqual(evidence["verifier_failures"], [])
        self.assertEqual(len(evidence["token_sha256"]), 64)

    def test_analyze_native_response_rejects_rows_without_argmax_evidence(self) -> None:
        # the server fills the top list of accepted draft tokens too, so a row without one proves nothing
        for top in (None, [], [{"logprob": -0.3}], [{"id": "17", "logprob": -0.3}]):
            row = {"id": 17, "logprob": -0.3}
            if top is not None:
                row["top_logprobs"] = top
            response = {"content": "draft", "tokens": [17], "completion_probabilities": [row]}

            evidence = BENCH_SPEC.analyze_native_response(response)

            self.assertFalse(evidence["verifier_invariant_ok"], top)
            self.assertEqual(evidence["verifier_failures"],
                             [{"index": 0, "token": 17, "reason": "missing_target_argmax"}], top)
            self.assertEqual(evidence["verifier_rows_with_argmax"], 0, top)

    def test_analyze_native_response_rejects_non_argmax_and_nonfinite_logits(self) -> None:
        response = {
            "content": "bad",
            "tokens": [21, 22],
            "completion_probabilities": [
                {"id": 21, "logprob": -0.1, "top_logprobs": [{"id": 99, "logprob": -0.05}]},
                {"id": 22, "logprob": math.nan, "top_logprobs": [{"id": 22, "logprob": math.nan}]},
            ],
        }

        evidence = BENCH_SPEC.analyze_native_response(response)

        self.assertFalse(evidence["verifier_invariant_ok"])
        self.assertEqual([failure["reason"] for failure in evidence["verifier_failures"]], [
            "generated_token_not_target_argmax",
            "nonfinite_target_logprob",
        ])

    def test_stress_mode_includes_target_only_and_hard_off_arms(self) -> None:
        with mock.patch.object(BENCH_SPEC, "MODE", "stress"), mock.patch.object(BENCH_SPEC, "KV", "q8_0"):
            arms = BENCH_SPEC.build_arms()

        self.assertEqual([arm["name"] for arm in arms], [
            "none-q8_0",
            "deadoff0-q8_0",
            "deadoff3-q8_0",
        ])

    def test_curve_arms_enable_the_adaptive_controller(self) -> None:
        with mock.patch.object(BENCH_SPEC, "MODE", "acceptance-curve"):
            arms = BENCH_SPEC.build_arms()
        self.assertEqual(arms[0]["extra"][:2], ["--spec-type", "draft-mtp-adaptive"])
        for arm, depth in zip(arms[1:], ("3", "7")):
            self.assertEqual(arm["extra"], ["--spec-type", "draft-mtp", "--spec-draft-n-min", depth,
                                             "--spec-draft-n-max", depth])

    def test_curve_publishes_only_validated_request_totals(self) -> None:
        arm = {"name": "adaptive-3-7"}
        run = {"draft_n": 100, "draft_n_accepted": 90}
        prompt = {"id": "p", "tg_median": 10.0, "all_verifier_invariants_ok": True, "runs": [run]}
        good = {"error": None, "spec_stats_missing": False, "prompts": [prompt]}
        cases = [
            (good, [], True),
            ({**good, "error": "health_timeout", "prompts": []}, [], False),
            ({**good, "prompts": [{**prompt, "all_verifier_invariants_ok": False}]}, [], False),
            (good, None, False),
            (good, ["xe: reset"], False),
        ]
        for drafted, accepted in ((100, 101), (True, 1), (100, False), (0, 0), (100, None), (1.5, 1)):
            cases.append(({**good, "prompts": [{**prompt, "runs": [
                {"draft_n": drafted, "draft_n_accepted": accepted}]}]}, [], False))
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(BENCH_SPEC, "RESULTS", Path(root)):
            path = BENCH_SPEC.curve_path(arm["name"])
            for launch, faults, valid in cases:
                path.write_text("stale evidence", encoding="utf-8")
                before = gf.LogSnapshot("dmesg", ("boot",))
                after = gf.LogSnapshot("dmesg", ("boot", *faults) if faults is not None else ("wrapped",))
                with mock.patch.object(BENCH_SPEC, "run_arm", return_value=launch), \
                        mock.patch.object(gf, "render_bdf", return_value=None), \
                        mock.patch.object(gf, "snapshot_kernel_log", side_effect=[before, after]):
                    result = BENCH_SPEC.run_arm_curve(arm, [{"id": "p"}])
                expected_status = "unknown" if faults is None else "fault" if faults else "clean"
                self.assertEqual(result["kernel_gpu_fault_status"], expected_status)
                self.assertEqual(result["error"] is None, valid)
                self.assertEqual(path.exists(), valid)
                if valid:
                    self.assertEqual(BENCH_SPEC.json.loads(path.read_text()),
                                     {"n_draft": 100, "n_accepted": 90, "prompt_id": "p"})

    def test_curve_main_propagates_arm_failures(self) -> None:
        arm = {"name": "adaptive-3-7"}
        # Campaign startup now removes traces; tests must never touch real results.
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.multiple(BENCH_SPEC, MODE="acceptance-curve", REPEATS=1, RESULTS=Path(root),
                                 load_prompts=mock.Mock(return_value=[{"id": "p"}]),
                                 build_arms=mock.Mock(return_value=[arm]),
                                 render_driver=mock.Mock(return_value="xe"),
                                 gpu_holders=mock.Mock(return_value=[])):
            for error, expected in (("health_timeout", 1), (None, 0)):
                with mock.patch.object(BENCH_SPEC, "run_arm_curve",
                                       return_value={"arm": arm, "error": error, "rows": 1}):
                    self.assertEqual(BENCH_SPEC.main(), expected)

    def test_curve_invalidates_all_old_traces_before_an_interrupted_campaign(self) -> None:
        arms = [{"name": name} for name in ("adaptive-3-7", "fixed-3", "fixed-7")]
        for interrupted in (False, True):
            with tempfile.TemporaryDirectory() as root, \
                    mock.patch.multiple(BENCH_SPEC, MODE="acceptance-curve", REPEATS=1, RESULTS=Path(root),
                                        load_prompts=mock.Mock(return_value=[{"id": "p"}]),
                                        build_arms=mock.Mock(return_value=arms),
                                        render_driver=mock.Mock(return_value="xe"),
                                        gpu_holders=mock.Mock(side_effect=[[], [] if interrupted else ["busy"]])):
                paths = [BENCH_SPEC.curve_path(arm["name"]) for arm in arms]
                for path in paths:
                    path.write_text("old campaign", encoding="utf-8")

                def launch(arm: dict, prompts: list) -> dict:
                    if arm == arms[0]:
                        self.assertTrue(all(not path.exists() for path in paths))
                        paths[0].write_text("new adaptive", encoding="utf-8")
                        return {"arm": arm, "error": None, "rows": 1}
                    raise KeyboardInterrupt

                with mock.patch.object(BENCH_SPEC, "run_arm_curve", side_effect=launch):
                    if interrupted:
                        with self.assertRaises(KeyboardInterrupt):
                            BENCH_SPEC.main()
                    else:
                        self.assertEqual(BENCH_SPEC.main(), BENCH_SPEC.EXIT_GPU_BUSY)
                self.assertTrue(paths[0].exists())
                self.assertFalse(paths[1].exists())
                self.assertFalse(paths[2].exists())

    def test_curve_interleaves_actual_requests_and_trace_rows(self) -> None:
        prompts = [{"id": name, "prompt": name} for name in ("p1", "p2", "p3")]
        response = {"tokens": [11], "timings": {"predicted_n": 1, "draft_n": 7, "draft_n_accepted": 6},
                    "completion_probabilities": [{"id": 11, "logprob": -0.1,
                                                   "top_logprobs": [{"id": 11, "logprob": -0.1}]}]}
        arm = {"name": "adaptive-3-7", "kv": "q8_0", "spec_label": "draft-mtp-adaptive"}
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.multiple(BENCH_SPEC, MODE="acceptance-curve", REPEATS=67, RESULTS=Path(root),
                                    start_server=mock.Mock(), stop_server=mock.Mock(),
                                    wait_health=mock.Mock(return_value=True),
                                    apply_chat_template=mock.Mock(side_effect=lambda messages: messages[0]["content"]),
                                    scan_log=mock.Mock(return_value={})), \
                mock.patch.object(gf, "render_bdf", return_value=None), \
                mock.patch.object(gf, "snapshot_kernel_log", return_value=gf.LogSnapshot("dmesg", ("boot",))), \
                mock.patch.object(BENCH_SPEC, "post_completion", return_value=response) as post, \
                mock.patch.object(BENCH_SPEC.time, "sleep"):
            result = BENCH_SPEC.run_arm_curve(arm, prompts)
            self.assertIsNone(result["error"])
            rows = [json.loads(line) for line in BENCH_SPEC.curve_path(arm["name"]).read_text().splitlines()]
        expected = [prompt["id"] for prompt in prompts] * 67
        self.assertEqual([call.args[0] for call in post.call_args_list], ["p1", *expected])  # warmup discarded
        self.assertEqual([row["prompt_id"] for row in rows], expected)
        tail = [row["prompt_id"] for row in rows[-50:]]
        self.assertEqual(sorted(tail.count(prompt["id"]) for prompt in prompts), [16, 17, 17])

    def test_stop_server_reaps_children_without_signalling_its_own_group(self) -> None:
        for shared in (False, True):
            proc = mock.Mock(pid=1234, owned_pgid=None if shared else 1234, existing_children=set())
            proc.poll.side_effect = ([None, 0] if shared else [0])
            with mock.patch.object(BENCH_SPEC, "curve_children", return_value=set()), \
                    mock.patch.object(BENCH_SPEC, "group_alive", side_effect=[True, False]), \
                    mock.patch.object(BENCH_SPEC.os, "killpg") as killpg:
                BENCH_SPEC.stop_server(proc)
            # An exited group leader must still trigger descendant cleanup.
            if shared:
                killpg.assert_not_called()
                proc.send_signal.assert_called_once_with(signal.SIGINT)
            else:
                proc.send_signal.assert_not_called()
                killpg.assert_called_once_with(1234, signal.SIGINT)
            proc.wait.assert_called_once()

    def test_memory_record_validation_and_permanent_failure(self) -> None:
        row = dict(schema_version=1, launch_id="test", device="SYCL0", interval_ms=50,
                   sample_count=3, min_free_bytes=60, final_free_bytes=80, total_bytes=100,
                   query_failure_count=0, valid=True, completed=True, providers=["exact_level_zero"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "memory.jsonl"
            for provider in ("exact_level_zero", "exact_sycl"):
                row["providers"] = [provider]
                path.write_text(json.dumps(row) + "\n")
                self.assertEqual(BENCH_SPEC.read_memory_record(path, "test")["min_free_bytes"], 60)
            for key, value in (("providers", ["total_as_free"]), ("providers", ["query_failure"]),
                               ("query_failure_count", 1), ("total_bytes", 0), ("total_bytes", 70),
                               ("interval_ms", 9), ("interval_ms", "50"), ("interval_ms", 1001),
                               ("sample_count", 1), ("valid", False), ("completed", False),
                               ("launch_id", "other")):
                path.write_text(json.dumps({**row, key: value}))
                with self.assertRaises(ValueError, msg=key):
                    BENCH_SPEC.read_memory_record(path, "test")
            for text in ("", "{}\n{}\n", "not JSON"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    BENCH_SPEC.read_memory_record(path, "test")
            path.unlink()
            with self.assertRaises(OSError):
                BENCH_SPEC.read_memory_record(path, "test")

    def test_memory_workload_requires_verified_prompt_and_decode_coverage(self) -> None:
        run = dict(prompt_tokens=1310, completion_tokens=2, token_ids=[1, 2], verifier_invariant_ok=True)
        prompt = dict(id="eight-percent", all_verifier_invariants_ok=True, runs=[run])
        launch = {"prompts": [prompt]}
        fixture = [{"id": "eight-percent", "expected_prompt_tokens": 1310}]
        BENCH_SPEC.memory_workload_check(launch, fixture)
        for field, value in (("prompt_tokens", 12), ("completion_tokens", 0), ("token_ids", []),
                             ("verifier_invariant_ok", False)):
            with self.assertRaises(ValueError):
                BENCH_SPEC.memory_workload_check({"prompts": [{**prompt, "runs": [{**run, field: value}]}]}, fixture)
        with self.assertRaises(ValueError):
            BENCH_SPEC.memory_workload_check({"prompts": [{**prompt, "all_verifier_invariants_ok": False}]}, fixture)
        with self.assertRaises(ValueError):
            BENCH_SPEC.memory_workload_check(launch, [{"id": "eight-percent"}])

    def test_memory_launch_has_no_performance_fields(self) -> None:
        launch = {"memory_only": True, "prompts": [{"tg_median": 5, "pp_median": 8,
                  "runs": [{"tg": 5, "pp": 8, "elapsed_s": 3}]}]}
        BENCH_SPEC.discard_memory_timings(launch)
        self.assertIsNone(launch["prompts"][0]["tg_median"])
        self.assertTrue(all(value is None for value in launch["prompts"][0]["runs"][0].values()))
        self.assertTrue(BENCH_SPEC.launch_problems(launch))

    @unittest.skipUnless(sys.platform == "linux", "requires POSIX sessions")
    def test_cancellation_during_spawn_health_warmup_and_requests(self) -> None:
        response = {"tokens": [11], "completion_probabilities": [
            {"id": 11, "logprob": -0.1, "top_logprobs": [{"id": 11}]}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "fake.py"
            server.write_text("""import json, os, signal, sys, time
from pathlib import Path
def stop(*args):
    row=dict(schema_version=1, launch_id=os.environ['LLAMA_BENCH_MEM_LAUNCH_ID'],
        device='SYCL0', interval_ms=50, sample_count=3, min_free_bytes=60,
        final_free_bytes=80, total_bytes=100, query_failure_count=0,
        valid=True, completed=True, providers=['exact_sycl'])
    Path(os.environ['LLAMA_BENCH_MEM_LOG']).write_text(json.dumps(row)+'\\n')
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
# Publish the PID contents before readiness becomes visible to the parent.
ready = Path(sys.argv[1])
pending = ready.with_name(ready.name + '.tmp')
pending.write_text(str(os.getpid()))
pending.replace(ready)
while True: time.sleep(.01)
""")
            for stage in ("spawn", "health", "warmup", "request", "complete"):
                ready = root / "ready"
                ready.unlink(missing_ok=True)
                def await_ready(*_args):
                    import time
                    deadline = time.monotonic() + 5
                    while not ready.exists() and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertTrue(ready.exists())
                    return True
                def cancel(*_args, **_kwargs):
                    await_ready()
                    os.kill(os.getpid(), signal.SIGTERM)
                real_popen = subprocess.Popen
                def spawn(*args, **kwargs):
                    child = real_popen(*args, **kwargs)
                    if stage == "spawn":
                        cancel()
                    return child
                with mock.patch.dict(os.environ, {"LLAMA_BENCH_MEM_LOG": str(root / "memory")}), \
                        mock.patch.multiple(BENCH_SPEC, RESULTS=root, MODE="baseline",
                            server_command=lambda arm: "exec " + shlex.join([sys.executable, str(server), str(ready)]),
                            wait_health=cancel if stage == "health" else await_ready,
                            apply_chat_template=lambda messages: "prompt",
                            post_completion=cancel if stage == "warmup" else lambda *_: response,
                            run_prompt=cancel if stage != "complete" else lambda _: {
                                "id": "p", "tg_median": 10, "pp_median": 20, "accept_rate_median": None,
                                "completion_tokens": 1, "all_verifier_invariants_ok": True,
                                "runs": [{"tg": 10, "pp": 20, "elapsed_s": 1, "prompt_tokens": 10,
                                          "completion_tokens": 1, "token_ids": [11], "verifier_invariant_ok": True}]}), \
                        mock.patch.object(BENCH_SPEC.subprocess, "Popen", side_effect=spawn), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = BENCH_SPEC.run_arm({"name": stage, "kv": "q8_0", "spec_label": "none"},
                                                [{"id": "p", "prompt": "hello", "expected_prompt_tokens": 10}])
                self.assertEqual(result["cancelled"], stage != "complete", stage)
                self.assertEqual(result["memory_valid"], stage == "complete", stage)
                self.assertEqual(bool(result["error"]), stage != "complete", stage)
                self.assertFalse(BENCH_SPEC._owned_servers, stage)
                self.assertFalse(BENCH_SPEC.group_alive(int(ready.read_text())), stage)
                self.assertTrue((root / (stage + ".launch.json")).exists())

    @unittest.skipUnless(sys.platform == "linux", "requires POSIX sessions")
    def test_exited_launcher_does_not_leave_live_descendant(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "child"
            code = ("import os,time,signal; from pathlib import Path; child=os.fork(); "
                    "os._exit(0) if child else None; "
                    "signal.signal(signal.SIGINT, lambda *args: os._exit(0)); "
                    f"ready=Path({str(ready)!r}); pending=ready.with_name(ready.name+'.tmp'); "
                    "pending.write_text(str(os.getpid())); pending.replace(ready); time.sleep(60)")
            proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
            proc.owned_pgid = proc.pid
            try:
                proc.wait(timeout=5)
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                self.assertTrue(BENCH_SPEC.group_alive(proc.pid))
                BENCH_SPEC.stop_server(proc)
                self.assertFalse(BENCH_SPEC.group_alive(proc.pid))
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()

    @unittest.skipUnless(sys.platform == "linux", "requires POSIX sessions")
    def test_curve_mode_reaps_orphan_without_signalling_shared_group(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ready = root / "child"
            code = ("import os,time,signal; from pathlib import Path; child=os.fork(); "
                    "os._exit(0) if child else None; "
                    "signal.signal(signal.SIGINT, lambda *args: os._exit(0)); "
                    f"ready=Path({str(ready)!r}); pending=ready.with_name(ready.name+'.tmp'); "
                    "pending.write_text(str(os.getpid())); pending.replace(ready); time.sleep(60)")
            with mock.patch.multiple(BENCH_SPEC, MODE="acceptance-curve",
                                     server_command=lambda _: "exec " + shlex.join([sys.executable, "-c", code])):
                proc = BENCH_SPEC.start_server({}, root / "server.log")
            try:
                proc.wait(timeout=5)
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                child = int(ready.read_text())
                self.assertEqual(os.getpgid(child), os.getpgrp())
                with mock.patch.object(BENCH_SPEC.os, "killpg") as killpg:
                    BENCH_SPEC.stop_server(proc)
                killpg.assert_not_called()
                self.assertFalse(Path(f"/proc/{child}").exists())
            finally:
                if ready.exists():
                    try:
                        os.kill(int(ready.read_text()), signal.SIGKILL)
                        os.waitpid(int(ready.read_text()), 0)
                    except (ProcessLookupError, ChildProcessError):
                        pass
                proc.wait()
                BENCH_SPEC._owned_servers.pop(proc.pid, None)

    @unittest.skipUnless(sys.platform == "linux", "requires POSIX sessions")
    def test_cleanup_escalates_to_kill_and_reaps(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            code = ("import signal,time; from pathlib import Path; "
                    "signal.signal(signal.SIGINT,signal.SIG_IGN); "
                    "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                    f"Path({str(ready)!r}).touch(); time.sleep(60)")
            proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
            proc.owned_pgid = proc.pid
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                real_clock, real_kill = time.monotonic, os.killpg
                # Scale the clock to exercise all three production grace periods quickly.
                with mock.patch.object(BENCH_SPEC.time, "monotonic", side_effect=lambda: real_clock() * 100), \
                        mock.patch.object(BENCH_SPEC.os, "killpg", side_effect=real_kill) as kill:
                    BENCH_SPEC.stop_server(proc)
                self.assertEqual([call.args[1] for call in kill.call_args_list],
                                 [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
                self.assertEqual(proc.returncode, -signal.SIGKILL)
                self.assertFalse(BENCH_SPEC.group_alive(proc.pid))
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("timeout"), "requires Linux and timeout")
    def test_curve_wrapper_hard_timeout_kills_server_before_service_restore(self) -> None:
        # Use real process groups and SIGKILL, but fake the server and service commands.
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            driver = root / "driver.py"
            driver.write_text('''import importlib.util, json, os, shlex, signal, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("bench", os.environ["HARNESS_PATH"])
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
bench.server_command = lambda arm: "exec " + shlex.join([sys.executable, "-c",
    "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
child = bench.start_server({}, Path(os.environ["TEST_ROOT"]) / "server.log")
Path(os.environ["TEST_ROOT"], "child.json").write_text(json.dumps({
    "pid": child.pid, "pgid": os.getpgid(child.pid), "parent_pgid": os.getpgrp(), "mode": bench.MODE}))
while True:
    time.sleep(60)
''', encoding="utf-8")
            commands = {
                "python3": f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(driver))}\n",
                "timeout": f"#!/bin/sh\nshift 3\nexec {shlex.quote(shutil.which('timeout'))} "
                           '--signal=INT --kill-after=0.2s 2s "$@"\n',
                "sudo": '#!/bin/sh\nshift\nexec "$@"\n',
                "systemctl": f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
root = Path(os.environ["TEST_ROOT"])
if sys.argv[1] == "start":
    child = json.loads((root / "child.json").read_text())
    stat = Path(f"/proc/{child['pid']}/stat")
    child["state_at_restore"] = stat.read_text().split()[2] if stat.exists() else "gone"
    (root / "restored.json").write_text(json.dumps(child))
''',
            }
            for name, content in commands.items():
                path = root / name
                path.write_text(content, encoding="utf-8")
                path.chmod(0o755)
            env = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"],
                   "HARNESS_PATH": str(MODULE_PATH.resolve()), "TEST_ROOT": str(root),
                   "SERVER_BIN": "unused", "MODEL": "unused", "MODE": "baseline", "SKIP_STOP_SERVICE": "0"}
            try:
                result = subprocess.run(["bash", str(MODULE_PATH.parents[1] / "run-spec-curve.sh")],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 137, result.stderr)
                observed = json.loads((root / "restored.json").read_text())
                self.assertEqual(observed["mode"], "acceptance-curve")
                self.assertEqual(observed["pgid"], observed["parent_pgid"])
                self.assertIn(observed["state_at_restore"], ("Z", "gone"))
            finally:
                # Also clean up if a regression detaches the fake server from timeout.
                if (root / "child.json").exists():
                    child = json.loads((root / "child.json").read_text())
                    try:
                        os.kill(child["pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_scan_log_records_hard_off_trips(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            logpath = Path(tmpdir) / "server.log"
            logpath.write_text(
                "common_speculative_impl_ngram_mod: 3 dead ngram-mod fires - disabling for seq 0\n",
                encoding="utf-8",
            )

            scan = BENCH_SPEC.scan_log(logpath)

        self.assertEqual(len(scan["hard_off_lines"]), 1)
        self.assertIn("disabling for seq 0", scan["hard_off_lines"][0])

    def test_parse_rejection_records_tracks_generated_positions_per_task(self) -> None:
        text = "\n".join([
            "slot update_slots: id 0 | task 7 | accepted 1/48 draft tokens",
            "slot update_slots: id 0 | task 7 | accepted 48/48 draft tokens",
            "slot update_slots: id 0 | task 7 | accepted 37/48 draft tokens",
        ])

        records = BENCH_SPEC.parse_rejection_records(text)

        self.assertEqual([record["rejection_position"] for record in records], [1, 88])
        self.assertEqual([record["task"] for record in records], [7, 7])

    def test_gpu_fault_re_covers_i915_and_xe(self) -> None:
        faults = [
            "[  812.101] i915 0000:03:00.0: [drm] GPU HANG: ecode 12:1:85dffffb, in llama-server [4242]",
            "[  812.102] i915 0000:03:00.0: [drm] Resetting rcs0 for preemption time out",
            "[  812.103] xe 0000:03:00.0: [drm] GT0: Engine reset: engine_class=rcs, logical_mask: 0x1",
            "[  812.104] xe 0000:03:00.0: [drm] GT0: GuC load failed",
            "[  812.105] xe 0000:03:00.0: [drm] device lost",
            # matched by no other word of the pattern: spaced and past-tense timeouts, a wedged device
            "[  812.109] xe 0000:03:00.0: [drm] Tile0: GT0: Timedout job: seqno=7811, lrc_seqno=7811, flags=0x20",
            # pr_notice without a device prefix: the driver name comes after the event
            "[  812.110] Fence expiration time out i915-0000:03:00.0:test-backend-op[3758008]:1a!",
            "[  812.111] xe 0000:03:00.0: [drm] Tile0: GT0: timed out waiting for the engine to idle",
            "[  812.112] xe 0000:03:00.0: [drm] device wedged, needs recovery",
            # formats from the xe and i915 modules of kernel 7.3 with values filled in
            "[  812.113] xe 0000:03:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EACCES",
            "[  812.114] xe 0000:03:00.0: [drm] PageFault Queue (0) full, shouldn't be possible",
            "[  812.115] xe 0000:03:00.0: [drm] *ERROR* [CRTC:88:pipe A] DSB 0 GTT fault",
            "[  812.116] i915 0000:03:00.0: [drm] context llama-server[4242]: guilty 1, banned",
            "[  812.117] xe 0000:03:00.0: [drm] *ERROR* Tile0: GT0: GSC ER timed-out",
        ]
        clean = [
            "[  812.106] pci 0000:03:00.0: reset complete",
            "[  812.107] usb 1-2: reset high-speed USB device number 3 using xhci_hcd",
            "[  812.108] xe 0000:03:00.0: [drm] Found dg2/g10 (device ID 56a0) display version 13.00",
            # "fault" inside another word is no fault
            "[  812.118] xe 0000:03:00.0: [drm] Using default_page_size: 64KiB",
        ]

        for line in faults:
            self.assertTrue(BENCH_SPEC.is_gpu_fault(line), line)
        for line in clean:
            self.assertFalse(BENCH_SPEC.is_gpu_fault(line), line)

    def test_render_driver_names_the_bound_kernel_driver(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            drm = Path(root) / "class" / "drm"
            driver = Path(root) / "bus" / "pci" / "drivers" / "xe"
            (drm / "renderD128" / "device").mkdir(parents=True)
            driver.mkdir(parents=True)
            (drm / "renderD128" / "device" / "driver").symlink_to(driver)

            self.assertEqual(BENCH_SPEC.render_driver("/dev/dri/renderD128", str(drm)), "xe")
            self.assertIsNone(BENCH_SPEC.render_driver("/dev/dri/renderD129", str(drm)))

    def test_build_hashes_cover_every_library_of_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            bin_dir = Path(root)
            exe = bin_dir / "llama-server"
            exe.write_bytes(b"server")
            (bin_dir / "libllama-server-impl.so").write_bytes(b"impl")
            (bin_dir / "libllama.so.0.5.0").write_bytes(b"llama a")
            (bin_dir / "libllama.so.0").symlink_to("libllama.so.0.5.0")
            (bin_dir / "libllama.so").symlink_to("libllama.so.0")
            (bin_dir / "test-foo").write_bytes(b"not loaded by the server")

            hashes = BENCH_SPEC.build_hashes(exe)
            # one entry per file: the symlinks name the same library
            self.assertEqual(sorted(hashes), ["libllama-server-impl.so", "libllama.so.0.5.0", "llama-server"])
            # a change confined to a core library shows up although the server binary is unchanged
            (bin_dir / "libllama.so.0.5.0").write_bytes(b"llama b")
            changed = BENCH_SPEC.build_hashes(exe)
            self.assertEqual(changed["llama-server"], hashes["llama-server"])
            self.assertNotEqual(changed["libllama.so.0.5.0"], hashes["libllama.so.0.5.0"])

    def test_workload_mismatches_name_pairs_that_generated_different_tokens(self) -> None:
        def launch(*prompts: tuple[str, list[str]]) -> dict:
            return {"prompts": [{"id": pid, "runs": [{"token_sha256": h} for h in hashes]} for pid, hashes in prompts]}

        a = [launch(("p1", ["x", "x"]), ("p2", ["y"])), launch(("p1", ["x", "x"]), ("p2", ["y"]))]
        same = [launch(("p2", ["y"]), ("p1", ["x", "x"])), launch(("p1", ["x", "x"]), ("p2", ["y"]))]
        self.assertEqual(BENCH_SPEC.workload_mismatches(a, same, ["p1", "p2"]), [])

        # the second pair generated another stream for p1, so its delta mixes speed with workload
        other = [launch(("p1", ["x", "x"]), ("p2", ["y"])), launch(("p1", ["x", "z"]), ("p2", ["y"]))]
        self.assertEqual(BENCH_SPEC.workload_mismatches(a, other, ["p1", "p2"]), [{"launch": 1, "prompt": "p1"}])
        # a prompt missing on one side does not count as matched
        self.assertEqual(BENCH_SPEC.workload_mismatches(a, [launch(("p1", ["x", "x"])), a[1]], ["p1", "p2"]),
                         [{"launch": 0, "prompt": "p2"}])

    def test_argmax_evidence_counts_rows_over_every_run(self) -> None:
        launches = [{"prompts": [{"id": "p1", "runs": [{"verifier_rows": 4, "verifier_rows_with_argmax": 1},
                                                       {"verifier_rows": 4, "verifier_rows_with_argmax": 4}]}]},
                    {"prompts": [{"id": "p1", "runs": [{"verifier_rows": 2, "verifier_rows_with_argmax": 0}]}]}]
        self.assertEqual(BENCH_SPEC.argmax_evidence(launches), {"rows": 10, "rows_with_argmax": 5})
        # a summary from before the count has no count: unknown, not zero rows with evidence
        launches[1]["prompts"][0]["runs"][0].pop("verifier_rows_with_argmax")
        self.assertEqual(BENCH_SPEC.argmax_evidence(launches), {"rows": 10, "rows_with_argmax": None})

    def test_kmsg_lines_since_returns_only_appended_lines(self) -> None:
        self.assertEqual(BENCH_SPEC.kmsg_lines_since(["a", "b"], ["a", "b", "c"]), ["c"])
        self.assertEqual(BENCH_SPEC.kmsg_lines_since(["a", "b"], ["a", "b"]), [])
        # the ring buffer dropped its oldest lines while the run appended new ones
        self.assertEqual(BENCH_SPEC.kmsg_lines_since(["a", "b", "c"], ["c", "d", "e"]), ["d", "e"])
        self.assertEqual(BENCH_SPEC.kmsg_lines_since(["a", "b", "a", "b"], ["b", "a", "b", "c"]), ["c"])

    def test_kmsg_lines_since_is_indeterminate_without_overlap(self) -> None:
        # wrapped past the first read, cleared, or nothing to anchor on
        self.assertIsNone(BENCH_SPEC.kmsg_lines_since(["a", "b"], ["x", "y"]))
        self.assertIsNone(BENCH_SPEC.kmsg_lines_since(["a", "b"], []))
        self.assertIsNone(BENCH_SPEC.kmsg_lines_since([], ["a"]))

    def test_new_gpu_faults_survives_eviction_of_an_identical_old_fault(self) -> None:
        fault = "xe 0000:03:00.0: [drm] GT0: Engine reset: engine_class=rcs"
        before = [fault, "usb 1-2: new device"]
        after = ["usb 1-2: new device", fault]

        # counting fault lines sees one before and one after and reports nothing new
        self.assertEqual(BENCH_SPEC.new_gpu_faults(before, after), [fault])
        self.assertEqual(BENCH_SPEC.new_gpu_faults(before, before), [])
        self.assertIsNone(BENCH_SPEC.new_gpu_faults(None, after))
        self.assertIsNone(BENCH_SPEC.new_gpu_faults(before, None))
        self.assertIsNone(BENCH_SPEC.new_gpu_faults(before, ["unrelated"]))

    def test_gpu_holders_only_clears_an_empty_client_list(self) -> None:
        import gpu_tenancy
        with mock.patch.object(BENCH_SPEC, "probe_holders", return_value=[]):
            self.assertEqual(BENCH_SPEC.gpu_holders(), [])
        holder = gpu_tenancy.DrmClient("Xorg", 2840, 0, 0, 7, active=False)
        with mock.patch.object(BENCH_SPEC, "probe_holders", return_value=[holder]):
            self.assertEqual(BENCH_SPEC.gpu_holders(), [holder.describe()])
        # an unreadable list (no sudo, missing node, changed format) counts as held
        with mock.patch.object(BENCH_SPEC, "probe_holders",
                               side_effect=gpu_tenancy.TenancyProbeError("sudo: a password is required")):
            self.assertTrue(BENCH_SPEC.gpu_holders())

    def test_launch_problems_names_what_makes_a_launch_unusable(self) -> None:
        good = {"error": None, "spec_stats_missing": False,
                "prompts": [{"id": "p", "tg_median": 12.0, "all_verifier_invariants_ok": True}]}
        self.assertEqual(BENCH_SPEC.launch_problems(good), [])

        self.assertEqual(BENCH_SPEC.launch_problems({"error": "health_timeout", "prompts": []}), ["health_timeout"])
        # a speculative arm that never drafted measures something else than it claims
        self.assertEqual(BENCH_SPEC.launch_problems({**good, "spec_stats_missing": True}), ["no draft statistics"])
        # a generated token that is not the target's argmax, or a non-finite log-probability
        bad_tokens = {**good, "prompts": [{"id": "p", "tg_median": 12.0, "all_verifier_invariants_ok": False}]}
        self.assertEqual(BENCH_SPEC.launch_problems(bad_tokens), ["p: response failed the target-argmax verifier"])
        no_timing = {**good, "prompts": [{"id": "p", "tg_median": None, "all_verifier_invariants_ok": True}]}
        self.assertEqual(BENCH_SPEC.launch_problems(no_timing), ["p: no timings"])

    def test_library_path_has_no_empty_entry(self) -> None:
        self.assertEqual(BENCH_SPEC.library_path("/build/bin", "/opt/lib:/usr/lib"), "/build/bin:/opt/lib:/usr/lib")
        # an empty entry anywhere would make the loader search the current directory
        self.assertEqual(BENCH_SPEC.library_path("/build/bin", ""), "/build/bin")
        for inherited in ("/opt/lib:", ":/opt/lib", "/opt/lib::"):
            self.assertEqual(BENCH_SPEC.library_path("/build/bin", inherited), "/build/bin:/opt/lib", inherited)
        self.assertEqual(BENCH_SPEC.library_path("/build/bin", "/opt/lib::/other"), "/build/bin:/opt/lib:/other")

    def test_run_arm_fails_the_launch_when_the_warmup_fails(self) -> None:
        arm = {"name": "a", "kv": "q8_0", "spec_label": "none"}
        prompts = [{"id": "p1", "messages": [{"role": "user", "content": "hi"}]}]
        good = {"content": "ok", "tokens": [11], "timings": {"predicted_n": 1},
                "completion_probabilities": [{"id": 11, "logprob": -0.1, "top_logprobs": [{"id": 11, "logprob": -0.1}]}]}
        bad = {"content": "ok", "tokens": [11], "timings": {"predicted_n": 1},
               "completion_probabilities": [{"id": 11, "logprob": -0.1, "top_logprobs": [{"id": 12, "logprob": -0.05}]}]}

        def launch(warmup: Any) -> tuple[dict, mock.Mock]:
            run_prompt = mock.Mock(return_value={"id": "p1", "tg_median": 10.0, "accept_rate_median": None,
                                                 "completion_tokens": 1, "draft_reported": False})
            with mock.patch.multiple(BENCH_SPEC, start_server=mock.Mock(), stop_server=mock.Mock(),
                                     wait_health=mock.Mock(return_value=True),
                                     apply_chat_template=mock.Mock(return_value="prompt"),
                                     post_completion=mock.Mock(**warmup), run_prompt=run_prompt,
                                     scan_log=mock.Mock(return_value={})), \
                    mock.patch.object(BENCH_SPEC.time, "sleep"):
                return BENCH_SPEC.run_arm(arm, prompts), run_prompt

        # a request error: the first measured request would absorb the JIT work the warmup removes
        result, run_prompt = launch({"side_effect": OSError("connection reset")})
        self.assertIn("warmup", result["error"])
        run_prompt.assert_not_called()
        self.assertTrue(BENCH_SPEC.launch_problems(result))
        # a response that fails the verifier fails the launch as a measured one would
        result, run_prompt = launch({"return_value": bad})
        self.assertIn("warmup", result["error"])
        run_prompt.assert_not_called()
        # a clean warmup goes on to the measured prompts
        result, run_prompt = launch({"return_value": good})
        self.assertIsNone(result["error"])
        run_prompt.assert_called_once()

    def test_run_ab_refuses_equal_arm_names(self) -> None:
        # both arms would share one launch list, and one arm's launches could stand in for the other's
        arms = [{"name": "x", "server_bin": "/nonexistent/a/llama-server"},
                {"name": "x", "server_bin": "/nonexistent/b/llama-server"}]
        self.assertEqual(BENCH_SPEC.run_ab(arms, []), BENCH_SPEC.EXIT_USAGE)

    def test_scan_log_takes_flash_attention_evidence_from_runtime_lines_only(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "server.log"
            log.write_text("load_model: loading model '/models/Qwen3.8-Flash-Next-IQ1_M.gguf'\n"
                           "llama_context: flash_attn    = enabled\n", encoding="utf-8")
            self.assertEqual(BENCH_SPEC.scan_log(log)["fa_lines"], ["llama_context: flash_attn    = enabled"])

    def test_resolved_libraries_parse_ldd(self) -> None:
        ldd = ("\tlinux-vdso.so.1 (0x00007ffd)\n"
               "\tlibllama.so.0 => /build/bin/libllama.so.0 (0x00007f00)\n"
               "\tlibggml-sycl.so.0 => not found\n"
               "\t/lib64/ld-linux-x86-64.so.2 (0x00007f01)\n")
        with mock.patch.object(BENCH_SPEC.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=ldd)):
            self.assertEqual(BENCH_SPEC.resolved_libraries(Path("/build/bin/llama-server"), "/build/bin"),
                             {"libllama.so.0": "/build/bin/libllama.so.0", "libggml-sycl.so.0": "not found"})
        with mock.patch.object(BENCH_SPEC.subprocess, "run", side_effect=OSError("no ldd")):
            self.assertIsNone(BENCH_SPEC.resolved_libraries(Path("/build/bin/llama-server"), "/build/bin"))

    def test_build_hashes_follow_core_libraries_resolved_elsewhere(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            bin_dir, elsewhere = Path(root) / "bin", Path(root) / "lib"
            bin_dir.mkdir()
            elsewhere.mkdir()
            exe = bin_dir / "llama-server"
            exe.write_bytes(b"server")
            (elsewhere / "libllama.so.0").write_bytes(b"llama")
            (elsewhere / "libsycl.so.8").write_bytes(b"runtime")
            resolved = {"libllama.so.0": str(elsewhere / "libllama.so.0"), "libsycl.so.8": str(elsewhere / "libsycl.so.8")}

            hashes = BENCH_SPEC.build_hashes(exe, resolved)
            # llama and ggml code loaded from outside the build is hashed under its path, the runtime is not
            self.assertIn(str(elsewhere / "libllama.so.0"), hashes)
            self.assertNotIn(str(elsewhere / "libsycl.so.8"), hashes)

    def test_run_ab_refuses_a_launch_count_that_cannot_balance_the_order(self) -> None:
        arms = [{"name": "a", "server_bin": "/nonexistent/a/llama-server"},
                {"name": "b", "server_bin": "/nonexistent/b/llama-server"}]
        # an odd number of AB pairs leaves one arm earlier on average, so drift biases the delta
        for launches in (0, -1, 1, 3):
            with mock.patch.object(BENCH_SPEC, "LAUNCHES", launches), \
                    mock.patch.object(BENCH_SPEC, "resolved_libraries",
                                      side_effect=AssertionError("ran past the launch count check")):
                self.assertEqual(BENCH_SPEC.run_ab(arms, []), BENCH_SPEC.EXIT_USAGE, launches)

    def test_run_ab_refuses_a_driver_other_than_xe_or_i915(self) -> None:
        arms = [{"name": "a", "server_bin": "/nonexistent/a/llama-server"},
                {"name": "b", "server_bin": "/nonexistent/b/llama-server"}]
        # a run that cannot be told xe from i915 is no baseline for either (AGENTS.md, "Kernel Driver"), and the
        # fault gate knows only those two drivers: another GPU's faults would pass it
        for driver in (None, "amdgpu", "nouveau"):
            with mock.patch.object(BENCH_SPEC, "LAUNCHES", 2), \
                    mock.patch.object(BENCH_SPEC, "resolved_libraries", return_value={}), \
                    mock.patch.object(BENCH_SPEC, "render_driver", return_value=driver), \
                    mock.patch.object(gf, "snapshot_kernel_log", side_effect=AssertionError("ran past the driver check")):
                self.assertEqual(BENCH_SPEC.run_ab(arms, []), BENCH_SPEC.EXIT_USAGE, driver)

    def test_run_ab_rejects_unreadable_baseline_before_launch(self) -> None:
        arms = [{"name": name, "server_bin": f"/nonexistent/{name}/llama-server"} for name in ("a", "b")]
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.multiple(BENCH_SPEC, LAUNCHES=2, RESULTS=Path(root), OUT_TAG="",
                                    resolved_libraries=mock.Mock(return_value={}),
                                    render_driver=mock.Mock(return_value="xe"),
                                    gpu_holders=mock.Mock(side_effect=AssertionError("ran past the baseline"))), \
                mock.patch.object(gf, "render_bdf", return_value=None), \
                mock.patch.object(gf, "snapshot_kernel_log",
                                  return_value=gf.LogSnapshot("unavailable", error="unreadable_log")):
            self.assertEqual(BENCH_SPEC.run_ab(arms, []), 1)
            summary = json.loads((Path(root) / "summary_ab.json").read_text())
            self.assertEqual(summary["kernel_gpu_fault_status"], "unknown")
            self.assertIsNone(summary["dmesg_new_gpu_faults"])

    def test_fault_artifacts_exclude_unrelated_logs_and_bound_evidence(self) -> None:
        before = gf.LogSnapshot("dmesg", ("private baseline",))
        faults = ("xe reset",) * (gf.MAX_FAULT_LINES + 1)
        after = gf.LogSnapshot("dmesg", (*before.lines, "private endpoint", *faults))
        with tempfile.TemporaryDirectory() as root, mock.patch.object(gf, "render_bdf", return_value=None), \
                mock.patch.object(gf, "snapshot_kernel_log", side_effect=[before, after]) as capture:
            log = Path(root) / "arm.log"
            report = BENCH_SPEC.finish_fault_window(BENCH_SPEC.start_fault_window(log), log)
            capture.assert_called_with(before=before)
            self.assertEqual(report.faults, faults)
            self.assertNotIn("private", log.with_suffix(".dmesg-before.txt").read_text())
            text = log.with_suffix(".dmesg-after.txt").read_text()
            self.assertNotIn("private", text)
            self.assertEqual(len(json.loads(text)["faults"]), gf.MAX_FAULT_LINES)

    def test_unknown_fault_artifact_keeps_partial_matches_separate(self) -> None:
        before = gf.LogSnapshot("dmesg", ("old context",))
        after = gf.LogSnapshot("dmesg", ("new context", "xe reset"))
        with tempfile.TemporaryDirectory() as root, mock.patch.object(gf, "render_bdf", return_value=None), \
                mock.patch.object(gf, "snapshot_kernel_log", return_value=after):
            log = Path(root) / "arm.log"
            BENCH_SPEC.finish_fault_window(before, log)
            saved = json.loads(log.with_suffix(".dmesg-after.txt").read_text())
            self.assertEqual(saved["kernel_gpu_fault_status"], "unknown")
            self.assertIsNone(saved["faults"])
            self.assertEqual(saved["kernel_gpu_fault_observed_lines"], ["xe reset"])

    def test_launch_order_is_balanced_only_for_an_even_count(self) -> None:
        self.assertEqual(BENCH_SPEC.launch_order(4), [(0, 1), (1, 0), (0, 1), (1, 0)])
        for launches, balanced in ((1, False), (2, True), (3, False), (4, True)):
            first = [pair[0] for pair in BENCH_SPEC.launch_order(launches)]
            self.assertEqual(first.count(0) == first.count(1), balanced, launches)

    def test_ab_exit_code_fails_closed_on_an_unevaluated_fault_gate(self) -> None:
        self.assertEqual(BENCH_SPEC.ab_exit_code(True, []), 0)
        self.assertEqual(BENCH_SPEC.ab_exit_code(True, ["xe 0000:03:00.0: [drm] GT0: Engine reset"]), 1)
        self.assertEqual(BENCH_SPEC.ab_exit_code(True, None), 1)
        self.assertEqual(BENCH_SPEC.ab_exit_code(False, []), 1)


if __name__ == "__main__":
    unittest.main()
