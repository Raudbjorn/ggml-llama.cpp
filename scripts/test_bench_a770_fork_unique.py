#!/usr/bin/env python3
"""Unit tests for the Arc A770 product campaign harness."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("bench-a770-fork-unique.py")
SPEC = importlib.util.spec_from_file_location("bench_a770_fork_unique", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load benchmark harness: {SCRIPT_PATH}")
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)

import bench_submission

GRAPH_LOG = (
    "GGML_SYCL_GRAPH_PROFILE: graph_calls=2 replay_calls=7 gen_rerecords=0 direct_calls=1 "
    "nodes=500 record_us=42 finalize_calls=1 finalize_us=12 update_calls=1 "
    "update_fallbacks=0 update_us=17 submit_us=100 wait_us=3000 direct_enqueue_us=25\n"
)



def bench_result(
    pp: float | None, tg: float | None, build_commit: str | None = None
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    if pp is not None:
        rows.append(
            {
                "n_prompt": 512,
                "n_gen": 0,
                "avg_ts": pp,
                "build_commit": build_commit,
            }
        )
    if tg is not None:
        rows.append(
            {
                "n_prompt": 0,
                "n_gen": 128,
                "avg_ts": tg,
                "build_commit": build_commit,
            }
        )
    return {
        "ok": True,
        "returncode": 0,
        "elapsed_s": 0.1,
        "stdout": json.dumps(rows),
        "stderr": "",
    }


class ProductCampaignTests(unittest.TestCase):
    def test_parses_library_fa_routes(self) -> None:
        # fattn.cpp emits both library routes; dropping them hides prefill dispatch.
        for route in ("MKL", "ONEDNN"):
            with self.subTest(route=route):
                logs = (
                    f"GGML_SYCL_FA_ROUTE: route={route} phase=prefill q_tokens=512 "
                    "head_dim=128 gqa=4 type_k=q8_0 type_v=q8_0 "
                    "k_quants_first=0 v_quants_first=0\n"
                )
                records = HARNESS._parse_fa_route_records(logs)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["route"], route)
                self.assertEqual(records[0]["phase"], "prefill")

    def test_runtime_packages_include_git_variants_without_unrelated_packages(self) -> None:
        captured = {
            "argv": ["pacman", "-Q"], "returncode": 0, "stderr": "",
            "stdout": (
                "intel-compute-runtime-git 22.43.test\n"
                "intel-graphics-compiler 1:2.41.10-1\n"
                "level-zero-loader-git 1.34.0.test\n"
                "unrelated-package 1.0\n"
            ),
        }
        with mock.patch.object(HARNESS, "_capture_command", return_value=captured):
            result = HARNESS._runtime_package_versions()
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["stdout"], captured["stdout"].replace("unrelated-package 1.0\n", ""))

    def test_runtime_packages_preserve_query_errors(self) -> None:
        captured = {"argv": ["pacman", "-Q"], "returncode": -1, "stdout": "", "stderr": "pacman unavailable"}
        with mock.patch.object(HARNESS, "_capture_command", return_value=captured):
            self.assertEqual(HARNESS._runtime_package_versions(), captured)

    def test_selects_pp512_and_tg128_rows(self) -> None:
        rows = [
            {"n_prompt": 64, "n_gen": 0, "avg_ts": 999.0},
            {"n_prompt": 512, "n_gen": 1, "avg_ts": 777.0},
            {"n_prompt": 1, "n_gen": 128, "avg_ts": 666.0},
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 101.5},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 12.25},
        ]
        selected = HARNESS._select_product_rows(rows)
        self.assertEqual(selected["pp512"], rows[3])
        self.assertEqual(selected["tg128"], rows[4])

    def test_parses_structured_fa_route_records(self) -> None:
        logs = (
            "GGML_SYCL_FA_ROUTE: route=TILE phase=prefill q_tokens=512 "
            "head_dim=128 gqa=4 type_k=q8_0 type_v=q8_0 "
            "k_quants_first=0 v_quants_first=0\n"
            "GGML_SYCL_FA_ROUTE: route=VEC phase=decode q_tokens=1 "
            "head_dim=128 gqa=4 type_k=q8_0 type_v=q8_0 "
            "k_quants_first=1 v_quants_first=1\n"
            "GGML_SYCL_FA_ROUTE: route=Q8_GQA phase=decode q_tokens=1 "
            "head_dim=128 gqa=8 type_k=q8_0 type_v=q8_0 "
            "k_quants_first=1 v_quants_first=1\n"
        )
        self.assertEqual(
            HARNESS._parse_fa_route_records(logs),
            [
                {
                    "route": "TILE",
                    "phase": "prefill",
                    "q_tokens": 512,
                    "head_dim": 128,
                    "gqa": 4,
                    "type_k": "q8_0",
                    "type_v": "q8_0",
                    "k_quants_first": False,
                    "v_quants_first": False,
                },
                {
                    "route": "VEC",
                    "phase": "decode",
                    "q_tokens": 1,
                    "head_dim": 128,
                    "gqa": 4,
                    "type_k": "q8_0",
                    "type_v": "q8_0",
                    "k_quants_first": True,
                    "v_quants_first": True,
                },
                {
                    "route": "Q8_GQA",
                    "phase": "decode",
                    "q_tokens": 1,
                    "head_dim": 128,
                    "gqa": 8,
                    "type_k": "q8_0",
                    "type_v": "q8_0",
                    "k_quants_first": True,
                    "v_quants_first": True,
                },
            ],
        )

    def test_parses_structured_fa_profile_records(self) -> None:
        logs = (
            "GGML_SYCL_FA_PROFILE: route=VEC layout=quants-first launches=4096 "
            "conversion_us=0 conversion_bytes=0 stage1_us=123456 combine_us=789 "
            "gqa=4 repeated_packed_kv_bytes=987654321\n"
        )
        self.assertEqual(
            HARNESS._parse_fa_profile_records(logs),
            [
                {
                    "route": "VEC",
                    "layout": "quants-first",
                    "launches": 4096,
                    "conversion_us": 0,
                    "conversion_bytes": 0,
                    "stage1_us": 123456,
                    "combine_us": 789,
                    "gqa": 4,
                    "repeated_packed_kv_bytes": 987654321,
                }
            ],
        )

    def test_parses_structured_graph_profile_records(self) -> None:
        logs = (
            "GGML_SYCL_GRAPH_PROFILE: graph_calls=128 direct_calls=0 nodes=16384 "
            "prepare_us=100 record_us=2000 finalize_calls=1 finalize_us=20 "
            "update_calls=127 update_fallbacks=0 update_us=3000 submit_us=400 "
            "wait_us=500000 direct_enqueue_us=0\n"
        )
        self.assertEqual(
            HARNESS._parse_graph_profile_records(logs),
            [
                {
                    "graph_calls": 128,
                    "direct_calls": 0,
                    "nodes": 16384,
                    "prepare_us": 100,
                    "record_us": 2000,
                    "finalize_calls": 1,
                    "finalize_us": 20,
                    "update_calls": 127,
                    "update_fallbacks": 0,
                    "update_us": 3000,
                    "submit_us": 400,
                    "wait_us": 500000,
                    "direct_enqueue_us": 0,
                }
            ],
        )

    def test_current_graph_profile_in_both_runners(self) -> None:
        records = HARNESS._parse_graph_profile_records(GRAPH_LOG)
        self.assertEqual(records, bench_submission.parse_server_log(GRAPH_LOG)["graph_profile_records"])
        self.assertEqual(records[0]["replay_calls"], 7)
        self.assertEqual(records[0]["gen_rerecords"], 0)
        self.assertEqual(records[0]["replay_share"], 0.7)
        self.assertNotIn("prepare_us", records[0])
        empty = GRAPH_LOG.replace("calls=2", "calls=0").replace("calls=7", "calls=0").replace("calls=1", "calls=0")
        self.assertIsNone(HARNESS._parse_graph_profile_records(empty)[0]["replay_share"])
        self.assertEqual(HARNESS._parse_graph_profile_records(GRAPH_LOG.split("wait_us")[0]), [])
        for arm, enabled in (("graph-on", "1"), ("graph-off", "0"), ("batch-16", "0"), ("batch-64", "0")):
            self.assertEqual(bench_submission.arm_environment(arm, False)["GGML_SYCL_ENABLE_GRAPH"], enabled)

    def test_gpu_fault_gate_handles_both_driver_orders(self) -> None:
        for line in ("Fence expiration time out i915-0000:03:00.0", "xe: Timedout job",
                     "xe: page fault", "fault response: unsuccessful (xe)", "i915 hung"):
            self.assertRegex(line, HARNESS.DMESG_RE)
        self.assertNotRegex("fixed a page fault", HARNESS.DMESG_RE)

    def test_compare_rotates_fa_and_rejects_incomplete_campaigns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.gguf").write_bytes(b"gguf")
            bench = root / "llama-bench"
            bench.touch(mode=0o755)
            provenance = {"repository_commit": {"returncode": 0, "stdout": "a" * 40},
                          "sycl_ls": {"returncode": 0, "stdout": "Intel Arc A770"}}

            def dmesg(path):
                # "aged": a pre-existing fault line leaves the rolling window mid-campaign.
                path.write_text("xe: Timedout job" if failure == "fault" and calls else
                                "xe: Timedout job" if failure == "aged" and not calls else "")
                return 0

            def simulate(argv, env, timeout_s):
                parallel = int(env.get("GGML_SYCL_MKL_FA_PARALLEL", "0"))
                tile = env["GGML_SYCL_ENABLE_MKL_FA"] == "0"
                calls.append("tile" if tile else "parallel" if parallel else "serial")
                self.assertEqual(bool(env.get("GGML_SYCL_FA_PROFILE")), len(calls) <= 3)
                self.assertEqual(env["SYCL_CACHE_PERSISTENT"], "0" if failure == "fit" else "1")
                row = dict(n_prompt=512, n_gen=0, n_depth=8192, devices="SYCL0", flash_attn=1, moe_cache="off",
                           n_gpu_layers=99, tensor_buft_overrides="none", n_threads=12, build_commit="a" * 9,
                           type_k="q8_0", type_v="q8_0", avg_ts=100 + 10 * parallel if len(calls) > 3 else 1)
                if len(calls) == 5:
                    if failure == "placement":
                        row["n_gpu_layers"] = 20
                    if failure == "revision":
                        row["build_commit"] = "b" * 9
                    if failure == "skipped":
                        row["n_prompt"] = 0
                kv_tokens = 8192 if failure == "prefix" else 8704
                route = "TILE" if tile else "MKL"
                log = (f"GGML_SYCL_FA_ROUTE: route={route} phase=prefill q_tokens=512 head_dim=128 gqa=4 "
                       f"type_k=q8_0 type_v=q8_0 k_quants_first=1 v_quants_first=1 kv_tokens={kv_tokens}\n")
                if not tile and not (failure == "unavailable" and parallel):
                    log += (f"GGML_SYCL_MKL_FA: parallel={parallel} accumulate=0 combine_heads=0 "
                            f"q_tokens=512 kv_tokens={kv_tokens} q_tile=2048\n")
                if failure == "fit":
                    self.assertEqual(bool(env.get("GGML_SYCL_MEMTRACE")), len(calls) <= 3)
                    self.assertIn("-fitt", argv)
                    log += "[SYCL-MEMTRACE] peak grew: allocated 345 MiB, peak  456 MiB\n"
                    log += "[SYCL-MEMTRACE] buffer allocated 200 MiB, peak  300 MiB\n"
                ok = not (failure == "nonzero" and len(calls) == 6)
                return dict(ok=ok, returncode=0 if ok else 1, stdout=json.dumps([row]), stderr=log if "-v" in argv else "")

            for failure in ("none", "fit", "unavailable", "nonzero", "prefix", "placement", "revision", "skipped", "fault", "aged"):
                out = root / failure
                argv = [str(SCRIPT_PATH), "--campaign", "compare", "--experiment", "fa", "--bin-dir", td,
                        "--model", str(root / "model.gguf"), "--out-dir", str(out), "--depths", "8192"]
                environ = {}
                if failure == "fit":
                    argv += ["--fit-target", "3072", "--fit-ctx", "131072"]
                    environ["SYCL_CACHE_PERSISTENT"] = "0"
                calls = []
                with self.subTest(failure=failure), mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(HARNESS.os.environ, environ, clear=True), \
                     mock.patch.object(HARNESS, "check_sole_tenancy"), \
                     mock.patch.object(HARNESS, "_capture_command", return_value={"stdout": "/drivers/xe"}), \
                     mock.patch.object(HARNESS, "capture_dmesg", side_effect=dmesg), \
                     mock.patch.object(HARNESS, "collect_product_provenance", return_value=provenance), \
                     mock.patch.object(HARNESS, "run", side_effect=simulate):
                    rc = HARNESS.main()
                    summary = out / "compare.json"
                    if failure in ("none", "fit", "aged"):
                        self.assertEqual(rc, 0)
                        if failure == "fit":
                            diag = json.loads((out / "d8192-serial-rep0.json").read_text())
                            self.assertEqual(diag["sycl_tracked_peak_mib"], 456)
                        self.assertEqual(calls[:6], ["serial", "parallel", "tile", "parallel", "tile", "serial"])
                        self.assertEqual(len(calls), 21)
                        cell = json.loads(summary.read_text())["cells"][0]
                        self.assertEqual(cell["paired"]["parallel"]["n"], 6)
                        self.assertAlmostEqual(cell["paired"]["parallel"]["pct_mean"], 10)
                        self.assertEqual(cell["tokens_per_second"]["serial"], [100] * 6)
                    else:
                        self.assertEqual(rc, 1)
                        self.assertFalse(summary.exists())

    def test_compare_requires_profile_evidence(self) -> None:
        decode = ("GGML_SYCL_FA_ROUTE: route=VEC phase=decode q_tokens=1 head_dim=128 gqa=4 "
                  "type_k=q8_0 type_v=q8_0 k_quants_first=1 v_quants_first=1 kv_tokens=256\n")
        tile = ("GGML_SYCL_FA_ROUTE: route=TILE phase=prefill q_tokens=512 head_dim=128 gqa=4 "
                "type_k=q8_0 type_v=q8_0 k_quants_first=1 v_quants_first=1 kv_tokens=512\n")
        for experiment, arm, log in (
            ("graph", "graph", GRAPH_LOG),
            ("grf", "large", tile + "GGML_SYCL_FA_GEOMETRY: route=TILE phase=prefill launches=3 grf=256"),
            ("wg", "24", decode + "GGML_SYCL_FA_GEOMETRY: route=VEC phase=decode launches=3 max_wg_per_cu=24"),
            ("kv", "quants", decode),
            ("turbo3", "packed", decode.replace("type_v=q8_0", "type_v=turbo3") + "GGML_SYCL_TURBO3_V4: head_dim=128"),
            ("moe4", "fused", "[SYCL] MUL_MAT_ID route=mmvq type=q4_K tokens=4 reordered=1"),
            ("moe8", "stock", "[SYCL] MUL_MAT_ID route=host-grouped type=q4_K tokens=8"),
            ("mmid", "device", "[SYCL] MUL_MAT_ID route=device-grouped type=q4_K tokens=512 reordered=1"),
            ("mmid", "host", "[SYCL] MUL_MAT_ID ids_readback=64\n[SYCL] MUL_MAT_ID route=per-expert type=q4_K tokens=512"),
            ("n4", "one", "GGML_SYCL_Q4_K_ROWS: n=4 rows=1 path=mmvq unshared=0"),
            ("n8", "two", "GGML_SYCL_Q4_K_ROWS: n=8 rows=2 path=glu unshared=0"),
            ("unshared", "unshared", "GGML_SYCL_Q4_K_ROWS: n=8 rows=1 path=mmvq unshared=1"),
            ("ffn", "esimd", "GGML_SYCL_Q4_K_GLU: path=esimd\n"),
            ("ffn", "mmvq", "GGML_SYCL_Q4_K_GLU: path=esimd\nGGML_SYCL_Q4_K_GLU: path=mmvq\n"),
        ):
            sample = dict(stderr=log, graph_profile_records=HARNESS._parse_graph_profile_records(log),
                          fa_route_records=HARNESS._parse_fa_route_records(log))
            with self.subTest(experiment=experiment):
                self.assertTrue(HARNESS._confirmed_dispatch(experiment, arm, 0, sample))
                other = next(name for name in HARNESS.EXPERIMENTS[experiment][2] if name != arm)
                self.assertFalse(HARNESS._confirmed_dispatch(experiment, other, 0, sample))

    def test_product_argv_uses_supported_no_warmup_flag(self) -> None:
        argv = HARNESS._product_bench_argv(
            Path("/tmp/bin"), "model.gguf", ("f16", "f16"), 0
        )
        self.assertIn("--no-warmup", argv)
        self.assertNotIn("-no-warmup", argv)
        self.assertIn("-p", argv)
        self.assertEqual(argv[argv.index("-p") + 1], "512")

    def test_product_argv_requests_verbose_backend_env_report(self) -> None:
        # Without -v the SYCL backend never prints "Running with Environment
        # Variables", so _candidate_env_log_assertions can never bind a sample
        # to its requested env (backend_logs_key stays False for every knob).
        argv = HARNESS._product_bench_argv(
            Path("/tmp/bin"), "model.gguf", ("q8_0", "q8_0"), 4096
        )
        self.assertIn("-v", argv)

    def test_product_argv_ngl_defaults_to_99_and_is_overridable(self) -> None:
        # Qwen3-Coder-30B (~18.6 GB) cannot fully offload on a 16 GB A770 and fails
        # with UR_RESULT_ERROR_OUT_OF_HOST_MEMORY at the old hardcoded -ngl 99.
        default_argv = HARNESS._product_bench_argv(
            Path("/tmp/bin"), "model.gguf", ("q8_0", "q8_0"), 0
        )
        self.assertEqual(default_argv[default_argv.index("-ngl") + 1], "99")

        partial_argv = HARNESS._product_bench_argv(
            Path("/tmp/bin"), "model.gguf", ("q8_0", "q8_0"), 0, ngl=40
        )
        self.assertEqual(partial_argv[partial_argv.index("-ngl") + 1], "40")

    def test_tenancy_gate_passes_only_an_empty_client_list(self) -> None:
        import gpu_tenancy
        holder = gpu_tenancy.DrmClient("kwin_wayland", 4003, 0, 1000, 11, active=False)
        with mock.patch.object(HARNESS, "probe_holders", return_value=[]) as probe:
            HARNESS.check_sole_tenancy()
        probe.assert_called_once_with("/dev/dri/renderD128")
        with mock.patch.object(HARNESS, "probe_holders", return_value=[holder]), \
                self.assertRaises(HARNESS.SoleTenancyViolation) as raised:
            HARNESS.check_sole_tenancy()
        self.assertIn("kwin_wayland on card0", str(raised.exception))
        self.assertIn("idle", str(raised.exception))
        with mock.patch.object(HARNESS, "probe_holders",
                               side_effect=gpu_tenancy.TenancyProbeError("sudo: a password is required")), \
                self.assertRaises(HARNESS.SoleTenancyViolation) as raised:
            HARNESS.check_sole_tenancy()
        self.assertIn("unproven", str(raised.exception))

    def test_candidate_binary_requires_candidate_environment(self) -> None:
        argv = [
            str(SCRIPT_PATH),
            "--campaign", "product",
            "--bin-dir", "/tmp/baseline",
            "--candidate-bin-dir", "/tmp/candidate",
            "--model", "/tmp/model.gguf",
            "--out-dir", "/tmp/output",
        ]
        with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as raised:
            HARNESS.main()
        self.assertEqual(raised.exception.code, 2)

    def test_effective_env_clears_ambient_behavior_toggles(self) -> None:
        controlled = (
            "GGML_SYCL_FA_XMX",
            "GGML_SYCL_FA_FORCE_VEC_STANDARD",
            "GGML_SYCL_FA_Q8_GQA_TILE",
            "GGML_SYCL_FA_Q8_GQA_DIRECT",
            "GGML_SYCL_FA_PROFILE",
            "GGML_SYCL_TURBO_SPARSE_V",
            "GGML_SYCL_TURBO_NORM_ALPHA_V",
            "GGML_SYCL_TURBO4_NORM_ALPHA_V",
            "GGML_SYCL_Q8_KV_QUANTS_FIRST",
            "LLAMA_ENABLE_INNERQ",
            "TURBO_LAYER_ADAPTIVE",
            "TURBO_AUTO_ASYMMETRIC",
        )
        with mock.patch.dict(HARNESS.os.environ, {name: "1" for name in controlled}):
            env = HARNESS._effective_env({"GGML_SYCL_FA_Q8_GQA_TILE": "1"})

        for name in controlled:
            if name == "GGML_SYCL_FA_Q8_GQA_TILE":
                self.assertEqual(env[name], "1")
            else:
                self.assertNotIn(name, env)

    def test_environment_lists_reject_duplicate_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate name 'TEST_ARM'"):
            HARNESS._parse_env_list(
                ["TEST_ARM=baseline", "TEST_ARM=candidate"]
            )

    def test_product_input_lists_reject_empty_incomplete_and_negative_entries(self) -> None:
        for value in ("", "0,", "-1"):
            with self.subTest(depths=value), self.assertRaises(ValueError):
                HARNESS._parse_depths(value)
        for value in ("", "q8_0/q8_0,", "q8_0", "/q8_0", "q8_0/"):
            with self.subTest(kv_types=value), self.assertRaises(ValueError):
                HARNESS._parse_kv_types(value)

    def test_non_finite_timing_invalidates_aligned_samples(self) -> None:
        samples = {
            "baseline": [{"rep": 1, "pp512_ts": 100.0}],
            "candidate": [{"rep": 1, "pp512_ts": float("nan")}],
        }

        _, failures = HARNESS._align_cell_samples_by_rep(samples, [1], "pp512")

        self.assertTrue(any("non-finite" in failure for failure in failures))

    def test_product_requires_two_retained_repetitions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)
            ns.repetitions = 2

            rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, 2)
            self.assertFalse(out_dir.exists())



    def test_run_product_cell_requires_two_retained_repetitions(self) -> None:
        with self.assertRaisesRegex(ValueError, "repetitions must be >= 3"):
            HARNESS.run_product_cell(
                bin_dir=Path("bin"),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env=None,
                repetitions=2,
                timeout_s=5,
                samples_dir=Path("samples"),
                cell_idx=1,
            )

    def test_product_argv_sets_fixed_product_shape(self) -> None:
        argv = HARNESS._product_bench_argv(
            Path("/tmp/bin"), "model.gguf", ("q8_0", "q8_0"), 4096
        )

        self.assertIn("--no-warmup", argv)
        self.assertNotIn("-no-warmup", argv)
        self.assertEqual(argv[argv.index("-n") + 1], "128")
        self.assertEqual(argv[argv.index("-b") + 1], "512")
        self.assertEqual(argv[argv.index("-ub") + 1], "512")
        self.assertEqual(argv[-2:], ["-d", "4096"])

    def test_discards_sample_zero_and_pairs_baseline_candidate(self) -> None:
        calls = {"baseline": 0, "candidate": 0}

        def fake_run(argv, env_extra, timeout_s, cwd=None):
            del argv, timeout_s, cwd
            arm = "candidate" if env_extra else "baseline"
            rep = calls[arm]
            calls[arm] += 1
            offset = 10.0 if arm == "candidate" else 0.0
            return bench_result(100.0 + offset + rep, 20.0 + offset + rep)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(HARNESS, "run", side_effect=fake_run):
            cell = HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env={"TEST_ARM": "candidate"},
                repetitions=3,
                timeout_s=5,
                samples_dir=Path(td) / "samples",
                cell_idx=1,
            )

        self.assertTrue(cell["valid"])
        self.assertEqual(
            cell["metrics"]["pp512"]["retained_baseline_ts"], [101.0, 102.0]
        )
        self.assertEqual(
            cell["metrics"]["pp512"]["retained_candidate_ts"], [111.0, 112.0]
        )
        self.assertEqual(cell["metrics"]["pp512"]["paired"]["n"], 2)
        self.assertEqual(cell["metrics"]["tg128"]["paired"]["n"], 2)

    def test_graph_replay_summary_aggregates_per_arm(self) -> None:
        samples = {
            "baseline": [
                {"graph_profile_records": [
                    {"graph_calls": 2, "replay_calls": 100, "direct_calls": 0},
                ]},
                {"graph_profile_records": [
                    {"graph_calls": 1, "replay_calls": 50, "direct_calls": 3},
                ]},
            ],
            "candidate": [
                # Legacy record: no replay counter, so the share is unmeasured, not zero.
                {"graph_profile_records": [
                    {"graph_calls": 128, "direct_calls": 0},
                ]},
            ],
        }
        summary = HARNESS._graph_replay_summary(samples)
        self.assertEqual(summary["baseline"]["graph_calls"], 3)
        self.assertEqual(summary["baseline"]["replay_calls"], 150)
        self.assertEqual(summary["baseline"]["direct_calls"], 3)
        self.assertAlmostEqual(summary["baseline"]["replay_share"], 150.0 / 156.0)
        self.assertEqual(summary["candidate"]["replay_calls"], 0)
        self.assertIsNone(summary["candidate"]["replay_share"])
        empty = HARNESS._graph_replay_summary({"baseline": [{"graph_profile_records": []}]})
        self.assertIsNone(empty["baseline"]["replay_share"])

    def _paired_cell(self, candidate_pp_ratio, adaptive_expansion: bool) -> dict:
        calls = {"baseline": 0, "candidate": 0}

        def fake_run(argv, env_extra, timeout_s, cwd=None):
            del argv, timeout_s, cwd
            arm = "candidate" if env_extra else "baseline"
            rep = calls[arm]
            calls[arm] += 1
            base_pp = 100.0 + rep
            base_tg = 20.0 + rep
            if arm == "candidate":
                return bench_result(base_pp * candidate_pp_ratio(rep), base_tg * 1.10)
            return bench_result(base_pp, base_tg)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(HARNESS, "run", side_effect=fake_run):
            return HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env={"TEST_ARM": "candidate"},
                repetitions=HARNESS.DEFAULT_PRODUCT_REPETITIONS,
                timeout_s=5,
                samples_dir=Path(td) / "samples",
                cell_idx=1,
                adaptive_expansion=adaptive_expansion,
            )

    # Alternating +12%/+8% pp512 gives a paired SD of about 2.2% (> 1.5%); tg128 stays +10%.
    @staticmethod
    def _noisy_ratio(rep: int) -> float:
        return 1.12 if rep % 2 else 1.08

    def test_adaptive_expansion_grows_noisy_paired_cell(self) -> None:
        cell = self._paired_cell(self._noisy_ratio, adaptive_expansion=True)
        self.assertTrue(cell["valid"])
        self.assertEqual(cell["repetitions"], HARNESS.ADAPTIVE_EXPANDED_REPETITIONS)
        expansion = cell["adaptive_expansion"]
        self.assertIsNotNone(expansion)
        self.assertEqual(expansion["initial_repetitions"], HARNESS.DEFAULT_PRODUCT_REPETITIONS)
        self.assertEqual(expansion["trigger_metric"], "pp512")
        self.assertGreater(expansion["trigger_paired_stddev_pct"], HARNESS.ADAPTIVE_PAIRED_SD_THRESHOLD_PCT)
        expanded_pairs = HARNESS.ADAPTIVE_EXPANDED_REPETITIONS - 1
        self.assertEqual(cell["metrics"]["pp512"]["paired"]["n"], expanded_pairs)
        self.assertEqual(cell["metrics"]["tg128"]["paired"]["n"], expanded_pairs)
        self.assertEqual(len(cell["samples"]["baseline"]), HARNESS.ADAPTIVE_EXPANDED_REPETITIONS)

    def test_adaptive_expansion_keeps_quiet_cell_at_initial_pairs(self) -> None:
        cell = self._paired_cell(lambda rep: 1.10, adaptive_expansion=True)
        self.assertTrue(cell["valid"])
        self.assertEqual(cell["repetitions"], HARNESS.DEFAULT_PRODUCT_REPETITIONS)
        self.assertIsNone(cell["adaptive_expansion"])
        self.assertEqual(cell["metrics"]["pp512"]["paired"]["n"], HARNESS.DEFAULT_PRODUCT_REPETITIONS - 1)

    def test_adaptive_expansion_disabled_keeps_noisy_cell_at_initial_pairs(self) -> None:
        cell = self._paired_cell(self._noisy_ratio, adaptive_expansion=False)
        self.assertTrue(cell["valid"])
        self.assertEqual(cell["repetitions"], HARNESS.DEFAULT_PRODUCT_REPETITIONS)
        self.assertIsNone(cell["adaptive_expansion"])
        self.assertEqual(cell["metrics"]["pp512"]["paired"]["n"], HARNESS.DEFAULT_PRODUCT_REPETITIONS - 1)

    def test_missing_required_row_invalidates_whole_cell(self) -> None:
        for missing_metric in ("pp512", "tg128"):
            with self.subTest(missing_metric=missing_metric):
                calls = 0

                def fake_run(argv, env_extra, timeout_s, cwd=None):
                    nonlocal calls
                    del argv, env_extra, timeout_s, cwd
                    calls += 1
                    if calls == 2 and missing_metric == "pp512":
                        return bench_result(None, 20.0)
                    if calls == 2 and missing_metric == "tg128":
                        return bench_result(100.0, None)
                    return bench_result(100.0, 20.0)

                with tempfile.TemporaryDirectory() as td, mock.patch.object(
                    HARNESS, "check_sole_tenancy"
                ), mock.patch.object(HARNESS, "run", side_effect=fake_run):
                    cell = HARNESS.run_product_cell(
                        bin_dir=Path(td),
                        model_path="model.gguf",
                        kv=("q8_0", "q8_0"),
                        depth=0,
                        baseline_env={},
                        candidate_env=None,
                        repetitions=3,
                        timeout_s=5,
                        samples_dir=Path(td) / "samples",
                        cell_idx=1,
                    )

                self.assertFalse(cell["valid"])
                for metric in cell["metrics"].values():
                    self.assertEqual(metric["retained_baseline_ts"], [])
                    self.assertEqual(metric["baseline_stats"]["n"], 0)

    def test_zero_byte_model_rejected_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.chmod(0o755)
            model = root / "empty.gguf"
            model.touch()
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)

            rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, 2)
            self.assertFalse(out_dir.exists())

    def test_tenancy_holder_returns_70(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)
            violation = HARNESS.SoleTenancyViolation(["1234 /usr/bin/gpu-user"])

            with mock.patch.object(
                HARNESS, "check_sole_tenancy", side_effect=violation
            ):
                rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, HARNESS.SOLE_TENANCY_EXIT)
            self.assertIn(
                "1234", (out_dir / "sole-tenancy-violation.txt").read_text()
            )

    def test_nonzero_sample_invalidates_cell(self) -> None:
        calls = 0

        def fake_run(argv, env_extra, timeout_s, cwd=None):
            nonlocal calls
            del argv, env_extra, timeout_s, cwd
            calls += 1
            result = bench_result(100.0, 20.0)
            if calls == 2:
                result["ok"] = False
                result["returncode"] = 3
            return result

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(HARNESS, "run", side_effect=fake_run):
            cell = HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env=None,
                repetitions=3,
                timeout_s=5,
                samples_dir=Path(td) / "samples",
                cell_idx=1,
            )

        self.assertFalse(cell["valid"])
        self.assertEqual(cell["metrics"]["pp512"]["baseline_stats"]["n"], 0)

    def test_sample_artifacts_preserve_raw_output_and_both_env_maps(self) -> None:
        prefix = "raw-prefix-" + ("x" * 5000)

        def fake_run(argv, env_extra, timeout_s, cwd=None):
            del argv, timeout_s, cwd
            result = bench_result(100.0, 20.0)
            result["stdout"] = prefix + result["stdout"]
            result["stderr"] = f"TEST_ARM: {env_extra['TEST_ARM']}\n" + ("y" * 5000) + "\n" + GRAPH_LOG
            return result

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(HARNESS, "run", side_effect=fake_run):
            samples_dir = Path(td) / "samples"
            HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={"TEST_ARM": "baseline"},
                candidate_env={"TEST_ARM": "candidate"},
                repetitions=3,
                timeout_s=5,
                samples_dir=samples_dir,
                cell_idx=1,
            )
            for sample_path in samples_dir.glob("*.json"):
                sample = json.loads(sample_path.read_text())
                self.assertTrue(sample["stdout"].startswith(prefix))
                self.assertGreater(len(sample["stderr"]), 5000)
                self.assertEqual(sample["graph_profile_records"][0]["replay_calls"], 7)
                self.assertEqual(sample["baseline_env"], {"TEST_ARM": "baseline"})
                self.assertEqual(sample["candidate_env"], {"TEST_ARM": "candidate"})

    def test_real_cell_shape_carries_build_commit_for_identity_gate(self) -> None:
        provenance = {
            "repository_commit": {
                "returncode": 0,
                "stdout": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
            }
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(
            HARNESS, "run", return_value=bench_result(100.0, 20.0, "aaaaaaaaa")
        ):
            cell = HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env={"TEST_ARM": "candidate"},
                repetitions=3,
                timeout_s=5,
                samples_dir=Path(td) / "samples",
                cell_idx=1,
            )

        self.assertEqual(
            HARNESS._build_commit_diagnostics(
                [cell], provenance, require_repository_match=True
            ),
            [],
        )

    def test_baseline_only_identity_gate_ignores_candidate_arm(self) -> None:
        provenance = {
            "repository_commit": {
                "returncode": 0,
                "stdout": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
            }
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            HARNESS, "check_sole_tenancy"
        ), mock.patch.object(
            HARNESS, "run", return_value=bench_result(100.0, 20.0, "aaaaaaaaa")
        ):
            cell = HARNESS.run_product_cell(
                bin_dir=Path(td),
                model_path="model.gguf",
                kv=("q8_0", "q8_0"),
                depth=0,
                baseline_env={},
                candidate_env=None,
                repetitions=3,
                timeout_s=5,
                samples_dir=Path(td) / "samples",
                cell_idx=1,
            )

        self.assertEqual(
            HARNESS._build_commit_diagnostics(
                [cell], provenance, require_repository_match=True
            ),
            [],
        )

    def test_env_assertion_renderer_marks_unlogged_key_unvalidated(self) -> None:
        assertions = {
            "GGML_SYCL_FFN_FUSION": {
                "requested_value": "1",
                "backend_logs_key": False,
                "candidate_samples": 36,
                "candidate_samples_with_requested_value": 0,
                "valid": True,
            }
        }

        self.assertEqual(
            HARNESS._format_candidate_env_log_assertions(assertions),
            "GGML_SYCL_FFN_FUSION=1 "
            "(not validated from backend logs; key not emitted)",
        )

    def test_build_commit_mismatch_is_rejected(self) -> None:
        cells = [
            {
                "samples": {
                    "baseline": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "b5ef0a84b"},
                                "tg128": {"build_commit": "b5ef0a84b"},
                            }
                        }
                    ],
                    "candidate": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "b5ef0a84b"},
                                "tg128": {"build_commit": "b5ef0a84b"},
                            }
                        }
                    ],
                }
            }
        ]
        provenance = {
            "repository_commit": {
                "returncode": 0,
                "stdout": "02f848c83a8aee4bfe0ce956b64cc4b9058e2bf2\n",
                "stderr": "",
            }
        }

        self.assertEqual(
            HARNESS._build_commit_diagnostics(
                cells, provenance, require_repository_match=True
            ),
            [
                "sample build_commit b5ef0a84b does not match repository "
                "commit 02f848c83a8aee4bfe0ce956b64cc4b9058e2bf2"
            ],
        )

    def test_rowless_sample_does_not_crash_build_commit_diagnostics(self) -> None:
        # A sample whose selected pp512/tg128 rows are both None (process crashed or
        # produced no matching row, e.g. OOM before any bench line printed) must not
        # raise AttributeError in the build-commit consistency check; it should simply
        # contribute no commit evidence, which the existing "no build_commit" path
        # already reports as a diagnostic.
        cells = [
            {
                "samples": {
                    "baseline": [
                        {"selected_rows": {"pp512": None, "tg128": None}},
                    ],
                }
            }
        ]
        provenance = {"repository_commit": {"returncode": 0, "stdout": "", "stderr": ""}}

        diagnostics = HARNESS._build_commit_diagnostics(
            cells, provenance, require_repository_match=False
        )
        self.assertIn("baseline samples do not report build_commit", diagnostics)

    def test_separate_binary_commits_match_their_own_arm_identity(self) -> None:
        cells = [
            {
                "samples": {
                    "baseline": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "aaaaaaaaa"}
                            }
                        }
                    ],
                    "candidate": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "bbbbbbbbb"}
                            }
                        }
                    ],
                }
            }
        ]
        provenance = {
            "repository_commit": {
                "returncode": 0,
                "stdout": "cccccccccccccccccccccccccccccccccccccccc\n",
                "stderr": "",
            }
        }

        self.assertEqual(
            HARNESS._build_commit_diagnostics(
                cells, provenance, require_repository_match=False
            ),
            [],
        )

    def test_separate_binary_arm_rejects_mixed_sample_commits(self) -> None:
        cells = [
            {
                "samples": {
                    "baseline": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "aaaaaaaaa"}
                            }
                        },
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "ccccccccc"}
                            }
                        },
                    ],
                    "candidate": [
                        {
                            "selected_rows": {
                                "pp512": {"build_commit": "bbbbbbbbb"}
                            }
                        }
                    ],
                }
            }
        ]

        self.assertEqual(
            HARNESS._build_commit_diagnostics(
                cells, {}, require_repository_match=False
            ),
            [
                "baseline samples report multiple build_commit values: "
                "aaaaaaaaa, ccccccccc"
            ],
        )

    def test_provenance_env_allowlists_relevant_prefixes_and_explicit_arm_env(self) -> None:
        # Committed provenance.json must never carry ambient workstation/session
        # state (home paths, hostnames, session/socket/PID identifiers, cloud
        # project names, ...); only variables the harness itself cares about,
        # plus whatever the caller explicitly requested for this arm.
        env = {
            "GGML_SYCL_FA_XMX": "1",
            "TURBO_AUTO_ASYMMETRIC": "0",
            "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
            "UR_L0_BATCH_SIZE": "64",
            "HOME": "/home/svnbjrn",
            "CLAUDE_CODE_SESSION_ID": "c05e83fd-5f8b-4569-b473-f448b4b572d0",
            "GOOGLE_CLOUD_PROJECT": "svnbjrn-ai",
            "SOME_EXPLICIT_ARM_KNOB": "42",
        }
        result = HARNESS._provenance_env(env, {"SOME_EXPLICIT_ARM_KNOB": "42"})
        self.assertEqual(
            result,
            {
                "GGML_SYCL_FA_XMX": "1",
                "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
                "SOME_EXPLICIT_ARM_KNOB": "42",
                "TURBO_AUTO_ASYMMETRIC": "0",
                "UR_L0_BATCH_SIZE": "64",
            },
        )
        for leaked in ("HOME", "CLAUDE_CODE_SESSION_ID", "GOOGLE_CLOUD_PROJECT"):
            self.assertNotIn(leaked, result)

    def test_q8_effective_requested_kv_bandwidth_formula(self) -> None:
        layers, heads, depth, head_dim = 32, 32, 16384, 128
        expected = 2 * layers * heads * depth * head_dim * (34 / 32)
        actual = HARNESS._effective_kv_read_bytes_per_step(
            ("q8_0", "q8_0"), depth, layers, heads, head_dim
        )
        self.assertEqual(actual, expected)
        cell = {
            "kv": ["q8_0", "q8_0"],
            "depth": depth,
            "metrics": {
                "tg128": {
                    "baseline_stats": {"median": 20.0},
                    "candidate_stats": {"median": 22.0, "n": 1},
                }
            },
        }
        HARNESS._annotate_effective_kv_bandwidth(
            cell, (layers, heads, head_dim)
        )
        self.assertEqual(cell["effective_kv_read_bytes_per_step"], expected)
        self.assertEqual(cell["effective_kv_gbps"]["baseline"], expected * 20 / 1e9)

    def test_campaign_routes_distinct_envs_and_asserts_logged_value(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            candidate_bin_dir = root / "candidate-bin"
            candidate_bin_dir.mkdir()
            candidate_bench = candidate_bin_dir / "llama-bench"
            candidate_bench.write_text("#!/bin/sh\n", encoding="utf-8")
            candidate_bench.chmod(0o755)
            bench.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)
            ns.candidate_bin_dir = str(candidate_bin_dir)
            ns.repetitions = 3
            ns.baseline_env = ["TEST_ARM=baseline"]
            ns.env = ["TEST_ARM=candidate"]
            seen_envs = []
            seen_bench_paths = []

            def fake_run(argv, env_extra, timeout_s, cwd=None):
                del timeout_s, cwd
                seen_bench_paths.append(argv[0])
                seen_envs.append(dict(env_extra))
                result = bench_result(100.0, 20.0, "aaaaaaaaa")
                result["stderr"] = f"TEST_ARM: {env_extra['TEST_ARM']}\n"
                return result

            def clean_dmesg(path, *args, **kwargs):
                del args, kwargs
                path.write_text("", encoding="utf-8")
                return 0

            with mock.patch.object(HARNESS, "check_sole_tenancy"), \
                 mock.patch.object(HARNESS, "run", side_effect=fake_run), \
                 mock.patch.object(HARNESS, "capture_dmesg", side_effect=clean_dmesg), \
                 mock.patch.object(HARNESS, "collect_product_provenance", return_value={}):
                rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, 0)
            self.assertIn({"TEST_ARM": "baseline"}, seen_envs)
            self.assertIn({"TEST_ARM": "candidate"}, seen_envs)
            self.assertIn(str(bench), seen_bench_paths)
            self.assertIn(str(candidate_bench), seen_bench_paths)
            summary = json.loads((out_dir / "product.json").read_text())
            self.assertEqual(summary["baseline_env"], {"TEST_ARM": "baseline"})
            self.assertEqual(
                summary["candidate_bin_dir"], str(candidate_bin_dir.resolve())
            )
            self.assertEqual(summary["candidate_env"], {"TEST_ARM": "candidate"})
            self.assertTrue(
                summary["candidate_env_log_assertions"]["TEST_ARM"]["valid"]
            )

    def test_new_i915_dmesg_fault_invalidates_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)
            ns.repetitions = 3
            captures = 0

            def capture(path, *args, **kwargs):
                nonlocal captures
                del args, kwargs
                captures += 1
                line = (
                    "[now] i915 GPU HANG detected\n" if captures == 2 else ""
                )
                path.write_text(line, encoding="utf-8")
                return 1 if line else 0

            with mock.patch.object(HARNESS, "check_sole_tenancy"), \
                 mock.patch.object(HARNESS, "run", return_value=bench_result(100.0, 20.0, "aaaaaaaaa")), \
                 mock.patch.object(HARNESS, "capture_dmesg", side_effect=capture), \
                 mock.patch.object(
                     HARNESS,
                     "collect_product_provenance",
                     return_value={
                         "repository_commit": {
                             "returncode": 0,
                             "stdout": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
                         }
                     },
                 ):
                rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, 1)
            summary = json.loads((out_dir / "product.json").read_text())
            self.assertFalse(summary["all_cells_valid"])
            self.assertEqual(
                summary["dmesg_new_matches"], ["[now] i915 GPU HANG detected"]
            )

    def test_capture_dmesg_falls_back_to_journalctl_k(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"
            seen_cmds: list[list[str]] = []

            def fake_runner(cmd, **kwargs):
                del kwargs
                seen_cmds.append(list(cmd))
                if cmd[0] in ("dmesg", "sudo"):
                    return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "Dec 20 12:00:00 host kernel: xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs\n",
                    "",
                )

            count = HARNESS.capture_dmesg(out_path, since="-1h", runner=fake_runner)
            self.assertEqual(count, 1)
            self.assertEqual(
                seen_cmds,
                [
                    ["dmesg", "-T", "--since", "-1h"],
                    ["sudo", "-n", "dmesg", "-T", "--since", "-1h"],
                    ["journalctl", "-k", "--since", "1 hour ago", "--no-pager"],
                ],
            )
            self.assertIn("Engine reset: engine_class=bcs", out_path.read_text(encoding="utf-8"))

    def test_capture_dmesg_falls_back_when_sudo_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"

            def fake_runner(cmd, **kwargs):
                del kwargs
                if cmd[0] == "dmesg":
                    return subprocess.CompletedProcess(cmd, 1, "", "dmesg: read kernel buffer failed")
                if cmd[0] == "sudo":
                    raise FileNotFoundError("sudo")
                return subprocess.CompletedProcess(cmd, 0, "Dec 20 12:00:00 host kernel: normal log\n", "")

            count = HARNESS.capture_dmesg(out_path, since="-30m", runner=fake_runner)
            self.assertEqual(count, 0)
            self.assertEqual(out_path.read_text(encoding="utf-8"), "")

    def test_capture_dmesg_all_sources_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"

            def fake_runner(cmd, **kwargs):
                del kwargs
                return subprocess.CompletedProcess(cmd, 1, "", f"{cmd[0]} denied")

            count = HARNESS.capture_dmesg(out_path, since="-1h", runner=fake_runner)
            self.assertEqual(count, -1)
            self.assertIn("journalctl denied", out_path.read_text(encoding="utf-8"))

    def test_capture_dmesg_rejects_missing_journal_files_on_zero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"

            def fake_runner(cmd, **kwargs):
                del kwargs
                if cmd[0] in ("dmesg", "sudo"):
                    return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")
                return subprocess.CompletedProcess(
                    cmd, 0, "-- No entries --\n", "No journal files were found.\n"
                )

            count = HARNESS.capture_dmesg(out_path, since="-1h", runner=fake_runner)
            self.assertEqual(count, -1)
            self.assertIn("No journal files were found.", out_path.read_text(encoding="utf-8"))

    def test_capture_dmesg_rejects_unprivileged_journal_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"

            def fake_runner(cmd, **kwargs):
                del kwargs
                if cmd[0] in ("dmesg", "sudo"):
                    return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "Dec 20 12:00:00 host kernel: user-only line\n",
                    "Hint: You are currently not seeing messages from other users and the system.\n",
                )

            count = HARNESS.capture_dmesg(out_path, since="-1h", runner=fake_runner)
            self.assertEqual(count, -1)
            self.assertIn("not seeing messages", out_path.read_text(encoding="utf-8"))

    def test_capture_dmesg_probes_boot_journal_when_window_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dmesg.txt"
            seen_cmds: list[list[str]] = []

            def fake_runner_no_boot_entries(cmd, **kwargs):
                del kwargs
                seen_cmds.append(list(cmd))
                if cmd[0] in ("dmesg", "sudo"):
                    return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")
                return subprocess.CompletedProcess(cmd, 0, "-- No entries --\n", "")

            count = HARNESS.capture_dmesg(out_path, since="-1h", runner=fake_runner_no_boot_entries)
            self.assertEqual(count, -1)
            self.assertIn(["journalctl", "-k", "-b", "-n", "1", "--no-pager"], seen_cmds)
            self.assertIn("no readable kernel journal entries", out_path.read_text(encoding="utf-8"))

            def fake_runner_quiet_window_with_boot_coverage(cmd, **kwargs):
                del kwargs
                if cmd[0] in ("dmesg", "sudo"):
                    return subprocess.CompletedProcess(cmd, 1, "", "Operation not permitted")
                if "-b" in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0, "Dec 20 01:00:00 host kernel: Linux version 7.3\n", ""
                    )
                return subprocess.CompletedProcess(cmd, 0, "-- No entries --\n", "")

            count_ok = HARNESS.capture_dmesg(
                out_path, since="-1h", runner=fake_runner_quiet_window_with_boot_coverage
            )
            self.assertEqual(count_ok, 0)
            self.assertEqual(out_path.read_text(encoding="utf-8"), "")

    def test_collect_product_provenance_records_sha256_driver_and_model_identity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_bytes(b"fake-llama-bench")
            sycl_lib = bin_dir / "libggml-sycl.so"
            sycl_lib.write_bytes(b"fake-libggml-sycl")
            model = root / "tiny.gguf"
            model.write_bytes(b"GGUF-model-bytes")

            with mock.patch.object(HARNESS, "_detect_gpu_driver", return_value="xe"), \
                 mock.patch.object(
                     HARNESS,
                     "_capture_command",
                     return_value={"argv": [], "returncode": 0, "stdout": "abc\n", "stderr": ""},
                 ):
                prov = HARNESS.collect_product_provenance(
                    bin_dir, bin_dir, {}, None, model_path=model
                )

            self.assertEqual(prov["driver"], "xe")
            self.assertEqual(prov["sha256"][str(bench)], HARNESS._sha256_file(bench))
            self.assertEqual(prov["sha256"][str(sycl_lib)], HARNESS._sha256_file(sycl_lib))
            self.assertEqual(prov["model_identity"]["mode"], "full_sha256")
            self.assertEqual(prov["model_identity"]["sha256"], HARNESS._sha256_file(model))
            self.assertEqual(prov["model_identity"]["size_bytes"], len(b"GGUF-model-bytes"))

            sampled = HARNESS._file_content_identity(model, full_hash_max_bytes=4, sample_chunk_bytes=4)
            self.assertEqual(sampled["mode"], "sampled_head_mid_tail_4mib")
            self.assertEqual(sampled["size_bytes"], len(b"GGUF-model-bytes"))
            self.assertIsNotNone(sampled["sha256"])

    def test_partial_model_shape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            bench = bin_dir / "llama-bench"
            bench.write_text("#!/bin/sh\n", encoding="utf-8")
            bench.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_dir = root / "output"
            ns = self.make_namespace(bin_dir, model, out_dir)
            ns.model_layers = 32

            rc = HARNESS.run_product_campaign_main(ns)

            self.assertEqual(rc, 2)
            self.assertFalse(out_dir.exists())

    @staticmethod
    def make_namespace(bin_dir: Path, model: Path, out_dir: Path) -> argparse.Namespace:
        return argparse.Namespace(
            bin_dir=str(bin_dir),
            candidate_bin_dir=None,
            model=str(model),
            out_dir=str(out_dir),
            depths="0",
            kv_types="q8_0/q8_0",
            env=[],
            baseline_env=[],
            model_layers=None,
            query_heads=None,
            head_dim=None,
            repetitions=3,
            timeout=5,
            baseline_label="stock",
            candidate_label="candidate",
        )


if __name__ == "__main__":
    unittest.main()
