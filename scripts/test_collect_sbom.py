#!/usr/bin/env python3
"""Unit tests for scripts/collect-sbom.py."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "collect-sbom.py"
SPEC = importlib.util.spec_from_file_location("collect_sbom", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SBOM = importlib.util.module_from_spec(SPEC)
sys.modules["collect_sbom"] = SBOM
SPEC.loader.exec_module(SBOM)


def offline_cli(test):
    # CLI format tests must not run sycl-ls or collect privileged host logs.
    test = mock.patch.object(SBOM, "collect_driver_and_hardware", new=lambda **kwargs: {})(test)
    test = mock.patch.object(SBOM.gf, "render_bdf", new=lambda node: None)(test)
    return mock.patch.object(SBOM.gf, "snapshot_kernel_log",
                             new=lambda **kwargs: SBOM.gf.LogSnapshot("dmesg", ("ctx",)))(test)


class CollectSbomTest(unittest.TestCase):
    def test_filter_runtime_env_allowlist_and_secret_scrubbing(self) -> None:
        raw = {
            "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
            "GGML_SYCL_ENABLE_GRAPH": "1",
            "TURBO_MOE_V_FLOOR": "1",
            "MKL_VERBOSE": "0",
            "DNNL_VERBOSE": "0",
            "ZES_ENABLE_SYSMAN": "0",
            "NEOReadDebugKeys": "1",
            "CL_JDK": "/usr/lib/jvm/jre-jetbrains",
            "HOME": "/home/alice",
            "PATH": "/usr/bin",
            "HF_TOKEN": "hf_secret",
            "LLAMA_API_KEY": "sk-secret",
            "GGML_AUTH_TOKEN": "tok",
            "ONEAPI_SECRET_VALUE": "nope",
        }
        got = SBOM.filter_runtime_env(raw)
        self.assertEqual(
            got,
            {
                "DNNL_VERBOSE": "0",
                "GGML_SYCL_ENABLE_GRAPH": "1",
                "MKL_VERBOSE": "0",
                "NEOReadDebugKeys": "1",
                "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
                "TURBO_MOE_V_FLOOR": "1",
                "ZES_ENABLE_SYSMAN": "0",
            },
        )

    def test_filter_cmdline_drops_unrelated_tokens(self) -> None:
        raw = (
            "root=UUID=1234-5678 zfs=zroot/ROOT/arch quiet splash "
            "i915.force_probe=!56a0 xe.force_probe=56a0 amd_iommu=on "
            "iommu=pt mitigations=off preempt=full"
        )
        self.assertEqual(
            SBOM.filter_cmdline(raw),
            [
                "i915.force_probe=!56a0",
                "xe.force_probe=56a0",
                "amd_iommu=on",
                "iommu=pt",
                "mitigations=off",
                "preempt=full",
            ],
        )

    def test_categorize_library(self) -> None:
        cases = {
            "/usr/lib/libigdgmm.so.12": "gmmlib",
            "/usr/lib/libigc.so.2": "igc_spirv",
            "/usr/lib/libigdfcl.so.2": "igc_spirv",
            "/usr/lib/libopencl-clang.so.22.1": "igc_spirv",
            "/usr/lib/libze_intel_gpu.so.1": "compute_runtime",
            "/usr/lib/libze_loader.so.1": "level_zero",
            "/usr/lib/libze_tracing_layer.so.1": "level_zero",
            "/opt/intel/oneapi/mkl/2026.2/lib/libmkl_sycl_blas.so.6": "oneapi_math",
            "/opt/intel/oneapi/dnnl/2026.1/lib/libdnnl.so.3": "oneapi_math",
            "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9": "sycl_compiler",
            "/opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero.so.0": "sycl_compiler",
            "/opt/intel/oneapi/tbb/2023.2/lib/libtbb.so.12": "oneapi_runtime",
            "/opt/intel/oneapi/umf/1.2/lib/libumf.so.1": "oneapi_runtime",
            "/tmp/build/bin/libggml-sycl.so.1": "project",
            "/usr/lib/libc.so.6": "system_core",
        }
        for path, expected in cases.items():
            self.assertEqual(SBOM.categorize_library(path), expected, path)

    def test_gpu_firmware_and_fault_parsing(self) -> None:
        sample = "\n".join([
            "Dec 19 01:42:57 host kernel: xe 0000:03:00.0: [drm] Found dg2/g10 (device ID 56a0) discrete display version 13.00 stepping C0",
            "Dec 19 01:42:57 host kernel: xe 0000:03:00.0: [drm] Finished loading DMC firmware i915/dg2_dmc_ver2_08.bin (v2.8)",
            "Dec 19 01:42:57 host kernel: xe 0000:03:00.0: [drm] Tile0: GT0: Using GuC firmware from i915/dg2_guc_70.bin version 70.83.0",
            "Dec 19 20:04:45 host kernel: xe 0000:03:00.0: [drm] Tile0: GT0: Engine memory CAT error: class=ccs, logical_mask: 0x1, guc_id=2",
            "Dec 19 20:05:00 host kernel: xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs",
            "Dec 19 20:06:00 host kernel: Fence expiration time out i915-0000:03:00.0:llama-bench",
            "Dec 19 20:07:00 host kernel: xe 0000:03:00.0: [drm] Timedout job: seqno=42",
        ])
        fw = SBOM.parse_gpu_firmware_from_logs(sample)
        self.assertEqual(fw["stepping"]["stepping"], "C0")
        self.assertEqual(fw["guc"]["version"], "70.83.0")
        self.assertEqual(fw["dmc"]["version"], "v2.8")

        faults = SBOM.count_gpu_fault_lines(sample)
        self.assertEqual(len(faults), 4)
        self.assertFalse(any("Using GuC firmware" in ln for ln in faults))

    def test_kmsg_lines_since_handles_wrap(self) -> None:
        before = ["a", "b", "c", "d"]
        after = ["c", "d", "e", "f"]
        self.assertEqual(SBOM.kmsg_lines_since(before, after), ["e", "f"])
        self.assertEqual(SBOM.kmsg_lines_since(before, before), [])

    def test_fault_status_and_counts_across_exports(self):
        gf = SBOM.gf
        snap = gf.LogSnapshot
        clean = snap("dmesg", ("context",))
        fault = "xe: Engine reset"
        failed = snap("unavailable", error="unreadable_log")
        for boot, before, after, status, count in [
            (clean, clean, clean, "clean", 0),
            (snap("dmesg", (fault,)), clean, snap("dmesg", ("context", fault)), "fault", 1),
            (failed, failed, None, "unknown", None),
            (failed, clean, snap("dmesg", ("wrap",)), "unknown", None),
        ]:
            with self.subTest(status=status), \
                 mock.patch.object(gf, "snapshot_kernel_log", side_effect=[boot, before, after]) as capture, \
                 mock.patch.object(gf, "render_bdf", return_value=None), \
                 mock.patch.object(SBOM, "collect_pci_gpus", return_value=[]), \
                 mock.patch.object(SBOM, "collect_cpu_and_memory", return_value={}), \
                 mock.patch.object(SBOM, "check_render_node_tenancy", return_value={}):
                hardware = SBOM.collect_driver_and_hardware({}, "mock", sycl_ls_path="/nonexistent/sycl-ls")
                self.assertEqual(capture.call_args, mock.call(boot_scan=True))
                sbom = {"driver_and_hardware": hardware}
                rc = SBOM._run_wrapped_command([sys.executable, "-c", "raise SystemExit(7)"], sbom, "mock")
                self.assertEqual(rc, 7)
                md = SBOM.render_markdown(sbom)
                props = {p["name"]: p["value"] for p in
                         SBOM.to_cyclonedx(sbom)["metadata"]["component"]["properties"]}
                for scope, fields, key in (("boot", hardware, "kernel_gpu_fault_count_this_boot"),
                                           ("command", sbom["command"], "new_gpu_fault_lines")):
                    self.assertEqual(fields["kernel_gpu_fault_status"], status)
                    self.assertEqual(fields[key], count)
                    self.assertEqual(props[f"llama:{scope}:kernel_gpu_fault_status"], status)
                    display = "unknown" if count is None else str(count)
                    self.assertEqual(props[f"llama:{scope}:{key}"], display)
                    self.assertIn(f"{key}=`{display}`", md)
                if count is None:
                    self.assertIsNone(sbom["command"]["new_gpu_faults"])
                    self.assertIn("unreadable_log", md)

    def test_parse_cmake_cache_and_header_versions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mkl_h = root / "mkl_version.h"
            mkl_h.write_text(
                "#define __INTEL_MKL__ 2026\n"
                "#define __INTEL_MKL_MINOR__ 0\n"
                "#define __INTEL_MKL_UPDATE__ 2\n"
                "#define __INTEL_MKL_BUILD_DATE 20260915\n",
                encoding="utf-8",
            )
            dnnl_inc = root / "dnnl" / "include" / "oneapi" / "dnnl"
            dnnl_inc.mkdir(parents=True)
            (dnnl_inc / "dnnl_version.h").write_text(
                "#define DNNL_VERSION_MAJOR 3\n"
                "#define DNNL_VERSION_MINOR 13\n"
                "#define DNNL_VERSION_PATCH 2\n",
                encoding="utf-8",
            )
            dnnl_lib = root / "dnnl" / "lib" / "libdnnl.so.3.13"
            dnnl_lib.parent.mkdir(parents=True)
            dnnl_lib.write_bytes(b"")

            cache = root / "CMakeCache.txt"
            cache.write_text(
                f"CMAKE_BUILD_TYPE:STRING=Release\n"
                f"GGML_SYCL:BOOL=ON\n"
                f"GGML_SYCL-ADVANCED:INTERNAL=1\n"
                f"MKL_VERSION_H:FILEPATH={mkl_h}\n"
                f"LEVEL_ZERO_VERSION:INTERNAL=1.34.0\n",
                encoding="utf-8",
            )
            parsed = SBOM.parse_cmake_cache(cache)
            self.assertEqual(parsed["CMAKE_BUILD_TYPE"], "Release")
            self.assertEqual(parsed["GGML_SYCL"], "ON")
            self.assertNotIn("GGML_SYCL-ADVANCED", parsed)

            hv = SBOM.parse_header_versions(parsed, [str(dnnl_lib)])
            self.assertEqual(hv["mkl_header"], "2026.0.2 (build 20260915)")
            self.assertEqual(hv["dnnl_header"], "3.13.2")

    def test_diff_sboms_flags_critical_driver_and_gmmlib_changes(self) -> None:
        base = {
            "sbom_fingerprint": "aaaa1111bbbb2222",
            "source": {"commit": "1111111", "dirty": False},
            "compile": {"build_mode": "JIT", "sycl_device_arch": "", "build_type": "Release", "sycl_xmx_gather_effective": "JIT"},
            "toolchain": {"tools": {"cxx_compiler": {"version": "icpx 2026.2.0"}}},
            "driver_and_hardware": {
                "kernel_release": "7.3.0-rc5",
                "firmware": {"guc": {"version": "70.83.0", "sha256": "abc"}},
                "gpus": [{"bdf": "0000:03:00.0", "driver": "i915", "sysfs": {"tile0/gt0/ccs_mode": "1"}}],
            },
            "runtime_libraries": [
                {"name": "libigdgmm.so.12", "realpath": "/usr/lib/libigdgmm.so.12.10.0", "category": "gmmlib", "package": "intel-gmmlib 22.10.1", "sha256": "111111111111"},
            ],
            "artifacts": {"llama-bench": {"sha256": "aaaaaaaaaaaa"}},
            "runtime_env": {"GGML_SYCL_ENABLE_GRAPH": "0"},
        }
        cand = json.loads(json.dumps(base))
        cand["sbom_fingerprint"] = "cccc3333dddd4444"
        cand["driver_and_hardware"]["gpus"][0]["driver"] = "xe"
        cand["runtime_libraries"][0]["sha256"] = "222222222222"
        cand["runtime_libraries"][0]["package"] = "intel-gmmlib-git 22.10.2"
        cand["runtime_env"]["GGML_SYCL_ENABLE_GRAPH"] = "1"

        diff = SBOM.diff_sboms(base, cand)
        self.assertFalse(diff["identical_fingerprint"])
        self.assertEqual(diff["critical_count"], 2)
        keys = {(c["severity"], c["section"], c["key"]) for c in diff["changes"]}
        self.assertIn(("CRITICAL", "gpu", "0000:03:00.0.driver"), keys)
        self.assertIn(("CRITICAL", "runtime_library", "libigdgmm.so.12"), keys)
        self.assertIn(("WARN", "runtime_env", "GGML_SYCL_ENABLE_GRAPH"), keys)

        md = SBOM.render_diff_markdown(diff)
        self.assertTrue(all(ord(ch) <= 127 for ch in md))
        self.assertIn("CRITICAL", md)

    def test_render_markdown_stale_build_warning_and_home_redaction(self) -> None:
        sbom = {
            "sbom_fingerprint": "0123456789abcdef",
            "collected_at_utc": "2026-12-20T00:00:00Z",
            "source": {"commit": "bbbbbbbbbbbb", "commit_short": "bbbbbbbbbbbb", "branch": "main", "dirty": False, "repo_root": "/home/alice/repo"},
            "compile": {
                "build_type": "Release",
                "build_mode": "JIT",
                "sycl_device_arch": "",
                "sycl_xmx_gather_effective": "JIT",
                "build_metadata_source_sha": "aaaaaaaaaaaa",
                "cmake_snapshot": {},
                "header_versions": {"mkl_header": "2026.0.2"},
                "cmake_options": {"LEVEL_ZERO_VERSION": "1.34.0"},
            },
            "toolchain": {"tools": {}},
            "driver_and_hardware": {
                "os": "Arch Linux",
                "kernel_release": "7.3.0-rc5",
                "gpus": [{
                    "bdf": "0000:03:00.0",
                    "vendor": "0x8086",
                    "device": "0x56a0",
                    "driver": "xe",
                    "pcie": {"current_link_speed": "2.5 GT/s", "current_link_width": "1", "max_link_speed": "16.0 GT/s", "max_link_width": "16"},
                    "sysfs": {"tile0/gt0/ccs_mode": "1", "tile0/gt0/num_cslices": "4"},
                }],
                "firmware": {},
                "render_node": {"node": "/dev/dri/renderD128", "exists": True, "sole_tenant": True, "holder_count": 0},
                "host": {"cpu_model": "Ryzen", "physical_cores": 12, "logical_cores": 24, "cpu0_l3_cache": "98304K", "scaling_governor": "powersave", "ram_total_mib": 60000.0},
                "kernel_gpu_fault_count_this_boot": 0,
            },
            "runtime_probe": {"devices_stdout": "Available devices:\n  SYCL0: Arc A770"},
            "runtime_libraries": [],
            "artifacts": {},
            "packages": {"intel-gmmlib-git": "22.10.2"},
            "runtime_env": {"OCL_ICD_VENDORS": "/home/alice/.local/vendors"},
            "inputs": [],
        }
        redacted = SBOM.redact_home_paths(sbom, home_dir="/home/alice")
        self.assertEqual(redacted["runtime_env"]["OCL_ICD_VENDORS"], "$HOME/.local/vendors")
        self.assertEqual(redacted["source"]["repo_root"], "$HOME/repo")

        md = SBOM.render_markdown(redacted)
        self.assertTrue(all(ord(ch) <= 127 for ch in md))
        self.assertIn("WARNING (Stale Build)", md)
        self.assertIn("max 16.0 GT/s x16", md)
        self.assertIn("intel-gmmlib-git", md)

    def test_cli_diff_fail_on_diff_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.json"
            p2 = Path(td) / "b.json"
            doc = {
                "sbom_fingerprint": "1",
                "source": {"commit": "aaa", "dirty": False},
                "compile": {"build_mode": "JIT"},
                "toolchain": {"tools": {}},
                "driver_and_hardware": {"kernel_release": "7.3", "firmware": {}, "gpus": [{"bdf": "0000:03:00.0", "driver": "xe", "sysfs": {}}]},
                "runtime_libraries": [],
                "artifacts": {},
                "runtime_env": {},
            }
            p1.write_text(json.dumps(doc), encoding="utf-8")
            p2.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(SBOM.main(["--diff", str(p1), str(p2), "--fail-on-diff", "-o", str(Path(td) / "out.md")]), 0)

            doc["driver_and_hardware"]["gpus"][0]["driver"] = "i915"
            p2.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(SBOM.main(["--diff", str(p1), str(p2), "--fail-on-diff", "-o", str(Path(td) / "out2.md")]), 2)

    def test_effective_compile_options_in_fingerprint_and_diff(self) -> None:
        base = {
            "source": {"commit": "111", "dirty": False},
            "compile": {
                "build_mode": "JIT",
                "sycl_device_arch": "",
                "build_type": "Release",
                "sycl_xmx_gather_effective": "JIT",
                "cmake_options": {"GGML_SYCL_F16": "OFF"},
                "cmake_snapshot": {"sycl": {"f16": "OFF"}, "compilers": {"cxx_flags": "-O3"}},
            },
            "toolchain": {"tools": {"cxx_compiler": {"version": "icpx 2026.2.0"}}},
            "driver_and_hardware": {"kernel_release": "7.3", "firmware": {}, "gpus": []},
            "runtime_libraries": [],
            "artifacts": {},
            "runtime_env": {},
        }
        cand = json.loads(json.dumps(base))
        cand["compile"]["cmake_options"]["GGML_SYCL_F16"] = "ON"
        cand["compile"]["cmake_snapshot"]["sycl"]["f16"] = "ON"

        fp_a = SBOM.compute_stack_fingerprint(base)
        fp_b = SBOM.compute_stack_fingerprint(cand)
        self.assertNotEqual(fp_a, fp_b)

        base["sbom_fingerprint"] = fp_a
        cand["sbom_fingerprint"] = fp_b
        diff = SBOM.diff_sboms(base, cand)
        self.assertFalse(diff["identical_fingerprint"])
        self.assertEqual(diff["critical_count"], 1)
        self.assertIn(
            ("CRITICAL", "compile_option", "GGML_SYCL_F16"),
            {(c["severity"], c["section"], c["key"]) for c in diff["changes"]},
        )

    def test_dpkg_query_preserves_multiarch_package_versions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_lib = str(Path(td) / "libc.so.6")
            Path(fake_lib).write_bytes(b"")

            def fake_which(name: str) -> str | None:
                return "/usr/bin/dpkg-query" if name == "dpkg-query" else None

            def fake_run_cmd(cmd: list[str], timeout_s: int = 30) -> dict[str, object]:
                if "-S" in cmd:
                    return {"ok": True, "stdout": f"libc6:amd64: {fake_lib}\n", "stderr": "", "returncode": 0}
                return {"ok": True, "stdout": "libc6:amd64\tlibc6\t2.39-0ubuntu8.7\n", "stderr": "", "returncode": 0}

            with mock.patch.object(SBOM.shutil, "which", side_effect=fake_which), \
                 mock.patch.object(SBOM, "_run_cmd", side_effect=fake_run_cmd):
                owners = SBOM.lookup_package_owners([fake_lib])
            self.assertEqual(owners[fake_lib], "libc6:amd64 2.39-0ubuntu8.7")

    @offline_cli
    def test_wrapper_mode_honors_output_and_rejects_both_with_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "wrapped.json"
            sidecar = Path(td) / "wrapped.cdx.json"
            rc = SBOM.main([
                "--no-runtime-probe",
                "--format", "json",
                "--output", str(out_json),
                "--cyclonedx", str(sidecar),
                "--",
                sys.executable, "-c", "print('hello')",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["command"]["returncode"], 0)
            self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["bomFormat"], "CycloneDX")

            rc_bad = SBOM.main([
                "--no-runtime-probe",
                "--format", "both",
                "--output", str(Path(td) / "bad.out"),
                "--",
                sys.executable, "-c", "print('should-not-run')",
            ])
            self.assertEqual(rc_bad, 2)

    def test_tenancy_uses_drm_clients_and_fails_closed_to_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_node = str(Path(td) / "renderD128")
            Path(fake_node).write_bytes(b"")

            class FakeMod:
                def probe_holders(self, node: str, sample_activity: bool = False):
                    raise RuntimeError("sudo -n failed")

                def describe_holders(self, clients):
                    return []

            with mock.patch.object(SBOM, "_load_gpu_tenancy_module", return_value=FakeMod()):
                rn = SBOM.check_render_node_tenancy(fake_node)
            self.assertTrue(rn["exists"])
            self.assertIsNone(rn["sole_tenant"])
            self.assertIn("sudo -n failed", rn["probe_error"])

            class IdleMod:
                def probe_holders(self, node: str, sample_activity: bool = False):
                    return []

                def describe_holders(self, clients):
                    return []

            with mock.patch.object(SBOM, "_load_gpu_tenancy_module", return_value=IdleMod()):
                rn_idle = SBOM.check_render_node_tenancy(fake_node)
            self.assertTrue(rn_idle["sole_tenant"])
            self.assertEqual(rn_idle["holder_count"], 0)

    def test_redact_home_boundary_and_null_json_fields(self) -> None:
        redacted = SBOM.redact_home_paths(
            {"a": "/home/alice/repo", "b": "/home/alice_bob/repo", "c": "/home/alice"},
            home_dir="/home/alice",
        )
        self.assertEqual(redacted["a"], "$HOME/repo")
        self.assertEqual(redacted["b"], "/home/alice_bob/repo")
        self.assertEqual(redacted["c"], "$HOME")

        null_sbom = {
            "source": None,
            "compile": {"cmake_snapshot": None},
            "toolchain": {"tools": None},
            "driver_and_hardware": {"firmware": None, "gpus": [{"bdf": "0000:03:00.0", "sysfs": None}], "render_node": {"exists": True, "node": "/dev/dri/renderD128", "sole_tenant": None}},
            "runtime_libraries": [],
            "runtime_env": None,
        }
        fp = SBOM.compute_stack_fingerprint(null_sbom)
        self.assertEqual(len(fp), 16)
        diff = SBOM.diff_sboms(null_sbom, null_sbom)
        self.assertEqual(diff["critical_count"], 0)
        md = SBOM.render_markdown(null_sbom)
        self.assertIn("unknown (DRM client list unreadable)", md)

    @offline_cli
    def test_duplicate_soname_config_flags_and_wrapper_destination_required(self) -> None:
        base = {
            "source": {"commit": "111", "dirty": False},
            "compile": {
                "build_mode": "JIT",
                "build_type": "Release",
                "cmake_options": {"CMAKE_CXX_FLAGS_RELEASE": "-O3"},
            },
            "toolchain": {"tools": {}},
            "driver_and_hardware": {"kernel_release": "7.3", "firmware": {}, "gpus": []},
            "runtime_libraries": [
                {"name": "libze_loader.so.1", "realpath": "/opt/stack/libze_loader.so.1", "category": "level_zero", "package": "custom", "sha256": "111111111111"},
                {"name": "libze_loader.so.1", "realpath": "/usr/lib/libze_loader.so.1", "category": "level_zero", "package": "sys", "sha256": "222222222222"},
            ],
            "artifacts": {},
            "runtime_env": {},
        }
        cand = json.loads(json.dumps(base))
        cand["compile"]["cmake_options"]["CMAKE_CXX_FLAGS_RELEASE"] = "-O3 -ffast-math"
        cand["runtime_libraries"][0]["sha256"] = "333333333333"
        diff = SBOM.diff_sboms(base, cand)
        keys = {(c["severity"], c["section"], c["key"]) for c in diff["changes"]}
        self.assertIn(("CRITICAL", "compile_option", "CMAKE_CXX_FLAGS_CONFIG"), keys)
        self.assertIn(("CRITICAL", "runtime_library", "libze_loader.so.1 [/opt/stack/libze_loader.so.1]"), keys)

        rc_missing_dest = SBOM.main(["--no-runtime-probe", "--", sys.executable, "-c", "print('nope')"])
        self.assertEqual(rc_missing_dest, 2)

        # GPU hardware device ID change at same PCI BDF must be CRITICAL
        base_gpu = {
            "source": {"commit": "1", "dirty": False},
            "compile": {},
            "toolchain": {"tools": {}},
            "driver_and_hardware": {
                "kernel_release": "7.3",
                "firmware": {},
                "gpus": [{"bdf": "0000:03:00.0", "vendor": "0x8086", "device": "0x56a0", "driver": "xe", "sysfs": {}}],
            },
            "runtime_libraries": [],
            "artifacts": {},
            "runtime_env": {},
        }
        cand_gpu = json.loads(json.dumps(base_gpu))
        cand_gpu["driver_and_hardware"]["gpus"][0]["device"] = "0x56a1"
        gpu_diff = SBOM.diff_sboms(base_gpu, cand_gpu)
        self.assertGreaterEqual(gpu_diff["critical_count"], 1)
        self.assertIn(("CRITICAL", "gpu", "0000:03:00.0.device"), {(c["severity"], c["section"], c["key"]) for c in gpu_diff["changes"]})

        # Missing wrapped command returns 127 cleanly instead of crashing
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "missing_cmd.json"
            rc_127 = SBOM.main(["--no-runtime-probe", "--format", "json", "--output", str(out_json), "--", "nonexistent_cmd_xyz_12345"])
            self.assertEqual(rc_127, 127)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["command"]["returncode"], 127)

    def test_parse_sycl_device_probe_banner_and_macro_diff(self) -> None:
        banner = "\n".join([
            "Build with Macros:",
            "  GGML_SYCL_DNNL: yes",
            "  optional diagnostic",
            "  GGML_SYCL_F16: yes",
            "  GGML_SYCL_GRAPH: yes",
            "Running with Environment Variables:",
            "  another diagnostic",
            "  GGML_SYCL_XMX_GATHER_EFFECTIVE: JIT",
            "  GGML_SYCL_FA_LARGE_GRF: 0 (effective mode; 256-GRF FA variants compiled: 0)",
            "  GGML_AUTH_TOKEN: should-be-scrubbed",
            "Found 1 SYCL devices:",
            "  SYCL0: device",
        ])
        macros, eff_env = SBOM.parse_sycl_device_probe_banner(banner)
        self.assertEqual(macros, {"GGML_SYCL_DNNL": "yes", "GGML_SYCL_F16": "yes", "GGML_SYCL_GRAPH": "yes"})
        self.assertEqual(eff_env["GGML_SYCL_XMX_GATHER_EFFECTIVE"], "JIT")
        self.assertNotIn("GGML_AUTH_TOKEN", eff_env)
        self.assertNotIn("SYCL0", eff_env)
        for prefix in ("I ", "\x1b[34m0.01.123.456\x1b[0m \x1b[32mI \x1b[0m"):
            prefixed = "\n".join(prefix + line for line in banner.splitlines())
            self.assertEqual(SBOM.parse_sycl_device_probe_banner(prefixed), (macros, eff_env))

        base = {
            "source": {"commit": "111", "dirty": False},
            "compile": {},
            "toolchain": {"tools": {}},
            "runtime_probe": {"sycl_compiled_macros": dict(macros)},
            "driver_and_hardware": {"kernel_release": "7.3", "firmware": {}, "gpus": []},
            "runtime_libraries": [],
            "artifacts": {},
            "runtime_env": {},
        }
        cand = json.loads(json.dumps(base))
        cand["runtime_probe"]["sycl_compiled_macros"]["GGML_SYCL_DNNL"] = "no"
        self.assertNotEqual(SBOM.compute_stack_fingerprint(base), SBOM.compute_stack_fingerprint(cand))

        diff = SBOM.diff_sboms(base, cand)
        self.assertGreaterEqual(diff["critical_count"], 1)
        self.assertIn(
            ("CRITICAL", "runtime_probe_macro", "GGML_SYCL_DNNL"),
            {(c["severity"], c["section"], c["key"]) for c in diff["changes"]},
        )
        md = SBOM.render_markdown(base)
        self.assertIn("Compiled SYCL Macros (binary)", md)
        self.assertIn("GGML_SYCL_DNNL=yes", md)

    def test_device_probe_isolates_logging_from_caller(self) -> None:
        env = {
            "LLAMA_ARG_LOG_FILE": "run.log",
            "LLAMA_ARG_LOG_JSONL": "1",
            "LLAMA_ARG_DEVICE": "SYCL0",
            "LLAMA_ARG_LOG_VERBOSITY": "1",
            "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
        }
        result = {"ok": True, "returncode": 0, "stdout": "", "stderr": "Build with Macros:\n  GGML_SYCL_F16: yes\n"}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(SBOM, "_run_cmd", return_value=result) as run:
            binary = Path(td) / "llama-cli"
            binary.touch()
            _, _, probe = SBOM.collect_artifacts_and_libraries(None, binary, [binary], env, True)
            children = {
                call.args[0][1]: call.kwargs["env"] for call in run.call_args_list
                if call.args[0][0] == str(binary.resolve())
            }
        # Both probes parse --log-file, which truncates the caller's log on open.
        self.assertNotIn("LLAMA_ARG_LOG_FILE", children["--version"])
        child = children["--list-devices"]
        self.assertEqual(child["LLAMA_ARG_LOG_VERBOSITY"], "4")
        for key in ("PREFIX", "TIMESTAMPS", "COLORS", "JSONL"):
            self.assertEqual(child["LLAMA_ARG_LOG_" + key], "0")
        self.assertNotIn("LLAMA_ARG_LOG_FILE", child)
        self.assertNotIn("LLAMA_ARG_DEVICE", child)
        self.assertEqual(child["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        self.assertEqual(env["LLAMA_ARG_LOG_VERBOSITY"], "1")
        self.assertEqual(probe["sycl_compiled_macros"], {"GGML_SYCL_F16": "yes"})

    def test_toolchain_relocates_cached_compilers_and_bundled_spirv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "compiler").mkdir()
            for name in ("icx", "icpx", "compiler/llvm-spirv"):
                (root / name).touch()
            cache = {"CMAKE_C_COMPILER": str(root / "old/icx"), "CMAKE_CXX_COMPILER": str(root / "old/icpx")}
            paths = {name: str(root / name) for name in ("icx", "icpx")}
            with mock.patch.object(SBOM.shutil, "which", side_effect=paths.get), \
                 mock.patch.object(SBOM, "_run_cmd", return_value={"stdout": "2026.2.0"}):
                tools = SBOM.collect_toolchain(cache)["tools"]
            self.assertEqual(tools["c_compiler"]["path"], paths["icx"])
            self.assertEqual(tools["cxx_compiler"]["path"], paths["icpx"])
            self.assertEqual(tools["oneapi_llvm_spirv"]["path"], str(root.resolve() / "compiler/llvm-spirv"))

    def test_drift_matches_complete_versions_and_warns_on_missing_tools(self) -> None:
        snap = {
            "compilers": {"cxx_compiler_version": "2024.1"},
            "tool_hashes": {"oneapi_llvm_spirv": "a" * 64, "ocloc": ""},
        }
        tools = {"cxx_compiler": {"version": "icpx 2024.10.0"}}
        drift = SBOM.detect_build_run_drift({"cmake_snapshot": snap}, {"tools": tools}, {})
        self.assertEqual([(d["field"], d["severity"], d["live"]) for d in drift], [
            ("toolchain.cxx_compiler.version", "CRITICAL", "icpx 2024.10.0"),
            ("toolchain.oneapi_llvm_spirv.sha256", "WARN", "missing"),
        ])

    def test_detect_build_run_drift_and_markdown_warning(self) -> None:
        compile_sec = {
            "cmake_snapshot": {
                "host": {"kernel_release": "7.3.0-rc5"},
                "compilers": {
                    "c_compiler_version": "2026.2.0",
                    "cxx_compiler_version": "2026.2.0",
                },
                "sycl": {"dnnl_version": "3.13.2"},
                "tool_hashes": {
                    "c_compiler": "a" * 64,
                    "cxx_compiler": "b" * 64,
                    "oneapi_llvm_spirv": "c" * 64,
                    "system_llvm_spirv": "d" * 64,
                    "ocloc": "e" * 64,
                },
            },
            "header_versions": {"dnnl_header": "3.13.2"},
        }
        toolchain = {
            "tools": {
                "c_compiler": {"version": "icx 2026.2.0 (20261001)", "sha256": "a" * 64},
                "cxx_compiler": {"version": "icpx 2026.2.0 (20261001)", "sha256": "b" * 64},
                "oneapi_llvm_spirv": {"version": "LLVM 23.1.1", "sha256": "c" * 64},
                "system_llvm_spirv": {"version": "LLVM 24.0.0", "sha256": "d" * 64},
                "ocloc": {"version": "22.43.24558", "sha256": "e" * 64},
            }
        }
        driver_hw = {"kernel_release": "7.3.0-rc5"}
        # Clean match produces no drift warnings
        self.assertEqual(SBOM.detect_build_run_drift(compile_sec, toolchain, driver_hw), [])

        # Null/empty safety
        self.assertEqual(SBOM.detect_build_run_drift(None, None, None), [])
        self.assertEqual(SBOM.detect_build_run_drift({"cmake_snapshot": None}, {"tools": None}, {}), [])

        # Introduce kernel, compiler version, hash-only ocloc/spirv, and oneDNN drift
        drifted_tc = json.loads(json.dumps(toolchain))
        drifted_tc["tools"]["cxx_compiler"]["version"] = "icpx 2026.3.0 (20270101)"
        drifted_tc["tools"]["cxx_compiler"]["sha256"] = "9" * 64
        drifted_tc["tools"]["ocloc"]["sha256"] = "8" * 64
        drifted_tc["tools"]["system_llvm_spirv"]["sha256"] = "7" * 64
        drifted_comp = json.loads(json.dumps(compile_sec))
        drifted_comp["header_versions"]["dnnl_header"] = "3.14.0"
        drifted_dh = {"kernel_release": "7.4.0-xe"}

        drift = SBOM.detect_build_run_drift(drifted_comp, drifted_tc, drifted_dh)
        by_field = {d["field"]: d for d in drift}
        self.assertEqual(by_field["host.kernel_release"]["severity"], "CRITICAL")
        self.assertEqual(by_field["toolchain.cxx_compiler.version"]["severity"], "CRITICAL")
        # Version drift for cxx_compiler must not double-emit hash drift
        self.assertNotIn("toolchain.cxx_compiler.sha256", by_field)
        self.assertEqual(by_field["toolchain.ocloc.sha256"]["severity"], "CRITICAL")
        self.assertEqual(by_field["toolchain.system_llvm_spirv.sha256"]["severity"], "WARN")
        self.assertEqual(by_field["sdk.dnnl_version"]["severity"], "CRITICAL")

        md = SBOM.render_markdown({
            "sbom_fingerprint": "0123456789abcdef",
            "collected_at_utc": "2026-12-22T00:00:00Z",
            "source": {"commit": "a" * 40, "commit_short": "a" * 12, "branch": "master", "dirty": False},
            "compile": drifted_comp,
            "build_vs_run_drift": drift,
            "toolchain": drifted_tc,
            "driver_and_hardware": drifted_dh,
            "runtime_libraries": [],
            "artifacts": {},
            "packages": {},
            "runtime_env": {},
        })
        self.assertIn("WARNING (Build-vs-Run Drift)", md)
        self.assertIn("host.kernel_release", md)
        self.assertTrue(all(ord(ch) <= 127 for ch in md))

    @offline_cli
    def test_to_cyclonedx_export_and_cli_formats(self) -> None:
        sample = {
            "sbom_fingerprint": "0123456789abcdef",
            "collected_at_utc": "2026-12-22T00:00:00Z",
            "source": {"commit": "a" * 40, "commit_short": "aaaaaaaaaaaa", "branch": "master", "dirty": False},
            "compile": {"build_mode": "JIT", "sycl_device_arch": ""},
            "runtime_probe": {"sycl_compiled_macros": {"GGML_SYCL_F16": "yes"}},
            "driver_and_hardware": {
                "kernel_release": "7.3.0-rc5",
                "firmware": {
                    "guc": {"name": "i915/dg2_guc_70.bin", "version": "70.83.0", "path": "/lib/firmware/i915/dg2_guc_70.bin.zst", "sha256": "1" * 64, "package": "linux-firmware-git 20261210-1"},
                    "dmc": {"name": "i915/dg2_dmc_ver2_08.bin", "version": "2.08"},
                },
            },
            "packages": {
                "intel-gmmlib-git": "22.10.2-1",
                "linux-firmware-git": "20261210-1",
            },
            "runtime_libraries": [
                {
                    "name": "libigdgmm.so.12",
                    "realpath": "/usr/lib/libigdgmm.so.12.10.0",
                    "category": "gmmlib",
                    "load_mechanism": "dlopen",
                    "package": "intel-gmmlib-git 22.10.2-1",
                    "sha256": "2" * 64,
                },
                {
                    "name": "libggml-sycl.so.1",
                    "realpath": "/home/alice/build/bin/libggml-sycl.so.1.2.0",
                    "category": "project",
                    "load_mechanism": "linked",
                    "package": "",
                    "sha256": "3" * 64,
                },
                {
                    "name": "libmtmd.so",
                    "realpath": "/home/alice/build/bin/libmtmd.so",
                    "category": "project",
                    "sha256": "6" * 64,
                },
            ],
            "artifacts": {
                "llama-bench": {"realpath": "/home/alice/build/bin/llama-bench", "sha256": "4" * 64},
                "libggml-sycl.so": {"realpath": "/home/alice/build/bin/libggml-sycl.so.1.2.0", "sha256": "3" * 64},
            },
            "inputs": [
                {"name": "model.gguf", "realpath": "/home/alice/models/model.gguf", "size_bytes": 1024, "sha256": "5" * 64}
            ],
        }
        redacted = SBOM.redact_home_paths(sample, home_dir="/home/alice")
        cdx = SBOM.to_cyclonedx(redacted, purl_prefix="pkg:alpm/arch")
        self.assertEqual(cdx["bomFormat"], "CycloneDX")
        self.assertEqual(cdx["specVersion"], "1.5")
        self.assertTrue(cdx["serialNumber"].startswith("urn:uuid:"))
        meta_props = {p["name"]: p["value"] for p in cdx["metadata"]["component"]["properties"]}
        self.assertEqual(meta_props["llama:sycl_macro:GGML_SYCL_F16"], "yes")
        self.assertEqual(meta_props["llama:sbom_fingerprint"], "0123456789abcdef")

        by_ref = {c["bom-ref"]: c for c in cdx["components"]}
        self.assertEqual(by_ref["pkg:intel-gmmlib-git@22.10.2-1"]["purl"], "pkg:alpm/arch/intel-gmmlib-git@22.10.2-1")
        self.assertEqual(by_ref["pkg:linux-firmware-git@20261210-1"]["type"], "operating-system")
        self.assertEqual(by_ref["lib:/usr/lib/libigdgmm.so.12.10.0"]["hashes"][0]["content"], "2" * 64)
        self.assertEqual(by_ref["fw:guc:i915/dg2_guc_70.bin"]["type"], "firmware")
        self.assertIn({"name": "llama:package", "value": "linux-firmware-git 20261210-1"},
                      by_ref["fw:guc:i915/dg2_guc_70.bin"]["properties"])
        self.assertNotIn("llama:package", {p["name"] for p in by_ref["fw:dmc:i915/dg2_dmc_ver2_08.bin"]["properties"]})
        self.assertEqual(by_ref["artifact:llama-bench"]["type"], "application")
        self.assertEqual(by_ref["input:$HOME/models/model.gguf"]["type"], "data")
        # Only a matching artifact realpath covers a project library, even when the soname differs.
        self.assertEqual(by_ref["artifact:libggml-sycl.so"]["hashes"][0]["content"], "3" * 64)
        self.assertNotIn("lib:$HOME/build/bin/libggml-sycl.so.1.2.0", by_ref)
        self.assertEqual(by_ref["lib:$HOME/build/bin/libmtmd.so"]["hashes"][0]["content"], "6" * 64)
        self.assertNotIn("/home/alice", json.dumps(cdx))

        probe_only = SBOM.to_cyclonedx({"runtime_libraries": redacted["runtime_libraries"]})
        libs = {c["bom-ref"]: c for c in probe_only["components"]}
        self.assertEqual(libs["lib:$HOME/build/bin/libggml-sycl.so.1.2.0"]["hashes"][0]["content"], "3" * 64)

        # Null-safety on sparse/null SBOM
        sparse_cdx = SBOM.to_cyclonedx({"source": None, "compile": None, "packages": None, "runtime_libraries": None})
        self.assertEqual(sparse_cdx["bomFormat"], "CycloneDX")

        # CLI format checks (--format all, --format cyclonedx, error cases)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "all_out"
            rc_all = SBOM.main(["--no-runtime-probe", "--format", "all", "--out-dir", str(out_dir)])
            self.assertEqual(rc_all, 0)
            self.assertTrue((out_dir / "sbom.json").is_file())
            self.assertTrue((out_dir / "sbom.md").is_file())
            self.assertTrue((out_dir / "sbom.cdx.json").is_file())
            cdx_disk = json.loads((out_dir / "sbom.cdx.json").read_text(encoding="utf-8"))
            self.assertEqual(cdx_disk["bomFormat"], "CycloneDX")

            cdx_path = Path(td) / "single.cdx.json"
            rc_cdx = SBOM.main(["--no-runtime-probe", "--format", "cyclonedx", "--output", str(cdx_path)])
            self.assertEqual(rc_cdx, 0)
            self.assertEqual(json.loads(cdx_path.read_text(encoding="utf-8"))["specVersion"], "1.5")

            # --output with --format all rejected
            self.assertEqual(
                SBOM.main(["--no-runtime-probe", "--format", "all", "--output", str(Path(td) / "bad")]),
                2,
            )
            # --diff with --format cyclonedx rejected
            self.assertEqual(
                SBOM.main(["--diff", str(out_dir / "sbom.json"), str(out_dir / "sbom.json"), "--format", "cyclonedx"]),
                2,
            )

    def test_cyclonedx_sidecar_preserves_stdout(self) -> None:
        sample = {"sbom_fingerprint": "0123456789abcdef"}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(SBOM, "collect_sbom", return_value=sample):
            for fmt in ("json", "markdown"):
                sidecar = Path(td) / f"{fmt}.cdx.json"
                with mock.patch.object(sys, "stdout", new_callable=io.StringIO) as out:
                    self.assertEqual(SBOM.main(["--format", fmt, "--cyclonedx", str(sidecar)]), 0)
                if fmt == "json":
                    self.assertEqual(json.loads(out.getvalue()), sample)
                else:
                    self.assertEqual(out.getvalue(), SBOM.render_markdown(sample))
                self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["bomFormat"], "CycloneDX")

    def test_invalid_outputs_rejected_before_collection_or_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(SBOM, "collect_sbom", return_value={}) as collect, \
             mock.patch.object(SBOM, "_run_wrapped_command", return_value=0) as run:
            path = str(Path(td) / "run.cdx.json")
            for args in (
                ["--format", "both"],
                ["--format", "all"],
                ["--format", "all", "--cyclonedx", path],
                ["--cyclonedx", path, "--", "cmd"],
                ["--format", "cyclonedx", "--output", path, "--", "cmd"],
                ["--format", "json", "--output", path, "--cyclonedx", path, "--", "cmd"],
            ):
                with self.subTest(args=args), mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err:
                    self.assertEqual(SBOM.main(args), 2)
                    self.assertIn("error:", err.getvalue())
            collect.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
