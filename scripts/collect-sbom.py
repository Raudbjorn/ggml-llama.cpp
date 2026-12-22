#!/usr/bin/env python3
"""Usable build + runtime SBOM collector, renderer, wrapper, and differ.

Captures what a llama.cpp / ggml-sycl binary was compiled, built, and run with:
  1. Source identity (git SHA, branch, dirty state, tracked diff stat).
  2. Compile-time provenance (build-sbom-compile.json, build-metadata.json,
     CMakeCache.txt, compiler & SPIR-V/AOT toolchains, header versions,
     oneAPI component tree).
  3. Built binary artifacts (SHA-256, size, ELF RUNPATH/RPATH, --version).
  4. External shared libraries: both static ldd closure AND live dlopen
     runtime closure (via LD_DEBUG=libs on --list-devices), capturing
     oneAPI/SYCL/UR, oneMKL, oneDNN, TBB/TCM/UMF, Level Zero, NEO
     compute-runtime, IGC/OpenCL-Clang/SPIR-V, gmmlib, and core system
     libraries, each with resolved realpath, distro package owner, and SHA-256.
  5. Kernel, GPU PCI driver (xe/i915/amdgpu), GuC/HuC/DMC firmware + blob
     SHA-256, GPU sysfs tuning (ccs_mode, frequencies, engine timeouts),
     sycl-ls / --list-devices output, render-node tenancy, CPU & RAM.
  6. Privacy-safe allowlisted runtime environment variables.
  7. Optional workload inputs (models/corpora with SHA-256) and wrapped
     command execution with pre/post GPU kernel fault checks.

Examples:
  # Paste-ready Markdown summary for a test/benchmark note:
  python3 scripts/collect-sbom.py --build-dir build-sycl-fixes --format markdown

  # Write sbom.json, sbom.md, and CycloneDX 1.5 sbom.cdx.json into a results directory:
  python3 scripts/collect-sbom.py --build-dir build-sycl-fixes \\
      --model /path/to/model.gguf --format all --out-dir results/run-01

  # Wrap a benchmark/test command and save SBOM + run metadata alongside it:
  python3 scripts/collect-sbom.py --build-dir build-sycl-fixes \\
      --out-dir results/run-01 -- \\
      ./build-sycl-fixes/bin/llama-bench -m /path/to/model.gguf -ngl 99 -fa 1

  # Diff two SBOM JSONs to flag driver/library/compiler/env drift:
  python3 scripts/collect-sbom.py --diff baseline/sbom.json candidate/sbom.json
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

ENV_ALLOW_PREFIXES = (
    "GGML_",
    "TURBO_",
    "LLAMA_",
    "ONEAPI_",
    "UR_",
    "SYCL_",
    "ZE_",
    "ZES_",
    "ZEX_",
    "IGC_",
    "MKL_",
    "DNNL_",
    "ONEDNN_",
    "OMP_",
    "KMP_",
    "TBB_",
    "TCM_",
    "UMF_",
    "OCL_",
)

ENV_ALLOW_EXACT = {
    "NEOReadDebugKeys",
    "OverrideDefaultFP64Settings",
    "EnableRecoverablePageFaults",
    "OverrideGpuAddressSpace",
}

ENV_SECRET_MARKERS = (
    "TOKEN",
    "SECRET",
    "PASS",
    "AUTH",
    "COOKIE",
    "CREDENTIAL",
    "API_KEY",
    "PRIVATE_KEY",
    "BEARER",
)

CMDLINE_RELEVANT_PREFIXES = (
    "xe.",
    "i915.",
    "amdgpu.",
    "amd_pstate",
    "intel_pstate",
    "iommu",
    "amd_iommu",
    "intel_iommu",
    "mitigations",
    "preempt",
    "zswap",
    "transparent_hugepage",
    "hugepages",
    "default_hugepagesz",
    "split_lock_detect",
    "init_on_alloc",
    "init_on_free",
    "skew_tick",
    "nowatchdog",
    "isolcpus",
    "nohz_full",
    "rcu_nocbs",
    "pcie_aspm",
)

PACKAGE_RELEVANT_PATTERNS = (
    re.compile(r"^intel-compute-runtime"),
    re.compile(r"^intel-graphics-compiler"),
    re.compile(r"^intel-gmmlib"),
    re.compile(r"^level-zero-(loader|headers)"),
    re.compile(r"^intel-(deep-learning-essentials|oneapi-|llvm|metrics-discovery|media-driver|metee)"),
    re.compile(r"^spirv-(tools|headers|llvm-translator)"),
    re.compile(r"^opencl-(headers|icd-loader)"),
    re.compile(r"^vulkan-(icd-loader|headers)"),
    re.compile(r"^libdrm$"),
    re.compile(r"^mesa"),
    re.compile(r"^linux-firmware($|-git$|-intel$)"),
    re.compile(r"^(glibc|libc6|gcc-libs|libstdc\+\+|openssl|curl|zlib|zstd)$"),
    re.compile(r"^(cmake|ninja|ccache)$"),
)

GPU_FAULT_DRIVER_RE = re.compile(r"\b(i915|xe)\b", re.IGNORECASE)
GPU_FAULT_EVENT_RE = re.compile(
    r"reset|hang|hung|timed?[ _-]?out|GuC|wedged|banned|CAT error|\b(page.?)?fault|device.?lost|Fault response: Unsuccessful",
    re.IGNORECASE,
)
GPU_BENIGN_BOOT_RE = re.compile(
    r"Using GuC firmware from|GuC submission enabled|GuC communication enabled|Finished loading DMC firmware",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _run_cmd(
    argv: list[str],
    env: dict[str, str] | None = None,
    timeout_s: int = 20,
    cwd: Path | None = None,
) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(exc)}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def filter_runtime_env(env: dict[str, str]) -> dict[str, str]:
    """Return a privacy-safe, benchmark-relevant slice of environment variables."""
    out: dict[str, str] = {}
    for key in sorted(env):
        if key in ENV_ALLOW_EXACT:
            out[key] = env[key]
            continue
        if not key.startswith(ENV_ALLOW_PREFIXES):
            continue
        upper = key.upper()
        if any(marker in upper for marker in ENV_SECRET_MARKERS):
            continue
        out[key] = env[key]
    return out


def filter_cmdline(cmdline: str) -> list[str]:
    """Keep only GPU, memory, IOMMU, and scheduler kernel boot parameters."""
    kept: list[str] = []
    for token in cmdline.split():
        lower = token.lower()
        if any(lower.startswith(p) for p in CMDLINE_RELEVANT_PREFIXES):
            kept.append(token)
    return kept


def categorize_library(path_str: str, build_dir: Path | None = None) -> str:
    """Assign a logical stack category to a shared library path."""
    p = Path(path_str)
    name = p.name.lower()
    if build_dir is not None:
        try:
            p.resolve().relative_to(build_dir.resolve())
            return "project"
        except (OSError, ValueError):
            pass
    if name.startswith(("libggml", "libllama", "libmtmd")):
        return "project"
    if name.startswith("libigdgmm"):
        return "gmmlib"
    if name.startswith(("libigc", "libigdfcl", "libopencl-clang", "libspirv", "libllvm")):
        return "igc_spirv"
    if name.startswith(("libze_intel_gpu", "libigdrcl", "libocloc")):
        return "compute_runtime"
    if name.startswith(("libze_loader", "libze_tracing", "libze_validation")):
        return "level_zero"
    if name.startswith(("libmkl_", "libdnnl", "libonednn")):
        return "oneapi_math"
    if name.startswith(("libsycl", "libur_", "libpi_", "libiomp5", "libimf", "libsvml", "libirng", "libintlc")):
        return "sycl_compiler"
    if name.startswith(("libtbb", "libtcm", "libumf", "libhwloc")):
        return "oneapi_runtime"
    if name.startswith((
        "libc.so", "libm.so", "libstdc++", "libgcc_s", "libpthread", "libdl.so", "librt.so",
        "ld-linux", "libdrm", "libssl", "libcrypto", "libcurl", "libz.so", "libzstd",
        "libbrotli", "libnl-", "libgomp", "libvulkan", "libopencl",
    )):
        return "system_core"
    return "other"


def parse_cmake_cache(cache_path: Path) -> dict[str, str]:
    """Parse relevant build/compiler/library variables from CMakeCache.txt."""
    prefixes = (
        "CMAKE_BUILD_TYPE",
        "CMAKE_C_COMPILER",
        "CMAKE_CXX_COMPILER",
        "CMAKE_C_FLAGS",
        "CMAKE_CXX_FLAGS",
        "CMAKE_GENERATOR",
        "GGML_SYCL",
        "GGML_CPU",
        "GGML_NATIVE",
        "GGML_OPENMP",
        "GGML_VULKAN",
        "GGML_OPENVINO",
        "GGML_CCACHE",
        "SYCL_",
        "IntelSYCL_",
        "MKL_",
        "DNNL_",
        "LEVEL_ZERO_",
        "ZE_LOADER",
        "OPENSSL_",
        "CURL_",
        "LLAMA_",
    )
    values: dict[str, str] = {}
    if not cache_path.is_file():
        return values
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("//", "#")) or "=" not in line:
            continue
        lhs, value = line.split("=", 1)
        if ":" not in lhs:
            continue
        key = lhs.split(":", 1)[0]
        if key.endswith("-ADVANCED") or key.endswith("-STRINGS"):
            continue
        if key.startswith(prefixes):
            values[key] = value
    return values


def parse_header_versions(cmake_cache: dict[str, str], loaded_libs: list[str]) -> dict[str, str]:
    """Extract exact MKL and oneDNN versions from installed headers."""
    versions: dict[str, str] = {}

    mkl_h_candidates: list[Path] = []
    if cmake_cache.get("MKL_VERSION_H"):
        mkl_h_candidates.append(Path(cmake_cache["MKL_VERSION_H"]))
    if cmake_cache.get("MKL_INCLUDE"):
        mkl_h_candidates.append(Path(cmake_cache["MKL_INCLUDE"]) / "mkl_version.h")
    for lib in loaded_libs:
        if "libmkl_core" in lib:
            mkl_h_candidates.append(Path(lib).resolve().parent.parent / "include" / "mkl_version.h")
    for path in mkl_h_candidates:
        txt = _read_text(path)
        if not txt:
            continue
        maj = re.search(r"#define\s+__INTEL_MKL__\s+(\d+)", txt)
        min_ = re.search(r"#define\s+__INTEL_MKL_MINOR__\s+(\d+)", txt)
        upd = re.search(r"#define\s+__INTEL_MKL_UPDATE__\s+(\d+)", txt)
        bld = re.search(r"#define\s+__INTEL_MKL_BUILD_DATE\s+(\d+)", txt)
        if maj and min_ and upd:
            ver = f"{maj.group(1)}.{min_.group(1)}.{upd.group(1)}"
            if bld:
                ver += f" (build {bld.group(1)})"
            versions["mkl_header"] = ver
            break

    dnnl_h_candidates: list[Path] = []
    if cmake_cache.get("DNNL_DIR"):
        dnnl_h_candidates.append(Path(cmake_cache["DNNL_DIR"]).parents[2] / "include" / "oneapi" / "dnnl" / "dnnl_version.h")
    for lib in loaded_libs:
        if "libdnnl" in lib:
            base = Path(lib).resolve().parent.parent
            dnnl_h_candidates.append(base / "include" / "oneapi" / "dnnl" / "dnnl_version.h")
            dnnl_h_candidates.append(base / "include" / "dnnl_version.h")
    if os.environ.get("DNNLROOT"):
        dnnl_h_candidates.append(Path(os.environ["DNNLROOT"]) / "include" / "oneapi" / "dnnl" / "dnnl_version.h")
    for path in dnnl_h_candidates:
        txt = _read_text(path)
        if not txt:
            continue
        maj = re.search(r"#define\s+DNNL_VERSION_MAJOR\s+(\d+)", txt)
        min_ = re.search(r"#define\s+DNNL_VERSION_MINOR\s+(\d+)", txt)
        pat = re.search(r"#define\s+DNNL_VERSION_PATCH\s+(\d+)", txt)
        if maj and min_ and pat:
            versions["dnnl_header"] = f"{maj.group(1)}.{min_.group(1)}.{pat.group(1)}"
            break

    return versions


def lookup_package_owners(paths: list[str]) -> dict[str, str]:
    """Map filesystem paths to OS package name + version in one batched call."""
    unique: list[str] = []
    seen: set[str] = set()
    for p in paths:
        if p and p not in seen and os.path.exists(p):
            seen.add(p)
            unique.append(p)
    if not unique:
        return {}

    owners: dict[str, str] = {}
    if shutil.which("pacman"):
        # Query both original path and realpath if distinct; Arch owns symlinks too.
        query_paths: list[str] = []
        qseen: set[str] = set()
        for p in unique:
            for cand in (p, os.path.realpath(p)):
                if cand not in qseen and os.path.exists(cand):
                    qseen.add(cand)
                    query_paths.append(cand)
        res = _run_cmd(["pacman", "-Qo", *query_paths], timeout_s=30)
        raw_owners: dict[str, str] = {}
        for line in res["stdout"].splitlines():
            m = re.match(r"^(.+?)\s+is owned by\s+(.+)$", line.strip())
            if m:
                raw_owners[m.group(1)] = m.group(2)
        for p in unique:
            rp = os.path.realpath(p)
            if rp in raw_owners:
                owners[p] = raw_owners[rp]
            elif p in raw_owners:
                owners[p] = raw_owners[p]
        return owners

    if shutil.which("dpkg-query"):
        pkg_for_path: dict[str, str] = {}
        pkgs: set[str] = set()
        for p in unique:
            res = _run_cmd(["dpkg-query", "-S", p], timeout_s=5)
            for line in res["stdout"].splitlines():
                if ": " in line:
                    pkg_part, path_part = line.split(": ", 1)
                    pkg_name = pkg_part.split(",", 1)[0].strip()
                    pkg_for_path[path_part.strip()] = pkg_name
                    pkgs.add(pkg_name)
        pkg_vers: dict[str, str] = {}
        if pkgs:
            vres = _run_cmd(
                ["dpkg-query", "-W", "-f=${binary:Package}\t${Package}\t${Version}\n", *sorted(pkgs)],
                timeout_s=20,
            )
            for line in vres["stdout"].splitlines():
                parts = line.split("\t")
                if len(parts) >= 3:
                    bin_pkg, raw_pkg, ver = parts[0], parts[1], parts[2]
                    if bin_pkg:
                        pkg_vers[bin_pkg] = ver
                    if raw_pkg and raw_pkg not in pkg_vers:
                        pkg_vers[raw_pkg] = ver
        for p in unique:
            pkg = pkg_for_path.get(p) or pkg_for_path.get(os.path.realpath(p))
            if pkg:
                ver = pkg_vers.get(pkg) or pkg_vers.get(pkg.split(":", 1)[0], "")
                owners[p] = f"{pkg} {ver}".strip()
        return owners

    if shutil.which("rpm"):
        res = _run_cmd(["rpm", "-qf", "--qf", "%{NAME}-%{VERSION}-%{RELEASE}.%{ARCH}\n", *unique], timeout_s=30)
        lines = res["stdout"].splitlines()
        if len(lines) == len(unique):
            for p, line in zip(unique, lines):
                if "is not owned" not in line:
                    owners[p] = line.strip()
        return owners

    return owners


def collect_relevant_packages() -> dict[str, str]:
    """Capture relevant OS packages (including header-only & firmware packages)."""
    pkgs: dict[str, str] = {}
    if shutil.which("pacman"):
        res = _run_cmd(["pacman", "-Q"], timeout_s=20)
        if res["ok"]:
            for line in res["stdout"].splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    name, ver = parts[0], parts[1]
                    if any(rx.search(name) for rx in PACKAGE_RELEVANT_PATTERNS):
                        pkgs[name] = ver
    elif shutil.which("dpkg-query"):
        res = _run_cmd(["dpkg-query", "-W", "-f=${binary:Package}\t${Version}\n"], timeout_s=20)
        if res["ok"]:
            for line in res["stdout"].splitlines():
                if "\t" not in line:
                    continue
                name, ver = line.split("\t", 1)
                if any(rx.search(name) for rx in PACKAGE_RELEVANT_PATTERNS):
                    pkgs[name] = ver
    elif shutil.which("rpm"):
        res = _run_cmd(["rpm", "-qa", "--qf", "%{NAME}\t%{VERSION}-%{RELEASE}\n"], timeout_s=20)
        if res["ok"]:
            for line in res["stdout"].splitlines():
                if "\t" not in line:
                    continue
                name, ver = line.split("\t", 1)
                if any(rx.search(name) for rx in PACKAGE_RELEVANT_PATTERNS):
                    pkgs[name] = ver
    return dict(sorted(pkgs.items()))


def collect_source_info(repo_root: Path) -> dict[str, Any]:
    """Capture git commit, branch, describe, and dirty working tree state."""
    sha = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "HEAD"])["stdout"].strip()
    short_sha = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"])["stdout"].strip()
    branch = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"])["stdout"].strip()
    describe = _run_cmd(["git", "-C", str(repo_root), "describe", "--always", "--dirty"])["stdout"].strip()
    porcelain = _run_cmd(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"]
    )["stdout"].splitlines()
    diff_stat = _run_cmd(
        ["git", "-C", str(repo_root), "diff", "--stat", "--no-ext-diff", "HEAD", "--"]
    )["stdout"].strip()
    return {
        "repo_root": str(repo_root),
        "commit": sha or "unknown",
        "commit_short": short_sha or "unknown",
        "branch": branch or "unknown",
        "describe": describe or "unknown",
        "dirty": bool(porcelain),
        "modified_tracked_files": [line.strip() for line in porcelain],
        "diff_stat": diff_stat,
    }


def _probe_tool(name: str, path: str | None, version_flag: str = "--version") -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    rp = p.resolve()
    version_line = ""
    if version_flag:
        res = _run_cmd([str(rp), version_flag], timeout_s=10)
        combined = (res["stdout"] or res["stderr"]).strip()
        lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        version_line = " | ".join(lines[:2])
    return {
        "name": name,
        "path": str(p),
        "realpath": str(rp),
        "version": version_line,
        "sha256": _sha256_file(rp),
    }


def collect_toolchain(cmake_cache: dict[str, str]) -> dict[str, Any]:
    """Inventory compilers, bundled oneAPI SPIR-V pipeline, AOT ocloc, and build tools."""
    tools: dict[str, dict[str, Any]] = {}

    def find_tool(cache_key: str, *defaults: str) -> str | None:
        cached = cmake_cache.get(cache_key)
        if cached and not cached.endswith("-NOTFOUND"):
            return cached if os.path.isfile(cached) else shutil.which(os.path.basename(cached))
        for name in defaults:
            path = shutil.which(name)
            if path:
                return path
        return None

    cc = find_tool("CMAKE_C_COMPILER", "icx", "cc")
    cxx = find_tool("CMAKE_CXX_COMPILER", "icpx", "c++")

    candidates: list[tuple[str, str | None, str]] = [
        ("c_compiler", cc, "--version"),
        ("cxx_compiler", cxx, "--version"),
    ]

    # Bundled oneAPI SYCL / SPIR-V compiler pipeline beside cxx_compiler
    if cxx and os.path.isfile(cxx):
        bin_dir = Path(cxx).resolve().parent
        compiler_sub = bin_dir / "compiler"
        for tool_name, rel, flag in (
            ("oneapi_llvm_spirv", compiler_sub / "llvm-spirv", "--version"),
            ("sycl_post_link", compiler_sub / "sycl-post-link", "--version"),
            ("clang_offload_bundler", compiler_sub / "clang-offload-bundler", "--version"),
            ("spirv_to_ir_wrapper", compiler_sub / "spirv-to-ir-wrapper", "--version"),
            ("opencl_clang", compiler_sub / "clang", "--version"),
            ("sycl_ls", bin_dir / "sycl-ls", ""),
        ):
            if rel.is_file():
                candidates.append((tool_name, str(rel), flag))

    sys_llvm_spirv = find_tool("GGML_SYCL_LLVM_SPIRV", "llvm-spirv")
    if sys_llvm_spirv:
        candidates.append(("system_llvm_spirv", sys_llvm_spirv, "--version"))

    for tool_name, exe, flag in (
        ("spirv_as", "spirv-as", "--version"),
        ("ocloc", "ocloc", "--version"),
        ("cmake", "cmake", "--version"),
        ("ninja", "ninja", "--version"),
        ("ccache", "ccache", "--version"),
    ):
        found = shutil.which(exe)
        if found:
            candidates.append((tool_name, found, flag))

    for key, path, flag in candidates:
        info = _probe_tool(key, path, flag)
        if info is not None:
            tools[key] = info

    # Attach OS package owners in one batch
    owners = lookup_package_owners([t["realpath"] for t in tools.values()])
    for info in tools.values():
        info["package"] = owners.get(info["realpath"], "")

    # Inventory installed oneAPI component directories & active roots
    oneapi_components: dict[str, Any] = {}
    oneapi_root = Path(os.environ.get("ONEAPI_ROOT", "/opt/intel/oneapi"))
    if oneapi_root.is_dir():
        for comp in ("compiler", "mkl", "dnnl", "tbb", "tcm", "umf", "dpl", "ccl", "mpi", "pti", "deep-learning-essentials"):
            cdir = oneapi_root / comp
            if not cdir.is_dir():
                continue
            latest = cdir / "latest"
            latest_target = os.readlink(latest) if latest.is_symlink() else None
            versions = sorted(
                entry.name for entry in cdir.iterdir()
                if entry.is_dir() and not entry.is_symlink() and entry.name != "latest"
            )
            oneapi_components[comp] = {
                "latest": latest_target,
                "installed": versions,
            }

    return {
        "tools": tools,
        "oneapi_root": str(oneapi_root) if oneapi_root.is_dir() else "",
        "oneapi_components": oneapi_components,
    }


def _elf_runpath(binary: Path) -> str:
    if not shutil.which("readelf"):
        return ""
    res = _run_cmd(["readelf", "-d", str(binary)], timeout_s=10)
    if not res["ok"]:
        return ""
    paths: list[str] = []
    for line in res["stdout"].splitlines():
        if "(RUNPATH)" in line or "(RPATH)" in line:
            m = re.search(r"\[([^\]]+)\]", line)
            if m:
                paths.append(m.group(1))
    return ";".join(paths)


def _parse_ldd(binary: Path, env: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return (resolved_paths, missing_sonames) from ldd."""
    if not shutil.which("ldd"):
        return [], []
    res = _run_cmd(["ldd", str(binary)], env=env, timeout_s=15)
    resolved: list[str] = []
    missing: list[str] = []
    for line in res["stdout"].splitlines():
        s = line.strip()
        if "not found" in s:
            missing.append(s.split("=>", 1)[0].strip())
            continue
        m = re.search(r"=>\s+(/\S+)", s)
        if m:
            resolved.append(m.group(1))
        elif s.startswith("/"):
            resolved.append(s.split()[0])
    return resolved, missing


def parse_sycl_device_probe_banner(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Parse ggml-sycl startup `Build with Macros:` and `Running with Environment Variables:` blocks."""
    macros: dict[str, str] = {}
    effective_env: dict[str, str] = {}
    target: dict[str, str] | None = None
    for raw_ln in text.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw_ln)
        line = re.sub(r"^(?:\d+\.\d{2}\.\d{3}\.\d{3} )?[IWED] ", "", line)
        stripped = line.strip()
        if stripped == "Build with Macros:":
            target = macros
        elif stripped == "Running with Environment Variables:":
            target = effective_env
        elif not line.startswith("  "):
            target = None
        elif target is not None and ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            if not key or (target is effective_env and any(sec in key.upper() for sec in ENV_SECRET_MARKERS)):
                continue
            target[key] = val.strip()
    return macros, effective_env


def _binary_probe_env(env: dict[str, str]) -> dict[str, str]:
    # CLI options can truncate the caller's log or initialize SYCL before verbosity is set.
    return {k: v for k, v in env.items() if not k.startswith("LLAMA_ARG_") and k != "MTMD_BACKEND_DEVICE"}


def _probe_runtime_dlopen(
    binary: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    """Run `<binary> --list-devices` with LD_DEBUG=libs to capture all dlopen'd DSOs."""
    with tempfile.TemporaryDirectory(prefix="llama-sbom-lddbg-") as td:
        out_prefix = os.path.join(td, "ld")
        probe_env = _binary_probe_env(env)
        probe_env.update({
            "LD_DEBUG": "libs",
            "LD_DEBUG_OUTPUT": out_prefix,
            "LLAMA_ARG_LOG_VERBOSITY": "4",
            "LLAMA_ARG_LOG_PREFIX": "0",
            "LLAMA_ARG_LOG_TIMESTAMPS": "0",
            "LLAMA_ARG_LOG_COLORS": "0",
            "LLAMA_ARG_LOG_JSONL": "0",
        })
        resolved_bin = str(binary.resolve())
        res = _run_cmd([resolved_bin, "--list-devices"], env=probe_env, timeout_s=25)
        loaded: list[str] = []
        seen: set[str] = set()
        for trace_file in sorted(glob.glob(out_prefix + "*")):
            txt = _read_text(Path(trace_file)) or ""
            for line in txt.splitlines():
                if "calling init:" in line:
                    lib_path = line.split("calling init:", 1)[1].strip()
                    if lib_path.startswith("/") and lib_path not in seen:
                        seen.add(lib_path)
                        loaded.append(lib_path)
        sycl_macros, sycl_env = parse_sycl_device_probe_banner(res["stdout"] + "\n" + res["stderr"])
        return {
            "binary": str(binary),
            "ok": res["ok"],
            "returncode": res["returncode"],
            "devices_stdout": res["stdout"].strip(),
            "devices_stderr": res["stderr"].strip(),
            "sycl_compiled_macros": sycl_macros,
            "sycl_effective_env": sycl_env,
            "loaded_paths": loaded,
        }


def collect_artifacts_and_libraries(
    build_dir: Path | None,
    probe_binary: Path | None,
    extra_binaries: list[Path],
    env: dict[str, str],
    run_runtime_probe: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Collect built artifact hashes plus merged linked + dlopen external libraries."""
    bin_dir = None
    if build_dir is not None:
        bin_dir = (build_dir / "bin") if (build_dir / "bin").is_dir() else build_dir

    artifact_paths: list[Path] = []
    if bin_dir is not None and bin_dir.is_dir():
        for name in (
            "llama-bench",
            "llama-cli",
            "llama-server",
            "llama-perplexity",
            "llama-completion",
            "libggml-sycl.so",
            "libggml-cpu.so",
            "libggml.so",
            "libggml-base.so",
            "libllama.so",
            "libllama-common.so",
        ):
            cand = bin_dir / name
            if cand.exists():
                artifact_paths.append(cand)
    for eb in extra_binaries:
        if eb.exists() and eb not in artifact_paths:
            artifact_paths.append(eb)

    artifacts: dict[str, Any] = {}
    for ap in artifact_paths:
        rp = ap.resolve()
        info: dict[str, Any] = {
            "path": str(ap),
            "realpath": str(rp),
            "size_bytes": rp.stat().st_size if rp.is_file() else 0,
            "sha256": _sha256_file(rp),
            "runpath": _elf_runpath(rp),
        }
        if ap.name in ("llama-cli", "llama-server", "llama-perplexity", "llama-completion"):
            vres = _run_cmd([str(rp), "--version"], env=_binary_probe_env(env), timeout_s=10)
            vtxt = (vres["stdout"] or vres["stderr"]).strip()
            vlines = [ln.strip() for ln in vtxt.splitlines() if ln.strip()]
            info["version"] = " | ".join(vlines[:2])
        artifacts[ap.name] = info

    # Choose target binary for ldd + runtime probe
    selected_probe = probe_binary
    if selected_probe is None and bin_dir is not None:
        for name in ("llama-bench", "llama-cli", "llama-perplexity", "llama-server", "llama-completion"):
            cand = bin_dir / name
            if cand.is_file() and os.access(cand, os.X_OK):
                selected_probe = cand
                break

    linked_set: set[str] = set()
    missing_libs: list[str] = []
    ldd_targets: list[Path] = []
    if selected_probe is not None and selected_probe.is_file():
        ldd_targets.append(selected_probe)
    if bin_dir is not None and (bin_dir / "libggml-sycl.so").exists():
        ldd_targets.append(bin_dir / "libggml-sycl.so")

    for target in ldd_targets:
        resolved, missing = _parse_ldd(target, env)
        linked_set.update(resolved)
        for m in missing:
            if m not in missing_libs:
                missing_libs.append(m)

    runtime_probe: dict[str, Any] = {
        "performed": False,
        "binary": str(selected_probe) if selected_probe else "",
        "ok": False,
        "devices_stdout": "",
        "devices_stderr": "",
        "sycl_compiled_macros": {},
        "sycl_effective_env": {},
        "missing_linked_libs": missing_libs,
    }
    dlopen_set: set[str] = set()
    if run_runtime_probe and selected_probe is not None and selected_probe.is_file():
        probe = _probe_runtime_dlopen(selected_probe, env)
        runtime_probe.update({
            "performed": True,
            "ok": probe["ok"],
            "returncode": probe["returncode"],
            "devices_stdout": probe["devices_stdout"],
            "devices_stderr": probe["devices_stderr"],
            "sycl_compiled_macros": probe.get("sycl_compiled_macros") or {},
            "sycl_effective_env": probe.get("sycl_effective_env") or {},
        })
        dlopen_set.update(probe["loaded_paths"])

    # Merge linked + dlopen libraries keyed by resolved realpath
    merged: dict[str, dict[str, Any]] = {}
    for src_kind, path_set in (("linked", linked_set), ("dlopen", dlopen_set)):
        for p_str in sorted(path_set):
            p = Path(p_str)
            if not p.exists():
                continue
            rp = str(p.resolve())
            entry = merged.get(rp)
            if entry is None:
                entry = {
                    "name": p.name,
                    "path": p_str,
                    "realpath": rp,
                    "category": categorize_library(p_str, build_dir),
                    "mechanisms": set(),
                    "size_bytes": Path(rp).stat().st_size if Path(rp).is_file() else 0,
                    "sha256": _sha256_file(Path(rp)),
                }
                merged[rp] = entry
            entry["mechanisms"].add(src_kind)

    owners = lookup_package_owners([e["path"] for e in merged.values()] + [e["realpath"] for e in merged.values()])
    libraries: list[dict[str, Any]] = []
    category_order = {
        "sycl_compiler": 0,
        "oneapi_math": 1,
        "oneapi_runtime": 2,
        "level_zero": 3,
        "compute_runtime": 4,
        "igc_spirv": 5,
        "gmmlib": 6,
        "system_core": 7,
        "other": 8,
        "project": 9,
    }
    for entry in merged.values():
        mechs = entry.pop("mechanisms")
        if "linked" in mechs and "dlopen" in mechs:
            entry["load_mechanism"] = "linked+dlopen"
        elif "dlopen" in mechs:
            entry["load_mechanism"] = "dlopen"
        else:
            entry["load_mechanism"] = "linked"
        entry["package"] = owners.get(entry["realpath"]) or owners.get(entry["path"]) or ""
        libraries.append(entry)

    libraries.sort(key=lambda e: (category_order.get(e["category"], 99), e["name"], e["realpath"]))
    return artifacts, libraries, runtime_probe


def _find_firmware_blob(relpath: str) -> dict[str, Any]:
    """Locate a firmware file under /lib/firmware (raw or compressed) and hash it."""
    base = Path("/lib/firmware") / relpath
    for suffix in ("", ".zst", ".xz", ".gz"):
        cand = Path(str(base) + suffix)
        if cand.is_file():
            return {
                "path": str(cand),
                "size_bytes": cand.stat().st_size,
                "sha256": _sha256_file(cand),
            }
    return {"path": "", "size_bytes": 0, "sha256": None}


def _collect_kernel_gpu_logs() -> str:
    """Read boot kernel logs via journalctl -k -b with dmesg fallback."""
    if shutil.which("journalctl"):
        res = _run_cmd(["journalctl", "-k", "-b", "--no-pager"], timeout_s=15)
        if res["ok"] and res["stdout"].strip():
            return res["stdout"]
    if shutil.which("dmesg"):
        res = _run_cmd(["dmesg"], timeout_s=15)
        if res["ok"] and res["stdout"].strip():
            return res["stdout"]
    return ""


def count_gpu_fault_lines(log_text: str) -> list[str]:
    """Return kernel log lines matching both i915/xe driver and GPU fault terms."""
    hits: list[str] = []
    for line in log_text.splitlines():
        if GPU_FAULT_DRIVER_RE.search(line) and GPU_FAULT_EVENT_RE.search(line):
            if GPU_BENIGN_BOOT_RE.search(line):
                continue
            hits.append(line.strip())
    return hits


def kmsg_lines_since(before: list[str], after: list[str]) -> list[str]:
    """Return newly appended kernel log lines via suffix overlap (handles ring wrap)."""
    if not before:
        return list(after)
    for dropped in range(len(before)):
        kept = len(before) - dropped
        if kept <= len(after) and after[:kept] == before[dropped:]:
            return after[kept:]
    return list(after)


def parse_gpu_firmware_from_logs(log_text: str) -> dict[str, Any]:
    """Extract GuC, HuC, DMC firmware versions and stepping from kernel logs."""
    fw: dict[str, Any] = {}
    for line in log_text.splitlines():
        m_step = re.search(r"(xe|i915)\s+([0-9a-f:.]+):.*Found\s+(\S+)\s+\(device ID\s+([0-9a-f]+)\).*stepping\s+(\S+)", line, re.IGNORECASE)
        if m_step and "stepping" not in fw:
            fw["stepping"] = {
                "driver": m_step.group(1),
                "bdf": m_step.group(2),
                "platform": m_step.group(3),
                "device_id": m_step.group(4),
                "stepping": m_step.group(5),
            }
        m_guc = re.search(r"Using GuC firmware from\s+(\S+)\s+version\s+(\S+)", line)
        if m_guc and "guc" not in fw:
            fw["guc"] = {
                "name": m_guc.group(1),
                "version": m_guc.group(2),
                **_find_firmware_blob(m_guc.group(1)),
            }
        m_huc = re.search(r"Using HuC firmware from\s+(\S+)(?:\s+version\s+(\S+))?", line)
        if m_huc and "huc" not in fw:
            fw["huc"] = {
                "name": m_huc.group(1),
                "version": m_huc.group(2) or "loaded",
                **_find_firmware_blob(m_huc.group(1)),
            }
        m_dmc = re.search(r"Finished loading DMC firmware\s+(\S+)\s+\(([^)]+)\)", line)
        if m_dmc and "dmc" not in fw:
            fw["dmc"] = {
                "name": m_dmc.group(1),
                "version": m_dmc.group(2),
                **_find_firmware_blob(m_dmc.group(1)),
            }
    return fw


def collect_pci_gpus() -> list[dict[str, Any]]:
    """Inspect PCI display/compute GPUs, bound kernel drivers, PCIe link, and sysfs knobs."""
    gpus: list[dict[str, Any]] = []
    pci_root = Path("/sys/bus/pci/devices")
    if not pci_root.is_dir():
        return gpus

    for dev in sorted(pci_root.iterdir()):
        cls = _read_text(dev / "class") or ""
        if not cls.startswith("0x03"):
            continue
        driver = ""
        drv_link = dev / "driver"
        if drv_link.is_symlink():
            driver = os.path.basename(os.readlink(drv_link))

        gpu: dict[str, Any] = {
            "bdf": dev.name,
            "class": cls,
            "vendor": _read_text(dev / "vendor") or "",
            "device": _read_text(dev / "device") or "",
            "subsystem_vendor": _read_text(dev / "subsystem_vendor") or "",
            "subsystem_device": _read_text(dev / "subsystem_device") or "",
            "driver": driver or "none",
            "pcie": {
                "current_link_speed": _read_text(dev / "current_link_speed") or "",
                "current_link_width": _read_text(dev / "current_link_width") or "",
                "max_link_speed": _read_text(dev / "max_link_speed") or "",
                "max_link_width": _read_text(dev / "max_link_width") or "",
            },
            "sysfs": {},
        }

        # xe sysfs knobs
        xe_keys = (
            "tile0/gt0/ccs_mode",
            "tile0/gt0/num_cslices",
            "tile0/gt0/freq0/cur_freq",
            "tile0/gt0/freq0/min_freq",
            "tile0/gt0/freq0/max_freq",
            "tile0/gt0/freq0/rp0_freq",
            "tile0/gt0/engines/ccs/preempt_timeout_us",
            "tile0/gt0/engines/ccs/job_timeout_ms",
            "tile0/gt0/engines/ccs/timeslice_duration_us",
            "tile0/gt0/engines/rcs/preempt_timeout_us",
            "tile0/gt0/engines/bcs/preempt_timeout_us",
        )
        for rel in xe_keys:
            val = _read_text(dev / rel)
            if val is not None:
                gpu["sysfs"][rel] = val

        # i915 sysfs knobs (if i915 bound)
        if driver == "i915":
            drm_dir = dev / "drm"
            if drm_dir.is_dir():
                for card in sorted(drm_dir.glob("card*")):
                    if "-" in card.name:
                        continue
                    for fname in ("gt_cur_freq_mhz", "gt_min_freq_mhz", "gt_max_freq_mhz", "gt_RP0_freq_mhz"):
                        val = _read_text(card / fname)
                        if val is not None:
                            gpu["sysfs"][f"{card.name}/{fname}"] = val
                    eng_dir = card / "engine"
                    if eng_dir.is_dir():
                        for eng in sorted(eng_dir.iterdir()):
                            for param in ("preempt_timeout_ms", "timeslice_duration_ms"):
                                val = _read_text(eng / param)
                                if val is not None:
                                    gpu["sysfs"][f"{card.name}/engine/{eng.name}/{param}"] = val

        # Selected kernel module parameters for this driver
        mod_params: dict[str, str] = {}
        if driver in ("xe", "i915"):
            pdir = Path(f"/sys/module/{driver}/parameters")
            if pdir.is_dir():
                for pname in ("force_probe", "enable_guc", "guc_log_level", "request_timeout_ms", "max_vfs"):
                    val = _read_text(pdir / pname)
                    if val is not None and val != "":
                        mod_params[pname] = val
        if mod_params:
            gpu["module_parameters"] = mod_params

        gpus.append(gpu)
    return gpus


def collect_cpu_and_memory() -> dict[str, Any]:
    """Collect CPU model, core counts, governor, L3 cache, RAM, and THP state."""
    cpu_model = ""
    logical_cores = os.cpu_count() or 0
    physical_ids: set[tuple[str, str]] = set()
    cpuinfo = _read_text(Path("/proc/cpuinfo")) or ""
    cur_phys = ""
    cur_core = ""
    for line in cpuinfo.splitlines():
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        if k == "model name" and not cpu_model:
            cpu_model = v
        elif k == "physical id":
            cur_phys = v
        elif k == "core id":
            cur_core = v
            if cur_phys != "" or cur_core != "":
                physical_ids.add((cur_phys, cur_core))

    l3_caches: list[str] = []
    for idx_dir in sorted(glob.glob("/sys/devices/system/cpu/cpu0/cache/index*")):
        lvl = _read_text(Path(idx_dir) / "level")
        sz = _read_text(Path(idx_dir) / "size")
        if lvl == "3" and sz:
            l3_caches.append(sz)

    governor = _read_text(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")) or ""

    mem_total_kib = 0
    meminfo = _read_text(Path("/proc/meminfo")) or ""
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_total_kib = int(parts[1])
            break

    thp = _read_text(Path("/sys/kernel/mm/transparent_hugepage/enabled")) or ""

    return {
        "cpu_model": cpu_model,
        "physical_cores": len(physical_ids) if physical_ids else logical_cores,
        "logical_cores": logical_cores,
        "cpu0_l3_cache": ", ".join(l3_caches),
        "scaling_governor": governor,
        "ram_total_mib": round(mem_total_kib / 1024.0, 1) if mem_total_kib else 0.0,
        "transparent_hugepage": thp,
    }


def _load_gpu_tenancy_module() -> Any | None:
    """Load scripts/perf/gpu_tenancy.py so tenancy matches the repo's DRM client gate."""
    tenancy_path = Path(__file__).resolve().parent / "perf" / "gpu_tenancy.py"
    if not tenancy_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("llama_sbom_gpu_tenancy", tenancy_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("llama_sbom_gpu_tenancy", mod)
    spec.loader.exec_module(mod)
    return mod


def check_render_node_tenancy(render_node: str) -> dict[str, Any]:
    """Derive GPU sole tenancy from the kernel's DRM client list (fail-closed to unknown)."""
    node_path = Path(render_node)
    if not node_path.exists():
        return {
            "node": render_node,
            "exists": False,
            "sole_tenant": None,
            "holder_count": None,
            "holders": [],
            "probe_method": "debugfs_drm_clients",
            "probe_error": f"{render_node} does not exist",
        }
    tenancy_mod = _load_gpu_tenancy_module()
    if tenancy_mod is None:
        return {
            "node": render_node,
            "exists": True,
            "sole_tenant": None,
            "holder_count": None,
            "holders": [],
            "probe_method": "debugfs_drm_clients",
            "probe_error": "scripts/perf/gpu_tenancy.py unavailable",
        }
    try:
        clients = tenancy_mod.probe_holders(render_node, sample_activity=False)
        holders = tenancy_mod.describe_holders(clients)
    except Exception as exc:
        return {
            "node": render_node,
            "exists": True,
            "sole_tenant": None,
            "holder_count": None,
            "holders": [],
            "probe_method": "debugfs_drm_clients",
            "probe_error": str(exc),
        }
    return {
        "node": render_node,
        "exists": True,
        "sole_tenant": len(clients) == 0,
        "holder_count": len(clients),
        "holders": holders,
        "probe_method": "debugfs_drm_clients",
    }


def collect_driver_and_hardware(
    env: dict[str, str],
    render_node: str,
    sycl_ls_path: str | None = None,
) -> dict[str, Any]:
    """Collect OS, kernel, PCI GPUs, firmware, sycl-ls, tenancy, and CPU/RAM."""
    os_pretty = ""
    os_rel = _read_text(Path("/etc/os-release")) or ""
    for line in os_rel.splitlines():
        if line.startswith("PRETTY_NAME="):
            os_pretty = line.split("=", 1)[1].strip().strip('"')
            break

    uname = platform.uname()
    cmdline_raw = _read_text(Path("/proc/cmdline")) or ""
    klogs = _collect_kernel_gpu_logs()
    firmware = parse_gpu_firmware_from_logs(klogs)
    gpus = collect_pci_gpus()

    sycl_ls_exe = sycl_ls_path or shutil.which("sycl-ls")
    sycl_ls_lines: list[str] = []
    if sycl_ls_exe and os.path.isfile(sycl_ls_exe):
        res = _run_cmd([sycl_ls_exe], env=env, timeout_s=15)
        if res["ok"]:
            sycl_ls_lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]

    return {
        "os": os_pretty or platform.platform(),
        "kernel_release": uname.release,
        "kernel_version": uname.version,
        "arch": uname.machine,
        "kernel_cmdline_relevant": filter_cmdline(cmdline_raw),
        "gpus": gpus,
        "firmware": firmware,
        "sycl_ls": sycl_ls_lines,
        "render_node": check_render_node_tenancy(render_node),
        "host": collect_cpu_and_memory(),
        "kernel_gpu_fault_count_this_boot": len(count_gpu_fault_lines(klogs)),
    }


def collect_inputs(paths: list[Path], skip_hash: bool = False) -> list[dict[str, Any]]:
    """Record model/corpus inputs with size and content SHA-256."""
    items: list[dict[str, Any]] = []
    for p in paths:
        rp = p.resolve() if p.exists() else p
        size = rp.stat().st_size if rp.is_file() else 0
        items.append({
            "name": p.name,
            "path": str(p),
            "realpath": str(rp),
            "exists": rp.is_file(),
            "size_bytes": size,
            "sha256": None if (skip_hash or not rp.is_file()) else _sha256_file(rp),
        })
    return items


CRITICAL_COMPILE_OPTION_KEYS = frozenset({
    "GGML_SYCL",
    "GGML_SYCL_TARGET",
    "GGML_SYCL_F16",
    "GGML_SYCL_GRAPH",
    "GGML_SYCL_DEVICE_CODE_SPLIT",
    "GGML_SYCL_SUPPORT_LEVEL_ZERO_API",
    "GGML_SYCL_DNN_EFFECTIVE",
    "GGML_SYCL_FA_LARGE_GRF",
    "GGML_SYCL_TURBO_QUANT",
    "CMAKE_C_FLAGS",
    "CMAKE_C_FLAGS_CONFIG",
    "CMAKE_CXX_FLAGS",
    "CMAKE_CXX_FLAGS_CONFIG",
})


def extract_effective_compile_options(compile_section: dict[str, Any]) -> dict[str, str]:
    """Normalize effective numerical/backend compile options and compiler flags."""
    if not isinstance(compile_section, dict):
        return {}
    snap = compile_section.get("cmake_snapshot") or {}
    if not isinstance(snap, dict):
        snap = {}
    sycl_snap = snap.get("sycl") if isinstance(snap.get("sycl"), dict) else {}
    cpu_snap = snap.get("cpu") if isinstance(snap.get("cpu"), dict) else {}
    comp_snap = snap.get("compilers") if isinstance(snap.get("compilers"), dict) else {}
    raw_opts = compile_section.get("cmake_options") or {}
    if not isinstance(raw_opts, dict):
        raw_opts = {}

    effective: dict[str, str] = {}

    def put(key: str, *candidates: Any) -> None:
        for val in candidates:
            if val is not None and str(val) != "":
                effective[key] = str(val)
                return

    bt = str(compile_section.get("build_type") or (snap.get("cmake") or {}).get("build_type") or "").upper()
    c_flags_cfg_key = f"CMAKE_C_FLAGS_{bt}" if bt else ""
    cxx_flags_cfg_key = f"CMAKE_CXX_FLAGS_{bt}" if bt else ""

    put("GGML_SYCL", sycl_snap.get("enabled"), raw_opts.get("GGML_SYCL"))
    put("GGML_SYCL_TARGET", sycl_snap.get("target"), raw_opts.get("GGML_SYCL_TARGET"))
    put("GGML_SYCL_F16", sycl_snap.get("f16"), raw_opts.get("GGML_SYCL_F16"))
    put("GGML_SYCL_GRAPH", sycl_snap.get("graph"), raw_opts.get("GGML_SYCL_GRAPH"))
    put("GGML_SYCL_DEVICE_CODE_SPLIT", sycl_snap.get("device_code_split"), raw_opts.get("GGML_SYCL_DEVICE_CODE_SPLIT"))
    put("GGML_SYCL_SUPPORT_LEVEL_ZERO_API", sycl_snap.get("level_zero_api"), raw_opts.get("GGML_SYCL_SUPPORT_LEVEL_ZERO_API"))
    put("GGML_SYCL_DNN_EFFECTIVE", sycl_snap.get("dnn_effective"), raw_opts.get("GGML_SYCL_DNNL_EFFECTIVE"), raw_opts.get("GGML_SYCL_DNN"))
    put("GGML_SYCL_FA_LARGE_GRF", sycl_snap.get("fa_large_grf"), raw_opts.get("GGML_SYCL_FA_LARGE_GRF"))
    put("GGML_SYCL_TURBO_QUANT", sycl_snap.get("turbo_quant"), raw_opts.get("GGML_SYCL_TURBO_QUANT"))
    put("CMAKE_C_FLAGS", comp_snap.get("c_flags"), raw_opts.get("CMAKE_C_FLAGS"))
    put("CMAKE_C_FLAGS_CONFIG", comp_snap.get("c_flags_config"), raw_opts.get(c_flags_cfg_key) if c_flags_cfg_key else None)
    put("CMAKE_CXX_FLAGS", comp_snap.get("cxx_flags"), raw_opts.get("CMAKE_CXX_FLAGS"))
    put("CMAKE_CXX_FLAGS_CONFIG", comp_snap.get("cxx_flags_config"), raw_opts.get(cxx_flags_cfg_key) if cxx_flags_cfg_key else None)
    put("GGML_CPU", cpu_snap.get("enabled"), raw_opts.get("GGML_CPU"))
    put("GGML_NATIVE", cpu_snap.get("native"), raw_opts.get("GGML_NATIVE"))
    put("GGML_OPENMP", cpu_snap.get("openmp"), raw_opts.get("GGML_OPENMP"))
    put("GGML_CPU_REPACK", cpu_snap.get("repack"), raw_opts.get("GGML_CPU_REPACK"))
    put("MKL_INTERFACE", sycl_snap.get("mkl_interface"), raw_opts.get("MKL_INTERFACE_FULL"))
    put("MKL_LINK", sycl_snap.get("mkl_link"), raw_opts.get("MKL_LINK"))
    put("MKL_THREADING", sycl_snap.get("mkl_threading"), raw_opts.get("MKL_THREADING"))

    skip_raw = {
        "GGML_SYCL_DEVICE_ARCH",
        "GGML_SYCL_DEVICE_ARCH_NORMALIZED",
        "GGML_SYCL_XMX_GATHER",
        "GGML_SYCL_XMX_GATHER_EFFECTIVE",
        "GGML_SYCL_DNN",
        "GGML_SYCL_DNNL_EFFECTIVE",
        "MKL_INTERFACE_FULL",
    }
    for k in sorted(raw_opts):
        if k in effective or k in skip_raw:
            continue
        if k.startswith("GGML_SYCL_") and not k.endswith(("_DIR", "_LIB", "_PATH", "_INCLUDE_DIR")):
            val = raw_opts[k]
            if val is not None and str(val) != "":
                effective[k] = str(val)

    return effective


def compute_stack_fingerprint(sbom: dict[str, Any]) -> str:
    """Compute a short deterministic fingerprint over key stack identity fields."""
    key_cats = {"sycl_compiler", "oneapi_math", "oneapi_runtime", "level_zero", "compute_runtime", "igc_spirv", "gmmlib"}
    lib_hashes = sorted(
        f"{lib['name']}={lib.get('sha256') or ''}"
        for lib in (sbom.get("runtime_libraries") or [])
        if lib.get("category") in key_cats
    )
    intel_gpus = [
        {
            "bdf": g.get("bdf"),
            "device": g.get("device"),
            "driver": g.get("driver"),
            "ccs_mode": (g.get("sysfs") or {}).get("tile0/gt0/ccs_mode", ""),
        }
        for g in ((sbom.get("driver_and_hardware") or {}).get("gpus") or [])
    ]
    payload = {
        "source_commit": (sbom.get("source") or {}).get("commit"),
        "source_dirty": (sbom.get("source") or {}).get("dirty"),
        "build_mode": (sbom.get("compile") or {}).get("build_mode"),
        "build_type": (sbom.get("compile") or {}).get("build_type"),
        "sycl_device_arch": (sbom.get("compile") or {}).get("sycl_device_arch"),
        "sycl_xmx_gather_effective": (sbom.get("compile") or {}).get("sycl_xmx_gather_effective"),
        "compile_options": extract_effective_compile_options(sbom.get("compile") or {}),
        "sycl_compiled_macros": (sbom.get("runtime_probe") or {}).get("sycl_compiled_macros") or {},
        "cxx_compiler_version": (((sbom.get("toolchain") or {}).get("tools") or {}).get("cxx_compiler") or {}).get("version"),
        "kernel_release": (sbom.get("driver_and_hardware") or {}).get("kernel_release"),
        "gpus": intel_gpus,
        "guc_version": (((sbom.get("driver_and_hardware") or {}).get("firmware") or {}).get("guc") or {}).get("version"),
        "gpu_stack_libs": lib_hashes,
        "runtime_env": sbom.get("runtime_env") or {},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def detect_build_run_drift(
    compile_section: dict[str, Any] | None,
    toolchain: dict[str, Any] | None,
    driver_hw: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Detect host kernel, toolchain, or SDK drift between configure time and run time."""
    if not isinstance(compile_section, dict):
        return []
    snap = compile_section.get("cmake_snapshot")
    if not isinstance(snap, dict) or not snap:
        return []

    drift: list[dict[str, str]] = []
    tools = (toolchain.get("tools") if isinstance(toolchain, dict) else None) or {}
    if not isinstance(tools, dict):
        tools = {}

    # 1. Host kernel release at configure time vs run time
    snap_host = snap.get("host") if isinstance(snap.get("host"), dict) else {}
    cfg_kernel = str(snap_host.get("kernel_release") or "").strip()
    live_kernel = str((driver_hw.get("kernel_release") if isinstance(driver_hw, dict) else "") or "").strip()
    if cfg_kernel and live_kernel and cfg_kernel != live_kernel:
        drift.append({
            "severity": "CRITICAL",
            "field": "host.kernel_release",
            "configured": cfg_kernel,
            "live": live_kernel,
        })

    # 2. Compiler versions & stamped tool binary SHA-256 hashes
    snap_comp = snap.get("compilers") if isinstance(snap.get("compilers"), dict) else {}
    snap_hashes = snap.get("tool_hashes") if isinstance(snap.get("tool_hashes"), dict) else {}
    critical_tools = {"cxx_compiler", "oneapi_llvm_spirv", "ocloc"}
    version_flagged: set[str] = set()

    for tool_key, ver_field in (("cxx_compiler", "cxx_compiler_version"), ("c_compiler", "c_compiler_version")):
        cfg_ver = str(snap_comp.get(ver_field) or "").strip()
        live_tool = tools.get(tool_key) if isinstance(tools.get(tool_key), dict) else {}
        live_ver = str(live_tool.get("version") or "").strip()
        if cfg_ver and live_ver and not re.search(rf"(?<![\d.]){re.escape(cfg_ver)}(?![\d.])", live_ver):
            drift.append({
                "severity": "CRITICAL" if tool_key in critical_tools else "WARN",
                "field": f"toolchain.{tool_key}.version",
                "configured": cfg_ver,
                "live": live_ver,
            })
            version_flagged.add(tool_key)

    for tool_key in ("cxx_compiler", "c_compiler", "oneapi_llvm_spirv", "system_llvm_spirv", "ocloc"):
        if tool_key in version_flagged:
            continue
        cfg_sha = str(snap_hashes.get(tool_key) or "").strip()
        live_tool = tools.get(tool_key) if isinstance(tools.get(tool_key), dict) else {}
        live_sha = str(live_tool.get("sha256") or "").strip()
        if cfg_sha and cfg_sha != live_sha:
            drift.append({
                "severity": "CRITICAL" if live_sha and tool_key in critical_tools else "WARN",
                "field": f"toolchain.{tool_key}.sha256",
                "configured": _short_hash(cfg_sha),
                "live": _short_hash(live_sha) if live_sha else "missing",
            })

    # 3. oneDNN header version at configure time vs run time
    snap_sycl = snap.get("sycl") if isinstance(snap.get("sycl"), dict) else {}
    cfg_dnnl = str(snap_sycl.get("dnnl_version") or "").strip()
    hvs = compile_section.get("header_versions") if isinstance(compile_section.get("header_versions"), dict) else {}
    live_dnnl = str(hvs.get("dnnl_header") or "").strip()
    if cfg_dnnl and live_dnnl and cfg_dnnl != live_dnnl:
        drift.append({
            "severity": "CRITICAL",
            "field": "sdk.dnnl_version",
            "configured": cfg_dnnl,
            "live": live_dnnl,
        })

    return drift


def collect_sbom(
    repo_root: Path,
    build_dir: Path | None = None,
    probe_binary: Path | None = None,
    extra_binaries: list[Path] | None = None,
    inputs: list[Path] | None = None,
    skip_input_hash: bool = False,
    run_runtime_probe: bool = True,
    render_node: str = "/dev/dri/renderD128",
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the complete build + runtime SBOM dictionary."""
    effective_env = dict(os.environ if env is None else env)
    source = collect_source_info(repo_root)

    compile_snapshot: dict[str, Any] = {}
    build_metadata: dict[str, Any] = {}
    cmake_cache: dict[str, str] = {}
    if build_dir is not None:
        snap_path = build_dir / "build-sbom-compile.json"
        if snap_path.is_file():
            try:
                compile_snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                compile_snapshot = {}
        meta_path = build_dir / "build-metadata.json"
        if meta_path.is_file():
            try:
                build_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                build_metadata = {}
        cmake_cache = parse_cmake_cache(build_dir / "CMakeCache.txt")

    toolchain = collect_toolchain(cmake_cache)
    artifacts, libraries, runtime_probe = collect_artifacts_and_libraries(
        build_dir=build_dir,
        probe_binary=probe_binary,
        extra_binaries=extra_binaries or [],
        env=effective_env,
        run_runtime_probe=run_runtime_probe,
    )
    header_versions = parse_header_versions(
        cmake_cache,
        [lib["realpath"] for lib in libraries],
    )

    sycl_arch = (
        build_metadata.get("sycl_device_arch")
        or cmake_cache.get("GGML_SYCL_DEVICE_ARCH_NORMALIZED")
        or cmake_cache.get("GGML_SYCL_DEVICE_ARCH")
        or ""
    )
    build_mode = build_metadata.get("build_mode") or ("AOT" if sycl_arch else "JIT")

    compile_section = {
        "build_dir": str(build_dir) if build_dir else "",
        "build_type": cmake_cache.get("CMAKE_BUILD_TYPE") or compile_snapshot.get("cmake", {}).get("build_type", ""),
        "generator": cmake_cache.get("CMAKE_GENERATOR") or compile_snapshot.get("cmake", {}).get("generator", ""),
        "build_mode": build_mode,
        "sycl_device_arch": sycl_arch,
        "sycl_xmx_gather_requested": build_metadata.get("sycl_xmx_gather_requested") or cmake_cache.get("GGML_SYCL_XMX_GATHER", ""),
        "sycl_xmx_gather_effective": build_metadata.get("sycl_xmx_gather_effective") or cmake_cache.get("GGML_SYCL_XMX_GATHER_EFFECTIVE", ""),
        "build_metadata_source_sha": build_metadata.get("source_sha", ""),
        "cmake_snapshot": compile_snapshot,
        "header_versions": header_versions,
        "cmake_options": {
            k: cmake_cache[k]
            for k in sorted(cmake_cache)
            if k.startswith((
                "GGML_SYCL",
                "GGML_CPU",
                "GGML_NATIVE",
                "GGML_OPENMP",
                "MKL_",
                "SYCL_",
                "LEVEL_ZERO_VERSION",
                "LLAMA_OPENSSL",
                "LLAMA_BUILD_",
                "CMAKE_C_FLAGS",
                "CMAKE_CXX_FLAGS",
            ))
        },
    }

    sycl_ls_tool = toolchain["tools"].get("sycl_ls", {}).get("path")
    driver_hw = collect_driver_and_hardware(
        env=effective_env,
        render_node=render_node,
        sycl_ls_path=sycl_ls_tool,
    )

    drift = detect_build_run_drift(compile_section, toolchain, driver_hw)

    sbom: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "collected_at_utc": _utc_now_iso(),
        "source": source,
        "compile": compile_section,
        "build_vs_run_drift": drift,
        "toolchain": toolchain,
        "artifacts": artifacts,
        "runtime_probe": runtime_probe,
        "runtime_libraries": libraries,
        "packages": collect_relevant_packages(),
        "driver_and_hardware": driver_hw,
        "runtime_env": filter_runtime_env(effective_env),
        "inputs": collect_inputs(inputs or [], skip_hash=skip_input_hash),
    }
    sbom["sbom_fingerprint"] = compute_stack_fingerprint(sbom)
    return sbom


def _detect_purl_prefix() -> str:
    if shutil.which("pacman"):
        return "pkg:alpm/arch"
    if shutil.which("dpkg-query"):
        return "pkg:deb/debian"
    if shutil.which("rpm"):
        return "pkg:rpm/generic"
    return "pkg:generic"


def to_cyclonedx(sbom: dict[str, Any], purl_prefix: str | None = None) -> dict[str, Any]:
    """Export a collected SBOM dictionary as CycloneDX 1.5 JSON."""
    src = sbom.get("source") if isinstance(sbom.get("source"), dict) else {}
    comp = sbom.get("compile") if isinstance(sbom.get("compile"), dict) else {}
    dh = sbom.get("driver_and_hardware") if isinstance(sbom.get("driver_and_hardware"), dict) else {}
    rp = sbom.get("runtime_probe") if isinstance(sbom.get("runtime_probe"), dict) else {}
    prefix = purl_prefix or _detect_purl_prefix()

    components: list[dict[str, Any]] = []
    seen_refs: set[str] = set()

    # 1. Installed OS stack packages
    pkgs = sbom.get("packages") if isinstance(sbom.get("packages"), dict) else {}
    for pname, pver in sorted(pkgs.items()):
        ver_str = str(pver or "unknown")
        ref = f"pkg:{pname}@{ver_str}"
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        ctype = "operating-system" if pname.startswith("linux-firmware") else "library"
        purl = f"{prefix}/{urllib.parse.quote(pname, safe='')}@{urllib.parse.quote(ver_str, safe='')}"
        components.append({
            "bom-ref": ref,
            "type": ctype,
            "name": pname,
            "version": ver_str,
            "purl": purl,
            "properties": [
                {"name": "llama:scope", "value": "os-package"},
            ],
        })

    # 2. Runtime libraries not already covered by built artifacts
    arts = sbom.get("artifacts") if isinstance(sbom.get("artifacts"), dict) else {}
    artifact_paths = {
        str(info.get("realpath") or info.get("path") or "")
        for info in arts.values() if isinstance(info, dict)
    }
    libs = sbom.get("runtime_libraries") if isinstance(sbom.get("runtime_libraries"), list) else []
    for lib in libs:
        if not isinstance(lib, dict):
            continue
        rpath = str(lib.get("realpath") or lib.get("path") or lib.get("name") or "")
        if lib.get("category") == "project" and rpath in artifact_paths:
            continue
        ref = f"lib:{rpath}"
        if not rpath or ref in seen_refs:
            continue
        seen_refs.add(ref)
        pkg_str = str(lib.get("package") or "").strip()
        pkg_parts = pkg_str.split()
        lib_ver = pkg_parts[1] if len(pkg_parts) >= 2 else (pkg_parts[0] if pkg_parts else "unpackaged")
        entry: dict[str, Any] = {
            "bom-ref": ref,
            "type": "library",
            "name": str(lib.get("name") or os.path.basename(rpath)),
            "version": lib_ver,
            "properties": [
                {"name": "llama:scope", "value": "runtime-library"},
                {"name": "llama:category", "value": str(lib.get("category") or "other")},
                {"name": "llama:load_mechanism", "value": str(lib.get("load_mechanism") or "")},
                {"name": "llama:realpath", "value": rpath},
                {"name": "llama:package", "value": pkg_str or "unpackaged"},
            ],
        }
        if lib.get("sha256"):
            entry["hashes"] = [{"alg": "SHA-256", "content": str(lib["sha256"])}]
        components.append(entry)

    # 3. Loaded GPU firmware blobs
    fw = dh.get("firmware") if isinstance(dh.get("firmware"), dict) else {}
    for kind in ("guc", "huc", "dmc"):
        finfo = fw.get(kind)
        if not isinstance(finfo, dict):
            continue
        fname = str(finfo.get("name") or kind)
        fver = str(finfo.get("version") or "unknown")
        ref = f"fw:{kind}:{fname}"
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        entry = {
            "bom-ref": ref,
            "type": "firmware",
            "name": fname,
            "version": fver,
            "properties": [
                {"name": "llama:firmware_kind", "value": kind},
                {"name": "llama:blob_path", "value": str(finfo.get("path") or "")},
            ],
        }
        package = str(finfo.get("package") or "").strip()
        if package:
            entry["properties"].append({"name": "llama:package", "value": package})
        if finfo.get("sha256"):
            entry["hashes"] = [{"alg": "SHA-256", "content": str(finfo["sha256"])}]
        components.append(entry)

    # 4. Built project artifacts
    for aname, ainfo in sorted(arts.items()):
        if not isinstance(ainfo, dict):
            continue
        ref = f"artifact:{aname}"
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        ctype = "library" if ".so" in aname else "application"
        entry = {
            "bom-ref": ref,
            "type": ctype,
            "name": aname,
            "version": str(src.get("commit_short") or "unknown"),
            "properties": [
                {"name": "llama:scope", "value": "built-artifact"},
                {"name": "llama:realpath", "value": str(ainfo.get("realpath") or ainfo.get("path") or "")},
            ],
        }
        if ainfo.get("sha256"):
            entry["hashes"] = [{"alg": "SHA-256", "content": str(ainfo["sha256"])}]
        components.append(entry)

    # 5. Optional workload inputs (models / datasets)
    inputs = sbom.get("inputs") if isinstance(sbom.get("inputs"), list) else []
    for item in inputs:
        if not isinstance(item, dict):
            continue
        iname = str(item.get("name") or item.get("path") or "")
        rpath = str(item.get("realpath") or item.get("path") or "")
        ref = f"input:{rpath or iname}"
        if not iname or ref in seen_refs:
            continue
        seen_refs.add(ref)
        entry = {
            "bom-ref": ref,
            "type": "data",
            "name": iname,
            "properties": [
                {"name": "llama:scope", "value": "workload-input"},
                {"name": "llama:realpath", "value": rpath},
                {"name": "llama:size_bytes", "value": str(item.get("size_bytes", 0))},
            ],
        }
        if item.get("sha256"):
            entry["hashes"] = [{"alg": "SHA-256", "content": str(item["sha256"])}]
        components.append(entry)

    meta_props = [
        {"name": "llama:git_branch", "value": str(src.get("branch") or "")},
        {"name": "llama:git_commit", "value": str(src.get("commit") or "")},
        {"name": "llama:git_dirty", "value": str(bool(src.get("dirty"))).lower()},
        {"name": "llama:sbom_fingerprint", "value": str(sbom.get("sbom_fingerprint") or "")},
        {"name": "llama:build_mode", "value": str(comp.get("build_mode") or "")},
        {"name": "llama:sycl_device_arch", "value": str(comp.get("sycl_device_arch") or "JIT")},
        {"name": "llama:kernel_release", "value": str(dh.get("kernel_release") or "")},
    ]
    sycl_macros = rp.get("sycl_compiled_macros") if isinstance(rp.get("sycl_compiled_macros"), dict) else {}
    for mk, mv in sorted(sycl_macros.items()):
        meta_props.append({"name": f"llama:sycl_macro:{mk}", "value": str(mv)})

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": str(sbom.get("collected_at_utc") or _utc_now_iso()),
            "tools": [
                {
                    "name": "llama.cpp/scripts/collect-sbom.py",
                    "version": str(SCHEMA_VERSION),
                }
            ],
            "component": {
                "type": "application",
                "name": "llama.cpp",
                "version": str(src.get("commit_short") or "unknown"),
                "properties": meta_props,
            },
        },
        "components": components,
    }


def _short_hash(h: str | None) -> str:
    return h[:12] if h else "-"


def render_markdown(sbom: dict[str, Any]) -> str:
    """Render a compact, paste-ready ASCII Markdown SBOM for benchmark/test notes."""
    src = sbom.get("source") or {}
    comp = sbom.get("compile") or {}
    tc = (sbom.get("toolchain") or {}).get("tools") or {}
    dh = sbom.get("driver_and_hardware") or {}
    host = dh.get("host") or {}
    fw = dh.get("firmware") or {}
    rp = sbom.get("runtime_probe") or {}
    gpus = dh.get("gpus") or []
    intel_gpu = next((g for g in gpus if g.get("vendor") == "0x8086"), gpus[0] if gpus else {})

    lines: list[str] = []
    lines.append(f"## Runtime & Build SBOM (`{sbom.get('sbom_fingerprint', '')}`)")
    lines.append("")
    lines.append(f"- **Collected (UTC)**: `{sbom.get('collected_at_utc', '')}`")
    dirty_str = "dirty" if src.get("dirty") else "clean"
    lines.append(
        f"- **Source**: `{src.get('commit_short', 'unknown')}` (`{src.get('branch', '')}`, {dirty_str}, full `{src.get('commit', '')}`)"
    )
    lines.append(
        f"- **Build**: `{comp.get('build_type', '')}` / `{comp.get('build_mode', '')}` "
        f"(arch=`{comp.get('sycl_device_arch') or 'JIT'}`, "
        f"xmx_gather=`{comp.get('sycl_xmx_gather_effective') or comp.get('sycl_xmx_gather_requested') or '-'}`)"
    )
    if intel_gpu:
        sysfs = intel_gpu.get("sysfs") or {}
        ccs_mode = sysfs.get("tile0/gt0/ccs_mode", "-")
        cslices = sysfs.get("tile0/gt0/num_cslices", "-")
        ccs_preempt = sysfs.get("tile0/gt0/engines/ccs/preempt_timeout_us", "-")
        bcs_preempt = sysfs.get("tile0/gt0/engines/bcs/preempt_timeout_us", "-")
        pcie = intel_gpu.get("pcie") or {}
        pcie_cur = f"{pcie.get('current_link_speed', '')} x{pcie.get('current_link_width', '')}".strip()
        pcie_max = f"{pcie.get('max_link_speed', '')} x{pcie.get('max_link_width', '')}".strip()
        pcie_str = f"{pcie_cur} (max {pcie_max})" if pcie_max and pcie_max != pcie_cur else pcie_cur
        lines.append(
            f"- **GPU & Driver**: `{intel_gpu.get('bdf', '')}` (`{intel_gpu.get('vendor', '')}:{intel_gpu.get('device', '')}`), "
            f"driver=`{intel_gpu.get('driver', '')}`, PCIe=`{pcie_str}`, "
            f"ccs_mode=`{ccs_mode}` (cslices=`{cslices}`), preempt_us=`ccs:{ccs_preempt} bcs:{bcs_preempt}`"
        )
    meta_sha = comp.get("build_metadata_source_sha") or ((comp.get("cmake_snapshot") or {}).get("source") or {}).get("sha", "")
    if meta_sha and src.get("commit") and meta_sha != "unknown" and meta_sha != src.get("commit"):
        lines.append(
            f"- **WARNING (Stale Build)**: build configured at `{meta_sha[:12]}` != current repo HEAD `{src.get('commit', '')[:12]}`"
        )
    drift_items = sbom.get("build_vs_run_drift") or []
    if drift_items:
        drift_summary = "; ".join(
            f"{d.get('severity', 'WARN')} {d.get('field', '')}: {d.get('configured', '')} -> {d.get('live', '')}"
            for d in drift_items
            if isinstance(d, dict)
        )
        if drift_summary:
            lines.append(f"- **WARNING (Build-vs-Run Drift)**: `{drift_summary}`")
    if fw:
        fw_parts = []
        for k in ("guc", "huc", "dmc"):
            if k in fw:
                entry = fw[k]
                fw_parts.append(f"{k}={entry.get('version', '')} ({entry.get('name', '')}, sha256={_short_hash(entry.get('sha256'))})")
        if "stepping" in fw:
            st = fw["stepping"]
            fw_parts.append(f"stepping={st.get('platform', '')}/{st.get('stepping', '')}")
        lines.append(f"- **GPU Firmware**: {', '.join(fw_parts)}")
    lines.append(
        f"- **OS & Kernel**: `{dh.get('os', '')}` / `{dh.get('kernel_release', '')}`"
    )
    lines.append(
        f"- **Host**: `{host.get('cpu_model', '')}` "
        f"({host.get('physical_cores', '')}C/{host.get('logical_cores', '')}T, "
        f"L3=`{host.get('cpu0_l3_cache', '')}`, gov=`{host.get('scaling_governor', '')}`, "
        f"RAM=`{host.get('ram_total_mib', '')} MiB`)"
    )
    rn = dh.get("render_node") or {}
    if rn.get("exists"):
        sole = rn.get("sole_tenant")
        if sole is True:
            tenancy = "sole-tenant"
        elif sole is False:
            tenancy = f"shared ({rn.get('holder_count', '?')} holders)"
        else:
            tenancy = "unknown (DRM client list unreadable)"
        lines.append(
            f"- **GPU Tenancy & Faults**: `{rn.get('node', '')}` = {tenancy}; "
            f"boot kernel GPU fault lines = `{dh.get('kernel_gpu_fault_count_this_boot', 0)}`"
        )
    if rp.get("devices_stdout"):
        dev_summary = " ; ".join(ln.strip() for ln in rp["devices_stdout"].splitlines() if ln.strip() and not ln.startswith("Available"))
        if dev_summary:
            lines.append(f"- **Visible Devices**: `{dev_summary}`")
    sycl_macros = rp.get("sycl_compiled_macros") if isinstance(rp.get("sycl_compiled_macros"), dict) else {}
    if sycl_macros:
        macro_str = ", ".join(f"{k}={v}" for k, v in sorted(sycl_macros.items()))
        lines.append(f"- **Compiled SYCL Macros (binary)**: `{macro_str}`")

    # Toolchain table
    lines.append("")
    lines.append("### Compile Toolchain & Header Versions")
    lines.append("")
    lines.append("| Component | Version | Package | SHA-256 (12) |")
    lines.append("| --- | --- | --- | --- |")
    for key in (
        "cxx_compiler",
        "c_compiler",
        "oneapi_llvm_spirv",
        "sycl_post_link",
        "clang_offload_bundler",
        "system_llvm_spirv",
        "spirv_as",
        "ocloc",
        "cmake",
        "ninja",
    ):
        t = tc.get(key)
        if t:
            ver = (t.get("version") or t.get("realpath") or "").replace("|", "/")
            lines.append(f"| `{key}` | {ver} | `{t.get('package') or '-'}` | `{_short_hash(t.get('sha256'))}` |")
    hv = comp.get("header_versions", {})
    for hk, hval in sorted(hv.items()):
        lines.append(f"| `{hk}` | {hval} | `-` | `-` |")
    l0_ver = comp.get("cmake_options", {}).get("LEVEL_ZERO_VERSION")
    if l0_ver:
        lines.append(f"| `level_zero_pc` | {l0_ver} | `-` | `-` |")

    # External runtime libraries (focus on GPU/SYCL/oneAPI/math/IGC/gmmlib + core system)
    libs = sbom.get("runtime_libraries", [])
    ext_libs = [lib for lib in libs if lib.get("category") != "project"]
    if ext_libs:
        lines.append("")
        lines.append("### External Runtime Libraries (Linked + dlopen)")
        lines.append("")
        lines.append("| Category | Library | Resolved File | Package | Load | SHA-256 (12) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for lib in ext_libs:
            rname = os.path.basename(lib.get("realpath", ""))
            lines.append(
                f"| `{lib.get('category', '')}` | `{lib.get('name', '')}` | `{rname}` | "
                f"`{lib.get('package') or 'unpackaged'}` | `{lib.get('load_mechanism', '')}` | "
                f"`{_short_hash(lib.get('sha256'))}` |"
            )

    # Built artifacts
    arts = sbom.get("artifacts", {})
    if arts:
        lines.append("")
        lines.append("### Built Artifacts")
        lines.append("")
        lines.append("| Artifact | Size (MiB) | SHA-256 (12) | Version |")
        lines.append("| --- | --- | --- | --- |")
        for name, info in sorted(arts.items()):
            mib = info.get("size_bytes", 0) / (1024.0 * 1024.0)
            ver = (info.get("version") or "-").replace("|", "/")
            lines.append(f"| `{name}` | {mib:.2f} | `{_short_hash(info.get('sha256'))}` | {ver} |")

    # Key installed packages (covers headers, SPIR-V, firmware, and stack packages)
    pkgs = sbom.get("packages", {})
    if pkgs:
        lines.append("")
        lines.append("### Installed Stack Packages (Headers, Firmware & Core)")
        lines.append("")
        lines.append("| Package | Version |")
        lines.append("| --- | --- |")
        for pname, pver in sorted(pkgs.items()):
            lines.append(f"| `{pname}` | `{pver}` |")

    # Runtime environment
    renv = sbom.get("runtime_env", {})
    if renv:
        lines.append("")
        lines.append("### Runtime Environment (Allowlisted)")
        lines.append("")
        lines.append("```text")
        for k, v in sorted(renv.items()):
            lines.append(f"{k}={v}")
        lines.append("```")

    # Workload inputs
    inputs = sbom.get("inputs", [])
    if inputs:
        lines.append("")
        lines.append("### Workload Inputs")
        lines.append("")
        lines.append("| File | Size (MiB) | SHA-256 |")
        lines.append("| --- | --- | --- |")
        for item in inputs:
            mib = item.get("size_bytes", 0) / (1024.0 * 1024.0)
            lines.append(f"| `{item.get('name', '')}` | {mib:.2f} | `{item.get('sha256') or 'skipped'}` |")

    # Wrapped command summary (if present)
    cmd = sbom.get("command")
    if cmd:
        lines.append("")
        lines.append("### Wrapped Command")
        lines.append("")
        lines.append(f"- **Command**: `{' '.join(cmd.get('argv', []))}`")
        lines.append(
            f"- **Result**: exit=`{cmd.get('returncode')}`, elapsed=`{cmd.get('elapsed_s')}s`, "
            f"new_gpu_fault_lines=`{cmd.get('new_gpu_fault_lines', 0)}`"
        )

    return "\n".join(lines) + "\n"


def diff_sboms(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two SBOM JSON dicts and classify critical vs informational changes."""
    changes: list[dict[str, Any]] = []

    def add(severity: str, section: str, key: str, old: Any, new: Any) -> None:
        if old != new:
            changes.append({
                "severity": severity,
                "section": section,
                "key": key,
                "baseline": old,
                "candidate": new,
            })

    # Source
    a_src = a.get("source") or {}
    b_src = b.get("source") or {}
    add("INFO", "source", "commit", a_src.get("commit"), b_src.get("commit"))
    add("WARN", "source", "dirty", a_src.get("dirty"), b_src.get("dirty"))

    # Compile
    a_comp = a.get("compile") or {}
    b_comp = b.get("compile") or {}
    for field, sev in (
        ("build_mode", "CRITICAL"),
        ("sycl_device_arch", "CRITICAL"),
        ("build_type", "CRITICAL"),
        ("sycl_xmx_gather_effective", "WARN"),
    ):
        add(sev, "compile", field, a_comp.get(field), b_comp.get(field))

    a_opts = extract_effective_compile_options(a_comp)
    b_opts = extract_effective_compile_options(b_comp)
    for opt_key in sorted(set(a_opts) | set(b_opts)):
        sev = "CRITICAL" if opt_key in CRITICAL_COMPILE_OPTION_KEYS else "WARN"
        add(sev, "compile_option", opt_key, a_opts.get(opt_key), b_opts.get(opt_key))

    # Compiler & SPIR-V toolchain versions
    a_tools = (a.get("toolchain") or {}).get("tools") or {}
    b_tools = (b.get("toolchain") or {}).get("tools") or {}
    for tname in sorted(set(a_tools) | set(b_tools)):
        av = (a_tools.get(tname) or {}).get("version")
        bv = (b_tools.get(tname) or {}).get("version")
        sev = "CRITICAL" if tname in ("cxx_compiler", "oneapi_llvm_spirv", "ocloc") else "WARN"
        add(sev, "toolchain", tname, av, bv)

    # Driver, kernel, firmware, sysfs
    adh = a.get("driver_and_hardware") or {}
    bdh = b.get("driver_and_hardware") or {}
    add("CRITICAL", "driver_and_hardware", "kernel_release", adh.get("kernel_release"), bdh.get("kernel_release"))
    add("CRITICAL", "driver_and_hardware", "guc_version",
        ((adh.get("firmware") or {}).get("guc") or {}).get("version"),
        ((bdh.get("firmware") or {}).get("guc") or {}).get("version"))
    add("WARN", "driver_and_hardware", "guc_sha256",
        ((adh.get("firmware") or {}).get("guc") or {}).get("sha256"),
        ((bdh.get("firmware") or {}).get("guc") or {}).get("sha256"))

    a_gpus = {g.get("bdf"): g for g in (adh.get("gpus") or [])}
    b_gpus = {g.get("bdf"): g for g in (bdh.get("gpus") or [])}
    for bdf in sorted(set(a_gpus) | set(b_gpus)):
        ag = a_gpus.get(bdf) or {}
        bg = b_gpus.get(bdf) or {}
        add("CRITICAL", "gpu", f"{bdf}.vendor", ag.get("vendor"), bg.get("vendor"))
        add("CRITICAL", "gpu", f"{bdf}.device", ag.get("device"), bg.get("device"))
        add("CRITICAL", "gpu", f"{bdf}.driver", ag.get("driver"), bg.get("driver"))
        add("CRITICAL", "gpu", f"{bdf}.ccs_mode",
            (ag.get("sysfs") or {}).get("tile0/gt0/ccs_mode"),
            (bg.get("sysfs") or {}).get("tile0/gt0/ccs_mode"))
        add("WARN", "gpu", f"{bdf}.ccs_preempt_us",
            (ag.get("sysfs") or {}).get("tile0/gt0/engines/ccs/preempt_timeout_us"),
            (bg.get("sysfs") or {}).get("tile0/gt0/engines/ccs/preempt_timeout_us"))

    # External runtime libraries: preserve distinct resolved copies sharing a SONAME
    a_ext = [lib for lib in (a.get("runtime_libraries") or []) if lib.get("category") != "project"]
    b_ext = [lib for lib in (b.get("runtime_libraries") or []) if lib.get("category") != "project"]
    dup_names = {
        n
        for n in ({lib.get("name", "") for lib in a_ext} | {lib.get("name", "") for lib in b_ext})
        if sum(1 for lib in a_ext if lib.get("name", "") == n) > 1
        or sum(1 for lib in b_ext if lib.get("name", "") == n) > 1
    }

    def _index_libs_consistent(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for lib in items:
            n = lib.get("name", "")
            key = f"{n} [{lib.get('realpath', '')}]" if n in dup_names else n
            indexed[key] = lib
        return indexed

    a_libs = _index_libs_consistent(a_ext)
    b_libs = _index_libs_consistent(b_ext)
    critical_cats = {"sycl_compiler", "oneapi_math", "level_zero", "compute_runtime", "igc_spirv", "gmmlib"}
    for name in sorted(set(a_libs) | set(b_libs)):
        al = a_libs.get(name)
        bl = b_libs.get(name)
        cat = (al or bl or {}).get("category", "other")
        sev = "CRITICAL" if cat in critical_cats else "INFO"
        if al is None:
            add(sev, "runtime_library", name, None, f"{bl.get('package') or os.path.basename(bl.get('realpath', ''))} ({_short_hash(bl.get('sha256'))})")
        elif bl is None:
            add(sev, "runtime_library", name, f"{al.get('package') or os.path.basename(al.get('realpath', ''))} ({_short_hash(al.get('sha256'))})", None)
        elif al.get("sha256") != bl.get("sha256") or al.get("package") != bl.get("package"):
            add(
                sev,
                "runtime_library",
                name,
                f"{al.get('package') or os.path.basename(al.get('realpath', ''))} ({_short_hash(al.get('sha256'))})",
                f"{bl.get('package') or os.path.basename(bl.get('realpath', ''))} ({_short_hash(bl.get('sha256'))})",
            )

    # Built artifacts
    a_arts = a.get("artifacts") or {}
    b_arts = b.get("artifacts") or {}
    for name in sorted(set(a_arts) & set(b_arts)):
        if (a_arts[name] or {}).get("sha256") != (b_arts[name] or {}).get("sha256"):
            add("INFO", "artifact", name, _short_hash((a_arts[name] or {}).get("sha256")), _short_hash((b_arts[name] or {}).get("sha256")))

    # Compiled SYCL macros parsed from --list-devices (covers builds without --build-dir)
    a_macros = ((a.get("runtime_probe") or {}).get("sycl_compiled_macros")) or {}
    b_macros = ((b.get("runtime_probe") or {}).get("sycl_compiled_macros")) or {}
    if isinstance(a_macros, dict) and isinstance(b_macros, dict):
        for mkey in sorted(set(a_macros) | set(b_macros)):
            add("CRITICAL", "runtime_probe_macro", mkey, a_macros.get(mkey), b_macros.get(mkey))

    # Runtime env
    a_env = a.get("runtime_env") or {}
    b_env = b.get("runtime_env") or {}
    for k in sorted(set(a_env) | set(b_env)):
        add("WARN", "runtime_env", k, a_env.get(k), b_env.get(k))

    return {
        "identical_fingerprint": a.get("sbom_fingerprint") == b.get("sbom_fingerprint"),
        "baseline_fingerprint": a.get("sbom_fingerprint"),
        "candidate_fingerprint": b.get("sbom_fingerprint"),
        "critical_count": sum(1 for c in changes if c["severity"] == "CRITICAL"),
        "changes": changes,
    }


def render_diff_markdown(diff: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"## SBOM Diff (`{diff.get('baseline_fingerprint')}` -> `{diff.get('candidate_fingerprint')}`)"
    )
    lines.append("")
    changes = diff.get("changes", [])
    if not changes:
        lines.append("No differences detected across source, toolchain, libraries, driver, or runtime env.")
        return "\n".join(lines) + "\n"
    if diff.get("critical_count", 0) > 0:
        lines.append(
            f"**WARNING**: {diff['critical_count']} CRITICAL stack difference(s) detected "
            "(driver, kernel, firmware, compiler, build mode, or GPU runtime library changed)."
        )
        lines.append("")
    lines.append("| Severity | Section | Key | Baseline | Candidate |")
    lines.append("| --- | --- | --- | --- | --- |")
    for c in changes:
        bval = str(c["baseline"]).replace("|", "/")
        cval = str(c["candidate"]).replace("|", "/")
        lines.append(f"| `{c['severity']}` | `{c['section']}` | `{c['key']}` | `{bval}` | `{cval}` |")
    return "\n".join(lines) + "\n"


def redact_home_paths(obj: Any, home_dir: str | None = None) -> Any:
    """Recursively replace the user's home directory prefix with $HOME."""
    home = (home_dir if home_dir is not None else os.path.expanduser("~")).rstrip("/")
    if not home or home == "/":
        return obj
    if isinstance(obj, str):
        return re.sub(r"(?<![\w~-])" + re.escape(home) + r"(?=/|$)", "$HOME", obj)
    if isinstance(obj, list):
        return [redact_home_paths(v, home) for v in obj]
    if isinstance(obj, dict):
        return {k: redact_home_paths(v, home) for k, v in obj.items()}
    return obj


def _run_wrapped_command(
    argv: list[str],
    sbom: dict[str, Any],
) -> int:
    """Execute a wrapped test/benchmark command and attach run telemetry + fault delta."""
    before_lines = _collect_kernel_gpu_logs().splitlines()
    t0 = time.monotonic()
    started = _utc_now_iso()
    try:
        proc = subprocess.run(argv, check=False)
        returncode = proc.returncode
    except FileNotFoundError:
        sys.stderr.write(f"error: command not found: {argv[0]}\n")
        returncode = 127
    elapsed_s = round(time.monotonic() - t0, 3)
    finished = _utc_now_iso()
    after_lines = _collect_kernel_gpu_logs().splitlines()
    delta_lines = kmsg_lines_since(before_lines, after_lines)
    new_faults = count_gpu_fault_lines("\n".join(delta_lines))

    sbom["command"] = {
        "argv": argv,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "elapsed_s": elapsed_s,
        "returncode": returncode,
        "new_gpu_fault_lines": len(new_faults),
        "new_gpu_faults": new_faults[:20],
    }
    return returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wrapped_cmd: list[str] = []
    if "--" in raw_argv:
        split_idx = raw_argv.index("--")
        wrapped_cmd = raw_argv[split_idx + 1:]
        raw_argv = raw_argv[:split_idx]

    parser = argparse.ArgumentParser(
        description="Collect, render, diff, or wrap tests/benchmarks with a usable build + runtime SBOM."
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--build-dir", type=Path, default=None, help="CMake build directory (e.g. build-sycl-fixes)")
    parser.add_argument("--probe-binary", type=Path, default=None, help="Binary to probe with ldd and LD_DEBUG=libs --list-devices")
    parser.add_argument("--binary", type=Path, action="append", default=[], help="Additional binary to hash (repeatable)")
    parser.add_argument("--model", "--input", dest="inputs", type=Path, action="append", default=[], help="Model or corpus file to hash (repeatable)")
    parser.add_argument("--skip-input-hash", action="store_true", help="Record input file sizes without computing SHA-256")
    parser.add_argument("--no-runtime-probe", action="store_true", help="Skip live LD_DEBUG=libs --list-devices probe")
    parser.add_argument("--render-node", default="/dev/dri/renderD128", help="DRI render node for tenancy check")
    parser.add_argument("--format", choices=("markdown", "json", "cyclonedx", "both", "all"), default="markdown",
                        help="both (JSON and Markdown) and all (also CycloneDX) require --out-dir")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write single-format output to this file")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write sbom.json, sbom.md, and/or sbom.cdx.json")
    parser.add_argument("--cyclonedx", type=Path, default=None, help="Also write CycloneDX 1.5 JSON SBOM to this path")
    parser.add_argument("--diff", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), type=Path, help="Diff two SBOM JSON files")
    parser.add_argument("--fail-on-diff", action="store_true", help="With --diff, exit 2 if any CRITICAL difference is found")
    parser.add_argument("--redact-home", action="store_true", help="Replace user home directory prefix with $HOME for shareable artifacts")

    args = parser.parse_args(raw_argv)

    if args.diff:
        if args.format in ("cyclonedx", "both", "all") or args.cyclonedx is not None:
            sys.stderr.write("error: --diff only supports --format markdown or --format json\n")
            return 2
        a = json.loads(args.diff[0].read_text(encoding="utf-8"))
        b = json.loads(args.diff[1].read_text(encoding="utf-8"))
        d = diff_sboms(a, b)
        out_text = json.dumps(d, indent=2) + "\n" if args.format == "json" else render_diff_markdown(d)
        if args.output:
            args.output.write_text(out_text, encoding="utf-8")
        else:
            sys.stdout.write(out_text)
        if args.fail_on_diff and d["critical_count"] > 0:
            return 2
        return 0

    if args.format in ("both", "all") and (args.out_dir is None or args.output is not None):
        sys.stderr.write(f"error: --format {args.format} requires --out-dir and cannot be combined with --output\n")
        return 2

    outputs: list[tuple[Path, str]] = []
    if args.out_dir is not None:
        if wrapped_cmd or args.format in ("json", "both", "all"):
            outputs.append((args.out_dir / "sbom.json", "json"))
        if wrapped_cmd or args.format in ("markdown", "both", "all"):
            outputs.append((args.out_dir / "sbom.md", "markdown"))
        if args.format in ("cyclonedx", "all"):
            outputs.append((args.out_dir / "sbom.cdx.json", "cyclonedx"))
    if args.output is not None:
        outputs.append((args.output, args.format))
    if args.cyclonedx is not None:
        outputs.append((args.cyclonedx, "cyclonedx"))

    formats: dict[Path, str] = {}
    for path, fmt in outputs:
        if formats.setdefault(path.resolve(), fmt) != fmt:
            sys.stderr.write(f"error: multiple output formats would overwrite {path}\n")
            return 2
    if wrapped_cmd and not any(fmt in ("json", "markdown") for fmt in formats.values()):
        sys.stderr.write("error: wrapper mode requires --out-dir or a JSON or Markdown --output to save run telemetry\n")
        return 2

    sbom = collect_sbom(
        repo_root=args.repo_root,
        build_dir=args.build_dir,
        probe_binary=args.probe_binary,
        extra_binaries=args.binary,
        inputs=args.inputs,
        skip_input_hash=args.skip_input_hash,
        run_runtime_probe=not args.no_runtime_probe,
        render_node=args.render_node,
    )

    exit_code = 0
    if wrapped_cmd:
        exit_code = _run_wrapped_command(wrapped_cmd, sbom)

    if args.redact_home:
        sbom = redact_home_paths(sbom)

    def _render_single(fmt: str) -> str:
        if fmt == "json":
            return json.dumps(sbom, indent=2, sort_keys=False) + "\n"
        if fmt == "cyclonedx":
            return json.dumps(to_cyclonedx(sbom), indent=2, sort_keys=False) + "\n"
        return render_markdown(sbom)

    for path, fmt in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_render_single(fmt), encoding="utf-8")
    if args.out_dir is None and args.output is None:
        sys.stdout.write(_render_single(args.format))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
