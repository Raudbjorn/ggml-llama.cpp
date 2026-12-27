#!/usr/bin/env python3
"""Reproducible Objective 2 benchmark harness for llama-fission (#143).

Evaluates:
1. N=100 executable C++17 coding tasks inside scripts/fission-verify.sh (bwrap)
   across 6 arms:
     - arm1_v2_single:        Single-shot Q3K_EXPS_Q6K_SENS_v2 (-ncmoe 0, q8_0 KV)
     - arm2_q4km_single:      Single-shot Q4_K_M (-ncmoe 10, q8_0 KV)
     - arm3_fission_bo3:      llama-fission Best-of-3 + verifier + 1-round repair
     - arm4_fission_1x1:      llama-fission single-shot + 1-round verifier-guided repair
     - arm5_fission_adaptive: llama-fission adaptive 1x1 -> repair#1 -> Bo3 escalation
     - arm6_v2_think_single:  Single-shot v2 with bounded reasoning_budget_tokens
2. N=50 strict JSON / multi-tool schema validity prompts on both models.
3. Mode auto-routing verification (llama-fission --mode auto without --no-decision).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from fission_bench_tasks import (  # noqa: E402
    CODING_TASKS,
    ROUTE_TASKS,
    TOOL_CALL_TASKS,
    TOOL_CATALOG,
    split_visible_hidden_harness,
)

CODING_SYSTEM_PROMPT = (
    "You are an expert systems and software engineer. Write clean, idiomatic, "
    "bug-free code with thorough edge-case handling."
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def split_think_trace(text: str) -> tuple[str, str]:
    start = text.find("<think>")
    if start == -1:
        return "", text
    end = text.find("</think>", start + len("<think>"))
    if end == -1:
        return text[start + len("<think>"):], text[:start].strip()
    think = text[start + len("<think>"):end]
    visible = (text[:start] + text[end + len("</think>"):]).strip()
    return think, visible


def count_visible_tokens(base_url: str, text: str) -> int | None:
    if not text:
        return 0
    status, body = http_post_json(
        f"{base_url.rstrip('/')}/tokenize",
        {"content": text, "add_special": False, "parse_special": False},
        timeout_sec=30,
    )
    if status == 200 and isinstance(body.get("tokens"), list):
        return len(body["tokens"])
    return None


def extract_primary_cpp(text: str) -> str:
    blocks: list[tuple[str, str]] = []
    lines = text.splitlines()
    in_fence = False
    fence_ticks = 0
    lang = ""
    buf: list[str] = []
    for line in lines:
        stripped = line.lstrip(" \t")
        if not in_fence:
            if stripped.startswith("```"):
                ticks = 0
                while ticks < len(stripped) and stripped[ticks] == "`":
                    ticks += 1
                fence_ticks = ticks
                lang = stripped[ticks:].strip().lower()
                in_fence = True
                buf = []
        else:
            if stripped.startswith("`" * fence_ticks) and all(c in "` \t\r" for c in stripped[fence_ticks:]):
                blocks.append((lang, "\n".join(buf) + "\n"))
                in_fence = False
            else:
                buf.append(line)
    if in_fence and buf:
        blocks.append((lang, "\n".join(buf) + "\n"))
    if blocks:
        cpp_blocks = [code for lg, code in blocks if lg in ("cpp", "c++", "cc", "cxx", "c")]
        if cpp_blocks:
            return max(cpp_blocks, key=len)
        return max((code for _, code in blocks), key=len)
    return text.strip()


def run_bwrap_verify(code: str, harness: str, verify_script: Path, timeout_sec: int = 90) -> tuple[bool, int, str]:
    with tempfile.TemporaryDirectory(prefix="fission-bench-v-") as td:
        cand_path = Path(td) / "cand.cpp"
        harness_path = Path(td) / "harness.cpp"
        cand_path.write_text(code, encoding="utf-8")
        harness_path.write_text(harness, encoding="utf-8")
        env = dict(os.environ)
        env["FISSION_VERIFY_APPEND_FILE"] = str(harness_path)
        try:
            proc = subprocess.run(
                [str(verify_script), str(cand_path)],
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_sec,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return (proc.returncode == 0, proc.returncode, out[:1000])
        except subprocess.TimeoutExpired:
            return (False, 124, "verifier subprocess timed out")


def http_post_json(url: str, payload: dict, timeout_sec: int = 300) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception as e:
                return resp.status, {"error": f"JSON decode error: {e}", "raw": raw[:500]}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw[:500]}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": f"Request failed: {e}"}


def validate_tasks(verify_script: Path, workers: int) -> int:
    print(
        f"Validating {len(CODING_TASKS)} C++17 coding tasks (full + visible + hidden split) "
        f"inside {verify_script} (workers={workers})..."
    )
    t0 = time.monotonic()

    def _one(task: dict[str, str]) -> tuple[str, bool, int, str]:
        vis_h, hid_h = split_visible_hidden_harness(task)
        if not re.search(r"\bassert\s*\(", vis_h) and "verify_" not in vis_h:
            return task["id"], False, 2, "visible_test_harness has no checks"
        if not re.search(r"\bassert\s*\(", hid_h) and "verify_" not in hid_h:
            return task["id"], False, 2, "hidden_test_harness has no checks"
        for label, h in (("full", task["test_harness"]), ("visible", vis_h), ("hidden", hid_h)):
            ok, rc, out = run_bwrap_verify(task["reference_solution"], h, verify_script)
            if not ok:
                return task["id"], False, rc, f"[{label}] {out}"
        return task["id"], True, 0, ""

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for tid, ok, rc, out in ex.map(_one, CODING_TASKS):
            if not ok:
                failed.append((tid, rc, out))
                print(f"FAIL {tid} (rc={rc}):\n{out}")
    dt = time.monotonic() - t0
    print(f"Validation complete in {dt:.1f}s: {len(CODING_TASKS) - len(failed)}/{len(CODING_TASKS)} passed (full + visible + hidden).")
    return 0 if not failed else 1


def load_done_ids(path: Path, expected_split_mode: str | None = None) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rec_mode = rec.get("split_mode", "legacy")
            if expected_split_mode is not None and rec_mode != expected_split_mode:
                raise ValueError(
                    f"Cannot --resume {path}: line {lineno} ({rec.get('id', '?')}) has split_mode={rec_mode!r}, "
                    f"which does not match requested --split-mode {expected_split_mode!r}"
                )
            done.add(rec["id"])
    return done


def run_coding_arm(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verify_script = Path(args.verify_script).resolve()
    fission_bin = Path(args.fission_bin).resolve() if args.fission_bin else None

    done_ids = load_done_ids(out_path, args.split_mode) if args.resume else set()
    if not args.resume and out_path.exists():
        out_path.unlink()

    tasks = CODING_TASKS[: args.limit] if args.limit else CODING_TASKS
    solved = 0
    total = 0

    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        if tid in done_ids:
            continue
        t0 = time.monotonic()
        if args.arm in ("arm1_v2_single", "arm2_q4km_single", "arm6_v2_think_single"):
            use_thinking = args.enable_thinking or (args.arm == "arm6_v2_think_single")
            payload = {
                "messages": [
                    {"role": "system", "content": CODING_SYSTEM_PROMPT},
                    {"role": "user", "content": task["prompt"]},
                ],
                "temperature": 0.4,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
                "max_tokens": args.max_tokens,
                "seed": 1001,
                "cache_prompt": True,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": use_thinking},
            }
            if use_thinking and args.reasoning_budget >= 0:
                payload["reasoning_budget_tokens"] = args.reasoning_budget
            status, body = http_post_json(f"{args.url.rstrip('/')}/v1/chat/completions", payload)
            gen_ms = (time.monotonic() - t0) * 1000.0
            content = ""
            reasoning = ""
            prompt_tok = 0
            pred_tok = 0
            tok_per_s = 0.0
            if status == 200 and body.get("choices"):
                msg = body["choices"][0].get("message", {}) or {}
                content = msg.get("content", "") or ""
                reasoning = msg.get("reasoning_content", "") or ""
                timings = body.get("timings") or {}
                usage = body.get("usage") or {}
                prompt_tok = int(
                    usage.get("prompt_tokens")
                    or ((timings.get("prompt_n") or 0) + (timings.get("cache_n") or 0))
                    or 0
                )
                pred_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
                tok_per_s = float(timings.get("predicted_per_second") or 0.0)
            inline_think, visible_content = split_think_trace(content)
            had_reasoning = bool(reasoning) or bool(inline_think) or ("<think>" in content)
            code = extract_primary_cpp(visible_content)
            v0 = time.monotonic()
            if args.split_mode == "hidden":
                vis_h, hid_h = split_visible_hidden_harness(task)
                vis_ok, vis_rc, vis_out = run_bwrap_verify(code, vis_h, verify_script) if code else (False, 2, "empty")
                hid_ok, hid_rc, hid_out = run_bwrap_verify(code, hid_h, verify_script) if code else (False, 2, "empty")
                ok = vis_ok and hid_ok
                rc = 0 if ok else (hid_rc if vis_ok else vis_rc)
                vout = "" if ok else (hid_out if vis_ok else vis_out)
            else:
                ok, rc, vout = run_bwrap_verify(code, task["test_harness"], verify_script) if code else (False, 2, "empty")
                vis_ok = ok
                hid_ok = ok
            ver_ms = (time.monotonic() - v0) * 1000.0
            wall_ms = (time.monotonic() - t0) * 1000.0
            delivered_tok = pred_tok
            if had_reasoning:
                vis_tok = count_visible_tokens(args.url, visible_content.strip())
                if vis_tok is not None:
                    delivered_tok = vis_tok
            rec = {
                "id": tid,
                "category": task["category"],
                "arm": args.arm,
                "split_mode": args.split_mode,
                "solved": ok,
                "visible_solved": vis_ok,
                "hidden_solved": hid_ok,
                "round_1_passed": 1 if ok else 0,
                "repaired": False,
                "exit_code": rc,
                "wall_ms": round(wall_ms, 2),
                "gen_ms": round(gen_ms, 2),
                "verify_ms": round(ver_ms, 2),
                "prompt_tokens": prompt_tok,
                "predicted_tokens": pred_tok,
                "delivered_tokens": delivered_tok,
                "total_tokens": prompt_tok + pred_tok,
                "raw_tok_per_sec": round(tok_per_s, 2),
                "error": "" if ok else vout[:300],
            }
        else:
            assert fission_bin is not None, "--fission-bin is required for fission arms"
            samples = 3 if args.arm in ("arm3_fission_bo3", "arm5_fission_adaptive") else 1
            rounds = 1
            vis_h, hid_h = split_visible_hidden_harness(task)
            verifier_harness = vis_h if args.split_mode == "hidden" else task["test_harness"]
            with tempfile.TemporaryDirectory(prefix="fission-arm-") as td:
                harness_path = Path(td) / "harness.cpp"
                prompt_path = Path(td) / "prompt.txt"
                harness_path.write_text(verifier_harness, encoding="utf-8")
                prompt_path.write_text(task["prompt"], encoding="utf-8")
                verify_cmd = f"FISSION_VERIFY_APPEND_FILE={harness_path} {verify_script} {{file}}"
                cmd = [
                    str(fission_bin),
                    "--url", args.url,
                    "--mode", "coding",
                    "--strategy", "code-verify",
                    "--samples", str(samples),
                    "--concurrency", "1",
                    "--rounds", str(rounds),
                    "--max-tokens", str(args.max_tokens),
                    "--no-decision",
                    "--json",
                    "--verify-cmd", verify_cmd,
                    "--prompt-file", str(prompt_path),
                ]
                if args.arm == "arm5_fission_adaptive":
                    cmd.append("--adaptive")
                if not args.enable_thinking:
                    cmd.append("--no-think")
                if args.enable_thinking and args.reasoning_budget >= 0:
                    cmd.extend(["--reasoning-budget", str(args.reasoning_budget)])
                if args.repair_reasoning_budget >= -1:
                    cmd.extend(["--repair-reasoning-budget", str(args.repair_reasoning_budget)])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                rep = {}
                try:
                    rep = json.loads(proc.stdout)
                except Exception:
                    rep = {"parse_error": proc.stderr[:400]}
                vis_ok = bool(rep.get("verified", False)) and proc.returncode == 0
                hidden_err = ""
                if args.split_mode == "hidden":
                    ans_text = str(rep.get("answer", "") or "")
                    ans_code = extract_primary_cpp(ans_text) if ans_text else ""
                    if vis_ok and ans_code:
                        hid_ok, _hrc, hout = run_bwrap_verify(ans_code, hid_h, verify_script)
                        if not hid_ok:
                            hidden_err = f"[hidden] {hout[:300]}"
                    else:
                        hid_ok = False
                    ok = vis_ok and hid_ok
                else:
                    hid_ok = vis_ok
                    ok = vis_ok
                wall_ms = (time.monotonic() - t0) * 1000.0
                r1_pass = int(rep.get("round_1_passed", 0))
                escalated = bool(rep.get("escalated", False))
                repaired = ok and any(
                    isinstance(v, dict) and bool(v.get("passed"))
                    for k, v in rep.items()
                    if k.startswith("repair_round_")
                )
                prompt_tok = int(rep.get("total_prompt_tokens", 0))
                pred_tok = int(rep.get("total_predicted_tokens", 0))
                # Delivered tokens = tokens of the emitted winning candidate (0 if unverified/empty)
                if "delivered_tokens" in rep and ok:
                    delivered_tok = int(rep.get("delivered_tokens", 0))
                else:
                    delivered_tok = 0
                    if ok:
                        if repaired:
                            for k, v in rep.items():
                                if k.startswith("repair_round_") and isinstance(v, dict) and v.get("passed"):
                                    delivered_tok = int(v.get("tokens", 0))
                                    break
                        elif r1_pass > 0 and isinstance(rep.get("verification_round_1"), list):
                            branches = rep.get("branches") or []
                            for vitem in rep["verification_round_1"]:
                                if vitem.get("passed"):
                                    bidx = int(vitem.get("index", 1)) - 1
                                    if 0 <= bidx < len(branches):
                                        delivered_tok = int(branches[bidx].get("tokens", 0))
                                    break
                rec = {
                    "id": tid,
                    "category": task["category"],
                    "arm": args.arm,
                    "split_mode": args.split_mode,
                    "solved": ok,
                    "visible_solved": vis_ok,
                    "hidden_solved": hid_ok,
                    "round_1_passed": r1_pass,
                    "repaired": repaired,
                    "escalated": escalated,
                    "branches_run": len(rep.get("branches") or []),
                    "exit_code": proc.returncode,
                    "wall_ms": round(wall_ms, 2),
                    "prompt_tokens": prompt_tok,
                    "predicted_tokens": pred_tok,
                    "delivered_tokens": delivered_tok,
                    "total_tokens": prompt_tok + pred_tok,
                    "error": "" if ok else (hidden_err or proc.stderr[:300] or str(rep.get("parse_error", ""))),
                }

        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        total += 1
        solved += int(rec["solved"])
        if idx % 10 == 0 or idx == len(tasks):
            print(
                f"[{args.arm}] {idx}/{len(tasks)} ({tid}): "
                f"solved={solved}/{total} ({100.0 * solved / max(1, total):.1f}%) "
                f"last_wall={rec['wall_ms']:.0f}ms tok={rec['predicted_tokens']}",
                flush=True,
            )
    return 0


def validate_json_schema(obj: object, schema: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return [f"expected object, got {type(obj).__name__}"]
    props = schema.get("properties", {})
    req = schema.get("required", [])
    for k in req:
        if k not in obj:
            errs.append(f"missing required key '{k}'")
    if schema.get("additionalProperties") is False:
        for k in obj:
            if k not in props:
                errs.append(f"unexpected key '{k}'")
    for k, v in obj.items():
        if k not in props:
            continue
        ps = props[k]
        t = ps.get("type")
        if t == "string":
            if not isinstance(v, str):
                errs.append(f"key '{k}' expected string, got {type(v).__name__}")
        elif t == "boolean":
            if not isinstance(v, bool):
                errs.append(f"key '{k}' expected boolean, got {type(v).__name__}")
        elif t == "integer":
            if not isinstance(v, int) or isinstance(v, bool):
                errs.append(f"key '{k}' expected integer, got {type(v).__name__}")
            else:
                if "minimum" in ps and v < ps["minimum"]:
                    errs.append(f"key '{k}' {v} < min {ps['minimum']}")
                if "maximum" in ps and v > ps["maximum"]:
                    errs.append(f"key '{k}' {v} > max {ps['maximum']}")
        elif t == "number":
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                errs.append(f"key '{k}' expected number, got {type(v).__name__}")
            else:
                if "minimum" in ps and v < ps["minimum"]:
                    errs.append(f"key '{k}' {v} < min {ps['minimum']}")
        elif t == "array":
            if not isinstance(v, list):
                errs.append(f"key '{k}' expected array, got {type(v).__name__}")
            else:
                item_t = ps.get("items", {}).get("type")
                if item_t == "string":
                    for elem in v:
                        if not isinstance(elem, str):
                            errs.append(f"key '{k}' array element not string")
        if "enum" in ps and v not in ps["enum"]:
            errs.append(f"key '{k}' value {v!r} not in enum {ps['enum']}")
    return errs


def run_tool_eval(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    passed = 0
    for idx, task in enumerate(TOOL_CALL_TASKS, 1):
        t0 = time.monotonic()
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise function-calling assistant. Call the provided tool(s) "
                        "with strictly valid JSON arguments matching the schema whenever a tool applies; "
                        "if no tool applies, reply directly without calling any tool."
                    ),
                },
                {"role": "user", "content": task["prompt"]},
            ],
            "tools": task["tools"],
            "tool_choice": "auto",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_tokens": 512,
            "seed": 42,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
        }
        status, body = http_post_json(f"{args.url.rstrip('/')}/v1/chat/completions", payload)
        wall_ms = (time.monotonic() - t0) * 1000.0
        errs: list[str] = []
        raw_calls = []
        if status != 200 or not body.get("choices"):
            errs.append(f"HTTP {status}")
        else:
            msg = body["choices"][0].get("message", {})
            raw_calls = msg.get("tool_calls") or []
            exp = task["expected_calls"]
            if len(raw_calls) != len(exp):
                errs.append(f"expected {len(exp)} tool_calls, got {len(raw_calls)}")
            else:
                parsed_calls = []
                for rc in raw_calls:
                    fn = rc.get("function") or {}
                    name = fn.get("name", "")
                    arg_str = fn.get("arguments", "")
                    if name not in TOOL_CATALOG:
                        errs.append(f"unknown tool '{name}'")
                        continue
                    try:
                        parsed_args = json.loads(arg_str) if isinstance(arg_str, str) else arg_str
                    except Exception as e:
                        errs.append(f"invalid JSON args for {name}: {e}")
                        continue
                    schema = TOOL_CATALOG[name]["function"]["parameters"]
                    serrs = validate_json_schema(parsed_args, schema)
                    errs.extend(f"{name}: {se}" for se in serrs)
                    parsed_calls.append((name, parsed_args))

                if not errs and exp:
                    # Match expected calls (order-insensitive for parallel calls)
                    used = [False] * len(parsed_calls)
                    for e in exp:
                        matched = False
                        for ci, (cname, cargs) in enumerate(parsed_calls):
                            if used[ci] or cname != e["name"]:
                                continue
                            checks_ok = all(cargs.get(k) == v for k, v in e["checks"].items())
                            if checks_ok:
                                used[ci] = True
                                matched = True
                                break
                        if not matched:
                            errs.append(f"no call matched expected {e}")

        ok = len(errs) == 0
        passed += int(ok)
        rec = {
            "id": task["id"],
            "kind": task["kind"],
            "model_label": args.label,
            "passed": ok,
            "wall_ms": round(wall_ms, 2),
            "n_calls": len(raw_calls),
            "errors": errs,
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if idx % 10 == 0 or idx == len(TOOL_CALL_TASKS):
            print(f"[tools:{args.label}] {idx}/{len(TOOL_CALL_TASKS)} passed={passed}/{idx}", flush=True)
    lo, hi = wilson_ci(passed, len(TOOL_CALL_TASKS))
    print(f"[tools:{args.label}] FINAL: {passed}/{len(TOOL_CALL_TASKS)} ({100*passed/len(TOOL_CALL_TASKS):.1f}%, 95% Wilson CI [{100*lo:.1f}%, {100*hi:.1f}%])")
    return 0


def run_route_check(args: argparse.Namespace) -> int:
    fission_bin = Path(args.fission_bin).resolve()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    correct = 0
    for task in ROUTE_TASKS:
        cmd = [
            str(fission_bin),
            "--url", args.url,
            "--mode", "auto",
            "--strategy", "single",
            "--max-tokens", "32",
            "--no-think",
            "--json",
            "--prompt", task["prompt"],
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        rep = {}
        try:
            rep = json.loads(proc.stdout)
        except Exception:
            rep = {"error": proc.stderr[:300]}
        got = rep.get("mode", "")
        ok = (proc.returncode == 0 and got == task["expected_mode"])
        correct += int(ok)
        rd = rep.get("route_decision") or {}
        rec = {
            "id": task["id"],
            "expected": task["expected_mode"],
            "got": got,
            "ok": ok,
            "used_decision_api": rd.get("used_decision_api", False),
            "used_fallback_classifier": rd.get("used_fallback_classifier", False),
            "latency_ms": round(float(rd.get("latency_ms", 0.0)), 1),
            "decision_error": rd.get("error", ""),
        }
        results.append(rec)
        print(
            f"[route:{args.label}] {task['id']} expected={task['expected_mode']} got={got} "
            f"ok={ok} api={rec['used_decision_api']} fallback={rec['used_fallback_classifier']} "
            f"lat={rec['latency_ms']:.1f}ms"
        )
    out_path.write_text(json.dumps({"label": args.label, "correct": correct, "total": len(ROUTE_TASKS), "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"[route:{args.label}] FINAL: {correct}/{len(ROUTE_TASKS)}")
    return 0


def summarize_dir(summary_dir: Path) -> int:
    print(f"=== Objective 2 Summary ({summary_dir}) ===\n")
    arm_order = [
        "arm1_v2_single",
        "arm2_q4km_single",
        "arm3_fission_bo3",
        "arm4_fission_1x1",
        "arm5_fission_adaptive",
        "arm6_v2_think_single",
    ]
    print("| Arm | Mode | Solved | Visible Pass | Pass Rate | 95% Wilson CI | Mean Wall (s) | p95 Wall (s) | Eff. Delivered t/s | Gen t/s (all pred) | Pred Tok / Solved | Total Tok / Solved |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    summary = {"coding": {}, "tools": {}}
    for arm in arm_order:
        p = summary_dir / f"{arm}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        modes = sorted({r.get("split_mode", "legacy") for r in rows})
        if len(modes) > 1:
            raise ValueError(f"{p} mixes incompatible grading modes: {modes}")
        mode_label = modes[0] if modes else "empty"
        n = len(rows)
        k = sum(1 for r in rows if r["solved"])
        kv = sum(1 for r in rows if r.get("visible_solved", r["solved"]))
        lo, hi = wilson_ci(k, n)
        walls_s = [r["wall_ms"] / 1000.0 for r in rows]
        mean_w = statistics.mean(walls_s) if walls_s else 0.0
        p95_w = percentile(walls_s, 95)
        tot_wall_s = sum(walls_s)
        tot_deliv = sum(r.get("delivered_tokens", r.get("predicted_tokens", 0)) for r in rows)
        tot_pred = sum(r.get("predicted_tokens", 0) for r in rows)
        tot_all = sum(r.get("total_tokens", 0) for r in rows)
        eff_tps = (tot_deliv / tot_wall_s) if tot_wall_s > 0 else 0.0
        gen_tps = (tot_pred / tot_wall_s) if tot_wall_s > 0 else 0.0
        pred_per_solved = (tot_pred / k) if k > 0 else float("inf")
        tot_per_solved = (tot_all / k) if k > 0 else float("inf")
        repaired_n = sum(1 for r in rows if r.get("repaired"))
        summary["coding"][arm] = {
            "mode": mode_label,
            "n": n, "solved": k, "visible_solved": kv, "repaired": repaired_n,
            "pass_rate": k / n if n else 0.0, "ci_lo": lo, "ci_hi": hi,
            "mean_wall_s": mean_w, "p95_wall_s": p95_w,
            "eff_delivered_tps": eff_tps, "all_pred_tps": gen_tps,
            "pred_tokens_total": tot_pred, "total_tokens_total": tot_all,
            "pred_tokens_per_solved": pred_per_solved, "total_tokens_per_solved": tot_per_solved,
        }
        print(
            f"| `{arm}` | `{mode_label}` | {k}/{n} | {kv}/{n} | {100*k/n:.1f}% | [{100*lo:.1f}%, {100*hi:.1f}%] | "
            f"{mean_w:.2f} | {p95_w:.2f} | {eff_tps:.2f} | {gen_tps:.2f} | "
            f"{pred_per_solved:.0f} | {tot_per_solved:.0f} |"
        )
    print()
    print("| Model | Tool Pass | Pass Rate | 95% Wilson CI | Mean Wall (ms) |")
    print("| --- | --- | --- | --- | --- |")
    for tp in sorted(summary_dir.glob("tools_*.jsonl")):
        rows = [json.loads(line) for line in tp.read_text(encoding="utf-8").splitlines() if line.strip()]
        n = len(rows)
        k = sum(1 for r in rows if r["passed"])
        lo, hi = wilson_ci(k, n)
        mw = statistics.mean(r["wall_ms"] for r in rows) if rows else 0.0
        label = tp.stem.replace("tools_", "")
        summary["tools"][label] = {"n": n, "passed": k, "pass_rate": k / n if n else 0.0, "ci_lo": lo, "ci_hi": hi, "mean_wall_ms": mw}
        print(f"| `{label}` | {k}/{n} | {100*k/n:.1f}% | [{100*lo:.1f}%, {100*hi:.1f}%] | {mw:.0f} |")
    (summary_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Objective 2 benchmark harness for llama-fission (#143)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-tasks", help="Verify all 100 C++17 reference solutions in bwrap sandbox")
    p_val.add_argument("--verify-script", default=str(REPO_ROOT / "scripts/fission-verify.sh"))
    p_val.add_argument("--workers", type=int, default=8)

    p_cod = sub.add_parser("coding", help="Run one coding benchmark arm against llama-server")
    p_cod.add_argument(
        "--arm",
        required=True,
        choices=[
            "arm1_v2_single",
            "arm2_q4km_single",
            "arm3_fission_bo3",
            "arm4_fission_1x1",
            "arm5_fission_adaptive",
            "arm6_v2_think_single",
        ],
    )
    p_cod.add_argument("--url", default="http://127.0.0.1:8080")
    p_cod.add_argument("--out", required=True)
    p_cod.add_argument("--verify-script", default=str(REPO_ROOT / "scripts/fission-verify.sh"))
    p_cod.add_argument("--fission-bin", default="")
    p_cod.add_argument("--max-tokens", type=int, default=1024)
    p_cod.add_argument("--enable-thinking", action="store_true")
    p_cod.add_argument("--reasoning-budget", type=int, default=-1)
    p_cod.add_argument("--repair-reasoning-budget", type=int, default=-2)
    p_cod.add_argument(
        "--split-mode",
        choices=["hidden", "legacy"],
        default="hidden",
        help="hidden: verifier sees only visible smoke asserts, final grader scores on held-out hidden asserts; legacy: single harness",
    )
    p_cod.add_argument("--limit", type=int, default=0)
    p_cod.add_argument("--resume", action="store_true")

    p_tool = sub.add_parser("tools", help="Run N=50 strict tool-call schema validity eval")
    p_tool.add_argument("--label", required=True)
    p_tool.add_argument("--url", default="http://127.0.0.1:8080")
    p_tool.add_argument("--out", required=True)
    p_tool.add_argument("--enable-thinking", action="store_true")

    p_rt = sub.add_parser("route-check", help="Verify llama-fission --mode auto routing")
    p_rt.add_argument("--label", required=True)
    p_rt.add_argument("--url", default="http://127.0.0.1:8080")
    p_rt.add_argument("--fission-bin", required=True)
    p_rt.add_argument("--out", required=True)

    p_sum = sub.add_parser("summarize", help="Summarize JSONL outputs into Markdown and JSON")
    p_sum.add_argument("--dir", required=True)

    args = ap.parse_args()
    if args.cmd == "validate-tasks":
        return validate_tasks(Path(args.verify_script).resolve(), args.workers)
    if args.cmd == "coding":
        return run_coding_arm(args)
    if args.cmd == "tools":
        return run_tool_eval(args)
    if args.cmd == "route-check":
        return run_route_check(args)
    if args.cmd == "summarize":
        return summarize_dir(Path(args.dir))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
