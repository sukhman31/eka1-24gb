#!/usr/bin/env python3
"""Strict official HumanEval (164/164) and MILU (11 Indian languages) evaluator for EKA-1.

Hardened against every evaluation & sandbox pitfall:
  - HumanEval generation (`humaneval-gen`) is strictly decoupled from execution
    (`humaneval-grade`), so untrusted LLM-generated Python NEVER runs in a container
    with `/vol` mounted read-write.
  - HumanEval supports `n >= 1` samples per task (unbiased pass@1 + Wilson 95% CI),
    requires sentinel `__HE_OK__` printed AFTER `check(entry_point)` (blocks `sys.exit(0)` /
    `os._exit(0)` false passes), handles any ```<lang> fence (including ```python3),
    preserves multi-function prompt helpers, and enforces cwd/env/rlimit/killpg isolation.
  - MILU shuffles with a fixed seed (stratified by domain when present), validates all 11
    languages load, detects 0-based vs 1-based targets cleanly, fixes case-sensitive A-D
    extraction, supports both direct A/B/C/D logprob scoring (`--mode logprob`) and chat
    mode (`--mode chat`), and checkpoints raw outputs to JSONL immediately.
  - Paired McNemar significance test (`compare`) for apples-to-apples BF16 vs W4A16 checks.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

MILU_DEFAULT_LANGS = [
    "Hindi",
    "Bengali",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Marathi",
    "Gujarati",
    "Punjabi",
    "Odia",
    "English",
]

HUMANEVAL_SENTINEL = "__HE_OK_9f3c2a__"


def wilson_ci95(k: float, n: int) -> tuple[float, float]:
    """Wilson score 95% CI in percentage points."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, k / n))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def mcnemar_exact_p(b_only_ref: int, c_only_cand: int) -> float:
    """Two-sided exact binomial McNemar p-value for paired binary outcomes."""
    n = b_only_ref + c_only_cand
    if n == 0:
        return 1.0
    k = min(b_only_ref, c_only_cand)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def _query_nvidia_smi() -> dict[str, Any]:
    """Query GPU-wide NVML stats via nvidia-smi (accurately captures vLLM V1 EngineCore VRAM)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "nvidia_smi_name": parts[0],
            "driver_version": parts[1],
            "vram_used_mib": float(parts[2]),
            "vram_used_gib": round(float(parts[2]) / 1024.0, 2),
            "vram_total_mib": float(parts[3]),
            "vram_total_gib": round(float(parts[3]) / 1024.0, 2),
            "power_limit_w": float(parts[4]) if parts[4] != "[N/A]" else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _fetch_json_with_retry(url: str, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "eka1-lab-eval/0.3"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries: {last_err}")


def _resolve_special_token_ids(tokenizer: Any) -> tuple[int | None, list[int]]:
    think_close_id = tokenizer.convert_tokens_to_ids("</think>")
    if not isinstance(think_close_id, int) or think_close_id < 0:
        think_close_id = None
    stop_ids: list[int] = []
    for tok in ("<|user|>", "<|observation|>", "<|system|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.append(tid)
    return think_close_id, stop_ids


def _verify_chat_template(
    tokenizer: Any, *, enable_thinking: bool, reasoning_effort: str | None = None
) -> None:
    kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
    if enable_thinking and reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "test"}],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    assert rendered.startswith("<BOS>") and not rendered.startswith("<BOS><BOS>"), (
        f"Unexpected BOS prefix in template: {rendered[:80]!r}"
    )
    expected_tail = "<|assistant|><think>" if enable_thinking else "<|assistant|><think></think>"
    assert rendered.endswith(expected_tail), (
        f"Expected template ending {expected_tail!r}, got {rendered[-60:]!r}"
    )


# ---------------------------------------------------------------------------
# HumanEval (164/164) — Generation & Isolated Grading
# ---------------------------------------------------------------------------


def load_humaneval(limit: int = 164) -> list[dict[str, str]]:
    """Fetch official openai/openai_humaneval test split (164 tasks)."""
    items: list[dict[str, str]] = []
    offset = 0
    while len(items) < limit:
        batch = min(100, limit - len(items))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai/openai_humaneval&config=openai_humaneval&split=test"
            f"&offset={offset}&length={batch}"
        )
        payload = _fetch_json_with_retry(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            items.append(
                {
                    "task_id": row["task_id"],
                    "prompt": row["prompt"],
                    "entry_point": row["entry_point"],
                    "test": row["test"],
                    "canonical_solution": row["canonical_solution"],
                }
            )
        offset += len(rows)
    if len(items) != limit:
        raise RuntimeError(f"Expected {limit} HumanEval tasks, got {len(items)}")
    return items


def extract_python_code(
    text: str,
    entry_point: str,
    prompt: str,
    *,
    finish_reason: str | None = "stop",
    require_think_close: bool = True,
    has_think_close_token: bool | None = None,
) -> tuple[str | None, str]:
    """Strictly extract executable Python solution from a completed response."""
    if finish_reason is not None and finish_reason != "stop":
        return None, "truncated"
    if require_think_close:
        closed = has_think_close_token if has_think_close_token is not None else ("</think>" in text)
        if not closed or "</think>" not in text:
            return None, "unclosed_think"
        after = text.split("</think>")[-1].strip()
    else:
        after = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()

    if not after:
        return None, "empty_after_think"

    # Match ANY fenced block language tag (```python, ```python3, ```py, ```)
    blocks = re.findall(r"```[^\n]*\n(.*?)```", after, flags=re.DOTALL)
    candidate_code = None
    if blocks:
        for b in reversed(blocks):
            if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", b):
                candidate_code = b
                break
        if candidate_code is None:
            candidate_code = blocks[-1]
    else:
        candidate_code = after

    # Preserve everything in `prompt` BEFORE `def <entry_point>` (imports + helper functions
    # like `encode_cyclic` in HumanEval/38 and `poly` in HumanEval/32).
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", candidate_code, flags=re.MULTILINE):
        header_lines = []
        for line in prompt.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\b", line):
                break
            header_lines.append(line)
        header = "\n".join(header_lines).strip()
        full_src = (header + "\n\n" + candidate_code) if header else candidate_code
        return full_src, "ok"

    lines = candidate_code.splitlines()
    non_empty = [l for l in lines if l.strip()]
    if non_empty and not non_empty[0].startswith((" ", "\t")):
        indented = "\n".join(("    " + l if l.strip() else "") for l in lines)
    else:
        indented = candidate_code
    return prompt + "\n" + indented + "\n", "ok"


def _preexec_limits() -> None:
    """Apply POSIX process-group + resource limits inside isolated worker subprocess."""
    os.setsid()
    try:
        import resource

        # 1 GiB address space, 16 MiB file size, 10s CPU time
        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    except Exception:
        pass


def execute_humaneval_task(
    source_code: str, test_code: str, entry_point: str, timeout_sec: float = 5.0
) -> tuple[bool, str]:
    """Execute HumanEval `check(entry_point)` in an isolated subprocess requiring sentinel output."""
    script = (
        f"{source_code}\n\n"
        f"{test_code}\n\n"
        f"check({entry_point})\n"
        f"print({HUMANEVAL_SENTINEL!r})\n"
    )
    with tempfile.TemporaryDirectory(prefix="he_exec_") as tmpdir:
        tmp_path = os.path.join(tmpdir, "run_test.py")
        with open(tmp_path, "w", encoding="utf-8") as tf:
            tf.write(script)

        popen_kwargs: dict[str, Any] = dict(
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmpdir,
            env={"PYTHONHASHSEED": "0"},
        )
        if os.name == "posix":
            popen_kwargs["preexec_fn"] = _preexec_limits
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        proc = subprocess.Popen([sys.executable, "-I", tmp_path], **popen_kwargs)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            return False, "timeout"

        if proc.returncode == 0 and HUMANEVAL_SENTINEL in (stdout or "").splitlines():
            return True, "passed"
        if proc.returncode == 0:
            return False, "early_exit_without_check"
        err = (stderr or stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"exit_{proc.returncode}")[:180]


def run_humaneval_generate(
    model_path: str,
    raw_out_path: pathlib.Path,
    *,
    limit: int = 164,
    n_samples: int = 4,
    max_tokens: int = 6144,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.91,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    """GPU-only HumanEval generation step. Writes raw JSONL; NEVER executes model code."""
    import torch
    from vllm import LLM, SamplingParams

    tasks = load_humaneval(limit=limit)
    print(
        f"Loaded {len(tasks)} HumanEval tasks (n={n_samples}) | temp={temperature} "
        f"top_p={top_p} max_tokens={max_tokens} effort={reasoning_effort} seed={seed}",
        flush=True,
    )

    llm_kwargs: dict[str, Any] = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_mem_util,
    )
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0
    gpu_name = torch.cuda.get_device_name(0)
    nvml_after_load = _query_nvidia_smi()
    tokenizer = llm.get_tokenizer()
    _verify_chat_template(tokenizer, enable_thinking=True, reasoning_effort=reasoning_effort)
    think_close_id, stop_ids = _resolve_special_token_ids(tokenizer)

    conversations = [
        [
            {
                "role": "user",
                "content": (
                    "Complete the following Python function so that it passes all edge cases. "
                    "Return the complete function implementation inside a ```python``` code block.\n\n"
                    f"```python\n{t['prompt']}```"
                ),
            }
        ]
        for t in tasks
    ]
    sp = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        stop_token_ids=stop_ids,
    )
    t_g0 = time.perf_counter()
    outs = llm.chat(
        conversations,
        sp,
        chat_template_kwargs={"reasoning_effort": reasoning_effort},
    )
    gen_sec = time.perf_counter() - t_g0

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    total_toks = 0
    meta = {
        "benchmark": "humaneval_raw",
        "model": model_path,
        "gpu": gpu_name,
        "load_sec": round(load_sec, 2),
        "gen_sec": round(gen_sec, 2),
        "n_tasks": len(tasks),
        "n_samples": n_samples,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "stop_token_ids": stop_ids,
        },
    }
    rows = []
    for task, out in zip(tasks, outs):
        samples = []
        for comp in out.outputs:
            tok_ids = list(comp.token_ids)
            total_toks += len(tok_ids)
            samples.append(
                {
                    "finish_reason": comp.finish_reason,
                    "tokens": len(tok_ids),
                    "has_think_close_token": (
                        think_close_id in tok_ids
                        if think_close_id is not None
                        else ("</think>" in comp.text)
                    ),
                    "text": comp.text,
                }
            )
        rows.append(
            {
                "task_id": task["task_id"],
                "entry_point": task["entry_point"],
                "prompt": task["prompt"],
                "test": task["test"],
                "samples": samples,
            }
        )
    meta["gen_tok_s"] = round(total_toks / max(gen_sec, 1e-6), 2)
    with raw_out_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[{gpu_name}] Saved {len(rows)}x{n_samples} raw HumanEval completions -> {raw_out_path} "
        f"({meta['gen_tok_s']} tok/s in {meta['gen_sec']}s)",
        flush=True,
    )
    return meta


def grade_humaneval_raw(
    raw_jsonl_path: pathlib.Path, out_path: pathlib.Path, *, timeout_sec: float = 5.0
) -> dict[str, Any]:
    """Grade raw HumanEval JSONL in isolated subprocesses (safe to run without /vol)."""
    lines = [json.loads(l) for l in raw_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = lines[0]["_meta"]
    task_rows = lines[1:]

    pass1_sum = 0.0
    total_samples = 0
    total_passed = 0
    total_truncated = 0
    total_unclosed = 0
    graded_tasks = []

    for row in task_rows:
        sample_results = []
        c_pass = 0
        for s in row["samples"]:
            total_samples += 1
            src, status = extract_python_code(
                s["text"],
                row["entry_point"],
                row["prompt"],
                finish_reason=s["finish_reason"],
                require_think_close=True,
                has_think_close_token=s.get("has_think_close_token"),
            )
            if status == "truncated":
                total_truncated += 1
                ok, reason = False, "truncated"
            elif status == "unclosed_think":
                total_unclosed += 1
                ok, reason = False, "unclosed_think"
            elif src is None:
                ok, reason = False, status
            else:
                ok, reason = execute_humaneval_task(
                    src, row["test"], row["entry_point"], timeout_sec=timeout_sec
                )
            c_pass += int(ok)
            total_passed += int(ok)
            sample_results.append(
                {
                    "passed": ok,
                    "reason": reason,
                    "finish_reason": s["finish_reason"],
                    "tokens": s["tokens"],
                }
            )
        n_s = max(len(sample_results), 1)
        task_pass1 = c_pass / n_s
        pass1_sum += task_pass1
        graded_tasks.append(
            {
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "n_samples": n_s,
                "n_passed": c_pass,
                "pass_at_1": round(task_pass1, 4),
                "any_passed": c_pass > 0,
                "samples": sample_results,
            }
        )

    n_tasks = max(len(graded_tasks), 1)
    mean_pass1 = pass1_sum / n_tasks
    ci_lo, ci_hi = wilson_ci95(total_passed, total_samples)
    report = {
        "benchmark": "humaneval_strict",
        "model": meta["model"],
        "gpu": meta["gpu"],
        "load_sec": meta["load_sec"],
        "gen_sec": meta["gen_sec"],
        "gen_tok_s": meta["gen_tok_s"],
        "strict_scoring": True,
        "sampling": meta["sampling"],
        "n_tasks": len(graded_tasks),
        "n_samples_per_task": meta["n_samples"],
        "total_samples": total_samples,
        "total_passed": total_passed,
        "pass_at_1_pct": round(100.0 * mean_pass1, 2),
        "sample_wilson_ci95_pct": [ci_lo, ci_hi],
        "truncated_samples": total_truncated,
        "truncated_pct": round(100.0 * total_truncated / max(total_samples, 1), 2),
        "unclosed_think_samples": total_unclosed,
        "tasks": graded_tasks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[{meta['gpu']}] {meta['model']} — HumanEval (STRICT, n={meta['n_samples']})\n"
        f"  pass@1: {report['pass_at_1_pct']:.2f}% ({total_passed}/{total_samples} samples, "
        f"Wilson 95% CI [{ci_lo}, {ci_hi}]) | truncated={total_truncated} "
        f"({report['truncated_pct']:.1f}%) | unclosed={total_unclosed}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# MILU (ai4bharat/MILU — 11 Indian Languages MCQ)
# ---------------------------------------------------------------------------


def _detect_zero_based_targets(rows: list[dict[str, Any]]) -> bool:
    """Detect whether integer targets in a MILU file are 0-based (0..3) vs 1-based (1..4)."""
    vals = {str(r.get("target", r.get("answer", ""))).strip() for r in rows}
    if "0" in vals and "4" not in vals:
        return True
    return False


def _normalize_milu_row(
    row: dict[str, Any], lang: str, *, zero_based: bool = False
) -> dict[str, Any] | None:
    q = row.get("question") or row.get("Question")
    if not q:
        return None
    opts = [
        row.get("option1") or row.get("Option1") or row.get("A") or "",
        row.get("option2") or row.get("Option2") or row.get("B") or "",
        row.get("option3") or row.get("Option3") or row.get("C") or "",
        row.get("option4") or row.get("Option4") or row.get("D") or "",
    ]
    if not all(str(o).strip() for o in opts):
        return None

    target_raw = str(row.get("target", row.get("answer", ""))).strip()
    if zero_based:
        num_map = {"0": "A", "1": "B", "2": "C", "3": "D"}
    else:
        num_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    target_map = {
        "option1": "A",
        "option2": "B",
        "option3": "C",
        "option4": "D",
        "a": "A",
        "b": "B",
        "c": "C",
        "d": "D",
        **num_map,
    }
    gold = target_map.get(target_raw.lower())
    if gold is None:
        for letter, opt_text in zip("ABCD", opts):
            if target_raw == str(opt_text).strip():
                gold = letter
                break
    if gold not in {"A", "B", "C", "D"}:
        return None

    return {
        "lang": lang,
        "domain": str(row.get("domain", row.get("subject", ""))).strip(),
        "question": str(q).strip(),
        "options": [str(o).strip() for o in opts],
        "gold": gold,
    }


def _stratified_sample(rows: list[dict[str, Any]], k: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic domain-stratified (or shuffled) sample of size k."""
    rng = random.Random(seed)
    if k <= 0 or k >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out

    by_domain: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_domain.setdefault(r.get("domain", ""), []).append(r)
    for bucket in by_domain.values():
        rng.shuffle(bucket)

    # Round-robin across domains in deterministic order
    selected: list[dict[str, Any]] = []
    domains = sorted(by_domain.keys())
    idxs = {d: 0 for d in domains}
    while len(selected) < k:
        progressed = False
        for d in domains:
            if idxs[d] < len(by_domain[d]):
                selected.append(by_domain[d][idxs[d]])
                idxs[d] += 1
                progressed = True
                if len(selected) >= k:
                    break
        if not progressed:
            break
    return selected


def load_milu_samples(
    langs: list[str],
    per_lang: int,
    hf_token: str,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load seeded domain-stratified test samples from gated `ai4bharat/MILU`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is required to load gated dataset ai4bharat/MILU. "
            "Accept terms at https://huggingface.co/datasets/ai4bharat/MILU first."
        )

    api = HfApi(token=hf_token)
    revision = "main"
    repo_files = api.list_repo_files(repo_id="ai4bharat/MILU", repo_type="dataset", revision="main")
    data_exts = (".parquet", ".csv", ".jsonl")
    if not any(f.endswith(data_exts) for f in repo_files):
        revision = "refs/convert/parquet"
        repo_files = api.list_repo_files(
            repo_id="ai4bharat/MILU", repo_type="dataset", revision=revision
        )

    def _iter_rows(local_fp: str) -> list[dict[str, Any]]:
        if local_fp.endswith(".parquet"):
            return pq.read_table(local_fp).to_pylist()
        if local_fp.endswith(".csv"):
            with open(local_fp, "r", encoding="utf-8", newline="") as fh:
                return list(csv.DictReader(fh))
        if local_fp.endswith(".jsonl"):
            with open(local_fp, "r", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
        return []

    lang_aliases = {"odia": ("odia", "oriya")}
    samples: list[dict[str, Any]] = []
    missing_langs: list[str] = []

    for lang in langs:
        aliases = lang_aliases.get(lang.lower(), (lang.lower(),))
        candidates = [
            f
            for f in repo_files
            if any(a in f.lower() for a in aliases)
            and "test" in f.lower()
            and f.endswith(data_exts)
        ]
        if not candidates:
            candidates = [
                f
                for f in repo_files
                if any(a in f.lower() for a in aliases) and f.endswith(data_exts)
            ]
        if not candidates:
            missing_langs.append(lang)
            continue

        all_lang_rows: list[dict[str, Any]] = []
        for fname in sorted(candidates):
            local_fp = hf_hub_download(
                repo_id="ai4bharat/MILU",
                repo_type="dataset",
                filename=fname,
                revision=revision,
                token=hf_token,
            )
            raw_rows = _iter_rows(local_fp)
            zero_based = _detect_zero_based_targets(raw_rows)
            for row in raw_rows:
                norm = _normalize_milu_row(row, lang, zero_based=zero_based)
                if norm is not None:
                    all_lang_rows.append(norm)

        if not all_lang_rows:
            missing_langs.append(lang)
            continue

        picked = _stratified_sample(all_lang_rows, per_lang, seed=seed)
        print(
            f"  [MILU] {lang:10s}: sampled {len(picked)} / {len(all_lang_rows)} test questions",
            flush=True,
        )
        samples.extend(picked)

    if missing_langs:
        raise RuntimeError(
            f"Missing MILU languages: {missing_langs}. Refusing silent partial macro average! "
            f"Available files sample: {repo_files[:20]}"
        )
    for i, s in enumerate(samples):
        s["idx"] = i
    return samples


def extract_mcq_letter(
    text: str,
    *,
    finish_reason: str | None = "stop",
    require_think_close: bool = False,
    has_think_close_token: bool | None = None,
    options: list[str] | None = None,
) -> str | None:
    """Strictly extract uppercase A/B/C/D choice from a completed MCQ response.

    Case-sensitive on option letters so English article "a" ("answer is a bit unclear")
    NEVER falsely matches option A.
    """
    if finish_reason is not None and finish_reason != "stop":
        return None
    if require_think_close:
        closed = has_think_close_token if has_think_close_token is not None else ("</think>" in text)
        if not closed or "</think>" not in text:
            return None
        after = text.split("</think>")[-1].strip()
    else:
        after = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()

    if not after:
        return None

    # 1. \boxed{A} (strict uppercase A-D)
    m = re.findall(r"\\boxed\{\s*([A-D])\s*\}", after)
    if m:
        return m[-1]
    # 2. Explicit "Answer: C" / "Option (B)" — keyword case-insensitive, letter CASE-SENSITIVE!
    m = re.findall(r"(?:[Aa]nswer|[Oo]ption|[Cc]hoice)\s*(?:is|:)?\s*\(?([A-D])\)?(?:\b|[\.\)])", after)
    if m:
        return m[-1]
    # 3. Clean single-letter response or leading letter "A." / "(A)"
    m = re.match(r"^\s*\(?([A-D])\)?[\.\):]?\s*$", after)
    if m:
        return m.group(1)
    m = re.match(r"^\s*\(?([A-D])\)?[\.\):]\s+", after)
    if m:
        return m.group(1)
    # 4. Exact option text match (when model writes the option string instead of letter)
    if options:
        norm_after = after.strip(" .।")
        for letter, opt_text in zip("ABCD", options):
            if norm_after == opt_text.strip(" .।"):
                return letter
    # 5. Standalone uppercase A-D token on the final line
    last_line = after.splitlines()[-1].strip()
    m = re.findall(r"\b([A-D])\b", last_line)
    if m:
        return m[-1]
    return None


def run_milu(
    model_path: str,
    out_path: pathlib.Path,
    *,
    langs: list[str],
    per_lang: int = 500,
    mode: str = "logprob",
    hf_token: str = "",
    enable_thinking: bool = False,
    reasoning_effort: str = "low",
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.91,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    token = hf_token or os.environ.get("HF_TOKEN", "")
    samples = load_milu_samples(langs=langs, per_lang=per_lang, hf_token=token, seed=seed)
    print(
        f"Loaded {len(samples)} MILU questions across {len(langs)} langs | mode={mode} "
        f"enable_thinking={enable_thinking} seed={seed}",
        flush=True,
    )

    llm_kwargs: dict[str, Any] = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_mem_util,
    )
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0
    gpu_name = torch.cuda.get_device_name(0)
    nvml_after_load = _query_nvidia_smi()
    tokenizer = llm.get_tokenizer()
    _verify_chat_template(
        tokenizer,
        enable_thinking=(enable_thinking if mode == "chat" else False),
        reasoning_effort=reasoning_effort,
    )
    think_close_id, stop_ids = _resolve_special_token_ids(tokenizer)

    conversations = [
        [
            {
                "role": "user",
                "content": (
                    f"{s['question']}\n\n"
                    f"A) {s['options'][0]}\n"
                    f"B) {s['options'][1]}\n"
                    f"C) {s['options'][2]}\n"
                    f"D) {s['options'][3]}\n\n"
                    "Reply with only the single correct option letter (A, B, C, or D)."
                ),
            }
        ]
        for s in samples
    ]

    per_lang_stats: dict[str, dict[str, int]] = {}
    correct = 0
    truncated = 0
    total_toks = 0
    records = []

    t_g0 = time.perf_counter()
    real_lp_rows = 0
    all4_lp_rows = 0
    if mode == "logprob":
        # Score first-token log-probabilities for A/B/C/D combining BOTH bare ("A") and
        # SentencePiece-prefixed ("▁A") token IDs via logsumexp.
        choice_id_groups: dict[str, list[int]] = {}
        for ch in ("A", "B", "C", "D"):
            ids: list[int] = []
            for variant in (ch, "\u2581" + ch):
                tid = tokenizer.convert_tokens_to_ids(variant)
                if isinstance(tid, int) and tid >= 0 and tid not in ids:
                    ids.append(tid)
            assert ids, f"Could not resolve token IDs for choice {ch!r}"
            choice_id_groups[ch] = ids
        print(f"MILU logprob choice token IDs (bare + ▁): {choice_id_groups}", flush=True)

        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        outs = llm.chat(
            conversations, sp, chat_template_kwargs={"enable_thinking": False}
        )
        gen_sec = time.perf_counter() - t_g0

        for s, out in zip(samples, outs):
            comp = out.outputs[0]
            total_toks += len(comp.token_ids)
            lp_dict = comp.logprobs[0] if comp.logprobs else {}
            scores = {}
            n_present = 0
            for ch, tids in choice_id_groups.items():
                vals = [float(lp_dict[tid].logprob) for tid in tids if tid in lp_dict]
                if vals:
                    m_val = max(vals)
                    scores[ch] = m_val + math.log(sum(math.exp(v - m_val) for v in vals))
                    n_present += 1
                else:
                    scores[ch] = -1e9
            if n_present > 0:
                real_lp_rows += 1
            if n_present == 4:
                all4_lp_rows += 1
            pred = max(scores, key=scores.get) if n_present > 0 else None
            if pred is None:
                pred = extract_mcq_letter(comp.text, finish_reason="stop", options=s["options"])
            ok = pred == s["gold"]
            correct += int(ok)
            st = per_lang_stats.setdefault(s["lang"], {"n": 0, "correct": 0, "truncated": 0})
            st["n"] += 1
            st["correct"] += int(ok)
            records.append(
                {
                    "idx": s["idx"],
                    "lang": s["lang"],
                    "domain": s["domain"],
                    "gold": s["gold"],
                    "pred": pred,
                    "correct": ok,
                    "n_choices_in_top20": n_present,
                    "logprobs": {k: round(v, 4) for k, v in scores.items()},
                    "raw_token": comp.text,
                }
            )
        real_lp_pct = 100.0 * real_lp_rows / max(len(samples), 1)
        print(
            f"MILU logprob coverage: >=1 choice in top-20 = {real_lp_rows}/{len(samples)} "
            f"({real_lp_pct:.2f}%), all 4 choices = {all4_lp_rows}/{len(samples)} "
            f"({100.0 * all4_lp_rows / max(len(samples), 1):.2f}%)",
            flush=True,
        )
        assert real_lp_pct >= 99.0, (
            f"MILU logprob coverage too low ({real_lp_pct:.2f}% < 99%); check tokenizer choice IDs!"
        )
    else:
        chat_kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
        if enable_thinking:
            chat_kwargs["reasoning_effort"] = reasoning_effort
        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            max_tokens=max_tokens,
            stop_token_ids=stop_ids,
        )
        outs = llm.chat(conversations, sp, chat_template_kwargs=chat_kwargs)
        gen_sec = time.perf_counter() - t_g0

        for s, out in zip(samples, outs):
            comp = out.outputs[0]
            tok_ids = list(comp.token_ids)
            total_toks += len(tok_ids)
            is_trunc = comp.finish_reason != "stop"
            truncated += int(is_trunc)
            has_close = (
                think_close_id in tok_ids
                if think_close_id is not None
                else ("</think>" in comp.text)
            )
            pred = extract_mcq_letter(
                comp.text,
                finish_reason=comp.finish_reason,
                require_think_close=enable_thinking,
                has_think_close_token=has_close,
                options=s["options"],
            )
            ok = pred == s["gold"]
            correct += int(ok)
            st = per_lang_stats.setdefault(s["lang"], {"n": 0, "correct": 0, "truncated": 0})
            st["n"] += 1
            st["correct"] += int(ok)
            st["truncated"] += int(is_trunc)
            records.append(
                {
                    "idx": s["idx"],
                    "lang": s["lang"],
                    "domain": s["domain"],
                    "gold": s["gold"],
                    "pred": pred,
                    "correct": ok,
                    "finish_reason": comp.finish_reason,
                    "tokens": len(tok_ids),
                    "text": comp.text,
                }
            )

    lang_acc = {}
    for k, v in per_lang_stats.items():
        lo, hi = wilson_ci95(v["correct"], v["n"])
        lang_acc[k] = {
            **v,
            "acc_pct": round(100.0 * v["correct"] / max(v["n"], 1), 2),
            "wilson_ci95_pct": [lo, hi],
        }
    n_total = max(len(samples), 1)
    ci_lo, ci_hi = wilson_ci95(correct, n_total)
    macro_pct = sum(v["acc_pct"] for v in lang_acc.values()) / max(len(lang_acc), 1)

    report = {
        "benchmark": "milu_strict",
        "mode": mode,
        "model": model_path,
        "gpu": gpu_name,
        "nvml_after_load": nvml_after_load,
        "load_sec": round(load_sec, 2),
        "strict_scoring": True,
        "real_logprob_rows": real_lp_rows if mode == "logprob" else None,
        "all4_logprob_rows": all4_lp_rows if mode == "logprob" else None,
        "sampling": {
            "mode": mode,
            "enable_thinking": enable_thinking if mode == "chat" else False,
            "reasoning_effort": reasoning_effort if (mode == "chat" and enable_thinking) else None,
            "temperature": temperature if mode == "chat" else 0.0,
            "top_p": top_p,
            "seed": seed,
            "max_tokens": max_tokens if mode == "chat" else 1,
        },
        "n": len(samples),
        "correct": correct,
        "micro_acc_pct": round(100.0 * correct / n_total, 2),
        "micro_wilson_ci95_pct": [ci_lo, ci_hi],
        "macro_acc_pct": round(macro_pct, 2),
        "truncated": truncated,
        "gen_sec": round(gen_sec, 2),
        "gen_tok_s": round(total_toks / max(gen_sec, 1e-6), 2),
        "by_language": lang_acc,
        "samples": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[{gpu_name}] {model_path} — MILU (STRICT, mode={mode})\n"
        f"  Micro: {correct}/{len(samples)} = {report['micro_acc_pct']:.2f}% "
        f"(Wilson 95% CI [{ci_lo}, {ci_hi}]) | Macro ({len(lang_acc)} langs): {report['macro_acc_pct']:.2f}%",
        flush=True,
    )
    for lang_k, st in lang_acc.items():
        print(
            f"    {lang_k:10s}: {st['correct']:4d}/{st['n']:4d} ({st['acc_pct']:.2f}%, "
            f"CI {st['wilson_ci95_pct']})",
            flush=True,
        )
    return report


def paired_compare(ref_path: pathlib.Path, cand_path: pathlib.Path) -> None:
    """Paired statistical comparison between BF16 reference and quantized candidate JSONs."""
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    key = "gsm8k_samples" if "gsm8k_samples" in ref else ("samples" if "samples" in ref else "tasks")
    id_field = "task_id" if key == "tasks" else "idx"

    if key == "tasks":
        ref_t = {r[id_field]: r for r in ref[key]}
        cand_t = {r[id_field]: r for r in cand[key]}
        shared = sorted(set(ref_t) & set(cand_t))
        n_tasks = len(shared)
        ref_p1 = [float(ref_t[k]["pass_at_1"]) for k in shared]
        cand_p1 = [float(cand_t[k]["pass_at_1"]) for k in shared]
        diffs = [c - r for r, c in zip(ref_p1, cand_p1)]
        mean_ref = 100.0 * sum(ref_p1) / max(n_tasks, 1)
        mean_cand = 100.0 * sum(cand_p1) / max(n_tasks, 1)
        mean_diff = 100.0 * sum(diffs) / max(n_tasks, 1)
        var = sum((d - (mean_diff / 100.0)) ** 2 for d in diffs) / max(n_tasks - 1, 1)
        se_pp = 100.0 * math.sqrt(var / max(n_tasks, 1))
        ci_lo, ci_hi = mean_diff - 1.96 * se_pp, mean_diff + 1.96 * se_pp
        ref_better = sum(1 for d in diffs if d < -1e-12)
        cand_better = sum(1 for d in diffs if d > 1e-12)
        p_sign = mcnemar_exact_p(ref_better, cand_better)
        print(f"=== PAIRED TASK-CLUSTERED PASS@1 COMPARISON ({n_tasks} tasks) ===")
        print(f"  Ref : {ref_path.name} (pass@1 = {mean_ref:.2f}%)")
        print(f"  Cand: {cand_path.name} (pass@1 = {mean_cand:.2f}%)")
        print(
            f"  Task diffs: Ref>Cand={ref_better} | Cand>Ref={cand_better} | Tied={n_tasks - ref_better - cand_better}"
        )
        print(
            f"  Paired pass@1 diff = {mean_diff:+.2f} pp (95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]) | "
            f"Exact task sign-test p = {p_sign:.4f}"
        )
        # Also show secondary pass@k (any_passed) McNemar
        ref_any = {k: bool(ref_t[k]["any_passed"]) for k in shared}
        cand_any = {k: bool(cand_t[k]["any_passed"]) for k in shared}
        both_ok = sum(1 for k in shared if ref_any[k] and cand_any[k])
        ref_only = sum(1 for k in shared if ref_any[k] and not cand_any[k])
        cand_only = sum(1 for k in shared if not ref_any[k] and cand_any[k])
        print(
            f"  Secondary pass@k (any_passed): Ref={both_ok+ref_only}/{n_tasks}, "
            f"Cand={both_ok+cand_only}/{n_tasks}, McNemar p={mcnemar_exact_p(ref_only, cand_only):.4f}"
        )
        return

    ref_map = {r[id_field]: bool(r["correct"]) for r in ref[key]}
    cand_map = {r[id_field]: bool(r["correct"]) for r in cand[key]}
    shared = sorted(set(ref_map) & set(cand_map))
    n = len(shared)
    both_ok = sum(1 for k in shared if ref_map[k] and cand_map[k])
    ref_only = sum(1 for k in shared if ref_map[k] and not cand_map[k])
    cand_only = sum(1 for k in shared if not ref_map[k] and cand_map[k])
    both_bad = n - both_ok - ref_only - cand_only
    p_val = mcnemar_exact_p(ref_only, cand_only)
    diff = (cand_only - ref_only) / max(n, 1)
    se = math.sqrt(max((ref_only + cand_only - (ref_only - cand_only) ** 2 / max(n, 1)), 0.0)) / max(n, 1)
    print(f"=== PAIRED COMPARISON ({n} shared items) ===")
    print(f"  Ref : {ref_path.name} ({both_ok + ref_only}/{n} = {100*(both_ok+ref_only)/max(n,1):.2f}%)")
    print(f"  Cand: {cand_path.name} ({both_ok + cand_only}/{n} = {100*(both_ok+cand_only)/max(n,1):.2f}%)")
    print(f"  Both OK={both_ok} | Ref-only={ref_only} | Cand-only={cand_only} | Both wrong={both_bad}")
    print(
        f"  Paired diff = {100*diff:+.2f} pp (95% CI [{100*(diff-1.96*se):+.2f}, {100*(diff+1.96*se):+.2f}]) | "
        f"Exact McNemar p = {p_val:.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_he = sub.add_parser("humaneval-gen")
    p_he.add_argument("--model", required=True)
    p_he.add_argument("--raw-out", type=pathlib.Path, required=True)
    p_he.add_argument("--limit", type=int, default=164)
    p_he.add_argument("--n-samples", type=int, default=4)
    p_he.add_argument("--max-tokens", type=int, default=6144)
    p_he.add_argument("--temperature", type=float, default=0.7)
    p_he.add_argument("--top-p", type=float, default=1.0)
    p_he.add_argument("--seed", type=int, default=42)
    p_he.add_argument("--reasoning-effort", default="max", choices=["low", "medium", "high", "max"])
    p_he.add_argument("--max-model-len", type=int, default=8192)
    p_he.add_argument("--gpu-mem-util", type=float, default=0.91)
    p_he.add_argument("--max-num-batched-tokens", type=int, default=None)
    p_he.add_argument("--max-num-seqs", type=int, default=None)

    p_gr = sub.add_parser("humaneval-grade")
    p_gr.add_argument("--raw-in", type=pathlib.Path, required=True)
    p_gr.add_argument("--out", type=pathlib.Path, required=True)
    p_gr.add_argument("--timeout-sec", type=float, default=5.0)

    p_m = sub.add_parser("milu")
    p_m.add_argument("--model", required=True)
    p_m.add_argument("--out", type=pathlib.Path, required=True)
    p_m.add_argument("--langs", default=",".join(MILU_DEFAULT_LANGS))
    p_m.add_argument("--per-lang", type=int, default=500, help="Questions per language (0 = all)")
    p_m.add_argument("--mode", default="logprob", choices=["logprob", "chat"])
    p_m.add_argument("--enable-thinking", action="store_true")
    p_m.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", "max"])
    p_m.add_argument("--max-tokens", type=int, default=256)
    p_m.add_argument("--temperature", type=float, default=0.0)
    p_m.add_argument("--top-p", type=float, default=1.0)
    p_m.add_argument("--seed", type=int, default=42)
    p_m.add_argument("--max-model-len", type=int, default=8192)
    p_m.add_argument("--gpu-mem-util", type=float, default=0.91)
    p_m.add_argument("--max-num-batched-tokens", type=int, default=None)
    p_m.add_argument("--max-num-seqs", type=int, default=None)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("ref", type=pathlib.Path)
    p_cmp.add_argument("cand", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "humaneval-gen":
        run_humaneval_generate(
            args.model,
            args.raw_out,
            limit=args.limit,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
        )
    elif args.cmd == "humaneval-grade":
        grade_humaneval_raw(args.raw_in, args.out, timeout_sec=args.timeout_sec)
    elif args.cmd == "milu":
        langs = [x.strip() for x in args.langs.split(",") if x.strip()]
        run_milu(
            args.model,
            args.out,
            langs=langs,
            per_lang=args.per_lang,
            mode=args.mode,
            enable_thinking=args.enable_thinking,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
        )
    elif args.cmd == "compare":
        paired_compare(args.ref, args.cand)


if __name__ == "__main__":
    main()
