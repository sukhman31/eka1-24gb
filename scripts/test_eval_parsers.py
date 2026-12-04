#!/usr/bin/env python3
"""$0 adversarial unit tests covering every edge case from the Opus 5.5 audit."""
from __future__ import annotations

import pathlib
import py_compile
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_gsm8k_indic import extract_pred_number, numbers_equal, wilson_ci95  # noqa: E402
from eval_humaneval_milu import (  # noqa: E402
    _detect_zero_based_targets,
    _normalize_milu_row,
    _stratified_sample,
    execute_humaneval_task,
    extract_mcq_letter,
    extract_python_code,
    mcnemar_exact_p,
)


def test_gsm8k_strict_and_nested_boxed() -> None:
    # 1. Valid completed output with </think> and \boxed{}
    out_ok = "3*14=42.</think>\nThe final answer is \\boxed{42}."
    assert extract_pred_number(out_ok, finish_reason="stop", token_ids=[10, 27, 11], think_close_token_id=27) == "42"

    # 2. Nested braces: \boxed{\frac{1}{2}} MUST parse as 0.5 (not 2!)
    out_frac = "half.</think>\nTherefore \\boxed{\\frac{1}{2}}."
    assert numbers_equal(extract_pred_number(out_frac, finish_reason="stop"), "0.5")

    # 3. Nested \text{} inside \boxed{} followed by stray number: MUST return 18 (not 2!)
    out_units = "done.</think>\n\\boxed{18 \\text{ dollars}} (checked 2 ways)"
    assert extract_pred_number(out_units, finish_reason="stop") == "18"

    # 4. Cut-off output (finish_reason == "length") MUST return None
    out_trunc = "42</think> The answer is \\boxed{42}"
    assert extract_pred_number(out_trunc, finish_reason="length") is None

    # 5. Missing think_close_token_id in token_ids MUST return None even if text has string
    assert (
        extract_pred_number(out_ok, finish_reason="stop", token_ids=[10, 11], think_close_token_id=27)
        is None
    )

    # 6. Unclosed <think> MUST return None
    assert extract_pred_number("Wait 3*14 = 42", finish_reason="stop", require_think_close=True) is None
    print("[PASS] test_gsm8k_strict_and_nested_boxed")


def test_humaneval_adversarial_cases() -> None:
    prompt = (
        "from typing import List\n\n\n"
        "def add_all(xs: List[int]) -> int:\n"
        '    """Return sum of xs."""\n'
    )
    test_code = (
        "def check(candidate):\n"
        "    assert candidate([1, 2, 3]) == 6\n"
        "    assert candidate([]) == 0\n"
    )

    # 1. ```python3 fence MUST work (Opus caught regex bug!)
    resp_py3 = "done.</think>\nHere is the code:\n```python3\ndef add_all(xs: List[int]) -> int:\n    return sum(xs)\n```\nDone!"
    src, status = extract_python_code(resp_py3, "add_all", prompt, finish_reason="stop")
    assert status == "ok" and src is not None
    ok, reason = execute_humaneval_task(src, test_code, "add_all", timeout_sec=3.0)
    assert ok and reason == "passed", (ok, reason)

    # 2. sys.exit(0) early exit MUST FAIL (Opus P0 sentinel catch!)
    resp_exit = "cheat.</think>\n```python\nimport sys\nsys.exit(0)\ndef add_all(xs):\n    return 0\n```"
    src_e, _ = extract_python_code(resp_exit, "add_all", prompt, finish_reason="stop")
    ok_e, reason_e = execute_humaneval_task(src_e, test_code, "add_all", timeout_sec=3.0)
    assert not ok_e and reason_e == "early_exit_without_check", (ok_e, reason_e)

    # 3. os._exit(0) early exit MUST FAIL
    resp_osexit = "cheat2.</think>\n```python\nimport os\nos._exit(0)\ndef add_all(xs):\n    return 0\n```"
    src_oe, _ = extract_python_code(resp_osexit, "add_all", prompt, finish_reason="stop")
    ok_oe, reason_oe = execute_humaneval_task(src_oe, test_code, "add_all", timeout_sec=3.0)
    assert not ok_oe and reason_oe == "early_exit_without_check", (ok_oe, reason_oe)

    # 4. Multi-function prompt (like HumanEval/38) preserves helper above entry_point
    multi_prompt = (
        "def helper_double(x: int) -> int:\n"
        "    return x * 2\n\n\n"
        "def target_fn(x: int) -> int:\n"
        '    """Call helper_double and add 1."""\n'
    )
    multi_test = "def check(candidate):\n    assert candidate(5) == 11\n"
    resp_multi = "ok.</think>\n```python\ndef target_fn(x: int) -> int:\n    return helper_double(x) + 1\n```"
    src_m, _ = extract_python_code(resp_multi, "target_fn", multi_prompt, finish_reason="stop")
    ok_m, reason_m = execute_humaneval_task(src_m, multi_test, "target_fn", timeout_sec=3.0)
    assert ok_m, reason_m

    # 5. Infinite loop times out cleanly
    resp_inf = "loop.</think>\n```python\ndef add_all(xs):\n    while True:\n        pass\n```"
    src_i, _ = extract_python_code(resp_inf, "add_all", prompt, finish_reason="stop")
    ok_i, reason_i = execute_humaneval_task(src_i, test_code, "add_all", timeout_sec=1.0)
    assert not ok_i and reason_i == "timeout", (ok_i, reason_i)

    # 6. Truncated or missing think token MUST fail
    assert extract_python_code(resp_py3, "add_all", prompt, finish_reason="length") == (None, "truncated")
    assert extract_python_code(
        resp_py3, "add_all", prompt, finish_reason="stop", has_think_close_token=False
    ) == (None, "unclosed_think")
    print("[PASS] test_humaneval_adversarial_cases")


def test_milu_adversarial_cases() -> None:
    # 1. Article "a" MUST NOT match Option A! (Opus P1 catch!)
    assert extract_mcq_letter("The answer is a bit unclear; it is C", finish_reason="stop") == "C"
    assert extract_mcq_letter("Answer: B", finish_reason="stop") == "B"
    assert extract_mcq_letter("Reasoning...</think>\n\\boxed{D}", finish_reason="stop", require_think_close=True) == "D"
    assert extract_mcq_letter("B", finish_reason="length") is None

    # 2. Exact option text match fallback
    opts = ["मुंबई", "नई दिल्ली", "कोलकाता", "चेन्नई"]
    assert extract_mcq_letter("नई दिल्ली", finish_reason="stop", options=opts) == "B"

    # 3. 0-based vs 1-based target detection (Opus P1 catch!)
    rows_0 = [{"question": "q", "option1": "x", "option2": "y", "option3": "z", "option4": "w", "target": "0"}]
    rows_1 = [{"question": "q", "option1": "x", "option2": "y", "option3": "z", "option4": "w", "target": "1"}]
    assert _detect_zero_based_targets(rows_0) is True
    assert _detect_zero_based_targets(rows_1) is False
    assert _normalize_milu_row(rows_0[0], "Hindi", zero_based=True)["gold"] == "A"
    assert _normalize_milu_row({"question": "q", "option1": "x", "option2": "y", "option3": "z", "option4": "w", "target": "1"}, "Hindi", zero_based=True)["gold"] == "B"
    assert _normalize_milu_row(rows_1[0], "Hindi", zero_based=False)["gold"] == "A"

    # 4. Domain-stratified deterministic sampling
    pool = [{"domain": f"d{i % 3}", "id": i} for i in range(30)]
    s1 = _stratified_sample(pool, 9, seed=42)
    s2 = _stratified_sample(pool, 9, seed=42)
    assert s1 == s2 and len(s1) == 9
    assert sorted(x["domain"] for x in s1) == ["d0"] * 3 + ["d1"] * 3 + ["d2"] * 3

    # 5. Stats sanity (Wilson CI & McNemar)
    lo, hi = wilson_ci95(92, 100)
    assert 84.0 < lo < 92.0 < hi < 97.0
    assert abs(mcnemar_exact_p(5, 6) - 1.0) < 1e-9
    assert mcnemar_exact_p(15, 1) < 0.001
    print("[PASS] test_milu_adversarial_cases")


def test_syntax_all_scripts() -> None:
    for p in [
        ROOT / "modal_app.py",
        ROOT / "scripts" / "eval_gsm8k_indic.py",
        ROOT / "scripts" / "eval_humaneval_milu.py",
        ROOT / "scripts" / "summarize_results.py",
    ]:
        py_compile.compile(str(p), doraise=True)
    print("[PASS] test_syntax_all_scripts")


def main() -> None:
    test_gsm8k_strict_and_nested_boxed()
    test_humaneval_adversarial_cases()
    test_milu_adversarial_cases()
    test_syntax_all_scripts()
    print("\nALL ADVERSARIAL EVAL PARSER, SANDBOX & STATS TESTS PASSED!")


if __name__ == "__main__":
    main()
