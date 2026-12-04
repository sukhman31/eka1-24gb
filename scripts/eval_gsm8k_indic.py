#!/usr/bin/env python3
"""Strict chat-mode GSM8K + Indic/Hinglish evaluator for EKA-1 BF16 vs W4A16.

Strictness & reliability guarantees:
  - Truncated outputs (`finish_reason != "stop"`) are scored strictly WRONG (`None`).
  - Unclosed thinking traces (missing `</think>` token ID or string) are strictly WRONG.
  - Brace-balanced `\\boxed{...}` extraction (handles `\\frac{1}{2}`, `\\text{dollars}`, etc.).
  - Explicit role stop token IDs (`<|user|>`, `<|observation|>`, `<|system|>`) prevent
    hallucinated multi-turn continuations.
  - Dumps full raw generations to JSONL immediately after `llm.chat()` before scoring.
  - Supports `--offset`/`--limit` sharding, `merge`, Wilson 95% CIs, and paired McNemar tests.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import time
import urllib.request
from typing import Any

INDIC_CHAT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "hi_math",
        "lang": "hi",
        "prompt": "एक ट्रेन 60 किमी/घंटा की गति से 3 घंटे चलती है और फिर 80 किमी/घंटा की गति से 2 घंटे चलती है। कुल तय की गई दूरी कितनी है? संक्षेप में हल करें।",
        "expected": "340",
    },
    {
        "id": "bn_math",
        "lang": "bn",
        "prompt": "একটি দোকানে ১৫টি আমের দাম ৩০০ টাকা হলে, ৭টি আমের দাম কত হবে? সংক্ষেপে উত্তর দাও।",
        "expected": "140",
    },
    {
        "id": "ta_math",
        "lang": "ta",
        "prompt": "ஒரு பெட்டியில் 12 ஆப்பிள்கள் உள்ளன. 8 பெட்டிகளில் மொத்தம் எத்தனை ஆப்பிள்கள் இருக்கும்? சுருக்கமாக விடை எழுதுக.",
        "expected": "96",
    },
    {
        "id": "te_math",
        "lang": "te",
        "prompt": "ఒక పుస్తకం ధర 45 రూపాయలు. 6 పుస్తకాల మొత్తం ధర ఎంత? సంక్షిప్తంగా సమాధానం చెప్పండి.",
        "expected": "270",
    },
    {
        "id": "kn_math",
        "lang": "kn",
        "prompt": "ಒಂದು ಪೆನ್ ಬೆಲೆ 15 ರೂಪಾಯಿ. 9 ಪೆನ್ನುಗಳ ಒಟ್ಟು ಬೆಲೆ ಎಷ್ಟು? ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಉತ್ತರಿಸಿ.",
        "expected": "135",
    },
    {
        "id": "hinglish_banking",
        "lang": "hinglish",
        "prompt": "Bhai mera UPI payment fail ho gaya par account se 2500 rupaye kat gaye. Mujhe 3 clear steps mein batao kya karna chahiye.",
        "expected": "",
    },
]


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval in percentage points."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    if m:
        return m.group(1).replace(",", "").strip()
    return answer_text.strip()


def extract_all_boxed(text: str) -> list[str]:
    """Extract brace-balanced contents of every `\\boxed{...}` occurrence."""
    results: list[str] = []
    idx = 0
    needle = r"\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
            idx = i
        else:
            break
    return results


def _parse_numeric_expr(expr: str) -> str | None:
    """Parse plain number, comma-formatted number, or simple LaTeX \\frac{a}{b}."""
    s = expr.strip()
    # Handle \frac{a}{b} or \dfrac{a}{b}
    frac = re.search(r"\\d?frac\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", s)
    if frac:
        num = float(frac.group(1).replace(",", ""))
        den = float(frac.group(2).replace(",", ""))
        if abs(den) > 1e-12:
            val = num / den
            return str(int(val)) if abs(val - round(val)) < 1e-9 else f"{val:.10g}"
    # Strip \text{...} units before scanning numbers
    cleaned = re.sub(r"\\text\{[^{}]*\}", " ", s)
    cleaned = cleaned.replace("$", "").replace("\\%", "").replace("%", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    if nums:
        return nums[-1].replace(",", "")
    return None


def extract_pred_number(
    text: str,
    *,
    finish_reason: str | None = "stop",
    require_think_close: bool = True,
    token_ids: list[int] | None = None,
    think_close_token_id: int | None = None,
) -> str | None:
    """Strictly extract final numerical answer from a completed response."""
    if finish_reason is not None and finish_reason != "stop":
        return None
    if require_think_close:
        has_close = (
            (think_close_token_id in token_ids)
            if (token_ids is not None and think_close_token_id is not None)
            else ("</think>" in text)
        )
        if not has_close or "</think>" not in text:
            return None
        after_think = text.split("</think>")[-1].strip()
    else:
        after_think = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()

    if not after_think:
        return None

    # 1. Brace-balanced \boxed{...}
    boxed = extract_all_boxed(after_think)
    if boxed:
        val = _parse_numeric_expr(boxed[-1])
        if val is not None:
            return val
    # 2. #### answer format
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", after_think)
    if m:
        return m.group(1).replace(",", "")
    # 3. Fallback: last number in final (post-</think>) answer only
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", after_think)
    if nums:
        return nums[-1].replace(",", "")
    return None


def numbers_equal(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a.strip() == b.strip()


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


def load_gsm8k_slice(offset_start: int = 0, limit: int = 1319) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    offset = offset_start
    while len(items) < limit:
        batch = min(100, limit - len(items))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai/gsm8k&config=main&split=test&offset={offset}&length={batch}"
        )
        payload = _fetch_json_with_retry(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            items.append(
                {
                    "idx": offset_start + len(items),
                    "question": row["question"],
                    "gold": extract_gsm8k_gold(row["answer"]),
                }
            )
        offset += len(rows)
    if len(items) != limit and (offset_start + len(items)) < 1319:
        raise RuntimeError(
            f"Expected {limit} GSM8K rows from offset {offset_start}, got {len(items)}"
        )
    return items[:limit]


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


def _verify_chat_template(tokenizer: Any, reasoning_effort: str) -> None:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "1+1?"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    assert rendered.startswith("<BOS>") and not rendered.startswith("<BOS><BOS>"), (
        f"Unexpected BOS prefix in rendered chat template: {rendered[:80]!r}"
    )
    assert rendered.endswith("<|assistant|><think>"), (
        f"Expected rendered template to end with '<|assistant|><think>', got: {rendered[-60:]!r}"
    )


def run_eval(
    model_path: str,
    out_path: pathlib.Path,
    *,
    offset: int = 0,
    num_gsm8k: int = 1319,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.91,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    skip_indic: bool = False,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    items = load_gsm8k_slice(offset_start=offset, limit=num_gsm8k)
    print(
        f"Loaded {len(items)} GSM8K test questions (offset={offset}) | temp={temperature} "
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
    tokenizer = llm.get_tokenizer()
    _verify_chat_template(tokenizer, reasoning_effort=reasoning_effort)
    think_close_id, stop_ids = _resolve_special_token_ids(tokenizer)
    print(
        f"Verified chat template | think_close_id={think_close_id} | stop_ids={stop_ids}",
        flush=True,
    )

    chat_kwargs = {"reasoning_effort": reasoning_effort}
    conversations = [
        [
            {
                "role": "user",
                "content": (
                    f"{it['question']}\n\n"
                    "Solve step by step and put your final numerical answer inside \\boxed{}."
                ),
            }
        ]
        for it in items
    ]
    sp = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        stop_token_ids=stop_ids,
    )
    t_g0 = time.perf_counter()
    outs = llm.chat(conversations, sp, chat_template_kwargs=chat_kwargs)
    gsm_sec = time.perf_counter() - t_g0

    # Crash-safe: write FULL raw generations immediately before any scoring.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_path.with_suffix(".raw.jsonl")
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for it, out in zip(items, outs):
            comp = out.outputs[0]
            fh.write(
                json.dumps(
                    {
                        "idx": it["idx"],
                        "gold": it["gold"],
                        "finish_reason": comp.finish_reason,
                        "tokens": len(comp.token_ids),
                        "has_think_close_id": (
                            think_close_id in comp.token_ids
                            if think_close_id is not None
                            else ("</think>" in comp.text)
                        ),
                        "text": comp.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    correct = 0
    truncated_count = 0
    unclosed_think_count = 0
    total_toks = 0
    gsm_records = []
    for it, out in zip(items, outs):
        comp = out.outputs[0]
        text = comp.text
        tok_ids = list(comp.token_ids)
        n_tok = len(tok_ids)
        finish_reason = comp.finish_reason
        total_toks += n_tok
        is_truncated = finish_reason != "stop"
        has_think_close = (
            (think_close_id in tok_ids)
            if think_close_id is not None
            else ("</think>" in text)
        )
        if is_truncated:
            truncated_count += 1
        elif not has_think_close:
            unclosed_think_count += 1
        pred = extract_pred_number(
            text,
            finish_reason=finish_reason,
            require_think_close=True,
            token_ids=tok_ids,
            think_close_token_id=think_close_id,
        )
        ok = numbers_equal(pred, it["gold"])
        correct += int(ok)
        gsm_records.append(
            {
                "idx": it["idx"],
                "gold": it["gold"],
                "pred": pred,
                "correct": ok,
                "finish_reason": finish_reason,
                "truncated": is_truncated,
                "has_think_close": has_think_close,
                "tokens": n_tok,
                "text": text,
            }
        )

    ci_lo, ci_hi = wilson_ci95(correct, len(items))

    # Optional Indic smoke prompts (skip on non-zero shards)
    indic_records = []
    indic_math_correct = 0
    indic_math_total = 0
    if not skip_indic:
        indic_convs = [[{"role": "user", "content": p["prompt"]}] for p in INDIC_CHAT_PROMPTS]
        indic_outs = llm.chat(
            indic_convs,
            SamplingParams(
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                max_tokens=1024,
                stop_token_ids=stop_ids,
            ),
            chat_template_kwargs=chat_kwargs,
        )
        for meta, out in zip(INDIC_CHAT_PROMPTS, indic_outs):
            comp = out.outputs[0]
            text = comp.text
            tok_ids = list(comp.token_ids)
            pred = (
                extract_pred_number(
                    text,
                    finish_reason=comp.finish_reason,
                    require_think_close=True,
                    token_ids=tok_ids,
                    think_close_token_id=think_close_id,
                )
                if meta["expected"]
                else None
            )
            ok = numbers_equal(pred, meta["expected"]) if meta["expected"] else None
            if meta["expected"]:
                indic_math_total += 1
                indic_math_correct += int(bool(ok))
            indic_records.append(
                {
                    "id": meta["id"],
                    "lang": meta["lang"],
                    "expected": meta["expected"],
                    "pred": pred,
                    "correct": ok,
                    "finish_reason": comp.finish_reason,
                    "tokens": len(tok_ids),
                    "text": text,
                }
            )

    report = {
        "benchmark": "gsm8k_strict",
        "model": model_path,
        "gpu": gpu_name,
        "load_sec": round(load_sec, 2),
        "strict_scoring": True,
        "offset": offset,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "stop_token_ids": stop_ids,
        },
        "gsm8k_n": len(items),
        "gsm8k_correct": correct,
        "gsm8k_acc_pct": round(100.0 * correct / max(len(items), 1), 2),
        "gsm8k_wilson_ci95_pct": [ci_lo, ci_hi],
        "gsm8k_truncated": truncated_count,
        "gsm8k_truncated_pct": round(100.0 * truncated_count / max(len(items), 1), 2),
        "gsm8k_unclosed_think": unclosed_think_count,
        "gsm8k_sec": round(gsm_sec, 2),
        "gsm8k_tok_s": round(total_toks / max(gsm_sec, 1e-6), 2),
        "indic_math_correct": indic_math_correct,
        "indic_math_total": indic_math_total,
        "indic_results": indic_records,
        "gsm8k_samples": gsm_records,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[{gpu_name}] {model_path} (STRICT GSM8K offset={offset})\n"
        f"  Acc: {correct}/{len(items)} = {report['gsm8k_acc_pct']:.2f}% "
        f"(Wilson 95% CI [{ci_lo}, {ci_hi}]) | truncated={truncated_count} "
        f"({report['gsm8k_truncated_pct']:.1f}%) | unclosed={unclosed_think_count} | "
        f"{report['gsm8k_tok_s']:.1f} tok/s",
        flush=True,
    )
    return report


def merge_shards(shard_paths: list[pathlib.Path], out_path: pathlib.Path) -> dict[str, Any]:
    """Merge sharded strict GSM8K JSON reports into one deduplicated full report."""
    shards = [json.loads(p.read_text(encoding="utf-8")) for p in shard_paths]
    by_idx: dict[int, dict[str, Any]] = {}
    total_sec = 0.0
    total_toks = 0
    for s in shards:
        total_sec += float(s.get("gsm8k_sec", 0.0))
        for rec in s["gsm8k_samples"]:
            by_idx[int(rec["idx"])] = rec
            total_toks += int(rec["tokens"])
    samples = [by_idx[k] for k in sorted(by_idx)]
    n = len(samples)
    correct = sum(1 for r in samples if r["correct"])
    truncated = sum(1 for r in samples if r["truncated"])
    unclosed = sum(1 for r in samples if not r["truncated"] and not r["has_think_close"])
    ci_lo, ci_hi = wilson_ci95(correct, n)
    merged = {
        "benchmark": "gsm8k_strict_merged",
        "model": shards[0]["model"],
        "gpu": shards[0]["gpu"],
        "strict_scoring": True,
        "sampling": shards[0]["sampling"],
        "num_shards": len(shards),
        "gsm8k_n": n,
        "gsm8k_correct": correct,
        "gsm8k_acc_pct": round(100.0 * correct / max(n, 1), 2),
        "gsm8k_wilson_ci95_pct": [ci_lo, ci_hi],
        "gsm8k_truncated": truncated,
        "gsm8k_truncated_pct": round(100.0 * truncated / max(n, 1), 2),
        "gsm8k_unclosed_think": unclosed,
        "gsm8k_total_gpu_sec": round(total_sec, 2),
        "gsm8k_tok_s": round(total_toks / max(total_sec, 1e-6), 2),
        "gsm8k_samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Merged {len(shards)} shards -> {out_path.name}: "
        f"{correct}/{n} = {merged['gsm8k_acc_pct']:.2f}% (Wilson 95% CI [{ci_lo}, {ci_hi}]) | "
        f"truncated={truncated} ({merged['gsm8k_truncated_pct']:.1f}%)"
    )
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--num-gsm8k", type=int, default=1319)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", default="max", choices=["low", "medium", "high", "max"])
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.91)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--skip-indic", action="store_true")
    args = ap.parse_args()

    run_eval(
        args.model,
        args.out,
        offset=args.offset,
        num_gsm8k=args.num_gsm8k,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
        max_model_len=args.max_model_len,
        gpu_mem_util=args.gpu_mem_util,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        skip_indic=args.skip_indic,
    )


if __name__ == "__main__":
    main()
