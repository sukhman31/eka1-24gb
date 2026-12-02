#!/usr/bin/env python3
"""Chat-mode GSM8K (100 questions) + Indic/Hinglish/Code evaluation for EKA-1 BF16 vs W4A16."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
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


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    if m:
        return m.group(1).replace(",", "").strip()
    return answer_text.strip()


def extract_pred_number(text: str) -> str | None:
    # Strip any <think>...</think> block if closed; otherwise check whole text
    after_think = text.split("</think>")[-1] if "</think>" in text else text
    # 1. Check \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", after_think)
    if boxed:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", boxed[-1])
        if nums:
            return nums[-1].replace(",", "")
    # 2. Check #### answer format
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", after_think)
    if m:
        return m.group(1).replace(",", "")
    # 3. Fallback: last number in final answer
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


def load_gsm8k_subset(num_samples: int) -> list[dict[str, str]]:
    import urllib.request

    items: list[dict[str, str]] = []
    offset = 0
    while len(items) < num_samples:
        batch = min(100, num_samples - len(items))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai/gsm8k&config=main&split=test&offset={offset}&length={batch}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "eka1-lab-eval/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            items.append(
                {
                    "idx": len(items),
                    "question": row["question"],
                    "gold": extract_gsm8k_gold(row["answer"]),
                }
            )
        offset += len(rows)
    return items[:num_samples]


def run_eval(
    model_path: str,
    out_path: pathlib.Path,
    *,
    num_gsm8k: int = 100,
    max_tokens: int = 1024,
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.91,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    items = load_gsm8k_subset(num_gsm8k)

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

    # 1. GSM8K chat eval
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
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t_g0 = time.perf_counter()
    outs = llm.chat(conversations, sp)
    gsm_sec = time.perf_counter() - t_g0

    correct = 0
    total_toks = 0
    gsm_records = []
    for it, out in zip(items, outs):
        text = out.outputs[0].text
        n_tok = len(out.outputs[0].token_ids)
        total_toks += n_tok
        pred = extract_pred_number(text)
        ok = numbers_equal(pred, it["gold"])
        correct += int(ok)
        gsm_records.append(
            {
                "idx": it["idx"],
                "gold": it["gold"],
                "pred": pred,
                "correct": ok,
                "tokens": n_tok,
                "tail": text[-240:],
            }
        )

    # 2. Indic + Hinglish chat eval
    indic_convs = [[{"role": "user", "content": p["prompt"]}] for p in INDIC_CHAT_PROMPTS]
    indic_outs = llm.chat(indic_convs, SamplingParams(temperature=0.0, max_tokens=512))
    indic_records = []
    indic_math_correct = 0
    indic_math_total = 0
    for meta, out in zip(INDIC_CHAT_PROMPTS, indic_outs):
        text = out.outputs[0].text
        pred = extract_pred_number(text) if meta["expected"] else None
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
                "tokens": len(out.outputs[0].token_ids),
                "text": text,
            }
        )

    report = {
        "model": model_path,
        "gpu": gpu_name,
        "load_sec": round(load_sec, 2),
        "gsm8k_n": len(items),
        "gsm8k_correct": correct,
        "gsm8k_acc_pct": round(100.0 * correct / max(len(items), 1), 2),
        "gsm8k_sec": round(gsm_sec, 2),
        "gsm8k_tok_s": round(total_toks / max(gsm_sec, 1e-6), 2),
        "indic_math_correct": indic_math_correct,
        "indic_math_total": indic_math_total,
        "indic_results": indic_records,
        "gsm8k_samples": gsm_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[{gpu_name}] {model_path}\n"
        f"  GSM8K ({len(items)}): {correct}/{len(items)} = {report['gsm8k_acc_pct']:.2f}% "
        f"({report['gsm8k_tok_s']:.1f} tok/s)\n"
        f"  Indic Math (hi/bn/ta/te/kn): {indic_math_correct}/{indic_math_total}"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--num-gsm8k", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.91)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    args = ap.parse_args()

    run_eval(
        args.model,
        args.out,
        num_gsm8k=args.num_gsm8k,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        gpu_mem_util=args.gpu_mem_util,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
    )


if __name__ == "__main__":
    main()
