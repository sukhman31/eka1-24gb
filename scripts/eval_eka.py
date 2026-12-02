#!/usr/bin/env python3
"""Benchmark quality (English + Indic + Code + Math) and systems stats (VRAM, TTFT, tok/s) for EKA-1 on vLLM."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any

# Includes Soket's 6 official parity prompts (from test_hotpatch.py) + Indic, Hinglish, Math, Code.
EVAL_PROMPTS: list[dict[str, str]] = [
    # Official Soket parity prompts
    {"id": "soket_en_cap", "lang": "en", "prompt": "The capital of France is"},
    {"id": "soket_hi_cap", "lang": "hi", "prompt": "भारत की राजधानी"},
    {"id": "soket_code_fib", "lang": "code", "prompt": "def fibonacci(n):"},
    {"id": "soket_en_sky", "lang": "en", "prompt": "Explain why the sky is blue in two sentences."},
    {"id": "soket_kn_trans", "lang": "kn", "prompt": "Translate to Kannada: Good morning, how are you?"},
    {"id": "soket_math_mul", "lang": "math", "prompt": "12 * 17 ="},
    # Extended Indic + Hinglish + Voice-Agent + Reasoning checks
    {
        "id": "indic_ta_explain",
        "lang": "ta",
        "prompt": "கணினி நிரலாக்கத்தில் (programming) recursion என்றால் என்ன? இரண்டு வாக்கியங்களில் விளக்கவும்.",
    },
    {
        "id": "indic_te_explain",
        "lang": "te",
        "prompt": "భారతదేశంలో అంతరిక్ష పరిశోధన (ISRO) గురించి రెండు వాక్యాల్లో చెప్పండి.",
    },
    {
        "id": "indic_bn_math",
        "lang": "bn",
        "prompt": "একটি দোকানে ১৫টি আমের দাম ৩০০ টাকা হলে, ৭টি আমের দাম কত হবে? ধাপে ধাপে উত্তর দাও।",
    },
    {
        "id": "hinglish_voice",
        "lang": "hinglish",
        "prompt": "Customer: Bhai mera UPI payment fail ho gaya par account se 2500 rupaye kat gaye, kya karun?\nSupport Agent:",
    },
    {
        "id": "math_gsm_style",
        "lang": "math",
        "prompt": "A train travels at 72 km/h for 2.5 hours, stops for 30 minutes, then travels at 90 km/h for 1.5 hours. What is the total distance covered? Show steps and give the final number.",
    },
    {
        "id": "code_algo",
        "lang": "code",
        "prompt": "Write a concise Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping intervals.",
    },
]

# Held-out passages for prompt-logprob perplexity (English, Hindi, Tamil, Hinglish, Python).
PPL_PASSAGES: list[dict[str, str]] = [
    {
        "id": "en_tech",
        "lang": "en",
        "text": (
            "Hybrid state-space language models combine linear-time recurrent Mamba-2 blocks with "
            "sparse mixture-of-experts feed-forward layers and a small number of multi-head latent "
            "attention layers. Because the recurrent state size remains constant with sequence length "
            "and MLA compresses keys and values into a low-rank latent vector, memory consumption "
            "stays dramatically lower than standard transformers at 64,000 tokens."
        ),
    },
    {
        "id": "hi_prose",
        "lang": "hi",
        "text": (
            "भारत एक विशाल और विविधताओं से भरा देश है, जहाँ अनेक भाषाएँ, संस्कृतियाँ और परंपराएँ "
            "एक साथ फलती-फूलती हैं। विज्ञान और प्रौद्योगिकी के क्षेत्र में भारत ने अंतरिक्ष अनुसंधान, "
            "डिजिटल भुगतान और कृत्रिम बुद्धिमत्ता में उल्लेखनीय प्रगति की है।"
        ),
    },
    {
        "id": "hinglish_dialog",
        "lang": "hinglish",
        "text": (
            "Namaste! Aapka SBI credit card statement generate ho chuka hai. Agar aapko EMI convert "
            "karwani hai ya koi unauthorized transaction report karna hai, toh please apna registered "
            "mobile number confirm kijiye taaki main turant aapki madad kar sakoon."
        ),
    },
    {
        "id": "python_code",
        "lang": "code",
        "text": (
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
    },
]


def run_eval(
    model_path: str,
    out_path: pathlib.Path,
    *,
    max_model_len: int = 8192,
    max_tokens: int = 128,
    gpu_memory_utilization: float = 0.90,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    context_sweep: list[int] | None = None,
    enforce_eager: bool = False,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    llm_kwargs: dict[str, Any] = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
    )
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t_load0
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    peak_load_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # 1. Greedy generation quality & parity check
    sp_gen = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=1)
    prompts = [p["prompt"] for p in EVAL_PROMPTS]
    t_gen0 = time.perf_counter()
    outputs = llm.generate(prompts, sp_gen)
    gen_sec = time.perf_counter() - t_gen0

    gen_results = []
    total_gen_tokens = 0
    for meta, out in zip(EVAL_PROMPTS, outputs):
        comp = out.outputs[0]
        n_tok = len(comp.token_ids)
        total_gen_tokens += n_tok
        lps = [next(iter(d.values())).logprob if d else None for d in (comp.logprobs or [])]
        gen_results.append(
            {
                "id": meta["id"],
                "lang": meta["lang"],
                "prompt": meta["prompt"],
                "text": comp.text,
                "token_ids": list(comp.token_ids),
                "mean_logprob": (
                    sum(x for x in lps if x is not None) / max(sum(x is not None for x in lps), 1)
                ),
            }
        )

    # 2. Prompt-logprob perplexity across English / Indic / Hinglish / Code
    sp_ppl = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    ppl_outs = llm.generate([p["text"] for p in PPL_PASSAGES], sp_ppl)
    ppl_results = []
    all_nll = 0.0
    all_cnt = 0
    for meta, out in zip(PPL_PASSAGES, ppl_outs):
        nlls = []
        for tok_id, lp_dict in zip(out.prompt_token_ids[1:], (out.prompt_logprobs or [])[1:]):
            if lp_dict and tok_id in lp_dict:
                nlls.append(-float(lp_dict[tok_id].logprob))
        mean_nll = sum(nlls) / max(len(nlls), 1)
        ppl = math.exp(min(mean_nll, 20.0))
        all_nll += sum(nlls)
        all_cnt += len(nlls)
        ppl_results.append(
            {
                "id": meta["id"],
                "lang": meta["lang"],
                "tokens": len(nlls),
                "ppl": round(ppl, 4),
            }
        )
    overall_ppl = math.exp(min(all_nll / max(all_cnt, 1), 20.0))

    # 3. Context-length latency & throughput sweep (1K -> max_model_len)
    sweep_results = []
    if context_sweep:
        tokenizer = llm.get_tokenizer()
        base_chunk = (
            "Agent: Namaste, welcome to TensorStudio banking support. "
            "Customer: Mera transaction ID 849201 pending dikha raha hai 20 minute se. "
        )
        chunk_ids = tokenizer.encode(base_chunk, add_special_tokens=False)
        for idx, ctx_len in enumerate(context_sweep):
            if ctx_len + 66 > max_model_len:
                continue
            reps = (ctx_len // len(chunk_ids)) + 1
            # Unique 1-token salt per ctx_len prevents cross-sweep prefix cache sharing
            prompt_ids = [1000 + idx] + (chunk_ids * reps)[: ctx_len - 1]

            # 1) Cold TTFT (uncached prefill + 1 token)
            t0 = time.perf_counter()
            llm.generate(
                [{"prompt_token_ids": prompt_ids}],
                SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
                use_tqdm=False,
            )
            cold_ttft_ms = (time.perf_counter() - t0) * 1000.0

            # 2) Warm TTFT (prefix-cached prefill + 1 token)
            t1 = time.perf_counter()
            llm.generate(
                [{"prompt_token_ids": prompt_ids}],
                SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
                use_tqdm=False,
            )
            warm_ttft_ms = (time.perf_counter() - t1) * 1000.0

            # 3) Decode throughput (prefix-cached + 65 tokens -> exact 64 decode steps)
            decode_n = 65
            t2 = time.perf_counter()
            llm.generate(
                [{"prompt_token_ids": prompt_ids}],
                SamplingParams(temperature=0.0, max_tokens=decode_n, ignore_eos=True),
                use_tqdm=False,
            )
            total_65_ms = (time.perf_counter() - t2) * 1000.0
            decode_ms = max(total_65_ms - warm_ttft_ms, 1.0)
            decode_tok_s = (decode_n - 1) / (decode_ms / 1000.0)
            itl_ms = decode_ms / max(decode_n - 1, 1)
            sweep_results.append(
                {
                    "context_tokens": ctx_len,
                    "ttft_ms": round(cold_ttft_ms, 1),
                    "warm_ttft_ms": round(warm_ttft_ms, 1),
                    "itl_ms": round(itl_ms, 2),
                    "decode_tok_s": round(decode_tok_s, 2),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                }
            )

    report = {
        "model": model_path,
        "gpu": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "load_sec": round(load_sec, 2),
        "peak_load_vram_gb": round(peak_load_gb, 2),
        "max_model_len": max_model_len,
        "batch_gen_tok_s": round(total_gen_tokens / max(gen_sec, 1e-6), 2),
        "overall_ppl": round(overall_ppl, 4),
        "ppl_by_passage": ppl_results,
        "context_sweep": sweep_results,
        "generations": gen_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def compare_reports(ref_path: pathlib.Path, cand_path: pathlib.Path) -> None:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    print(f"\n=== COMPARISON: {ref['model']} ({ref['gpu']}) vs {cand['model']} ({cand['gpu']}) ===")
    print(f"  Overall PPL : {ref['overall_ppl']:.4f} -> {cand['overall_ppl']:.4f} "
          f"(delta={cand['overall_ppl'] - ref['overall_ppl']:+.4f})")
    for rp, cp in zip(ref["ppl_by_passage"], cand["ppl_by_passage"]):
        print(f"    [{rp['lang']:<8}] {rp['id']:<16}: {rp['ppl']:.4f} -> {cp['ppl']:.4f} "
              f"({cp['ppl'] - rp['ppl']:+.4f})")

    print("\n  Greedy prefix match:")
    for rg, cg in zip(ref["generations"], cand["generations"]):
        ta, tb = rg["token_ids"], cg["token_ids"]
        match_n = next((i for i, (a, b) in enumerate(zip(ta, tb)) if a != b), min(len(ta), len(tb)))
        print(f"    [{rg['lang']:<8}] {rg['id']:<16}: {match_n}/{min(len(ta), len(tb))} tokens exact")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", type=pathlib.Path, required=True)
    r.add_argument("--max-model-len", type=int, default=8192)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--gpu-mem-util", type=float, default=0.90)
    r.add_argument("--max-num-batched-tokens", type=int, default=None)
    r.add_argument("--max-num-seqs", type=int, default=None)
    r.add_argument("--sweep", default="1024,4096,16384,32768")
    r.add_argument("--eager", action="store_true")

    c = sub.add_parser("compare")
    c.add_argument("ref", type=pathlib.Path)
    c.add_argument("cand", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "run":
        sweep = [int(x) for x in args.sweep.split(",") if x.strip()]
        rep = run_eval(
            args.model,
            args.out,
            max_model_len=args.max_model_len,
            max_tokens=args.max_tokens,
            gpu_memory_utilization=args.gpu_mem_util,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            context_sweep=sweep,
            enforce_eager=args.eager,
        )
        print(f"\nSaved report to {args.out}")
        print(f"Overall PPL: {rep['overall_ppl']} | Load: {rep['load_sec']}s")
        for row in rep["context_sweep"]:
            print(f"  ctx={row['context_tokens']:>5} | cold_TTFT={row['ttft_ms']:>7.1f}ms | "
                  f"warm_TTFT={row.get('warm_ttft_ms', 0):>6.1f}ms | "
                  f"ITL={row['itl_ms']:>6.2f}ms | decode={row['decode_tok_s']:>6.2f} tok/s")
    else:
        compare_reports(args.ref, args.cand)


if __name__ == "__main__":
    main()
