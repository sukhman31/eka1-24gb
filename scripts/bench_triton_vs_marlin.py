#!/usr/bin/env python3
"""Warmed-up, NVML-logged Triton vs. Marlin W4A16 systems benchmark on a single 24 GB GPU.

Eliminates first-call JIT artifacts and vLLM V1 separate-process VRAM zeros:
  - Runs each checkpoint in an isolated subprocess on the exact same GPU host.
  - Logs `nvidia-smi` GPU name, driver, power limit, post-load VRAM, and peak VRAM.
  - Performs 1 full warmup pass, then 3 timed repeats (reports all 3 runs + median) for:
      1) 12-prompt batch generation (`max_tokens=128`)
      2) Long-context single-stream decode (`1024`, `16384`, `61440` prompt tokens)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

# Same 12 diverse English/Indic/Hinglish/Code/Math prompts used in eval_eka.py
BATCH_12_PROMPTS = [
    "The capital of India is",
    "भारत की राजधानी",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Question: Why is the sky blue?\nAnswer:",
    "Translate to Kannada: Good morning, how are you today?",
    "Solve step by step: What is 17 * 24 + 13?",
    "தமிழில் குவாண்டம் கணினி என்றால் என்ன என்பதை சுருக்கமாக விளக்கவும்:",
    "తెలుగులో కృత్రిమ మేధస్సు గురించి రెండు వాక్యాలు రాయండి:",
    "একটি ট্রেন ৬০ কিমি/ঘণ্টা বেগে ৩ ঘণ্টা চললে কত দূরত্ব অতিক্রম করবে?",
    "User: Bhai kal subah 7 baje Mumbai flight hai, cab book karna bhool gaya.\nAssistant:",
    "A store sells apples for $2 each and oranges for $3 each. If Priya buys 4 apples and 5 oranges, how much does she pay in total? Let's think step by step.",
    "Write a concise Python function to check if a binary tree is height-balanced in O(n) time.\n```python\n",
]


def query_nvidia_smi() -> dict[str, Any]:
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


class PeakVramMonitor:
    """Background NVML poller capturing true GPU-wide peak VRAM across EngineCore child procs."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval = interval_sec
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                info = query_nvidia_smi()
                if info["vram_used_mib"] > self.peak_mib:
                    self.peak_mib = info["vram_used_mib"]
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakVramMonitor":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def bench_single_model(
    model_path: str,
    label: str,
    out_path: pathlib.Path,
    *,
    repeats: int = 3,
    max_model_len: int = 65536,
    sweep_contexts: list[int] | None = None,
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    contexts = sweep_contexts or [1024, 16384, 61440]
    nvml_before = query_nvidia_smi()

    with PeakVramMonitor() as mon:
        t0 = time.perf_counter()
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=max_model_len,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.91,
            max_num_batched_tokens=1024,
            max_num_seqs=16,
        )
        load_sec = time.perf_counter() - t0
        nvml_after_load = query_nvidia_smi()
        gpu_torch_name = torch.cuda.get_device_name(0)
        tok = llm.get_tokenizer()

        # 1. Full warmup pass (eliminates Triton/Marlin first-call JIT / autotune)
        sp_batch = SamplingParams(temperature=0.0, max_tokens=128)
        _ = llm.generate(BATCH_12_PROMPTS, sp_batch)

        # 2. Timed 3x repeats of 12-prompt batch generation
        batch_runs = []
        for r in range(repeats):
            t_b0 = time.perf_counter()
            outs = llm.generate(BATCH_12_PROMPTS, sp_batch)
            dt = time.perf_counter() - t_b0
            gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            prompt_toks = sum(len(o.prompt_token_ids) for o in outs)
            batch_runs.append(
                {
                    "repeat": r + 1,
                    "elapsed_sec": round(dt, 3),
                    "gen_toks": gen_toks,
                    "prompt_toks": prompt_toks,
                    "gen_tok_s": round(gen_toks / max(dt, 1e-6), 2),
                }
            )
        batch_median_tok_s = round(statistics.median(x["gen_tok_s"] for x in batch_runs), 2)

        # 3. Long-context single-stream decode (3x repeats per context; ignore_eos=True for exact 65-token ITL)
        filler_ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 7000, add_special_tokens=False)
        max_ctx = max(contexts)
        assert len(filler_ids) >= max_ctx - 2, (
            f"Filler has only {len(filler_ids)} tokens, need at least {max_ctx - 2}"
        )
        sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        sp_65 = SamplingParams(temperature=0.0, max_tokens=65, ignore_eos=True)

        sweep_summary = []
        salt_base = 1000
        for ctx in contexts:
            ctx_runs = []
            for r in range(repeats):
                salt_id = salt_base + ctx % 997 + r * 31
                prompt_ids = [1, salt_id] + filler_ids[: ctx - 2]
                assert len(prompt_ids) == ctx, f"Prompt length {len(prompt_ids)} != requested {ctx}"
                inp = [{"prompt_token_ids": prompt_ids}]

                # Cold prefill (1 token)
                tc0 = time.perf_counter()
                llm.generate(inp, sp_1)
                cold_ttft_ms = (time.perf_counter() - tc0) * 1000.0

                # Warm prefix-cached TTFT (1 token)
                tw0 = time.perf_counter()
                llm.generate(inp, sp_1)
                warm_ttft_ms = (time.perf_counter() - tw0) * 1000.0

                # 65-token decode from warm prefix
                td0 = time.perf_counter()
                out65 = llm.generate(inp, sp_65)
                total_65_ms = (time.perf_counter() - td0) * 1000.0
                n_gen = len(out65[0].outputs[0].token_ids)
                assert n_gen == 65, f"Expected 65 generated tokens with ignore_eos=True, got {n_gen}"
                decode_ms = max(total_65_ms - warm_ttft_ms, 1.0)
                itl_ms = decode_ms / max(n_gen - 1, 1)
                decode_tok_s = 1000.0 / itl_ms
                ctx_runs.append(
                    {
                        "repeat": r + 1,
                        "actual_prompt_tokens": len(prompt_ids),
                        "n_gen": n_gen,
                        "cold_ttft_ms": round(cold_ttft_ms, 1),
                        "warm_ttft_ms": round(warm_ttft_ms, 1),
                        "itl_ms": round(itl_ms, 2),
                        "decode_tok_s": round(decode_tok_s, 2),
                    }
                )
            sweep_summary.append(
                {
                    "context_tokens": ctx,
                    "median_cold_ttft_ms": round(statistics.median(x["cold_ttft_ms"] for x in ctx_runs), 1),
                    "median_warm_ttft_ms": round(statistics.median(x["warm_ttft_ms"] for x in ctx_runs), 1),
                    "median_itl_ms": round(statistics.median(x["itl_ms"] for x in ctx_runs), 2),
                    "median_decode_tok_s": round(statistics.median(x["decode_tok_s"] for x in ctx_runs), 2),
                    "runs": ctx_runs,
                }
            )

    peak_vram_gib = round(mon.peak_mib / 1024.0, 2)
    report = {
        "label": label,
        "model": model_path,
        "torch_gpu_name": gpu_torch_name,
        "nvml_before_load": nvml_before,
        "nvml_after_load": nvml_after_load,
        "nvml_peak_vram_gib": peak_vram_gib,
        "max_model_len": max_model_len,
        "load_sec": round(load_sec, 2),
        "warmed_up": True,
        "repeats": repeats,
        "batch_12_median_tok_s": batch_median_tok_s,
        "batch_12_runs": batch_runs,
        "context_sweep": sweep_summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[{label} | {nvml_after_load['nvidia_smi_name']}] "
        f"post_load_vram={nvml_after_load['vram_used_gib']} GiB | "
        f"peak_vram={peak_vram_gib} GiB | "
        f"batch12_median={batch_median_tok_s} tok/s | "
        f"decode_medians={[ (x['context_tokens'], x['median_decode_tok_s']) for x in sweep_summary ]}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--contexts", default="1024,16384,61440")
    args = ap.parse_args()
    ctxs = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    bench_single_model(
        args.model,
        args.label,
        args.out,
        repeats=args.repeats,
        max_model_len=args.max_model_len,
        sweep_contexts=ctxs,
    )


if __name__ == "__main__":
    main()
