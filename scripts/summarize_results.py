#!/usr/bin/env python3
"""Summarize all local EKA-1 benchmark JSON reports in eval_results/."""
from __future__ import annotations

import json
import pathlib

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "eval_results"


def summarize_eval(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {path.name} ({d.get('gpu')}) ===")
    print(f"  Model         : {d.get('model')}")
    print(f"  Overall PPL   : {d.get('overall_ppl')}")
    print(f"  Batch (12p)   : {d.get('batch_gen_tok_s')} tok/s")
    for p in d.get("ppl_by_passage", []):
        print(f"    [{p['lang']:8s}] {p['id']:16s}: {p['ppl']:.4f}")
    for row in d.get("context_sweep", []):
        print(
            f"  ctx={row['context_tokens']:5d}: "
            f"cold={row.get('ttft_ms')}ms | "
            f"warm={row.get('warm_ttft_ms')}ms | "
            f"ITL={row.get('itl_ms')}ms | "
            f"decode={row.get('decode_tok_s')} tok/s"
        )
    print()


def summarize_gsm8k(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    samples = d.get("gsm8k_samples", [])
    if d.get("strict_scoring"):
        hit_cap = [s for s in samples if s.get("truncated")]
        finished = [s for s in samples if not s.get("truncated")]
    else:
        max_tok = max((s["tokens"] for s in samples), default=0)
        cap_thresh = 4090 if max_tok > 2000 else 1020
        hit_cap = [s for s in samples if s["tokens"] >= cap_thresh]
        finished = [s for s in samples if s["tokens"] < cap_thresh]
    fin_ok = sum(1 for s in finished if s["correct"])
    cap_ok = sum(1 for s in hit_cap if s["correct"])
    avg_toks = sum(s["tokens"] for s in samples) / max(1, len(samples))
    med_toks = sorted(s["tokens"] for s in samples)[len(samples) // 2] if samples else 0
    sec = d.get("gsm8k_total_gpu_sec", d.get("gsm8k_sec"))
    print(f"=== {path.name} ({d.get('gpu')}) ===")
    indic_str = (
        f" | Indic Math: {d['indic_math_correct']}/{d['indic_math_total']}"
        if "indic_math_correct" in d
        else ""
    )
    print(
        f"  Raw Acc    : {d['gsm8k_correct']}/{d['gsm8k_n']} ({d['gsm8k_acc_pct']:.2f}%){indic_str}"
    )
    print(
        f"  Finished   : {fin_ok}/{len(finished)} ({100 * fin_ok / max(1, len(finished)):.2f}%) | "
        f"Truncated: {len(hit_cap)} ({100 * len(hit_cap) / max(1, len(samples)):.2f}%, {cap_ok} ok)"
    )
    print(
        f"  Speed      : {d.get('gsm8k_tok_s')} tok/s ({sec}s) | "
        f"Avg toks: {avg_toks:.1f} | Median: {med_toks}"
    )
    print()


def summarize_humaneval(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {path.name} ({d.get('gpu')}) ===")
    print(
        f"  pass@1     : {d['total_passed']}/{d['total_samples']} ({d['pass_at_1_pct']:.2f}%) | "
        f"pass@{d['n_samples_per_task']}: {sum(1 for t in d['tasks'] if t['any_passed'])}/{d['n_tasks']} | "
        f"Truncated: {d['truncated_samples']} ({d['truncated_pct']:.2f}%)"
    )
    print()


def summarize_milu(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {path.name} ({d.get('gpu')}) ===")
    print(
        f"  Micro/Macro: {d['correct']}/{d['n']} ({d['micro_acc_pct']:.2f}%, CI {d['micro_wilson_ci95_pct']}) | "
        f"Real logprobs: {d.get('real_logprob_rows')}/{d['n']}"
    )
    print()


def summarize_systems(path: pathlib.Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {path.name} (batch12 speedup={d.get('batch_12_median_speedup_x')}x) ===")
    for k in ("triton", "marlin"):
        if k not in d:
            continue
        m = d[k]
        nv = m.get("nvml_after_load", {})
        print(
            f"  [{k:6s}] {nv.get('nvidia_smi_name')} | VRAM post={nv.get('vram_used_gib')} GiB, "
            f"peak={m.get('nvml_peak_vram_gib')} GiB | batch12={m.get('batch_12_median_tok_s')} tok/s"
        )
        for row in m.get("context_sweep", []):
            print(
                f"    ctx={row['context_tokens']:5d}: cold={row['median_cold_ttft_ms']}ms | "
                f"warm={row['median_warm_ttft_ms']}ms | ITL={row['median_itl_ms']}ms | "
                f"decode={row['median_decode_tok_s']} tok/s"
            )
    print()


def main() -> None:
    for p in sorted(RESULTS_DIR.glob("systems_*.json")):
        summarize_systems(p)
    for p in sorted(RESULTS_DIR.glob("gsm8k_*.json")):
        summarize_gsm8k(p)
    for p in sorted(RESULTS_DIR.glob("humaneval_*.json")):
        summarize_humaneval(p)
    for p in sorted(RESULTS_DIR.glob("milu_*.json")):
        summarize_milu(p)


if __name__ == "__main__":
    main()
