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
    max_tok = max((s["tokens"] for s in samples), default=0)
    cap_thresh = 4090 if max_tok > 2000 else 1020
    hit_cap = [s for s in samples if s["tokens"] >= cap_thresh]
    finished = [s for s in samples if s["tokens"] < cap_thresh]
    fin_ok = sum(1 for s in finished if s["correct"])
    cap_ok = sum(1 for s in hit_cap if s["correct"])
    avg_toks = sum(s["tokens"] for s in samples) / max(1, len(samples))
    med_toks = sorted(s["tokens"] for s in samples)[len(samples) // 2] if samples else 0
    wrong_fin = [s for s in finished if not s["correct"]]
    print(f"=== {path.name} ({d.get('gpu')}) ===")
    print(
        f"  Raw Acc    : {d['gsm8k_correct']}/{d['gsm8k_n']} ({d['gsm8k_acc_pct']:.2f}%) | "
        f"Indic Math: {d['indic_math_correct']}/{d['indic_math_total']}"
    )
    print(
        f"  Finished   : {fin_ok}/{len(finished)} ({100 * fin_ok / max(1, len(finished)):.1f}%) | "
        f"Hit cap (>={cap_thresh}): {len(hit_cap)} ({cap_ok} ok)"
    )
    print(
        f"  Speed      : {d['gsm8k_tok_s']} tok/s ({d['gsm8k_sec']}s) | "
        f"Avg toks: {avg_toks:.1f} | Median: {med_toks}"
    )
    if wrong_fin:
        brief = [(s["idx"], s["gold"], s["pred"], s["tokens"]) for s in wrong_fin]
        print(f"  Wrong (finished, {len(wrong_fin)}): {brief}")
    print()


def main() -> None:
    for name in [
        "bf16_exact_A100.json",
        "w4a16_mse-clip_gs64_L4.json",
        "w4a16_mse-clip_gs64-marlin128_24gb.json",
    ]:
        p = RESULTS_DIR / name
        if p.exists():
            summarize_eval(p)

    for p in sorted(RESULTS_DIR.glob("gsm8k_*.json")):
        summarize_gsm8k(p)


if __name__ == "__main__":
    main()
