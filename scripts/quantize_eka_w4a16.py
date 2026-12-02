#!/usr/bin/env python3
"""Streaming W4A16-MoE quantizer for soketlabs/EKA-1 (RASLNet).

Design principles:
  1. Preserves 100% of sensitive layers in lossless BF16/FP32 (all 23 Mamba-2
     layers, all 6 MLA layers, all 23 shared experts, latent bottlenecks, FP32
     routers, 256K embed_tokens, and 256K lm_head = 6.05 GB total).
  2. Quantizes ONLY the 23 x 128 routed Latent MoE experts (87.18% of trunk
     params, 41.04 GB -> ~10.9 GB) to symmetric INT4 W4A16 in standard
     `compressed-tensors` pack-quantized format (compatible with vLLM Marlin).
  3. Uses group_size=64 because EKA-1's expert dimensions (moe_latent_size=1344
     and moe_intermediate_size=1856) are divisible by 64 (21x64 and 29x64),
     NOT by 128.
  4. Streams tensors lazily via `safetensors.safe_open` and writes ~4 GB shards
     + `model.safetensors.index.json`, so peak RAM stays tiny even on a 49 GB
     unsharded source file.
  5. Supports both plain RTN and vectorized MSE-optimal per-group clipping
     (data-free, language-agnostic: zero bias toward English over Indic).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Matches routed expert linear weights in EKA-1's Megatron-exported safetensors:
#   model.decoder.layers.{idx}.mlp.experts.{e}.linear_fc1.gate_proj.weight
#   model.decoder.layers.{idx}.mlp.experts.{e}.linear_fc1.up_proj.weight
#   model.decoder.layers.{idx}.mlp.experts.{e}.linear_fc2.weight
ROUTED_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.decoder\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(linear_fc1\.(?:gate_proj|up_proj)|linear_fc2)\.weight$"
)

# Exact vLLM module prefixes in eka_v1.py to keep in full BF16/FP32.
VLLM_IGNORE_PATTERNS = [
    "lm_head",
    "model.embed_tokens",
    r"re:.*\.mixer\.in_proj$",
    r"re:.*\.mixer\.out_proj$",
    r"re:.*\.mixer\.fused_qkv_a_proj$",
    r"re:.*\.mixer\.q_b_proj$",
    r"re:.*\.mixer\.kv_b_proj$",
    r"re:.*\.mixer\.o_proj$",
    r"re:.*\.mixer\.shared_experts\..*",
    r"re:.*\.mixer\.fc1_latent_proj$",
    r"re:.*\.mixer\.fc2_latent_proj$",
    r"re:.*\.mixer\.gate$",
]


def pack_int4_to_int32(q_signed: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values in [-8, 7] into int32 along the last dimension.

    Matches `compressed_tensors.compressors.pack_quantized.pack_to_int32`:
      - Shifts signed [-8, 7] -> unsigned [0, 15] via `q + 8` (zero_point = 8)
      - Packs 8 consecutive 4-bit nibbles (little-endian) into one int32.
    """
    try:
        from compressed_tensors.compressors.quantized_compressors.pack_quantized import (
            pack_to_int32,
        )

        # compressed_tensors expects int8 signed values in [-8, 7] for symmetric 4-bit
        return pack_to_int32(q_signed.to(torch.int8), num_bits=4, packed_dim=1)
    except Exception:
        pass

    assert q_signed.ndim == 2, f"Expected 2D weight, got {q_signed.shape}"
    out_features, in_features = q_signed.shape
    assert in_features % 8 == 0, f"in_features ({in_features}) must be divisible by 8"

    q_u4 = (q_signed.to(torch.int32) + 8).clamp_(0, 15)
    q_u4 = q_u4.view(out_features, in_features // 8, 8)
    shifts = torch.arange(0, 32, 4, device=q_signed.device, dtype=torch.int32)
    packed = torch.sum(q_u4 << shifts, dim=-1, dtype=torch.int32)
    return packed.contiguous()


def unpack_int32_to_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Inverse of `pack_int4_to_int32` for local verification and unit tests."""
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nibbles = ((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(packed.shape[0], -1)
    nibbles = nibbles[:, :in_features]
    return (nibbles - 8).to(torch.int8)


@torch.no_grad()
def quantize_weight_symmetric_int4(
    weight: torch.Tensor,
    group_size: int = 64,
    method: str = "mse-clip",
    clip_steps: int = 21,
    min_clip: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize a 2D weight [out, in] to symmetric INT4 ([-8, 7] or [-7, 7]).

    Returns:
      (weight_packed [out, in//8] int32,
       weight_scale  [out, in//group_size] bf16,
       weight_shape  [2] int64,
       rel_rmse      float)
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {tuple(weight.shape)}"
    out_features, in_features = weight.shape
    assert in_features % group_size == 0, (
        f"in_features={in_features} not divisible by group_size={group_size}"
    )
    assert group_size % 8 == 0, f"group_size={group_size} must be divisible by 8"

    w_f32 = weight.float()
    n_groups = in_features // group_size
    w_g = w_f32.view(out_features, n_groups, group_size)

    # Symmetric int4 range: [-8, 7], using 7.0 as positive max to avoid overflow on +7
    max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if method == "rtn":
        scale = max_abs / 7.0
    elif method == "mse-clip":
        # Vectorized per-group MSE grid search over clip ratio alpha in [min_clip, 1.0].
        best_err = torch.full((out_features, n_groups, 1), float("inf"), device=w_f32.device)
        best_scale = max_abs / 7.0
        alphas = torch.linspace(min_clip, 1.0, clip_steps, device=w_f32.device)
        for alpha in alphas:
            cand_scale = (max_abs * alpha) / 7.0
            q = torch.round(w_g / cand_scale).clamp(-8.0, 7.0)
            deq = q * cand_scale
            err = (w_g - deq).pow(2).mean(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, cand_scale, best_scale)
        scale = best_scale
    else:
        raise ValueError(f"Unknown quantization method: {method!r}")

    q_int = torch.round(w_g / scale).clamp(-8.0, 7.0).to(torch.int8)
    deq = (q_int.float() * scale).view(out_features, in_features)
    rel_rmse = float(
        (w_f32 - deq).pow(2).mean().sqrt() / w_f32.pow(2).mean().sqrt().clamp(min=1e-8)
    )

    q_flat = q_int.view(out_features, in_features)
    weight_packed = pack_int4_to_int32(q_flat)
    weight_scale = scale.squeeze(-1).to(torch.bfloat16).contiguous()
    weight_shape = torch.tensor([out_features, in_features], dtype=torch.int64)
    return weight_packed.cpu(), weight_scale.cpu(), weight_shape, rel_rmse


def build_quantization_config(group_size: int) -> dict[str, Any]:
    """Build standard vLLM-compatible `compressed-tensors` W4A16 config."""
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "ignore": VLLM_IGNORE_PATTERNS,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": group_size,
                    "dynamic": False,
                    "actorder": None,
                    "observer": "minmax",
                },
            }
        },
    }


def list_safetensors_files(model_dir: pathlib.Path) -> list[pathlib.Path]:
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    shards = sorted(model_dir.glob("model-*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(f"No model.safetensors or model-*.safetensors found in {model_dir}")


def quantize_checkpoint(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    group_size: int = 64,
    method: str = "mse-clip",
    drop_mtp: bool = True,
    pad_to_128: bool = False,
    max_shard_gb: float = 4.0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, Any]:
    """Stream-quantize EKA-1 safetensors into sharded W4A16-MoE checkpoint."""
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_files = list_safetensors_files(src_dir)

    max_shard_bytes = int(max_shard_gb * (1024**3))
    current_shard: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shard_tensors_list: list[tuple[str, dict[str, torch.Tensor]]] = []
    weight_map: dict[str, str] = {}
    temp_shards: list[pathlib.Path] = []

    stats = {
        "quantized_tensors": 0,
        "kept_bf16_tensors": 0,
        "dropped_mtp_tensors": 0,
        "src_bytes": 0,
        "dst_bytes": 0,
        "rmse_sum": 0.0,
        "rmse_max": 0.0,
        "group_size": group_size,
        "method": method,
        "drop_mtp": drop_mtp,
        "pad_to_128": pad_to_128,
    }

    def flush_shard() -> None:
        nonlocal current_shard, current_bytes
        if not current_shard:
            return
        idx = len(temp_shards) + 1
        tmp_path = dst_dir / f".tmp_shard_{idx:05d}.safetensors"
        save_file(current_shard, str(tmp_path), metadata={"format": "pt"})
        temp_shards.append(tmp_path)
        for k in current_shard:
            weight_map[k] = f"SHARD_{idx:05d}"
        current_shard = {}
        current_bytes = 0

    def add_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal current_bytes
        nbytes = tensor.numel() * tensor.element_size()
        if current_shard and current_bytes + nbytes > max_shard_bytes:
            flush_shard()
        current_shard[name] = tensor.contiguous()
        current_bytes += nbytes
        stats["dst_bytes"] += nbytes

    for sf_path in src_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for i, key in enumerate(keys):
                if drop_mtp and key.startswith("mtp."):
                    stats["dropped_mtp_tensors"] += 1
                    continue

                tensor = f.get_tensor(key)
                stats["src_bytes"] += tensor.numel() * tensor.element_size()

                if ROUTED_EXPERT_WEIGHT_RE.match(key):
                    w_dev = tensor.to(device=device)
                    if pad_to_128:
                        out_f, in_f = w_dev.shape
                        pad_out = ((out_f + 127) // 128) * 128 - out_f
                        pad_in = ((in_f + 127) // 128) * 128 - in_f
                        if pad_out or pad_in:
                            w_dev = torch.nn.functional.pad(w_dev, (0, pad_in, 0, pad_out))
                    w_packed, w_scale, w_shape, rel_rmse = quantize_weight_symmetric_int4(
                        w_dev, group_size=group_size, method=method
                    )
                    base = key[: -len(".weight")]
                    add_tensor(f"{base}.weight_packed", w_packed)
                    add_tensor(f"{base}.weight_scale", w_scale)
                    add_tensor(f"{base}.weight_shape", w_shape)
                    stats["quantized_tensors"] += 1
                    stats["rmse_sum"] += rel_rmse
                    stats["rmse_max"] = max(stats["rmse_max"], rel_rmse)
                else:
                    add_tensor(key, tensor)
                    stats["kept_bf16_tensors"] += 1

                if (i + 1) % 500 == 0 or (i + 1) == len(keys):
                    elapsed = time.time() - t0
                    avg_rmse = stats["rmse_sum"] / max(stats["quantized_tensors"], 1)
                    print(
                        f"[{sf_path.name}] {i+1}/{len(keys)} | "
                        f"quant={stats['quantized_tensors']} kept={stats['kept_bf16_tensors']} | "
                        f"dst={stats['dst_bytes']/(1024**3):.2f} GB | "
                        f"avg_rel_rmse={avg_rmse:.5f} | {elapsed:.1f}s",
                        flush=True,
                    )

    flush_shard()

    # Rename temporary shards to standard HF shard names
    num_shards = len(temp_shards)
    if num_shards == 1:
        final_name = "model.safetensors"
        temp_shards[0].rename(dst_dir / final_name)
    else:
        rename_map: dict[str, str] = {}
        for idx, tmp_path in enumerate(temp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            tmp_path.rename(dst_dir / final_name)
            rename_map[f"SHARD_{idx:05d}"] = final_name
        index_obj = {
            "metadata": {"total_size": stats["dst_bytes"]},
            "weight_map": {k: rename_map[v] for k, v in weight_map.items()},
        }
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2), encoding="utf-8"
        )

    # Copy non-weight files (code, tokenizer, chat template, vllm_patch)
    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name in {
            "model.safetensors.index.json",
            "_manifest.json",
            "config.json",
        }:
            continue
        target = dst_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # Write updated config.json with compressed-tensors quantization_config
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = build_quantization_config(group_size)
    if pad_to_128:
        lat = int(cfg["moe_latent_size"])
        inter = int(cfg["moe_intermediate_size"])
        cfg["moe_marlin_pad_latent_size"] = ((lat + 127) // 128) * 128
        cfg["moe_marlin_pad_intermediate_size"] = ((inter + 127) // 128) * 128
    if drop_mtp:
        cfg["num_nextn_predict_layers"] = 0
        cfg["mtp_num_layers"] = 0
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    stats["avg_rel_rmse"] = stats["rmse_sum"] / max(stats["quantized_tensors"], 1)
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    stats["src_gb"] = round(stats["src_bytes"] / (1024**3), 3)
    stats["dst_gb"] = round(stats["dst_bytes"] / (1024**3), 3)
    (dst_dir / "quant_report.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, required=True, help="Source BF16 EKA-1 directory")
    ap.add_argument("--dst", type=pathlib.Path, required=True, help="Output W4A16-MoE directory")
    ap.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    ap.add_argument("--method", default="mse-clip", choices=["rtn", "mse-clip"])
    ap.add_argument("--pad-to-128", action="store_true", help="Zero-pad expert dims to mult of 128 for Marlin W4A16")
    ap.add_argument("--keep-mtp", action="store_true", help="Keep mtp.* weights in output")
    ap.add_argument("--max-shard-gb", type=float, default=4.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    stats = quantize_checkpoint(
        args.src,
        args.dst,
        group_size=args.group_size,
        method=args.method,
        drop_mtp=not args.keep_mtp,
        pad_to_128=args.pad_to_128,
        max_shard_gb=args.max_shard_gb,
        device=args.device,
    )
    print("\nQuantization complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
