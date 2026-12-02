"""Compute exact parameter counts and VRAM footprints for soketlabs/EKA-1 from upstream/config.json."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "upstream" / "config.json").read_text(encoding="utf-8"))


def main() -> None:
    v = CFG["vocab_size"]
    h = CFG["hidden_size"]
    pattern = CFG["hybrid_override_pattern"]
    n_m = pattern.count("M")
    n_e = pattern.count("E")
    n_a = pattern.count("*")

    # Mamba-2 dims
    m_heads = CFG["mamba_num_heads"]
    m_hdim = CFG["mamba_head_dim"]
    m_groups = CFG["mamba_num_groups"]
    m_sdim = CFG["mamba_state_dim"]
    d_inner = m_heads * m_hdim
    d_bc = m_groups * m_sdim
    conv_dim = d_inner + 2 * d_bc
    in_proj_out = 2 * d_inner + 2 * d_bc + m_heads

    # MoE dims
    n_exp = CFG["n_routed_experts"]
    n_sh = CFG["n_shared_experts"]
    moe_inter = CFG["moe_intermediate_size"]
    moe_lat = CFG["moe_latent_size"]

    # MLA dims
    a_heads = CFG["num_attention_heads"]
    q_rank = CFG["q_lora_rank"]
    kv_rank = CFG["kv_lora_rank"]
    qk_nope = CFG["qk_nope_head_dim"]
    qk_rope = CFG["qk_rope_head_dim"]
    v_dim = CFG["v_head_dim"]

    groups = {
        "embed_tokens (BF16)": v * h,
        "lm_head (BF16)": v * h,
        f"Mamba-2 ({n_m}L) in/out/conv/norms": n_m * (
            h * in_proj_out + d_inner * h + conv_dim * 4 + conv_dim + 2 * m_heads + d_inner + h
        ),
        f"MLA ({n_a}L) q/kv/o/norms": n_a * (
            h * (q_rank + kv_rank + qk_rope)
            + q_rank * a_heads * (qk_nope + qk_rope)
            + kv_rank * a_heads * (qk_nope + v_dim)
            + a_heads * v_dim * h
            + h + q_rank + kv_rank
        ),
        f"MoE Shared Experts ({n_e}L x {n_sh})": n_e * (3 * h * (moe_inter * n_sh)),
        f"MoE Latent Projs + Norms ({n_e}L)": n_e * (2 * h * moe_lat + 2 * moe_lat + h),
        f"MoE Routers + Biases ({n_e}L, FP32)": n_e * (h * n_exp + n_exp),
        f"MoE Routed Experts ({n_e}L x {n_exp} exp)": n_e * n_exp * (3 * moe_lat * moe_inter),
    }

    total_params = sum(groups.values())
    print(f"Pattern ({len(pattern)}L): {n_m} Mamba-2, {n_e} Latent MoE, {n_a} MLA")
    print(f"{'Component':<42} {'Params':>13} {'Share':>7} {'BF16 GB':>9} {'W4A16-MoE GB':>13}")
    print("-" * 88)

    bf16_total_gb = 0.0
    w4_total_gb = 0.0
    for name, p in groups.items():
        share = 100.0 * p / total_params
        if "FP32" in name:
            bf16_gb = p * 4 / (1024**3)
            w4_gb = bf16_gb
        elif "Routed Experts" in name:
            bf16_gb = p * 2 / (1024**3)
            # W4A16 group_size=128: 4 bits weight + 16-bit scale per 128 weights = 4.125 bits/param
            w4_gb = p * (4.125 / 8.0) / (1024**3)
        else:
            bf16_gb = p * 2 / (1024**3)
            w4_gb = bf16_gb
        bf16_total_gb += bf16_gb
        w4_total_gb += w4_gb
        print(f"{name:<42} {p:>13,} {share:>6.2f}% {bf16_gb:>8.2f}G {w4_gb:>12.2f}G")

    print("-" * 88)
    print(f"{'TOTAL (trunk, excl. 1L MTP)':<42} {total_params:>13,} {'100.0%':>7} {bf16_total_gb:>8.2f}G {w4_total_gb:>12.2f}G")

    # Hybrid cache math at 64K context (batch=1, BF16)
    mamba_conv_bytes = n_m * conv_dim * 3 * 2  # kernel-1 = 3
    mamba_ssm_bytes = n_m * m_heads * m_hdim * m_sdim * 2
    mla_kv_64k_bytes = n_a * 65536 * (kv_rank + qk_rope) * 2
    print("\nHybrid Cache Footprint at 64K Context (batch=1, BF16):")
    print(f"  23 Mamba-2 conv+SSM states (FIXED, O(1)): {(mamba_conv_bytes + mamba_ssm_bytes) / (1024**2):.2f} MB")
    print(f"  6 MLA compressed KV caches @ 64K tokens : {mla_kv_64k_bytes / (1024**2):.2f} MB")
    print(f"  TOTAL 64K hybrid cache (batch=1)        : {(mamba_conv_bytes + mamba_ssm_bytes + mla_kv_64k_bytes) / (1024**2):.2f} MB")
    print(f"\nEstimated single-4090 (24 GB) headroom w/ W4A16-MoE + 64K cache: {24.0 - w4_total_gb - (mamba_conv_bytes + mamba_ssm_bytes + mla_kv_64k_bytes)/(1024**3):.2f} GB free!")


if __name__ == "__main__":
    main()
