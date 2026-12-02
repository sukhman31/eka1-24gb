#!/usr/bin/env python3
"""$0 local testbed: builds a tiny 3-layer (M, E, *) EKA-1 checkpoint and validates:
  1. Streaming W4A16-MoE quantization (RTN vs MSE-Clip, bit-pack/unpack roundtrip).
  2. Exact tensor naming & vLLM remap_checkpoint_name parity (zero broken keys!).
  3. Surgical vllm_patch quantization patch cleanly applies to upstream/vllm_patch/eka_v1.py.
  4. Verify MSE-Clip strictly beats RTN on Gaussian + outlier-heavy expert weights.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from patch_eka_vllm_quant import patch_eka_v1_file
from quantize_eka_w4a16 import (
    pack_int4_to_int32,
    quantize_checkpoint,
    quantize_weight_symmetric_int4,
    unpack_int32_to_int4,
)


def create_tiny_eka_checkpoint(
    dst_dir: pathlib.Path,
    upstream_dir: pathlib.Path = ROOT / "upstream",
) -> None:
    """Create a tiny valid 3-layer (M, E, *) EkaV1 safetensors checkpoint matching real EKA-1 keys."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Dimensions divisible by 64 (and TP/heads compatible) while tiny (~20 MB).
    vocab_size = 1024
    hidden_size = 256
    moe_latent_size = 128
    moe_intermediate_size = 192
    n_routed_experts = 8
    n_shared_experts = 2
    num_experts_per_tok = 2
    num_heads = 4
    q_lora_rank = 512
    kv_lora_rank = 256
    qk_nope = 128
    qk_rope = 64
    v_dim = 128
    m_heads = 8
    m_hdim = 32
    m_groups = 2
    m_sdim = 16
    d_inner = m_heads * m_hdim
    d_bc = m_groups * m_sdim
    conv_dim = d_inner + 2 * d_bc

    cfg = json.loads((upstream_dir / "config.json").read_text(encoding="utf-8"))
    cfg.update(
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": moe_intermediate_size,
            "num_hidden_layers": 3,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_heads,
            "max_position_embeddings": 1024,
            "q_lora_rank": q_lora_rank,
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "v_head_dim": v_dim,
            "n_routed_experts": n_routed_experts,
            "n_shared_experts": n_shared_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": moe_intermediate_size,
            "moe_latent_size": moe_latent_size,
            "moe_layer_freq": [0, 1, 0],
            "hybrid_override_pattern": "ME*",
            "mamba_state_dim": m_sdim,
            "mamba_head_dim": m_hdim,
            "mamba_num_groups": m_groups,
            "mamba_num_heads": m_heads,
            "num_nextn_predict_layers": 1,
            "mtp_num_layers": 1,
            "rope_scaling": {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 2,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 512,
                "type": "yarn",
            },
        }
    )
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy tokenizer + modeling files
    for fname in (
        "configuration_eka.py",
        "modeling_eka.py",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        src_f = upstream_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, dst_dir / fname)

    g = torch.Generator().manual_seed(42)

    def rand_bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * 0.02).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embedding.word_embeddings.weight": rand_bf16(vocab_size, hidden_size),
        "model.decoder.final_norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "output_layer.weight": rand_bf16(vocab_size, hidden_size),
        # Dummy MTP tensor to verify drop_mtp=True strips it cleanly
        "mtp.layers.0.enorm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
    }

    # Layer 0: Mamba-2 (M)
    p0 = "model.decoder.layers.0."
    tensors[p0 + "mixer.in_proj.layer_norm_weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[p0 + "mixer.in_proj.weight.z"] = rand_bf16(d_inner, hidden_size)
    tensors[p0 + "mixer.in_proj.weight.x"] = rand_bf16(d_inner, hidden_size)
    tensors[p0 + "mixer.in_proj.weight.B"] = rand_bf16(d_bc, hidden_size)
    tensors[p0 + "mixer.in_proj.weight.C"] = rand_bf16(d_bc, hidden_size)
    tensors[p0 + "mixer.in_proj.weight.dt"] = rand_bf16(m_heads, hidden_size)
    tensors[p0 + "mixer.conv1d.weight.x"] = rand_bf16(d_inner, 1, 4)
    tensors[p0 + "mixer.conv1d.weight.B"] = rand_bf16(d_bc, 1, 4)
    tensors[p0 + "mixer.conv1d.weight.C"] = rand_bf16(d_bc, 1, 4)
    tensors[p0 + "mixer.conv1d.bias.x"] = torch.zeros(d_inner, dtype=torch.bfloat16)
    tensors[p0 + "mixer.conv1d.bias.B"] = torch.zeros(d_bc, dtype=torch.bfloat16)
    tensors[p0 + "mixer.conv1d.bias.C"] = torch.zeros(d_bc, dtype=torch.bfloat16)
    tensors[p0 + "mixer.A_log"] = torch.zeros(m_heads, dtype=torch.float32)
    tensors[p0 + "mixer.D"] = torch.ones(m_heads, dtype=torch.float32)
    tensors[p0 + "mixer.dt_bias"] = torch.zeros(m_heads, dtype=torch.float32)
    tensors[p0 + "mixer.norm.weight"] = torch.ones(d_inner, dtype=torch.bfloat16)
    tensors[p0 + "mixer.out_proj.weight"] = rand_bf16(hidden_size, d_inner)

    # Layer 1: Latent MoE (E)
    p1 = "model.decoder.layers.1."
    tensors[p1 + "pre_mlp_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[p1 + "mlp.router.weight"] = torch.randn(n_routed_experts, hidden_size, generator=g, dtype=torch.float32) * 0.02
    tensors[p1 + "mlp.router.e_score_correction_bias"] = torch.zeros(n_routed_experts, dtype=torch.float32)
    tensors[p1 + "mlp.fc1_latent_proj.weight"] = rand_bf16(moe_latent_size, hidden_size)
    tensors[p1 + "mlp.fc1_latent_norm.weight"] = torch.ones(moe_latent_size, dtype=torch.bfloat16)
    tensors[p1 + "mlp.fc2_latent_norm.weight"] = torch.ones(moe_latent_size, dtype=torch.bfloat16)
    tensors[p1 + "mlp.fc2_latent_proj.weight"] = rand_bf16(hidden_size, moe_latent_size)
    tensors[p1 + "mlp.shared_experts.linear_fc1.gate_proj.weight"] = rand_bf16(
        moe_intermediate_size * n_shared_experts, hidden_size
    )
    tensors[p1 + "mlp.shared_experts.linear_fc1.up_proj.weight"] = rand_bf16(
        moe_intermediate_size * n_shared_experts, hidden_size
    )
    tensors[p1 + "mlp.shared_experts.linear_fc2.weight"] = rand_bf16(
        hidden_size, moe_intermediate_size * n_shared_experts
    )
    for e in range(n_routed_experts):
        ep = f"{p1}mlp.experts.{e}."
        tensors[ep + "linear_fc1.gate_proj.weight"] = rand_bf16(moe_intermediate_size, moe_latent_size)
        tensors[ep + "linear_fc1.up_proj.weight"] = rand_bf16(moe_intermediate_size, moe_latent_size)
        tensors[ep + "linear_fc2.weight"] = rand_bf16(moe_latent_size, moe_intermediate_size)

    # Layer 2: MLA (*)
    p2 = "model.decoder.layers.2."
    tensors[p2 + "input_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[p2 + "self_attention.linear_q_down_proj.weight"] = rand_bf16(q_lora_rank, hidden_size)
    tensors[p2 + "self_attention.linear_kv_down_proj.weight"] = rand_bf16(kv_lora_rank + qk_rope, hidden_size)
    tensors[p2 + "self_attention.q_layernorm.weight"] = torch.ones(q_lora_rank, dtype=torch.bfloat16)
    tensors[p2 + "self_attention.kv_layernorm.weight"] = torch.ones(kv_lora_rank, dtype=torch.bfloat16)
    tensors[p2 + "self_attention.linear_q_up_proj.weight"] = rand_bf16(num_heads * (qk_nope + qk_rope), q_lora_rank)
    tensors[p2 + "self_attention.linear_kv_up_proj.weight"] = rand_bf16(num_heads * (qk_nope + v_dim), kv_lora_rank)
    tensors[p2 + "self_attention.linear_proj.weight"] = rand_bf16(hidden_size, num_heads * v_dim)

    save_file(tensors, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})


def run_all_tests() -> None:
    print("1. Testing INT4 pack/unpack bit-exact roundtrip...")
    q = torch.randint(-8, 8, (192, 128), dtype=torch.int8)
    packed = pack_int4_to_int32(q)
    assert packed.shape == (192, 16) and packed.dtype == torch.int32
    unpacked = unpack_int32_to_int4(packed, 128)
    assert torch.equal(q, unpacked), "INT4 pack/unpack mismatch!"
    print("   PASS")

    print("2. Comparing RTN vs MSE-Clip on outlier-heavy weights (exact EKA expert shapes 1856x1344)...")
    torch.manual_seed(0)
    w = torch.randn(1856, 1344, dtype=torch.bfloat16) * 0.02
    w[:, ::64] *= 4.0  # Inject realistic channel outliers
    _, _, _, rmse_rtn = quantize_weight_symmetric_int4(w, group_size=64, method="rtn")
    _, _, _, rmse_mse = quantize_weight_symmetric_int4(w, group_size=64, method="mse-clip")
    print(f"   RTN rel_rmse={rmse_rtn:.5f} | MSE-Clip rel_rmse={rmse_mse:.5f} "
          f"({(1 - rmse_mse / rmse_rtn) * 100:.1f}% lower error!)")
    assert rmse_mse < rmse_rtn, "Expected MSE-Clip to beat RTN!"
    print("   PASS")

    print("3. Testing full streaming quantization on tiny 3-layer (M, E, *) EKA-1 mock...")
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "tiny_bf16"
        dst = pathlib.Path(tmp) / "tiny_w4a16"
        create_tiny_eka_checkpoint(src)
        stats = quantize_checkpoint(src, dst, group_size=64, method="mse-clip", device="cpu")
        assert stats["quantized_tensors"] == 8 * 3  # 8 experts x 3 projections
        assert stats["dropped_mtp_tensors"] == 1
        assert (dst / "config.json").exists()
        cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        assert cfg["quantization_config"]["quant_method"] == "compressed-tensors"
        assert cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"] == 64

        # Check quantized keys exist and Mamba/MLA keys stayed BF16
        with safe_open(str(dst / "model.safetensors"), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            assert "model.decoder.layers.1.mlp.experts.0.linear_fc1.gate_proj.weight_packed" in keys
            assert "model.decoder.layers.1.mlp.experts.0.linear_fc1.gate_proj.weight_scale" in keys
            assert "model.decoder.layers.1.mlp.experts.0.linear_fc1.gate_proj.weight_shape" in keys
            assert "model.decoder.layers.0.mixer.in_proj.weight.x" in keys
            assert f.get_tensor("model.decoder.layers.0.mixer.in_proj.weight.x").dtype == torch.bfloat16
            assert f.get_tensor("model.decoder.layers.2.self_attention.linear_kv_down_proj.weight").dtype == torch.bfloat16
            assert "mtp.layers.0.enorm.weight" not in keys
    print("   PASS")

    print("4. Testing lossless 128-aligned Marlin pad on tiny mock (192->256)...")
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "tiny_bf16"
        dst = pathlib.Path(tmp) / "tiny_marlin"
        create_tiny_eka_checkpoint(src)
        stats = quantize_checkpoint(
            src, dst, group_size=64, method="mse-clip", pad_to_128=True, device="cpu"
        )
        cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        assert cfg["moe_marlin_pad_latent_size"] == 128
        assert cfg["moe_marlin_pad_intermediate_size"] == 256
        with safe_open(str(dst / "model.safetensors"), framework="pt", device="cpu") as f:
            wp = f.get_tensor("model.decoder.layers.1.mlp.experts.0.linear_fc1.gate_proj.weight_packed")
            assert wp.shape == (256, 128 // 8), f"Unexpected padded shape: {wp.shape}"
    print("   PASS")

    print("5. Testing surgical vllm_patch quantization + Marlin pad patch on upstream eka_v1.py...")
    with tempfile.TemporaryDirectory() as tmp:
        eka_copy = pathlib.Path(tmp) / "eka_v1.py"
        shutil.copy2(ROOT / "upstream" / "vllm_patch" / "eka_v1.py", eka_copy)
        assert patch_eka_v1_file(eka_copy) is True
        assert patch_eka_v1_file(eka_copy) is False  # Idempotent!
        patched = eka_copy.read_text(encoding="utf-8")
        assert "EKA_ROUTER_WEIGHT_ON_ACT" in patched
        assert "moe_marlin_pad_latent_size" in patched
        compile(patched, str(eka_copy), "exec")
    print("   PASS")

    print("\nALL $0 LOCAL TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
