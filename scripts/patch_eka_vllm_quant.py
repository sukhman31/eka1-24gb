#!/usr/bin/env python3
"""Surgical patch on top of Soket's `vllm_patch/eka_v1.py` to unlock quantized FusedMoE
and optional lossless 128-aligned Marlin W4A16 expert padding.

Why this patch is needed:
  1. Soket's `eka_v1.py` hardcodes `apply_router_weight_on_activation=True` in
     `FusedMoEFactory(...)` so BF16 outputs match Megatron's `weighted_swiglu`.
     However, `vllm-v0.31.0-eka-kernels.patch` only implements that flag in
     unquantized `TritonExperts` (`assert self.quant_dtype is None`), rejecting
     all quantized MoE backends (TritonWNA16, Marlin W4A16, FP8, AWQ, GPTQ).
     Because `w2` is linear, `w2(p * act) == p * w2(act)` up to 1 rounding ULP.
  2. EKA-1's native expert dims (`moe_latent_size=1344`, `moe_intermediate_size=1856`)
     are odd multiples of 64, failing Marlin's `min_thread_k=128` check. When a
     checkpoint specifies `moe_marlin_pad_latent_size` (1408) and
     `moe_marlin_pad_intermediate_size` (1920), we zero-pad activations AFTER
     `fc1_latent_norm` and slice BEFORE `fc2_latent_norm` — 100% mathematically
     lossless while unlocking vLLM's fused Marlin W4A16 CUDA kernel!
"""
from __future__ import annotations

import argparse
import pathlib
import sys

OLD_LATENT_TRANSFORMS = '''class _LatentProjThenNorm(nn.Module):
    """Routed-input transform: ``fc1_latent_proj`` then ``fc1_latent_norm``."""

    def __init__(self, proj: nn.Module, norm: nn.Module) -> None:
        super().__init__()
        # Held in a tuple so the modules stay owned (and loaded) by EkaV1MoE.
        self._mods = (proj, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj, norm = self._mods
        return norm(proj(x)[0])


class _LatentNormThenProj(nn.Module):
    """Routed-output transform: ``fc2_latent_norm`` then ``fc2_latent_proj``.

    The norm is non-linear, so the runner must all-reduce partial expert
    outputs before applying it (``reduce_commutative`` stays False).
    """

    def __init__(self, norm: nn.Module, proj: nn.Module) -> None:
        super().__init__()
        self._mods = (norm, proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm, proj = self._mods
        return proj(norm(x))[0]'''

NEW_LATENT_TRANSFORMS = '''class _LatentProjThenNorm(nn.Module):
    """Routed-input transform: ``fc1_latent_proj`` then ``fc1_latent_norm`` (+ optional zero-pad for Marlin)."""

    def __init__(self, proj: nn.Module, norm: nn.Module, pad_to: int | None = None) -> None:
        super().__init__()
        # Held in a tuple so the modules stay owned (and loaded) by EkaV1MoE.
        self._mods = (proj, norm)
        self._pad_to = pad_to

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj, norm = self._mods
        out = norm(proj(x)[0])
        if self._pad_to is not None and out.shape[-1] < self._pad_to:
            out = torch.nn.functional.pad(out, (0, self._pad_to - out.shape[-1]))
        return out


class _LatentNormThenProj(nn.Module):
    """Routed-output transform: optional slice -> ``fc2_latent_norm`` -> ``fc2_latent_proj``.

    The norm is non-linear, so the runner must all-reduce partial expert
    outputs before applying it (``reduce_commutative`` stays False).
    """

    def __init__(self, norm: nn.Module, proj: nn.Module, slice_to: int | None = None) -> None:
        super().__init__()
        self._mods = (norm, proj)
        self._slice_to = slice_to

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm, proj = self._mods
        if self._slice_to is not None and x.shape[-1] > self._slice_to:
            x = x[..., : self._slice_to]
        return proj(norm(x))[0]'''

OLD_MOE_FACTORY = '''        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=functools.partial(
                eka_hf_topk,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=config.routed_scaling_factor,
            ),
            activation="silu",
            routed_input_transform=_LatentProjThenNorm(
                self.fc1_latent_proj, self.fc1_latent_norm
            ),
            routed_output_transform=_LatentNormThenProj(
                self.fc2_latent_norm, self.fc2_latent_proj
            ),
            # eka_hf_topk scales the top-k weights (HF), not the output.
            # HF MLP: router weight on the SwiGLU activation before fc2 (weighted_swiglu).
            apply_router_weight_on_activation=True,
            router_logits_dtype=torch.float32,
        )'''

NEW_MOE_FACTORY = '''        expert_latent_size = (
            getattr(config, "moe_marlin_pad_latent_size", None) or latent_size
        )
        expert_intermediate_size = (
            getattr(config, "moe_marlin_pad_intermediate_size", None)
            or config.moe_intermediate_size
        )
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=expert_latent_size,
            intermediate_size=expert_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=functools.partial(
                eka_hf_topk,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=config.routed_scaling_factor,
            ),
            activation="silu",
            routed_input_transform=_LatentProjThenNorm(
                self.fc1_latent_proj, self.fc1_latent_norm, pad_to=expert_latent_size
            ),
            routed_output_transform=_LatentNormThenProj(
                self.fc2_latent_norm, self.fc2_latent_proj, slice_to=latent_size
            ),
            # Preserve exact Megatron BF16 parity when unquantized; allow Marlin/Triton
            # WNA16/FP8 kernels when quantized (w2 is linear: w2(p * act) == p * w2(act)).
            apply_router_weight_on_activation=(
                os.environ.get("EKA_ROUTER_WEIGHT_ON_ACT", "1" if quant_config is None else "0")
                == "1"
            ),
            router_logits_dtype=torch.float32,
        )'''


def patch_eka_v1_file(eka_v1_path: pathlib.Path) -> bool:
    text = eka_v1_path.read_text(encoding="utf-8")
    if "moe_marlin_pad_latent_size" in text and "EKA_ROUTER_WEIGHT_ON_ACT" in text:
        print(f"[SKIP] {eka_v1_path} is already patched for quantized FusedMoE + Marlin pad.")
        return False
    if OLD_LATENT_TRANSFORMS not in text:
        raise RuntimeError(f"Could not find _LatentProjThenNorm/_LatentNormThenProj in {eka_v1_path}")
    if OLD_MOE_FACTORY not in text:
        raise RuntimeError(f"Could not find FusedMoEFactory block in {eka_v1_path}")
    new_text = text.replace(OLD_LATENT_TRANSFORMS, NEW_LATENT_TRANSFORMS, 1).replace(
        OLD_MOE_FACTORY, NEW_MOE_FACTORY, 1
    )
    eka_v1_path.write_text(new_text, encoding="utf-8", newline="\n")
    print(f"[OK] Patched {eka_v1_path} for quantized FusedMoE + lossless Marlin 128-alignment pad.")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--eka-v1-path",
        type=pathlib.Path,
        help="Path to eka_v1.py (defaults to installed vllm's model_executor/models/eka_v1.py)",
    )
    args = ap.parse_args()

    if args.eka_v1_path is not None:
        target = args.eka_v1_path.resolve()
    else:
        import vllm

        target = pathlib.Path(vllm.__file__).resolve().parent / "model_executor" / "models" / "eka_v1.py"

    if not target.exists():
        sys.exit(f"eka_v1.py not found at {target}. Run Soket's hotpatch_vllm.py first.")
    patch_eka_v1_file(target)


if __name__ == "__main__":
    main()
