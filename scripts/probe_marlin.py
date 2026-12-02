#!/usr/bin/env python3
"""Probe exact vLLM 0.31.0 Marlin WNA16 eligibility & latency vs TritonWNA16 for EKA-1 expert shapes."""
from __future__ import annotations

import inspect
import torch


def main() -> None:
    print("GPU:", torch.cuda.get_device_name(0), "CC:", torch.cuda.get_device_capability(0))
    from vllm.model_executor.layers.quantization.utils import marlin_utils
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        check_moe_marlin_supports_layer,
    )
    from vllm.scalar_type import scalar_types

    print("\n--- check_moe_marlin_supports_layer source ---")
    print(inspect.getsource(check_moe_marlin_supports_layer))

    print("\n--- Eligibility matrix for EKA-1 MoE shapes (w13: K=latent, N=2*inter; w2: K=inter, N=latent) ---")
    # check_moe_marlin_supports_layer(layer, group_size) or check_marlin_supports_shape
    if hasattr(marlin_utils, "check_marlin_supports_shape"):
        fn = marlin_utils.check_marlin_supports_shape
        print("check_marlin_supports_shape sig:", inspect.signature(fn))
        cases = [
            ("EKA-1 native w13 (N=3712, K=1344)", 3712, 1344, 64),
            ("EKA-1 native w2  (N=1344, K=1856)", 1344, 1856, 64),
            ("Pad inter->1920 w13 (N=3840, K=1344)", 3840, 1344, 64),
            ("Pad inter->1920 w2  (N=1344, K=1920)", 1344, 1920, 64),
            ("Pad both 1408/1920 w13 (N=3840, K=1408)", 3840, 1408, 64),
            ("Pad both 1408/1920 w2  (N=1408, K=1920)", 1408, 1920, 64),
            ("EKA-1 native w13 gs=128", 3712, 1344, 128),
            ("Pad inter->1920 w13 gs=128", 3840, 1344, 128),
        ]
        for label, n, k, gs in cases:
            try:
                res = fn(output_size_per_partition=n, input_size_per_partition=k, input_size=k, group_size=gs)
            except TypeError:
                res = fn(n, k, k, gs)
            print(f"  {label:<42}: {res}")

    # Also check int_wna16 backend selector source!
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_wNa16,
    )
    import vllm.model_executor.layers.fused_moe.oracle.int_wna16 as int_wna16

    print("\n--- int_wna16 select_int_wna16_moe_backend source (snippet) ---")
    for name in dir(int_wna16):
        if "marlin" in name.lower() or "select" in name.lower() or "support" in name.lower():
            obj = getattr(int_wna16, name)
            if callable(obj):
                print(f"\n[{name}]")
                try:
                    print(inspect.getsource(obj)[:2000])
                except Exception as exc:
                    print("  (could not inspect:", exc, ")")


if __name__ == "__main__":
    main()
