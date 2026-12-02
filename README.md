# `eka1-24gb` — Single-24GB Marlin W4A16-MoE Serving & Optimization for `soketlabs/EKA-1`

Unlocks **single-24GB GPU inference** (RTX 3090/4090, L4, A10G) at up to **65,536 context** for Soket AI's **26.3B / 3.6B-active RASLNet** hybrid model (`soketlabs/EKA-1`), keeping **100% of sensitive layers in lossless BF16/FP32** and unlocking **vLLM's fused Marlin W4A16 CUDA kernel** via lossless 128-aligned latent padding.

* **Pre-quantized Hugging Face checkpoint (17.85 GB, turnkey vLLM patch bundled):** [`skhmn/EKA-1-W4A16-Marlin-24GB`](https://huggingface.co/skhmn/EKA-1-W4A16-Marlin-24GB)
* **Upstream `vllm_patch` PR:** [`soketlabs/EKA-1#3`](https://huggingface.co/soketlabs/EKA-1/discussions/3)
* **Base model:** [`soketlabs/EKA-1`](https://huggingface.co/soketlabs/EKA-1) (Apache-2.0, Soket AI Labs / IndiaAI Mission)

## Why This Works (Exact Parameter & Memory Audit)

| Component | Share | Official BF16 | Unpadded W4A16 (`gs=64`) | **Marlin W4A16 (`1408×1920`)** |
| :--- | :---: | :---: | :---: | :---: |
| 23 Mamba-2 + 6 MLA + 23 Shared Experts + Latent Projs + FP32 Routers + 256K Embed & LM Head | 12.82% | `6.05 GB` | **`6.05 GB` (lossless BF16/FP32)** | **`6.05 GB` (lossless BF16/FP32)** |
| 23 × 128 Routed Latent MoE Experts (`1344×1856` → `1408×1920`) | 87.18% | `41.04 GB` | `10.89 GB` (INT4 TritonWNA16) | **`11.80 GB` (INT4 Marlin)** |
| **Total Checkpoint on Disk** (`mtp.*` dropped) | **100%** | `47.07 GB` | `16.94 GB` | **`17.85 GB`** |
| **Loaded Model Weights in VRAM** | — | `48.23 GiB` | `17.23 GiB` | **`18.27 GiB`** |
| **64K Hybrid Cache (batch=1)** | — | `263.8 MB` | `263.8 MB` | **`263.8 MB`** *(23.8 MB Mamba-2 + 240 MB MLA)* |

## Three Engineering Findings & Fixes

1. **Quantized `vllm serve` Blocker in `vllm_patch/eka_v1.py`:**
   Soket's `eka_v1.py` hardcodes `apply_router_weight_on_activation=True` to match Megatron's `weighted_swiglu`, while `vllm-v0.31.0-eka-kernels.patch` enforces `assert self.quant_dtype is None` inside `TritonExperts` — blocking all quantized MoE backends. Because `down_proj` (`w2`) is linear (`bias=False`), $W_2(p \cdot a) = p \cdot (W_2 a)$ up to 1 BF16 ULP. Our surgical patch (`scripts/patch_eka_vllm_quant.py`) sets `apply_router_weight_on_activation = (quant_config is None)` (overridable via `EKA_ROUTER_WEIGHT_ON_ACT`), keeping BF16 100% bit-exact while unlocking quantized `FusedMoE`.
2. **`1344` / `1856` Hardware Alignment Discovery & Lossless Marlin Unlock:**
   EKA-1's routed expert dimensions are `moe_latent_size=1344` (`21×64`) and `moe_intermediate_size=1856` (`29×64`). Neither is divisible by `128`, which breaks `group_size=128` **and** fails vLLM Marlin's `min_thread_k=128` check (`scripts/probe_marlin.py`), silently forcing fallback to `TritonWNA16Experts`. Zero-padding expert weights to `(1408, 1920)` (`22×64`, `30×64`), padding activations after `fc1_latent_norm`, and slicing back to `1344` before `fc2_latent_norm` is **mathematically lossless** and unlocks `Using MarlinExperts` — delivering **3.20× higher batch throughput** and **+32.5% faster single-stream decode** on the same 24 GB GPU.
3. **Data-Free Language-Agnostic MSE-Clip Quantization (`group_size=64`):**
   Streaming `safe_open` per-group MSE-optimal clipping (`scripts/quantize_eka_w4a16.py`) quantizes all `8,832` routed expert tensors from the unsharded 49 GB file in **136–166 seconds** on a single 24 GB GPU with zero English calibration bias across EKA-1's 22 Indian languages.

## Verified End-to-End Benchmark Results

All 24 GB runs were executed on a **single NVIDIA A10G (24 GB)** at full **`max_model_len=65536`** (with `--gpu-memory-utilization 0.91 --max-num-batched-tokens 1024 --max-num-seqs 16` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Raw JSON reports live in [`eval_results/`](eval_results/).

| Metric | Official BF16 (`A100-80GB`) | W4A16 Triton (`1× 24 GB A10G`) | **W4A16 Marlin (`1× 24 GB A10G`)** |
| :--- | :---: | :---: | :---: |
| **Weight VRAM** | `48.23 GiB` | `17.23 GiB` (`2.80×` smaller) | **`18.27 GiB` (`2.64×` smaller)** |
| **MoE Kernel Backend** | Unquantized Triton | `TritonWNA16Experts` | **`MarlinExperts` (Fused CUDA)** |
| **Max Context (1 GPU)** | `65,536` *(needs 80 GB)* | `65,536` | **`65,536`** |
| **Overall PPL (En/Hi/Hinglish/Code)** | `7.9426` | `8.0256` (`+1.04%`) | **`8.0855` (`+1.80%`)** |
| **Hindi PPL (`hi_prose`)** | `4.8386` | `4.8571` (`+0.38%`) | **`4.9120` (`+1.52%`)** |
| **Python PPL (`python_code`)** | `1.4936` | `1.4816` (`-0.012`) | **`1.4936` (`+0.0000` exact!)** |
| **Hinglish PPL (`hinglish_dialog`)** | `17.4036` | `17.9623` (`+3.21%`) | **`17.8647` (`+2.65%`)** |
| **GSM8K (100-q, `t=4096`, greedy)** | `82 / 100` (`75/75` finished) | `79 / 100` (`68/70` finished) | **`83 / 100` (`71/72 = 98.6%` finished!)** |
| **Indic Math (`hi/bn/ta/te/kn`)** | `5 / 5` | `5 / 5` | **`5 / 5` (100% parity)** |
| **12-Prompt Batch Throughput** | `420.78 tok/s` | `69.82 tok/s` | **`223.64 tok/s` (`3.20×` vs Triton!)** |
| **Single-Stream Decode (1K → 61.4K)** | — | `51.65 → 51.63 tok/s` (`19.36 ms`) | **`68.44 → 67.84 tok/s` (`14.61–14.74 ms`, `+32.5%`)** |

### Full 1K → 61.4K Long-Context Sweep on Single 24 GB A10G (Marlin W4A16)

| Context Length | Cold TTFT | Warm TTFT (Prefix Cached) | Decode ITL | Decode Throughput |
| :---: | :---: | :---: | :---: | :---: |
| `1,024` | `165.3 ms` | `161.3 ms` | **`14.61 ms`** | **`68.44 tok/s`** |
| `4,096` | `655.2 ms` | **`98.6 ms`** | **`14.67 ms`** | **`68.18 tok/s`** |
| `16,384` | `2,882.9 ms` | **`100.1 ms`** | **`14.77 ms`** | **`67.70 tok/s`** |
| `32,768` | `6,693.4 ms` | **`192.2 ms`** | **`14.78 ms`** | **`67.66 tok/s`** |
| `61,440` | `15,657.7 ms` | **`289.5 ms`** | **`14.74 ms`** | **`67.84 tok/s`** |

*(Only `0.13 ms/tok` decode drift across 60,000 tokens thanks to RASLNet's $O(1)$ Mamba-2 state + 25.6× compressed MLA cache.)*

## Reproducing Locally & on Modal

```powershell
# 0. Fetch upstream non-weight files (config, tokenizer, vllm_patch) from soketlabs/EKA-1
.\.venv\Scripts\python.exe scripts\fetch_upstream_code.py

# 1. $0 local validation (tiny 3-layer M/E/* mock + RTN vs MSE-Clip + vLLM patch + Marlin pad check)
.\.venv\Scripts\python.exe scripts\test_local_mock.py

# 2. Authenticate Modal once
.\.venv\Scripts\modal.exe setup

# 3. Smoke-test tiny quantized RASLNet inside real vLLM 0.31.0 on Modal L4/A10G
.\.venv\Scripts\modal.exe run modal_app.py::smoke_test_tiny

# 4. Download EKA-1 (49 GB) to persistent Modal Volume on CPU
.\.venv\Scripts\modal.exe run modal_app.py::download_eka1

# 5. Stream-quantize to Lossless 128-Aligned Marlin W4A16-MoE (MSE-Clip, gs=64) in ~136s
.\.venv\Scripts\modal.exe run modal_app.py::quantize_eka1 --pad-to-128

# 6. Benchmark Marlin W4A16 on 24GB A10G up to 64K context + GSM8K/Indic Math (t=4096)
.\.venv\Scripts\modal.exe run modal_app.py::eval_w4a16 --pad-to-128
.\.venv\Scripts\modal.exe run modal_app.py::eval_gsm8k_w4a16 --model-subdir eka1-w4a16-mse-clip-gs64-marlin128 --max-tokens 4096

# 7. Summarize all local JSON reports ($0)
.\.venv\Scripts\python.exe scripts\summarize_results.py
```
