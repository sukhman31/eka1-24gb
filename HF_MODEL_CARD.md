---
license: apache-2.0
base_model: soketlabs/EKA-1
base_model_relation: quantized
pipeline_tag: text-generation
library_name: transformers
tags:
  - vllm
  - compressed-tensors
  - marlin
  - w4a16
  - int4
  - moe
  - mamba2
  - mla
  - raslnet
  - indic
---

# EKA-1-W4A16-Marlin-24GB

Mixed-precision **W4A16-MoE (Marlin)** quantization of **[`soketlabs/EKA-1`](https://huggingface.co/soketlabs/EKA-1)** (26.3B total / 3.6B active **RASLNet** hybrid Mamba-2 + Latent MoE + MLA), engineered to run at **full 65,536 context on a single 24 GB GPU** (RTX 3090 / 4090, L4, A10 / A10G) while keeping **100% of sensitive backbone layers (`71.2%` of active forward parameters) in BF16/FP32**.

* **Reproducible code, quantizer, unit tests & raw benchmark JSONs:** [github.com/sukhman31/eka1-24gb](https://github.com/sukhman31/eka1-24gb)
* **Upstream `vllm_patch` PR:** [`soketlabs/EKA-1#3`](https://huggingface.co/soketlabs/EKA-1/discussions/3)
* **Base model:** [`soketlabs/EKA-1`](https://huggingface.co/soketlabs/EKA-1) by Soket AI Labs (Project EKA / IndiaAI Mission, Apache-2.0)

---

## Highlights

*(Disk/VRAM sizes use binary `GiB` = $1024^3$ bytes.)*

* **Fits a single 24 GB GPU at full `65,536` context (`17.85 GiB` on disk; NVML `19.16 GiB` post-load / `21.68 GiB` peak of `22.49 GiB` on `NVIDIA A10`):** Drops single-GPU hardware requirement from an 80 GB datacenter card (`48.99 GiB` upstream incl. 1L MTP; `47.07 GiB` trunk w/ `mtp.*` dropped; `70.79 GiB` NVML reservation on A100-80GB @ 8K, 0.90 util) down to a single 24 GB GPU.
* **Untouched sensitive backbone (`6.05 GiB` BF16/FP32 = `71.2%` of active forward compute):** All 23 Mamba-2 layers, all 6 MLA layers, all 23 shared experts, latent projections/norms, FP32 routers, and the 256K Indic `embed_tokens` + `lm_head` stay completely unquantized. **Only** the 23 × 128 routed Latent MoE experts (`87.18%` of total trunk parameters; `28.8%` of active forward parameters excl. embeddings) are quantized to symmetric INT4 (`group_size=64`) using data-free per-group **MSE-optimal clipping** (zero English calibration bias).
* **128-aligned Marlin W4A16 unlock (`3.38×` warmed batch speedup on the same GPU):** Native EKA-1 expert dims (`moe_latent_size=1344 = 21×64`, `moe_intermediate_size=1856 = 29×64`) fail vLLM Marlin's `min_thread_k=128` shape check and fall back to `TritonWNA16Experts`. Zero-padding routed expert weights to `(1408, 1920)` — with activation padding **after** `fc1_latent_norm` and slicing **before** `fc2_latent_norm` (bundled in this repo's `vllm_patch/eka_v1.py`) — is exact in real arithmetic (kernel accumulation numerics differ slightly) and unlocks vLLM's fused **`MarlinExperts`** CUDA kernel.
* **No statistically detectable aggregate accuracy drop across 3 official benchmarks (`7,475` strictly scored evaluations):** Post hoc non-inferior to Official BF16 (`A100-80GB`) within a `2.5 pp` margin across **GSM8K (`1,319`)**, **HumanEval (`164 × 4`)**, and **MILU (`5,500` across 10 Indic languages + English)** — all paired `p >= 0.42`.

---

## Strict Quality Benchmarks (Official BF16 `A100-80GB` vs. 24 GB Marlin `NVIDIA A10`)

Every truncated (`finish_reason != "stop"`) or unclosed-`</think>` output is scored strictly **WRONG / FAIL**. HumanEval code execution ran in a volume-less isolated CPU container requiring a post-`check()` stdout sentinel (`__HE_OK_9f3c2a__`).

| Benchmark | Protocol & Scope | Official BF16 (`A100-80GB`) | **24 GB Marlin W4A16 (this repo)** | Paired `Δ` (95% CI) | Paired Test `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GSM8K** | Full `1,319`, `max_tokens=8192`, `temp=0.7`, `effort=max`, strict | **`88.93%`** (`1,173/1,319`, `5.0%` trunc) | **`88.48%`** (`1,167/1,319`, `6.0%` trunc) | **`-0.45 pp`** `[-2.16, +1.25]` | McNemar `p = 0.664` |
| **HumanEval (`pass@1`)** | Full `164 × 4 = 656` samples, `max_tokens=8192`, `temp=0.7`, isolated CPU grader | **`89.33%`** (`586/656`, task CI `[85.5, 93.1]`, `7.6%` trunc) | **`89.48%`** (`587/656`, task CI `[85.6, 93.4]`, `6.25%` trunc) | **`+0.15 pp`** `[-1.95, +2.25]` | Task sign-test `p = 0.541` *(`pass@4` `157/164` both, `p = 1.00`)* |
| **MILU** *(10 Indic + En)* | `500/lang = 5,500` domain-stratified q, `logsumexp(bare, ▁)` (`99.98%` real logprobs) | **`49.18%`** (`2,705/5,500`, CI `[47.86, 50.50]`) | **`48.89%`** (`2,689/5,500`, CI `[47.57, 50.21]`) | **`-0.29 pp`** `[-0.96, +0.38]` | McNemar `p = 0.423` |

<details>
<summary>MILU Per-Language Breakdown (500 domain-stratified test questions per language)</summary>

| Language | Official BF16 (`A100-80GB`) | **24 GB Marlin (`NVIDIA A10`)** | Delta |
| :--- | :---: | :---: | :---: |
| English | `53.80%` (`269/500`) | `53.40%` (`267/500`) | `-0.40 pp` |
| Kannada | `52.60%` (`263/500`) | `53.00%` (`265/500`) | `+0.40 pp` |
| Tamil | `51.00%` (`255/500`) | `49.40%` (`247/500`) | `-1.60 pp` |
| Hindi | `50.80%` (`254/500`) | `50.60%` (`253/500`) | `-0.20 pp` |
| Punjabi | `50.60%` (`253/500`) | `51.00%` (`255/500`) | `+0.40 pp` |
| Bengali | `50.00%` (`250/500`) | `50.60%` (`253/500`) | `+0.60 pp` |
| Malayalam | `49.40%` (`247/500`) | `49.20%` (`246/500`) | `-0.20 pp` |
| Gujarati | `46.40%` (`232/500`) | `46.80%` (`234/500`) | `+0.40 pp` |
| Marathi | `46.00%` (`230/500`) | `45.40%` (`227/500`) | `-0.60 pp` |
| Odia | `45.60%` (`228/500`) | `43.40%` (`217/500`) | `-2.20 pp` |
| Telugu | `44.80%` (`224/500`) | `45.00%` (`225/500`) | `+0.20 pp` |

*(At `n=500/lang`, per-language paired power is ~`±2.4 pp`; Odia `-2.20 pp` is nominal unadjusted `p=0.027`, Tamil `-1.60 pp` is `p=0.256`.)*

</details>

### Observed Quantization Drift (Not Lossless)

* **MILU per-item drift:** `562 / 5,500` (`10.22%`) predictions flipped between BF16 and Marlin (`mean |Δlogp| = 0.466` nats, `mean KL(BF16 || Marlin) = 0.055` nats across `4,899` all-4 rows). On BF16-correct items, 4-way NLL worsened (`0.237 → 0.290`, `+0.053`), while logit entropy softened slightly (`0.603 → 0.631` nats).
* **GSM8K length & truncation shift:** Marlin averaged `+125` tokens longer (`1,440 → 1,565` tokens/problem), shifting 8,192-cap truncations from `5.0%` (`66`) → `6.0%` (`79`) while non-truncated accuracy was `93.62%` (BF16) vs. `94.11%` (Marlin).
* **Scope:** Harder long-horizon benchmarks (AIME, GPQA, LiveCodeBench) and long-document perplexity were not tested and may show larger deltas.

---

## Same-GPU Systems Performance (Warmed 3× Median + NVML VRAM)

Measured on the **exact same `NVIDIA A10` (`22.49 GiB`, `150W` TDP, Modal A10G tier)** at full **`max_model_len=65536`**, after 1 full warmup pass followed by 3 timed repeats (median reported; every sweep repeat verified exact `actual_prompt_tokens == ctx` and `n_gen == 65` with `ignore_eos=True`):

| Metric (`max_model_len=65536`) | Unpadded Triton WNA16 | **128-Padded Marlin W4A16 (this repo)** | Gain |
| :--- | :---: | :---: | :---: |
| **NVML Post-Load / Peak VRAM** | `19.11` / `21.48 GiB` | **`19.16` / `21.68 GiB`** *(of `22.49 GiB`)* | Fits 1× 24 GB |
| **12-Prompt Batch Throughput (3× median)** | `79.73 tok/s` | **`269.37 tok/s`** | **`3.38×` faster** |
| **Single-Stream Decode @ 1K / 16K / 61.4K** | `51.66` / `51.51` / `51.36 tok/s` | **`68.34` / `67.88` / `68.32 tok/s`** (`14.63–14.73 ms` ITL) | **`+31.8%–33.0%`, flat 60K** |
| **Cold Prefill TTFT (1K / 16K / 61.4K)** | `255.5 ms` / `4.21 s` / `20.73 s` | **`156.8 ms` / `2.78 s` / `15.30 s`** | **`1.36×–1.63×` faster** |
| **Warm Prefix-Cache Re-Hit TTFT (1K / 16K / 61.4K)** | `251.7 ms` / `129.8 ms` / `337.7 ms` | **`153.2 ms` / `96.0 ms` / `290.2 ms`** | Prefix-cache hit |

---

## Quickstart — Serve on a Single 24 GB GPU with vLLM

This repository bundles the patched `vllm_patch/eka_v1.py` (preserving bit-exact BF16 when `quant_config is None` while unlocking quantized `FusedMoE` + `(1408, 1920)` Marlin padding).

```bash
# 1. Install the EKA-1 vLLM 0.31.0 wheel (same stack as soketlabs/EKA-1)
pip install "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu129
# (On CUDA 12.x hosts, pin compatible torchcodec if needed: pip install "torchcodec==0.17.0+cu126" --extra-index-url https://download.pytorch.org/whl/cu126)

# 2. Download this repo and apply the bundled hotpatch
huggingface-cli download skhmn/EKA-1-W4A16-Marlin-24GB --local-dir ./EKA-1-W4A16-Marlin-24GB
python -u ./EKA-1-W4A16-Marlin-24GB/vllm_patch/hotpatch_vllm.py --skip-install
python ./EKA-1-W4A16-Marlin-24GB/vllm_patch/test_hotpatch.py check

# 3. Serve at full 65,536 context on a single 24 GB GPU
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
vllm serve ./EKA-1-W4A16-Marlin-24GB \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.91 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 16 \
  --host 0.0.0.0 --port 8000
```

---

## Quantization Details & Caveats

* **Format:** `compressed-tensors` (`pack-quantized`), symmetric INT4 (`[-8, 7]`), `group_size=64`
* **Method:** Data-free per-group MSE-optimal clipping (`21`-step grid search over $\alpha \in [0.80, 1.00]$), `avg_rel_rmse = 0.09498` across `8,832` routed expert tensors (recorded in `quant_report.json` during quantization)
* **Padding:** Zero-padded `(1344, 1856) → (1408, 1920)` (`moe_marlin_pad_latent_size: 1408`, `moe_marlin_pad_intermediate_size: 1920`), exact in real arithmetic (kernel accumulation numerics differ slightly)
* **Untouched BF16/FP32 layers (`6.05 GiB`):** `embed_tokens`, `lm_head`, all 23 `MambaMixer2` layers, all 6 MLA layers, all 23 shared experts, `fc1_latent_proj`, `fc2_latent_proj`, `fc1_latent_norm`, `fc2_latent_norm`, and FP32 routers
* **Dropped unused weights:** `mtp.*` (unused by vLLM's `eka_v1.py`, saving ~1.92 GiB)
* **Benchmark notes:** Under our strict `max_tokens=8192` + `reasoning_effort=max` harness, `5.0%` of BF16 GSM8K (`66/1,319`) and `7.6%` of BF16 HumanEval (`50/656`, plus `1` unclosed-`</think>` stop) were scored wrong (explaining the ~3–5 pp offset vs. Soket's model card; non-truncated BF16 traces score `93.62%` GSM8K and `96.70%` HumanEval, or `96.86%` also excluding the `1` unclosed-`</think>` stop). Changelog (Dec 4–5, 2026): replaced the initial 100-question greedy GSM8K slice (which had a truncation-scraping parser bug) with full strict GSM8K-1319, HumanEval `164×4`, MILU-5500, and warmed 3× assertion-checked NVML systems benchmarks.

## License & Attribution

Licensed under **Apache-2.0**, inheriting [`soketlabs/EKA-1`](https://huggingface.co/soketlabs/EKA-1). All credit for EKA-1 (RASLNet), pretraining, SFT, and tokenizer belongs to **Soket AI Labs** and the **IndiaAI Mission**.
