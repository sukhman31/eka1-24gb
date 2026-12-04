# `eka1-24gb` — Single-24GB Marlin W4A16-MoE Serving & Optimization for `soketlabs/EKA-1`

Unlocks **single-24GB GPU inference** (RTX 3090/4090, L4, A10/A10G) at up to **65,536 context** for Soket AI's **26.3B / 3.6B-active RASLNet** hybrid model (`soketlabs/EKA-1`), keeping **100% of sensitive backbone layers (`71.2%` of active forward parameters) in BF16/FP32** and unlocking **vLLM's fused Marlin W4A16 CUDA kernel** via 128-aligned zero-padding (exact in real arithmetic).

* **Pre-quantized Hugging Face checkpoint (`17.85 GiB` on disk, patched `vllm_patch` bundled):** [`skhmn/EKA-1-W4A16-Marlin-24GB`](https://huggingface.co/skhmn/EKA-1-W4A16-Marlin-24GB)
* **Upstream `vllm_patch` PR:** [`soketlabs/EKA-1#3`](https://huggingface.co/soketlabs/EKA-1/discussions/3)
* **Base model:** [`soketlabs/EKA-1`](https://huggingface.co/soketlabs/EKA-1) (Apache-2.0, Soket AI Labs / IndiaAI Mission)

---

## Why This Works (Exact Parameter & Memory Audit)

*(All disk/VRAM sizes below use binary `GiB` = $1024^3$ bytes.)*

| Component | Total Share | Official BF16 | Unpadded W4A16 (`gs=64`) | **Marlin W4A16 (`1408×1920`)** |
| :--- | :---: | :---: | :---: | :---: |
| 23 Mamba-2 + 6 MLA + 23 Shared Experts + Latent Projs + FP32 Routers + 256K Embed & LM Head | 12.82% *(71.2% of active compute)* | `6.05 GiB` | **`6.05 GiB` (untouched BF16/FP32)** | **`6.05 GiB` (untouched BF16/FP32)** |
| 23 × 128 Routed Latent MoE Experts (`1344×1856` → `1408×1920`) | 87.18% *(28.8% of active compute)* | `41.04 GiB` | `10.89 GiB` (INT4 TritonWNA16) | **`11.80 GiB` (INT4 Marlin)** |
| **Total Checkpoint on Disk** (`mtp.*` dropped; full upstream w/ 1L MTP = `48.99 GiB`) | **100%** | `47.07 GiB` | `16.94 GiB` | **`17.85 GiB`** |
| **NVML VRAM (Post-Load / Peak, incl. EngineCore & KV)** | — | `70.79 GiB` *(A100-80GB @ 8K, 0.90 util)* | `19.11` / `21.48 GiB` *(@ 64K)* | **`19.16` / `21.68 GiB`** *(of `22.49 GiB` @ 64K)* |
| **64K Hybrid Cache (batch=1, analytical)** | — | `263.8 MiB` | `263.8 MiB` | **`263.8 MiB`** *(23.8 MiB Mamba-2 + 240 MiB MLA)* |

---

## Strict Quality Evaluation (Official BF16 vs. 24 GB Marlin W4A16)

All 3 official benchmarks (`7,475` total evaluations: `1,319` GSM8K + `656` HumanEval samples across 164 tasks + `5,500` MILU) were evaluated strictly apples-to-apples between **Official BF16 (`A100-80GB`)** and **24 GB Marlin W4A16 (`Modal A10G tier`, reported `NVIDIA A10`)**. Any truncated (`finish_reason != "stop"`) or unclosed-`</think>` generation is scored strictly **WRONG / FAIL**. HumanEval code execution ran in a volume-less isolated CPU container requiring a post-`check()` stdout sentinel (`__HE_OK_9f3c2a__`) to block early-exit false passes.

| Benchmark | Protocol & Scope | Official BF16 (`A100-80GB`) | **24 GB Marlin W4A16 (`NVIDIA A10`)** | Paired `Δ` (95% CI) | Paired Test `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GSM8K** | Full `1,319`, `max_tokens=8192`, `temp=0.7`, `effort=max`, strict | **`88.93%`** (`1,173/1,319`, `5.0%` trunc) | **`88.48%`** (`1,167/1,319`, `6.0%` trunc) | **`-0.45 pp`** `[-2.16, +1.25]` | McNemar `p = 0.664` |
| **HumanEval (`pass@1`)** | Full `164 × 4 = 656` samples, `max_tokens=8192`, `temp=0.7`, isolated CPU grader | **`89.33%`** (`586/656`, task CI `[85.5, 93.1]`, `7.6%` trunc) | **`89.48%`** (`587/656`, task CI `[85.6, 93.4]`, `6.25%` trunc) | **`+0.15 pp`** `[-1.95, +2.25]` | Task sign-test `p = 0.541` *(`pass@4` `157/164` both, `p = 1.00`)* |
| **MILU** *(10 Indic + En)* | `500/lang = 5,500` domain-stratified q, `logsumexp(bare, ▁)` (`99.98%` real logprobs) | **`49.18%`** (`2,705/5,500`, CI `[47.86, 50.50]`) | **`48.89%`** (`2,689/5,500`, CI `[47.57, 50.21]`) | **`-0.29 pp`** `[-0.96, +0.38]` | McNemar `p = 0.423` |

**Statistical Summary:** Across all 3 benchmarks, there is **no statistically detectable aggregate accuracy degradation** (`p >= 0.42` everywhere). Post hoc, 24 GB Marlin is non-inferior to BF16 within a **`2.5 pp` margin** (all paired 95% lower bounds ≥ `-2.16 pp`).

<details>
<summary>MILU Per-Language Breakdown (500 domain-stratified test questions per language, true logprob MCQ)</summary>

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

*(Note: At `n=500/lang`, per-language paired power is ~`±2.4 pp`; Odia's `-2.20 pp` dip is nominal unadjusted `p=0.027`, Tamil `-1.60 pp` is `p=0.256`.)*

</details>

---

## Observed Quantization Drift (Not Lossless)

Small aggregate accuracy deltas (`-0.29` to `-0.45 pp`) do **not** mean zero quantization perturbation — real weight quantization drift is clearly visible inside the raw JSON logs:

* **Why aggregate accuracy stays tight:** Because only `6/128` routed experts activate per layer (`1.03B / 3.59B = 28.8%` of active forward params excl. `embed_tokens`, `24.2%` incl. embeddings), **`71.2%` of active forward compute remains in full BF16/FP32**, and the INT4 routed experts use fine-grained `group_size=64` MSE-clipped scales with 16-bit activations (W4A16).
* **MILU per-item perturbation:** **`562 / 5,500` (`10.22%`) predictions flipped** between BF16 and Marlin, with `mean |Δlogp| = 0.466` nats and `mean KL(BF16 || Marlin) = 0.055` nats across A–D (`n=4,899` all-4 rows). On BF16-correct items, Marlin's 4-way NLL worsened (`0.237 → 0.290`, `+0.053`), while quantization noise slightly softened logit entropy (`0.603 → 0.631` nats). Lower-resource scripts showed small dips (Odia `-2.20 pp`, Tamil `-1.60 pp`).
* **GSM8K reasoning length & truncation shift:** Marlin averaged **`+125` tokens longer** (`1,440 → 1,565` mean tokens/problem), raising 8,192-token truncations from **`5.0%` (`66`) → `6.0%` (`79`)** (non-truncated accuracy: `93.62%` BF16 vs. `94.11%` Marlin).
* **Untested regimes:** Harder long-horizon benchmarks (AIME, GPQA, LiveCodeBench) and long-document token perplexity were not run here and may exhibit larger degradation where small token drifts compound over 10K+ reasoning tokens.

---

## Same-GPU Systems Benchmark (Warmed 3× Median + NVML VRAM)

Measured in [`eval_results/systems_triton_vs_marlin_warmed3x_A10G.json`](eval_results/systems_triton_vs_marlin_warmed3x_A10G.json) on the **exact same `NVIDIA A10` (`22.49 GiB`, `150W` TDP, Modal A10G tier)** at full **`max_model_len=65536`**, after 1 full warmup pass followed by 3 timed repeats (median reported; every context sweep repeat asserts exact `actual_prompt_tokens == ctx` and `n_gen == 65` with `ignore_eos=True`):

| Systems Metric (`max_model_len=65536`) | Unpadded Triton WNA16 | **128-Padded Marlin W4A16** | Marlin Gain |
| :--- | :---: | :---: | :---: |
| **NVML Post-Load / Peak VRAM** | `19.11` / `21.48 GiB` | **`19.16` / `21.68 GiB`** *(of `22.49 GiB`)* | Fits 1× 24 GB |
| **12-Prompt Batch Throughput (3× median)** | `79.73 tok/s` | **`269.37 tok/s`** | **`3.38×` faster** |
| **Decode Speed @ 1K (`1,024` ctx, 3× median)** | `51.66 tok/s` (`19.36 ms` ITL) | **`68.34 tok/s`** (`14.63 ms` ITL) | **`+32.3%` faster** |
| **Decode Speed @ 16K (`16,384` ctx, 3× median)** | `51.51 tok/s` (`19.41 ms` ITL) | **`67.88 tok/s`** (`14.73 ms` ITL) | **`+31.8%` faster** |
| **Decode Speed @ 61K (`61,440` ctx, 3× median)** | `51.36 tok/s` (`19.47 ms` ITL) | **`68.32 tok/s`** (`14.64 ms` ITL) | **`+33.0%` faster, flat 60K** |
| **Cold Prefill TTFT (1K / 16K / 61.4K)** | `255.5 ms` / `4.21 s` / `20.73 s` | **`156.8 ms` / `2.78 s` / `15.30 s`** | **`1.36×–1.63×` faster** |
| **Warm Prefix-Cache Re-Hit TTFT (1K / 16K / 61.4K)** | `251.7 ms` / `129.8 ms` / `337.7 ms` | **`153.2 ms` / `96.0 ms` / `290.2 ms`** | Prefix-cache hit |

---

## Three Engineering Findings & Fixes

1. **Quantized `vllm serve` Blocker in `vllm_patch/eka_v1.py`:**
   Soket's `eka_v1.py` hardcodes `apply_router_weight_on_activation=True` to match Megatron's `weighted_swiglu`, while `vllm-v0.31.0-eka-kernels.patch` asserts `self.quant_dtype is None` inside `TritonExperts`, blocking all quantized MoE backends. Because `down_proj` (`w2`) is linear (`bias=False`), $W_2(p \cdot a) = p \cdot (W_2 a)$ up to 1 BF16 ULP. [`scripts/patch_eka_vllm_quant.py`](scripts/patch_eka_vllm_quant.py) defaults `apply_router_weight_on_activation = (quant_config is None)` (overridable via `EKA_ROUTER_WEIGHT_ON_ACT`), keeping BF16 bit-exact while unlocking quantized `FusedMoE`.
2. **`1344` / `1856` Alignment Discovery & Marlin Unlock:**
   Native expert dimensions (`moe_latent_size=1344 = 21×64`, `moe_intermediate_size=1856 = 29×64`) fail vLLM Marlin's `min_thread_k=128` check (`scripts/probe_marlin.py`), forcing fallback to `TritonWNA16Experts`. Zero-padding expert weights to `(1408, 1920)`, padding activations **after** `fc1_latent_norm` (preserving exact RMSNorm statistics), and slicing back to `1344` **before** `fc2_latent_norm` is exact in real arithmetic (kernel accumulation numerics differ slightly) and unlocks `MarlinExperts` for a **`3.38×` warmed batch speedup**.
3. **Data-Free Language-Agnostic MSE-Clip Quantization (`group_size=64`):**
   Streaming `safe_open` per-group MSE-optimal clipping (`scripts/quantize_eka_w4a16.py`) quantizes all `8,832` routed expert tensors from the unsharded `48.99 GiB` source in ~136 seconds on a single 24 GB GPU without English calibration bias.

---

## Methodology & Caveats

* **GPU hardware naming:** Modal's `A10G` tier reported `NVIDIA A10` (`22.49 GiB`, `150W` TDP) via `nvidia-smi` on all final runs; BF16 ran on `A100-SXM4-80GB` (GSM8K, MILU) and `A100-80GB-PCIe` (HumanEval). Do not compare raw `tok/s` across A100 and A10 runs.
* **Difference vs. Soket's official BF16 card (`92.0%` GSM8K / `95.1%` HumanEval / `49.9%` MILU):** Under our strict `max_tokens=8192` + `reasoning_effort=max` harness, `5.0%` of BF16 GSM8K (`66/1,319`) and `7.6%` of BF16 HumanEval (`50/656`, plus `1` unclosed-`</think>` stop) were scored strictly wrong. On non-truncated traces, BF16 scored `93.62%` GSM8K and `96.70%` HumanEval (`96.86%` also excluding the `1` unclosed-`</think>` stop). Both BF16 and Marlin ran through the identical harness.
* **Warm vs. cold TTFT:** Warm TTFT (`96.0–290.2 ms`) measures a prefix-cache re-hit of an already-prefilled prompt; cold prefill at 16K / 61.4K takes `2.78 s` / `15.30 s` on the 150W A10.
* **Changelog (Dec 4–5, 2026):** Replaced the initial 100-question greedy (`temp=0.0`) GSM8K slice (where `extract_pred_number` had a bug scraping numbers from truncated `<think>` traces) and 290-token PPL smoke test with full strict `1,319` GSM8K, `164×4` isolated HumanEval, `5,500`-q true logprob MILU, and warmed 3× assertion-checked NVML systems benchmarks.

---

## Reproducing Locally & on Modal

```powershell
# 0. Fetch upstream non-weight files (config, tokenizer, vllm_patch) from soketlabs/EKA-1
.\.venv\Scripts\python.exe scripts\fetch_upstream_code.py

# 1. $0 local validation (tiny mock quantizer + adversarial strict eval parser/sandbox tests)
.\.venv\Scripts\python.exe scripts\test_local_mock.py
.\.venv\Scripts\python.exe scripts\test_eval_parsers.py

# 2. Quantize to 128-aligned Marlin W4A16-MoE on Modal (~136s)
.\.venv\Scripts\modal.exe run modal_app.py::download_eka1
.\.venv\Scripts\modal.exe run modal_app.py::quantize_eka1 --pad-to-128

# 3. Run strict benchmarks & warmed 3x same-GPU systems benchmark
.\.venv\Scripts\modal.exe run modal_app.py::eval_gsm8k_full_bf16
.\.venv\Scripts\modal.exe run modal_app.py::eval_gsm8k_full_marlin
.\.venv\Scripts\modal.exe run modal_app.py::eval_humaneval_bf16
.\.venv\Scripts\modal.exe run modal_app.py::eval_humaneval_marlin
.\.venv\Scripts\modal.exe run modal_app.py::eval_milu_bf16
.\.venv\Scripts\modal.exe run modal_app.py::eval_milu_marlin
.\.venv\Scripts\modal.exe run modal_app.py::bench_systems_a10g

# 4. Interactive terminal chat on a single 24GB GPU
.\.venv\Scripts\modal.exe run modal_app.py::chat_eka1
```
