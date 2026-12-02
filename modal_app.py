"""Modal GPU runner for EKA-1-24GB (zero idle billing, persistent volume, vLLM 0.31.0+cu129).

Workflow (run in order):
  1. modal run modal_app.py::smoke_test_tiny   # ~$0.01 on L4: validates W4A16 Marlin loading on a tiny 3L RASLNet
  2. modal run modal_app.py::download_eka1     # ~$0.01 on CPU: fast hf_transfer download of 49GB EKA-1 into /vol
  3. modal run modal_app.py::quantize_eka1     # ~$0.08 on L4: streaming W4A16-MoE (gs=64) -> /vol/eka1-w4a16-gs64
  4. modal run modal_app.py::eval_w4a16        # ~$0.10 on L4 (24GB!): quality + 1K..64K VRAM/TTFT/ITL benchmark
  5. modal run modal_app.py::eval_bf16         # ~$0.35 on A100-80GB: BF16 baseline + router-weight ablation
  6. modal run modal_app.py::compare_results   # Free/CPU: prints side-by-side BF16 vs W4A16-24GB table
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import modal

APP_NAME = "eka1-24gb-lab"
VOL_NAME = "eka1-lab-vol"
VOL_PATH = "/vol"
BF16_DIR = f"{VOL_PATH}/eka1-bf16"
W4A16_DIR = f"{VOL_PATH}/eka1-w4a16-gs64"
RESULTS_DIR = f"{VOL_PATH}/results"

ROOT = pathlib.Path(__file__).resolve().parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# CPU-only lightweight image for fast HuggingFace downloads / uploads / comparisons.
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]", "safetensors")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(ROOT / "scripts", remote_path="/app/scripts")
    .add_local_dir(ROOT / "upstream", remote_path="/app/upstream")
    .add_local_file(ROOT / "HF_MODEL_CARD.md", remote_path="/app/HF_MODEL_CARD.md")
)

# Exact Soket EKA-1 vLLM 0.31.0+cu129 stack + hotpatch + our surgical W4A16 quantization patch.
VLLM_WHEEL = (
    "https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
    "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
)
TORCH_INDEX = "https://download.pytorch.org/whl/cu129"
TORCHCODEC = "torchcodec==0.17.0+cu126"
TORCHCODEC_INDEX = "https://download.pytorch.org/whl/cu126"

gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "build-essential")
    .pip_install("packaging", "wheel", "safetensors", "huggingface_hub[hf_transfer]")
    .run_commands(
        f"pip install 'vllm @ {VLLM_WHEEL}' --extra-index-url {TORCH_INDEX}",
        f"pip install --no-deps --force-reinstall --index-url {TORCHCODEC_INDEX} {TORCHCODEC}",
    )
    .add_local_dir(ROOT / "upstream", remote_path="/app/upstream", copy=True)
    .add_local_file(
        ROOT / "scripts" / "patch_eka_vllm_quant.py",
        remote_path="/app/patch_eka_vllm_quant.py",
        copy=True,
    )
    .run_commands(
        "python /app/upstream/vllm_patch/hotpatch_vllm.py --skip-install",
        "python /app/patch_eka_vllm_quant.py",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "EKA_PRINT_ARCH": "0"})
    .add_local_dir(ROOT / "scripts", remote_path="/app/scripts")
)


def _read_local_hf_token() -> str:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                return line.strip().split("=", 1)[1].strip()
    return os.environ.get("HF_TOKEN", "")


@app.function(
    image=cpu_image,
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def _download_eka1(hf_token: str) -> None:
    from huggingface_hub import snapshot_download

    os.makedirs(BF16_DIR, exist_ok=True)
    print(f"Downloading soketlabs/EKA-1 into {BF16_DIR} with hf_transfer...")
    snapshot_download(
        repo_id="soketlabs/EKA-1",
        local_dir=BF16_DIR,
        token=hf_token,
    )
    vol.commit()
    print("Download complete and volume committed!")


@app.function(
    image=gpu_image,
    gpu=["L4", "A10G"],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=1800,
)
def _smoke_test_tiny() -> None:
    """Create a tiny 3-layer (M, E, *) dummy RASLNet, quantize to W4A16, and verify vLLM Marlin runs!"""
    import tempfile

    subprocess.check_call([sys.executable, "/app/upstream/vllm_patch/test_hotpatch.py", "check"])
    sys.path.insert(0, "/app/scripts")
    from quantize_eka_w4a16 import quantize_checkpoint
    from test_local_mock import create_tiny_eka_checkpoint
    from vllm import LLM, SamplingParams

    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "tiny_bf16"
        dst = pathlib.Path(tmp) / "tiny_w4a16"
        create_tiny_eka_checkpoint(src, upstream_dir=pathlib.Path("/app/upstream"))
        stats = quantize_checkpoint(src, dst, group_size=64, method="mse-clip", device="cuda")
        print("Tiny quant stats:", stats)

        llm = LLM(
            model=str(dst),
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=512,
            enforce_eager=True,
        )
        out = llm.generate(
            [{"prompt_token_ids": [1, 10, 20, 30]}],
            SamplingParams(temperature=0.0, max_tokens=8),
        )
        print("SUCCESS! Tiny W4A16 Marlin vLLM output token_ids:", out[0].outputs[0].token_ids)


@app.function(
    image=gpu_image,
    gpu=["A10G", "L4", "T4", "A100-40GB", "A100-80GB"],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=3600,
)
def _quantize_eka1(
    method: str = "mse-clip", group_size: int = 64, pad_to_128: bool = False
) -> None:
    sys.path.insert(0, "/app/scripts")
    from quantize_eka_w4a16 import quantize_checkpoint

    suffix = "-marlin128" if pad_to_128 else ""
    out_dir = f"{VOL_PATH}/eka1-w4a16-{method}-gs{group_size}{suffix}"
    stats = quantize_checkpoint(
        pathlib.Path(BF16_DIR),
        pathlib.Path(out_dir),
        group_size=group_size,
        method=method,
        drop_mtp=True,
        pad_to_128=pad_to_128,
        device="cuda",
    )
    vol.commit()
    print(f"Committed quantized checkpoint to {out_dir}:", stats)


@app.function(
    image=gpu_image,
    gpu=["L4", "A10G"],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=3600,
)
def _eval_w4a16(
    method: str = "mse-clip",
    group_size: int = 64,
    pad_to_128: bool = False,
    max_model_len: int = 65536,
    sweep: str = "1024,4096,16384,32768,61440",
) -> None:
    suffix = "-marlin128" if pad_to_128 else ""
    model_dir = f"{VOL_PATH}/eka1-w4a16-{method}-gs{group_size}{suffix}"
    out_file = f"{RESULTS_DIR}/w4a16_{method}_gs{group_size}{suffix}_24gb.json"
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable,
        "/app/scripts/eval_eka.py",
        "run",
        "--model",
        model_dir,
        "--out",
        out_file,
        "--max-model-len",
        str(max_model_len),
        "--gpu-mem-util",
        "0.91",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "16",
        "--sweep",
        sweep,
    ]
    subprocess.check_call(cmd, env=env)
    vol.commit()


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=65536,
    timeout=3600,
)
def _eval_bf16(
    router_weight_on_act: int = 1,
    max_model_len: int = 65536,
    sweep: str = "1024,4096,16384,32768,61440",
) -> None:
    env = os.environ.copy()
    env["EKA_ROUTER_WEIGHT_ON_ACT"] = str(router_weight_on_act)
    tag = "bf16_exact" if router_weight_on_act else "bf16_postw2"
    out_file = f"{RESULTS_DIR}/{tag}_A100.json"
    cmd = [
        sys.executable,
        "/app/scripts/eval_eka.py",
        "run",
        "--model",
        BF16_DIR,
        "--out",
        out_file,
        "--max-model-len",
        str(max_model_len),
        "--sweep",
        sweep,
    ]
    subprocess.check_call(cmd, env=env)
    vol.commit()


@app.function(
    image=cpu_image,
    volumes={VOL_PATH: vol},
    cpu=2,
    memory=4096,
    timeout=600,
)
def _compare_results(ref_name: str, cand_name: str) -> None:
    cmd = [
        sys.executable,
        "/app/scripts/eval_eka.py",
        "compare",
        f"{RESULTS_DIR}/{ref_name}",
        f"{RESULTS_DIR}/{cand_name}",
    ]
    subprocess.check_call(cmd)


@app.function(
    image=gpu_image,
    gpu=["A10G", "L4"],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=16384,
    timeout=600,
)
def _probe_marlin() -> None:
    subprocess.check_call([sys.executable, "/app/scripts/probe_marlin.py"])


@app.function(
    image=gpu_image,
    gpu=["A10G", "L4"],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=3600,
)
def _eval_gsm8k_w4a16(
    method: str = "mse-clip",
    group_size: int = 64,
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    model_subdir: str | None = None,
) -> None:
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subdir = model_subdir or f"eka1-w4a16-{method}-gs{group_size}"
    model_dir = f"{VOL_PATH}/{subdir}"
    tag = subdir.replace("/", "_")
    out_file = f"{RESULTS_DIR}/gsm8k_{tag}_t{max_tokens}_24gb.json"
    cmd = [
        sys.executable,
        "/app/scripts/eval_gsm8k_indic.py",
        "--model",
        model_dir,
        "--out",
        out_file,
        "--num-gsm8k",
        str(num_gsm8k),
        "--max-tokens",
        str(max_tokens),
        "--max-model-len",
        "8192",
        "--gpu-mem-util",
        "0.91",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "32",
    ]
    subprocess.check_call(cmd, env=env)
    vol.commit()


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=65536,
    timeout=3600,
)
def _eval_gsm8k_bf16(num_gsm8k: int = 100, max_tokens: int = 4096) -> None:
    out_file = f"{RESULTS_DIR}/gsm8k_bf16_t{max_tokens}_A100.json"
    cmd = [
        sys.executable,
        "/app/scripts/eval_gsm8k_indic.py",
        "--model",
        BF16_DIR,
        "--out",
        out_file,
        "--num-gsm8k",
        str(num_gsm8k),
        "--max-tokens",
        str(max_tokens),
        "--max-model-len",
        "8192",
        "--gpu-mem-util",
        "0.90",
    ]
    subprocess.check_call(cmd)
    vol.commit()


@app.local_entrypoint()
def probe_marlin() -> None:
    _probe_marlin.remote()


@app.local_entrypoint()
def eval_gsm8k_w4a16(
    method: str = "mse-clip",
    group_size: int = 64,
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    model_subdir: str = "",
) -> None:
    _eval_gsm8k_w4a16.remote(
        method=method,
        group_size=group_size,
        num_gsm8k=num_gsm8k,
        max_tokens=max_tokens,
        model_subdir=model_subdir or None,
    )


@app.local_entrypoint()
def eval_gsm8k_bf16(num_gsm8k: int = 100, max_tokens: int = 4096) -> None:
    _eval_gsm8k_bf16.remote(num_gsm8k=num_gsm8k, max_tokens=max_tokens)


@app.local_entrypoint()
def smoke_test_tiny() -> None:
    _smoke_test_tiny.remote()


@app.local_entrypoint()
def download_eka1() -> None:
    token = _read_local_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    _download_eka1.remote(token)


@app.local_entrypoint()
def quantize_eka1(
    method: str = "mse-clip", group_size: int = 64, pad_to_128: bool = False
) -> None:
    _quantize_eka1.remote(method=method, group_size=group_size, pad_to_128=pad_to_128)


@app.local_entrypoint()
def eval_w4a16(
    method: str = "mse-clip",
    group_size: int = 64,
    pad_to_128: bool = False,
    max_model_len: int = 65536,
    sweep: str = "1024,4096,16384,32768,61440",
) -> None:
    _eval_w4a16.remote(
        method=method,
        group_size=group_size,
        pad_to_128=pad_to_128,
        max_model_len=max_model_len,
        sweep=sweep,
    )


@app.local_entrypoint()
def eval_bf16(
    router_weight_on_act: int = 1,
    max_model_len: int = 65536,
    sweep: str = "1024,4096,16384,32768,61440",
) -> None:
    _eval_bf16.remote(
        router_weight_on_act=router_weight_on_act,
        max_model_len=max_model_len,
        sweep=sweep,
    )


@app.function(
    image=cpu_image,
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def _upload_hf_marlin(hf_token: str, repo_id: str, model_subdir: str) -> str:
    import shutil
    from huggingface_hub import HfApi

    model_dir = pathlib.Path(f"{VOL_PATH}/{model_subdir}")
    assert model_dir.exists(), f"Checkpoint not found: {model_dir}"

    # Ensure bundled vllm_patch/eka_v1.py includes our surgical quant + Marlin patch
    eka_v1 = model_dir / "vllm_patch" / "eka_v1.py"
    if eka_v1.exists():
        subprocess.check_call(
            [sys.executable, "/app/scripts/patch_eka_vllm_quant.py", "--eka-v1-path", str(eka_v1)]
        )
    # Write clean Model Card as README.md
    shutil.copy2("/app/HF_MODEL_CARD.md", model_dir / "README.md")
    vol.commit()

    api = HfApi(token=hf_token)
    url = api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"Created/verified HF repo: {url}", flush=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=[".cache/**", ".tmp_*", "__pycache__/**", "*.pyc"],
        commit_message="Upload EKA-1 W4A16-MoE Marlin 24GB checkpoint + patched vllm_patch + Model Card",
    )
    print(f"SUCCESS! Uploaded {model_dir} -> https://huggingface.co/{repo_id}", flush=True)
    return f"https://huggingface.co/{repo_id}"


@app.local_entrypoint()
def upload_hf_marlin(
    repo_id: str = "skhmn/EKA-1-W4A16-Marlin-24GB",
    model_subdir: str = "eka1-w4a16-mse-clip-gs64-marlin128",
) -> None:
    token = _read_local_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    url = _upload_hf_marlin.remote(token, repo_id, model_subdir)
    print("Published:", url)


PR_TITLE = (
    "vllm_patch: unlock quantized FusedMoE (W4A16/FP8) + optional lossless 128-aligned Marlin padding"
)

PR_DESCRIPTION = """### Summary

This minimal, backward-compatible patch to `vllm_patch/eka_v1.py` makes two surgical improvements that unlock **single-24GB GPU full-64K-context serving** for EKA-1 with zero impact on unquantized BF16 parity:

1. **Unblock quantized `FusedMoE` kernels (`apply_router_weight_on_activation`):**
   - `eka_v1.py` currently hardcodes `apply_router_weight_on_activation=True` to match Megatron's `weighted_swiglu`, while `vllm-v0.31.0-eka-kernels.patch` asserts `self.quant_dtype is None` inside `TritonExperts`. That prevents any quantized MoE backend (TritonWNA16, Marlin W4A16, FP8, AWQ, GPTQ) from loading.
   - Because `down_proj` (`w2`) is linear with `bias=False`, `w2(p * act) == p * w2(act)` up to 1 BF16 rounding ULP.
   - **Fix:** Default `apply_router_weight_on_activation` to `True` when `quant_config is None` and `False` when quantized (with an `EKA_ROUTER_WEIGHT_ON_ACT=0|1` env override). Unquantized BF16 stays **100% bit-exact** with Megatron and passes `test_hotpatch.py check`.

2. **Optional lossless 128-aligned padding to unlock fused Marlin W4A16 (`3.20x` batch speedup):**
   - EKA-1's native routed expert dims (`moe_latent_size=1344 = 21*64`, `moe_intermediate_size=1856 = 29*64`) are odd multiples of 64, failing vLLM Marlin's `min_thread_k=128` check on both `w13` and `w2` and forcing fallback to `TritonWNA16Experts`.
   - **Fix:** If a quantized checkpoint's `config.json` sets optional `moe_marlin_pad_latent_size` (e.g. `1408`) and `moe_marlin_pad_intermediate_size` (e.g. `1920`), `_LatentProjThenNorm` zero-pads activations **after** `fc1_latent_norm` (preserving exact RMSNorm statistics) and `_LatentNormThenProj` slices back to `1344` **before** `fc2_latent_norm`. When these fields are absent (all standard checkpoints), behavior is a complete no-op.

### Verified Benchmarks (vLLM 0.31.0, full `max_model_len=65536`)

All 24 GB runs were benchmarked on a single **NVIDIA A10G (24 GB)** using a mixed-precision W4A16-MoE checkpoint where all 23 Mamba-2, 6 MLA, 23 shared experts, latent projections/norms, FP32 routers, and 256K `embed_tokens`/`lm_head` (`6.05 GB`, 12.82%) stay untouched BF16/FP32 and only the 23x128 routed experts (`87.18%`) are quantized (`group_size=64`, data-free MSE-clip):

| Metric | Official BF16 (`A100-80GB`) | W4A16 Triton (`1x 24 GB A10G`) | **W4A16 Marlin (`1x 24 GB A10G`)** |
| :--- | :---: | :---: | :---: |
| **Loaded Weight VRAM** | `48.23 GiB` | `17.23 GiB` | **`18.27 GiB`** |
| **MoE Kernel** | Unquantized Triton | `TritonWNA16Experts` | **`MarlinExperts` (Fused CUDA)** |
| **Overall PPL (En/Hi/Hinglish/Code)** | `7.9426` | `8.0256` (`+1.04%`) | **`8.0855` (`+1.80%`)** |
| **Hindi / Python PPL** | `4.8386` / `1.4936` | `4.8571` / `1.4816` | **`4.9120` / `1.4936` (`+0.0000`)** |
| **GSM8K (100-q, `t=4096`, greedy)** | `82/100` (`75/75` fin) | `79/100` (`68/70` fin) | **`83/100` (`71/72 = 98.6%` fin)** |
| **Indic Math (`hi/bn/ta/te/kn`)** | `5/5` | `5/5` | **`5/5`** |
| **12-Prompt Batch Throughput** | `420.78 tok/s` | `69.82 tok/s` | **`223.64 tok/s` (`3.20x` vs Triton)** |
| **Decode Speed (1K -> 61.4K)** | — | `51.65 -> 51.63 tok/s` | **`68.44 -> 67.84 tok/s` (`+32.5%`, flat 60K)** |
| **Warm TTFT (4K / 16K / 61.4K)** | — | `167.6 / 155.5 / 359.8 ms` | **`98.6 / 100.1 / 289.5 ms`** |

*(Side note for future EKA models: choosing 128-aligned `moe_latent_size` / `moe_intermediate_size` at training time unlocks Marlin W4A16 out of the box with zero padding!)*

### Links & Reproducibility
- Quantized Marlin 24 GB checkpoint: https://huggingface.co/skhmn/EKA-1-W4A16-Marlin-24GB
- Quantizer, patch, and raw benchmark JSONs: https://github.com/sukhman31/eka1-24gb
"""


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=600,
)
def _open_soket_pr(hf_token: str, target_repo: str = "soketlabs/EKA-1") -> str:
    import difflib
    import tempfile
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=hf_token)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        orig_path = pathlib.Path(
            hf_hub_download(
                repo_id=target_repo,
                filename="vllm_patch/eka_v1.py",
                local_dir=str(tmp_dir),
                token=hf_token,
            )
        )
        orig_text = orig_path.read_text(encoding="utf-8")
        subprocess.check_call(
            [sys.executable, "/app/scripts/patch_eka_vllm_quant.py", "--eka-v1-path", str(orig_path)]
        )
        patched_text = orig_path.read_text(encoding="utf-8")
        diff = "".join(
            difflib.unified_diff(
                orig_text.splitlines(keepends=True),
                patched_text.splitlines(keepends=True),
                fromfile="a/vllm_patch/eka_v1.py",
                tofile="b/vllm_patch/eka_v1.py",
            )
        )
        print("=== PR DIFF ===\n" + diff, flush=True)
        assert diff.strip(), "Empty diff — patch did not modify eka_v1.py"

        commit_info = api.upload_file(
            path_or_fileobj=str(orig_path),
            path_in_repo="vllm_patch/eka_v1.py",
            repo_id=target_repo,
            repo_type="model",
            commit_message=PR_TITLE,
            commit_description=PR_DESCRIPTION,
            create_pr=True,
        )
        pr_url = getattr(commit_info, "pr_url", None) or str(commit_info)
        print("OPENED PR:", pr_url, flush=True)
        return pr_url


@app.local_entrypoint()
def open_soket_pr(target_repo: str = "soketlabs/EKA-1") -> None:
    token = _read_local_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    pr_url = _open_soket_pr.remote(token, target_repo)
    print("PR URL:", pr_url)


@app.local_entrypoint()
def compare_results(
    ref_name: str = "bf16_exact_A100.json",
    cand_name: str = "w4a16_mse-clip_gs64_L4.json",
) -> None:
    _compare_results.remote(ref_name, cand_name)
