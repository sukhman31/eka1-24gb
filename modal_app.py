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
    .pip_install("pyarrow")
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
    gpu="A10G",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=14400,
    retries=1,
)
def _eval_gsm8k_w4a16(
    offset: int = 0,
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
    model_subdir: str = "eka1-w4a16-mse-clip-gs64-marlin128",
) -> str:
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    model_dir = f"{VOL_PATH}/{model_subdir}"
    tag = model_subdir.replace("/", "_")
    out_file = (
        f"{RESULTS_DIR}/gsm8k_strict_{tag}_off{offset}_n{num_gsm8k}"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A10G.json"
    )
    cmd = [
        sys.executable,
        "/app/scripts/eval_gsm8k_indic.py",
        "--model",
        model_dir,
        "--out",
        out_file,
        "--offset",
        str(offset),
        "--num-gsm8k",
        str(num_gsm8k),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--reasoning-effort",
        reasoning_effort,
        "--max-model-len",
        str(max_model_len),
        "--gpu-mem-util",
        "0.91",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "16",
    ]
    if offset > 0:
        cmd.append("--skip-indic")
    subprocess.check_call(cmd, env=env)
    vol.commit()
    return out_file


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=65536,
    timeout=14400,
    retries=1,
)
def _eval_gsm8k_bf16(
    offset: int = 0,
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
) -> str:
    out_file = (
        f"{RESULTS_DIR}/gsm8k_strict_bf16_off{offset}_n{num_gsm8k}"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A100.json"
    )
    cmd = [
        sys.executable,
        "/app/scripts/eval_gsm8k_indic.py",
        "--model",
        BF16_DIR,
        "--out",
        out_file,
        "--offset",
        str(offset),
        "--num-gsm8k",
        str(num_gsm8k),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--reasoning-effort",
        reasoning_effort,
        "--max-model-len",
        str(max_model_len),
        "--gpu-mem-util",
        "0.90",
    ]
    if offset > 0:
        cmd.append("--skip-indic")
    subprocess.check_call(cmd)
    vol.commit()
    return out_file


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, cpu=2, memory=4096, timeout=600)
def _merge_gsm8k_shards(shard_files: list[str], merged_out: str) -> str:
    sys.path.insert(0, "/app/scripts")
    from eval_gsm8k_indic import merge_shards

    merge_shards([pathlib.Path(p) for p in shard_files], pathlib.Path(merged_out))
    vol.commit()
    return merged_out


@app.function(
    image=gpu_image,
    gpu="A10G",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=14400,
    retries=1,
)
def _gen_humaneval_w4a16(
    model_subdir: str = "eka1-w4a16-mse-clip-gs64-marlin128",
    limit: int = 164,
    n_samples: int = 4,
    max_tokens: int = 6144,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
) -> tuple[str, str]:
    """GPU-only HumanEval generation. Never executes model code on the /vol container."""
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    model_dir = f"{VOL_PATH}/{model_subdir}"
    tag = model_subdir.replace("/", "_")
    stem = (
        f"humaneval_strict_{tag}_n{limit}x{n_samples}"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A10G"
    )
    raw_file = f"{RESULTS_DIR}/{stem}.raw.jsonl"
    cmd = [
        sys.executable,
        "/app/scripts/eval_humaneval_milu.py",
        "humaneval-gen",
        "--model",
        model_dir,
        "--raw-out",
        raw_file,
        "--limit",
        str(limit),
        "--n-samples",
        str(n_samples),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--reasoning-effort",
        reasoning_effort,
        "--max-model-len",
        str(max_model_len),
        "--gpu-mem-util",
        "0.91",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "16",
    ]
    subprocess.check_call(cmd, env=env)
    vol.commit()
    return stem, pathlib.Path(raw_file).read_text(encoding="utf-8")


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=65536,
    timeout=14400,
    retries=1,
)
def _gen_humaneval_bf16(
    limit: int = 164,
    n_samples: int = 4,
    max_tokens: int = 6144,
    temperature: float = 0.7,
    top_p: float = 1.0,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
) -> tuple[str, str]:
    """GPU-only HumanEval BF16 generation. Never executes model code on the /vol container."""
    stem = (
        f"humaneval_strict_bf16_n{limit}x{n_samples}"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A100"
    )
    raw_file = f"{RESULTS_DIR}/{stem}.raw.jsonl"
    cmd = [
        sys.executable,
        "/app/scripts/eval_humaneval_milu.py",
        "humaneval-gen",
        "--model",
        BF16_DIR,
        "--raw-out",
        raw_file,
        "--limit",
        str(limit),
        "--n-samples",
        str(n_samples),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--reasoning-effort",
        reasoning_effort,
        "--max-model-len",
        str(max_model_len),
        "--gpu-mem-util",
        "0.90",
    ]
    subprocess.check_call(cmd)
    vol.commit()
    return stem, pathlib.Path(raw_file).read_text(encoding="utf-8")


@app.function(
    image=cpu_image,
    cpu=4,
    memory=4096,
    timeout=1800,
    # CRITICAL: NO /vol volume mounted! Untrusted LLM-generated Python cannot touch checkpoints.
)
def _grade_humaneval_isolated(raw_jsonl_text: str, timeout_sec: float = 5.0) -> str:
    import tempfile

    sys.path.insert(0, "/app/scripts")
    from eval_humaneval_milu import grade_humaneval_raw

    with tempfile.TemporaryDirectory() as tmp:
        raw_p = pathlib.Path(tmp) / "raw.jsonl"
        out_p = pathlib.Path(tmp) / "graded.json"
        raw_p.write_text(raw_jsonl_text, encoding="utf-8")
        grade_humaneval_raw(raw_p, out_p, timeout_sec=timeout_sec)
        return out_p.read_text(encoding="utf-8")


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, cpu=1, memory=2048, timeout=300)
def _save_result_to_vol(filename: str, content: str) -> str:
    dst = pathlib.Path(RESULTS_DIR) / filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    vol.commit()
    return str(dst)


@app.function(
    image=gpu_image,
    gpu="A10G",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=7200,
    retries=1,
)
def _eval_milu_w4a16(
    hf_token: str,
    model_subdir: str = "eka1-w4a16-mse-clip-gs64-marlin128",
    per_lang: int = 500,
    mode: str = "logprob",
    enable_thinking: bool = False,
    seed: int = 42,
) -> str:
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_TOKEN"] = hf_token
    model_dir = f"{VOL_PATH}/{model_subdir}"
    tag = model_subdir.replace("/", "_")
    submode = f"chat_{'think' if enable_thinking else 'direct'}" if mode == "chat" else "logprob_v2"
    out_file = f"{RESULTS_DIR}/milu_strict_{tag}_p{per_lang}_{submode}_s{seed}_A10G.json"
    cmd = [
        sys.executable,
        "/app/scripts/eval_humaneval_milu.py",
        "milu",
        "--model",
        model_dir,
        "--out",
        out_file,
        "--per-lang",
        str(per_lang),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--max-tokens",
        "1024" if enable_thinking else "256",
        "--temperature",
        "0.7" if enable_thinking else "0.0",
        "--max-model-len",
        "8192",
        "--gpu-mem-util",
        "0.91",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "32",
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    subprocess.check_call(cmd, env=env)
    vol.commit()
    return out_file


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=65536,
    timeout=7200,
    retries=1,
)
def _eval_milu_bf16(
    hf_token: str,
    per_lang: int = 500,
    mode: str = "logprob",
    enable_thinking: bool = False,
    seed: int = 42,
) -> str:
    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token
    submode = f"chat_{'think' if enable_thinking else 'direct'}" if mode == "chat" else "logprob_v2"
    out_file = f"{RESULTS_DIR}/milu_strict_bf16_p{per_lang}_{submode}_s{seed}_A100.json"
    cmd = [
        sys.executable,
        "/app/scripts/eval_humaneval_milu.py",
        "milu",
        "--model",
        BF16_DIR,
        "--out",
        out_file,
        "--per-lang",
        str(per_lang),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--max-tokens",
        "1024" if enable_thinking else "256",
        "--temperature",
        "0.7" if enable_thinking else "0.0",
        "--max-model-len",
        "8192",
        "--gpu-mem-util",
        "0.90",
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    subprocess.check_call(cmd, env=env)
    vol.commit()
    return out_file


@app.cls(
    image=gpu_image,
    gpu="A10G",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    scaledown_window=180,
    timeout=1800,
)
class Eka1ChatServer:
    """Interactive single-24GB Marlin W4A16 EKA-1 chat server (auto-scales to 0 in 3 min)."""

    @modal.enter()
    def load_model(self) -> None:
        import time as _t
        import torch
        from vllm import LLM

        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        model_dir = f"{VOL_PATH}/eka1-w4a16-mse-clip-gs64-marlin128"
        t0 = _t.perf_counter()
        self.llm = LLM(
            model=model_dir,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=32768,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.91,
            max_num_batched_tokens=1024,
            max_num_seqs=8,
        )
        tok = self.llm.get_tokenizer()
        self.stop_ids = [
            tid
            for t in ("<|user|>", "<|observation|>", "<|system|>")
            if isinstance((tid := tok.convert_tokens_to_ids(t)), int) and tid >= 0
        ]
        self.gpu_name = torch.cuda.get_device_name(0)
        self.load_sec = round(_t.perf_counter() - t0, 1)

    @modal.method()
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        enable_thinking: bool = True,
        reasoning_effort: str = "medium",
    ) -> dict[str, object]:
        import time as _t
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop_token_ids=self.stop_ids,
        )
        chat_kwargs: dict[str, object] = {"enable_thinking": enable_thinking}
        if enable_thinking:
            chat_kwargs["reasoning_effort"] = reasoning_effort

        t0 = _t.perf_counter()
        out = self.llm.chat([messages], sp, chat_template_kwargs=chat_kwargs)[0].outputs[0]
        dt = _t.perf_counter() - t0
        n_tok = len(out.token_ids)
        return {
            "text": out.text,
            "tokens": n_tok,
            "elapsed_sec": round(dt, 2),
            "tok_s": round(n_tok / max(dt, 1e-6), 1),
            "finish_reason": out.finish_reason,
            "gpu": self.gpu_name,
        }


def _trim_chat_history(history: list[dict[str, str]], max_chars: int = 60000) -> None:
    """Drop oldest user/assistant turns if history grows close to max_model_len."""
    while len(history) > 2 and sum(len(m["content"]) for m in history) > max_chars:
        history.pop(0)
        if history and history[0]["role"] == "assistant":
            history.pop(0)


@app.local_entrypoint()
def chat_eka1(
    temperature: float = 0.7,
    max_tokens: int = 2048,
    reasoning_effort: str = "medium",
) -> None:
    """Interactive terminal chat with your 24GB Marlin EKA-1 on Modal (pinned A10G)."""
    server = Eka1ChatServer()
    history: list[dict[str, str]] = []
    show_think = True
    enable_thinking = True
    effort = reasoning_effort
    temp = temperature

    print(
        "\n=== EKA-1-24GB Marlin Interactive Chat (Single 24GB A10G on Modal) ===\n"
        "Commands: /quit | /reset | /think (toggle showing <think>) | "
        "/nothink (toggle thinking mode) | /effort low|medium|high|max | /temp 0.7\n"
        "First message loads the 17.85 GB Marlin weights (~3 min); replies after that are instant!\n",
        flush=True,
    )
    while True:
        try:
            user_msg = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break
        if not user_msg:
            continue
        if user_msg in {"/quit", "/exit", "exit", "quit"}:
            print("Exiting chat (Modal container auto-scales to 0 cleanly).")
            break
        if user_msg == "/reset":
            history.clear()
            print("[History cleared]\n")
            continue
        if user_msg == "/think":
            show_think = not show_think
            print(f"[show_think = {show_think}]\n")
            continue
        if user_msg == "/nothink":
            enable_thinking = not enable_thinking
            print(f"[enable_thinking = {enable_thinking}]\n")
            continue
        if user_msg.startswith("/effort "):
            val = user_msg.split(None, 1)[1].strip().lower()
            if val in {"low", "medium", "high", "max"}:
                effort = val
                print(f"[reasoning_effort = {effort}]\n")
            else:
                print("[Use: /effort low|medium|high|max]\n")
            continue
        if user_msg.startswith("/temp "):
            try:
                temp = float(user_msg.split(None, 1)[1].strip())
                print(f"[temperature = {temp}]\n")
            except ValueError:
                print("[Invalid float]\n")
            continue

        history.append({"role": "user", "content": user_msg})
        _trim_chat_history(history)
        try:
            res = server.generate.remote(
                history,
                temperature=temp,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=effort,
            )
        except Exception as exc:
            history.pop()
            print(f"\n[ERROR calling Modal server: {exc}]\n", flush=True)
            continue

        raw = str(res["text"])
        finish = str(res["finish_reason"])
        if "</think>" in raw:
            think_part, answer_part = raw.split("</think>", 1)
            if show_think:
                print(f"\n[think]\n{think_part.strip()}\n[/think]\n")
            print(f"EKA-1 > {answer_part.strip()}")
            history.append({"role": "assistant", "content": answer_part.strip()})
        elif enable_thinking and finish != "stop":
            print(f"\n[Cut off inside <think> at {res['tokens']} tokens — not added to history]")
            if show_think:
                print(raw.strip()[:800] + ("..." if len(raw) > 800 else ""))
            history.pop()
        else:
            print(f"\nEKA-1 > {raw.strip()}")
            history.append({"role": "assistant", "content": raw.strip()})
        print(
            f"  ({res['gpu']} | {res['tokens']} toks in {res['elapsed_sec']}s = "
            f"{res['tok_s']} tok/s | finish={finish})\n",
            flush=True,
        )


@app.local_entrypoint()
def eval_humaneval_marlin(
    limit: int = 164,
    n_samples: int = 4,
    max_tokens: int = 8192,
    max_model_len: int = 12288,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
) -> None:
    stem, raw_text = _gen_humaneval_w4a16.remote(
        limit=limit,
        n_samples=n_samples,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    graded_json = _grade_humaneval_isolated.remote(raw_text)
    vol_path = _save_result_to_vol.remote(f"{stem}.json", graded_json)
    local_out = ROOT / "eval_results" / f"{stem}.json"
    local_out.write_text(graded_json, encoding="utf-8")
    print(f"Saved isolated-graded HumanEval -> {local_out} and {vol_path}")


@app.local_entrypoint()
def eval_humaneval_bf16(
    limit: int = 164,
    n_samples: int = 4,
    max_tokens: int = 8192,
    max_model_len: int = 12288,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
) -> None:
    stem, raw_text = _gen_humaneval_bf16.remote(
        limit=limit,
        n_samples=n_samples,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    graded_json = _grade_humaneval_isolated.remote(raw_text)
    vol_path = _save_result_to_vol.remote(f"{stem}.json", graded_json)
    local_out = ROOT / "eval_results" / f"{stem}.json"
    local_out.write_text(graded_json, encoding="utf-8")
    print(f"Saved isolated-graded HumanEval BF16 -> {local_out} and {vol_path}")


@app.function(
    image=gpu_image,
    gpu="A10G",
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=32768,
    timeout=3600,
)
def _bench_systems_a10g(repeats: int = 3) -> str:
    """Run warmed-up 3x Triton vs Marlin + NVML VRAM benchmark on the SAME A10G host."""
    import json as _json

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    triton_out = f"{RESULTS_DIR}/systems_triton_warmed{repeats}x_A10G.json"
    marlin_out = f"{RESULTS_DIR}/systems_marlin_warmed{repeats}x_A10G.json"
    combined_out = f"{RESULTS_DIR}/systems_triton_vs_marlin_warmed{repeats}x_A10G.json"

    for label, subdir, out_p in [
        ("triton_unpadded", "eka1-w4a16-mse-clip-gs64", triton_out),
        ("marlin_pad128", "eka1-w4a16-mse-clip-gs64-marlin128", marlin_out),
    ]:
        subprocess.check_call(
            [
                sys.executable,
                "/app/scripts/bench_triton_vs_marlin.py",
                "--model",
                f"{VOL_PATH}/{subdir}",
                "--label",
                label,
                "--out",
                out_p,
                "--repeats",
                str(repeats),
                "--max-model-len",
                "65536",
                "--contexts",
                "1024,16384,61440",
            ],
            env=env,
        )

    t_rep = _json.loads(pathlib.Path(triton_out).read_text(encoding="utf-8"))
    m_rep = _json.loads(pathlib.Path(marlin_out).read_text(encoding="utf-8"))
    speedup = round(m_rep["batch_12_median_tok_s"] / max(t_rep["batch_12_median_tok_s"], 1e-6), 2)
    combined = {
        "benchmark": "systems_triton_vs_marlin_same_gpu",
        "repeats": repeats,
        "warmed_up": True,
        "batch_12_median_speedup_x": speedup,
        "triton": t_rep,
        "marlin": m_rep,
    }
    pathlib.Path(combined_out).write_text(_json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(
        f"\n=== WARMED {repeats}x SAME-GPU SUMMARY ===\n"
        f"  Triton median batch12: {t_rep['batch_12_median_tok_s']} tok/s | "
        f"NVML peak={t_rep['nvml_peak_vram_gib']} GiB\n"
        f"  Marlin median batch12: {m_rep['batch_12_median_tok_s']} tok/s | "
        f"NVML peak={m_rep['nvml_peak_vram_gib']} GiB\n"
        f"  Speedup (Marlin / Triton): {speedup}x",
        flush=True,
    )
    return combined_out


@app.local_entrypoint()
def bench_systems_a10g(repeats: int = 3) -> None:
    out = _bench_systems_a10g.remote(repeats=repeats)
    print("Saved systems comparison:", out)


@app.local_entrypoint()
def eval_milu_marlin(
    per_lang: int = 500, mode: str = "logprob", enable_thinking: bool = False, seed: int = 42
) -> None:
    token = _read_local_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    out = _eval_milu_w4a16.remote(
        token, per_lang=per_lang, mode=mode, enable_thinking=enable_thinking, seed=seed
    )
    print("Saved MILU Marlin:", out)


@app.local_entrypoint()
def eval_milu_bf16(
    per_lang: int = 500, mode: str = "logprob", enable_thinking: bool = False, seed: int = 42
) -> None:
    token = _read_local_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    out = _eval_milu_bf16.remote(
        token, per_lang=per_lang, mode=mode, enable_thinking=enable_thinking, seed=seed
    )
    print("Saved MILU BF16:", out)


@app.local_entrypoint()
def probe_marlin() -> None:
    _probe_marlin.remote()


@app.local_entrypoint()
def eval_gsm8k_pilot_marlin(
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
) -> None:
    """Fast 100-q pilot to verify cap-hit rate <3% before full 1,319 run."""
    out = _eval_gsm8k_w4a16.remote(
        offset=0,
        num_gsm8k=num_gsm8k,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
        max_model_len=max_model_len,
    )
    print("Saved GSM8K pilot Marlin:", out)


@app.local_entrypoint()
def eval_gsm8k_pilot_bf16(
    num_gsm8k: int = 100,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 8192,
) -> None:
    """Fast 100-q BF16 pilot to verify cap-hit rate <3% and ~92% baseline calibration."""
    out = _eval_gsm8k_bf16.remote(
        offset=0,
        num_gsm8k=num_gsm8k,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
        max_model_len=max_model_len,
    )
    print("Saved GSM8K pilot BF16:", out)


@app.local_entrypoint()
def eval_gsm8k_full_marlin(
    max_tokens: int = 8192,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 12288,
    shards: int = 4,
) -> None:
    """Sharded full 1,319-question strict GSM8K on pinned A10G (crash-safe + parallel)."""
    total = 1319
    chunk = (total + shards - 1) // shards
    jobs = []
    for off in range(0, total, chunk):
        n = min(chunk, total - off)
        jobs.append((off, n, max_tokens, temperature, 1.0, seed, reasoning_effort, max_model_len))
    shard_files = list(_eval_gsm8k_w4a16.starmap(jobs))
    merged = (
        f"{RESULTS_DIR}/gsm8k_strict_marlin128_full1319"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A10G.json"
    )
    _merge_gsm8k_shards.remote(shard_files, merged)
    print("Merged full GSM8K Marlin:", merged)


@app.local_entrypoint()
def eval_gsm8k_full_bf16(
    max_tokens: int = 8192,
    temperature: float = 0.7,
    seed: int = 42,
    reasoning_effort: str = "max",
    max_model_len: int = 12288,
    shards: int = 2,
) -> None:
    """Sharded full 1,319-question strict GSM8K BF16 on A100-80GB."""
    total = 1319
    chunk = (total + shards - 1) // shards
    jobs = []
    for off in range(0, total, chunk):
        n = min(chunk, total - off)
        jobs.append((off, n, max_tokens, temperature, 1.0, seed, reasoning_effort, max_model_len))
    shard_files = list(_eval_gsm8k_bf16.starmap(jobs))
    merged = (
        f"{RESULTS_DIR}/gsm8k_strict_bf16_full1319"
        f"_t{max_tokens}_temp{temperature}_s{seed}_{reasoning_effort}_A100.json"
    )
    _merge_gsm8k_shards.remote(shard_files, merged)
    print("Merged full GSM8K BF16:", merged)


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
    "vllm_patch: unlock quantized FusedMoE (W4A16/FP8) + optional 128-aligned Marlin padding"
)

PR_DESCRIPTION = """### Summary

This minimal, backward-compatible patch to `vllm_patch/eka_v1.py` makes two surgical improvements that unlock **single-24GB GPU full-64K-context serving** for EKA-1 with zero impact on unquantized BF16 parity:

1. **Unblock quantized `FusedMoE` kernels (`apply_router_weight_on_activation`):**
   - `eka_v1.py` currently hardcodes `apply_router_weight_on_activation=True` to match Megatron's `weighted_swiglu`, while `vllm-v0.31.0-eka-kernels.patch` asserts `self.quant_dtype is None` inside `TritonExperts`. That prevents any quantized MoE backend (TritonWNA16, Marlin W4A16, FP8, AWQ, GPTQ) from loading.
   - Because `down_proj` (`w2`) is linear with `bias=False`, `w2(p * act) == p * w2(act)` up to 1 BF16 rounding ULP.
   - **Fix:** Default `apply_router_weight_on_activation` to `True` when `quant_config is None` and `False` when quantized (with an `EKA_ROUTER_WEIGHT_ON_ACT=0|1` env override). Unquantized BF16 stays **100% bit-exact** with Megatron and passes `test_hotpatch.py check`.

2. **Optional 128-aligned padding to unlock fused Marlin W4A16 (`3.38x` warmed batch speedup):**
   - EKA-1's native routed expert dims (`moe_latent_size=1344 = 21*64`, `moe_intermediate_size=1856 = 29*64`) are odd multiples of 64, failing vLLM Marlin's `min_thread_k=128` check on both `w13` and `w2` and forcing fallback to `TritonWNA16Experts`.
   - **Fix:** If a quantized checkpoint's `config.json` sets optional `moe_marlin_pad_latent_size` (e.g. `1408`) and `moe_marlin_pad_intermediate_size` (e.g. `1920`), `_LatentProjThenNorm` zero-pads activations **after** `fc1_latent_norm` (preserving exact RMSNorm statistics) and `_LatentNormThenProj` slices back to `1344` **before** `fc2_latent_norm` (exact in real arithmetic; kernel accumulation numerics differ slightly). When these fields are absent (all standard checkpoints), behavior is a complete no-op.

### Links & Verified Strict Benchmarks
- Quantized Marlin 24 GB checkpoint: https://huggingface.co/skhmn/EKA-1-W4A16-Marlin-24GB
- Full strict GSM8K-1319, HumanEval 164x4, MILU-5500, and warmed 3x same-GPU systems JSONs: https://github.com/sukhman31/eka1-24gb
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
