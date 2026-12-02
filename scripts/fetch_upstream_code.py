"""Fetch only lightweight code/config/patch files from soketlabs/EKA-1 (skips weight shards)."""
from __future__ import annotations

import json
import os
import pathlib
import urllib.error
import urllib.parse
import urllib.request

REPO_ID = "soketlabs/EKA-1"
ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_DIR = ROOT / "upstream"
SKIP_EXTS = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".tar", ".gz", ".zip"}
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap (allows tokenizer.json, skips huge weights)


def load_hf_token() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("HF_TOKEN", "")


def api_get(url: str, token: str) -> bytes:
    headers = {"User-Agent": "eka1-lab-fetcher/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def list_tree(token: str, subpath: str = "") -> list[dict]:
    encoded = urllib.parse.quote(subpath, safe="/")
    suffix = f"/{encoded}" if encoded else ""
    url = f"https://huggingface.co/api/models/{REPO_ID}/tree/main{suffix}?recursive=true"
    raw = api_get(url, token)
    return json.loads(raw.decode("utf-8"))


def main() -> None:
    token = load_hf_token()
    if not token:
        raise SystemExit("HF_TOKEN not found in .env or environment")

    print(f"Listing files in {REPO_ID}...")
    entries = list_tree(token)
    UPSTREAM_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    downloaded = []
    skipped = []

    for entry in entries:
        if entry.get("type") != "file":
            continue
        rel_path = entry["path"]
        size = entry.get("size", 0)
        manifest.append({"path": rel_path, "size": size})
        ext = pathlib.Path(rel_path).suffix.lower()

        if ext in SKIP_EXTS or size > MAX_FILE_BYTES:
            skipped.append((rel_path, size))
            continue

        dest = UPSTREAM_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded_path = urllib.parse.quote(rel_path, safe="/")
        url = f"https://huggingface.co/{REPO_ID}/resolve/main/{encoded_path}"
        data = api_get(url, token)
        dest.write_bytes(data)
        downloaded.append((rel_path, len(data)))
        print(f"  [OK] {rel_path} ({len(data):,} bytes)")

    (UPSTREAM_DIR / "_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nDownloaded {len(downloaded)} files; skipped {len(skipped)} large/weight files.")
    if skipped:
        total_skipped_gb = sum(s for _, s in skipped) / (1024**3)
        print(f"Skipped {len(skipped)} files totaling {total_skipped_gb:.2f} GB:")
        for p, s in skipped[:10]:
            print(f"  [SKIP] {p} ({s / (1024**3):.2f} GB)")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more.")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise SystemExit(f"HTTP {exc.code} {exc.reason}: {body}")
