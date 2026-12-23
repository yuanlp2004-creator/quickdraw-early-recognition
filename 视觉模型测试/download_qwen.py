"""Download the pinned Qwen checkpoint and validate its source SHA-256."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time

import requests


ROOT = Path(__file__).resolve().parent
MIRROR = "https://hf-mirror.com"
WEIGHT = "model.safetensors-00001-of-00001.safetensors"
MODELS = {
    "0.8B": ("2fc06364715b967f1860aea9cf38778875588b17", 1746942600,
             "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696", 8),
    "2B": ("15852e8c16360a2fea060d615a32b45270f8a8fc", 4548221488,
           "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1", 16),
}
AUX = ("config.json", "preprocessor_config.json", "video_preprocessor_config.json",
       "model.safetensors.index.json", "chat_template.jinja", "tokenizer.json",
       "tokenizer_config.json", "merges.txt", "vocab.json", "LICENSE")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url_root, name, dest, weight_bytes, span=None):
    temp = dest.with_suffix(dest.suffix + ".incomplete")
    url = f"{url_root}/{name}"
    for attempt in range(4):
        try:
            headers = {"Accept-Encoding": "identity"}
            params = {"download": "true"}
            if span is not None:
                lo, hi = span
                headers["Range"] = f"bytes={lo}-{hi}"
                params["part"] = f"{lo}-{hi}"
            with requests.get(url, headers=headers, params=params, timeout=(18, 55), stream=True) as response:
                response.raise_for_status()
                if span is not None:
                    assert response.headers.get("Content-Range") == f"bytes {lo}-{hi}/{weight_bytes}"
                with temp.open("wb") as target:
                    for data in response.iter_content(chunk_size=1024 * 1024):
                        target.write(data)
                if span is not None:
                    assert temp.stat().st_size == hi - lo + 1
            temp.replace(dest)
            return
        except (requests.RequestException, OSError, AssertionError) as err:
            if attempt == 3:
                raise
            print(f"Retry {name} {span}: {type(err).__name__}", flush=True)
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=tuple(MODELS), default="0.8B")
    args = parser.parse_args()
    release, size, sha, num_parts = MODELS[args.size]
    model = ROOT / f"Qwen3.5-{args.size}"
    repo = f"Qwen/{model.name}"
    url = f"{MIRROR}/{repo}/resolve/{release}"
    model.mkdir(exist_ok=True)
    target = model / WEIGHT

    def fetch_part(index):
        path = model / f"weights.part{index}"
        lo = size * index // num_parts
        hi = size * (index + 1) // num_parts - 1
        if not path.exists() or path.stat().st_size != hi - lo + 1:
            download(url, WEIGHT, path, size, (lo, hi))
        print(f"{model.name}: checkpoint part {index + 1}/{num_parts} ready", flush=True)
        return path

    with ThreadPoolExecutor(max_workers=min(num_parts, 12)) as pool:
        configs = [pool.submit(download, url, name, model / name, size)
                   for name in AUX if not (model / name).exists()]
        if not target.exists() or digest(target) != sha:
            parts = list(pool.map(fetch_part, range(num_parts)))
            partial = model / "weights.joining"
            with partial.open("wb") as out:
                for part in parts:
                    with part.open("rb") as block:
                        shutil.copyfileobj(block, out, 4 * 1024 * 1024)
            if digest(partial) != sha:
                raise ValueError("Checkpoint SHA256 differs from upstream")
            partial.replace(target)
            for part in parts:
                part.unlink()
        for config in configs:
            config.result()
    metadata = {"repository": repo, "revision": release, "mirror": MIRROR,
                "checkpoint": WEIGHT, "size": size, "sha256": sha}
    (model / "download_verified.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified {size} bytes: {sha}", flush=True)


if __name__ == "__main__":
    main()
