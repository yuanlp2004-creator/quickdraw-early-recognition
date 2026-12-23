"""Sample Google Quick, Draw! raw vectors and render only observed strokes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw
import requests


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ("bear", "bird", "butterfly", "cat", "crab", "dog", "elephant", "fish", "panda", "rabbit")
CN_CLASSES = ("熊", "鸟", "蝴蝶", "猫", "螃蟹", "狗", "象", "鱼", "熊猫", "兔子")
SOURCE = "https://storage.googleapis.com/quickdraw_dataset/full/raw/"
CAP, SIZE = 8, 48
WINDOWS, WINDOW_BYTES = 12, 4 * 1024 * 1024
SPLIT_COUNTS = {"train": 2400, "model_val": 100, "policy_val": 200, "test": 300}


def json_file(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def get_range(url, lo, hi, expected_total=None):
    for attempt in range(4):
        try:
            response = requests.get(
                url, params={"window": f"{lo}-{hi}"},
                headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"},
                timeout=(12, 45), stream=True,
            )
            with response:
                response.raise_for_status()
                content_range = response.headers.get("Content-Range", "")
                prefix, total = content_range.rsplit("/", 1)
                if response.status_code != 206 or prefix != f"bytes {lo}-{hi}":
                    raise ValueError(f"Unexpected response {response.status_code}: {content_range}")
                total = int(total)
                if expected_total is not None and total != expected_total:
                    raise ValueError(f"Source length changed for {url}")
                data = response.content
                if len(data) != hi - lo + 1:
                    raise ValueError(f"Short response for {url}")
                return data, total, response.headers.get("x-goog-generation")
        except (requests.RequestException, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not read {url} bytes {lo}-{hi}") from error
            time.sleep(2 ** attempt)


def priority(purpose, key):
    return hashlib.sha256(f"quickdraw-course-v1/{purpose}/{key}".encode()).digest()


def candidate_records(word, windows=WINDOWS, window_bytes=WINDOW_BYTES):
    url = SOURCE + quote(word) + ".ndjson"
    _, total, generation = get_range(url, 0, 0)
    starts = [i * (total - window_bytes) // (windows - 1) for i in range(windows)]
    if any(b - a < window_bytes for a, b in zip(starts, starts[1:])):
        raise ValueError(f"Source too small for distinct windows: {word}")
    candidates = {}
    seen_records = 0
    for lo in starts:
        hi = lo + window_bytes - 1
        data, _, observed_generation = get_range(url, lo, hi, total)
        if observed_generation != generation:
            raise ValueError(f"Source generation changed for {word}")
        lines = data.split(b"\n")
        if lo:
            lines = lines[1:]
        lines = lines[:-1]
        for line in lines:
            record = json.loads(line)
            seen_records += 1
            if record["word"] != word or not record["recognized"]:
                continue
            drawing = [[stroke[0], stroke[1]] for stroke in record["drawing"]
                       if len(stroke[0]) and len(stroke[0]) == len(stroke[1])]
            if drawing and all(np.isfinite(axis).all() for stroke in drawing for axis in stroke):
                key = record["key_id"]
                candidates[key] = {"key_id": key, "word": word, "drawing": drawing}
    details = {"word": word, "url": url, "generation": generation,
               "source_bytes": total, "window_bytes": window_bytes, "window_starts": starts,
               "candidate_records": seen_records, "recognized_valid_keys": len(candidates)}
    return candidates, details


def drawing_signature(drawing):
    coords = np.concatenate([np.array(s).T for s in drawing])
    scale = max(float(np.ptp(coords, axis=0).max()), 1.0)
    return (tuple(len(x) for x, _ in drawing),
            np.rint((coords - coords.min(axis=0)) * (1024 / scale)).astype("<i2").tobytes())


def pick_unique(candidates, count, initial, sample_salt, split_salt):
    selected = []
    signatures = {drawing_signature(r["drawing"]) for r in initial}
    used = {r["key_id"] for r in initial}
    for key in sorted(candidates.keys() - used, key=lambda key: priority(sample_salt, key)):
        candidate = candidates[key]
        signature = drawing_signature(candidate["drawing"])
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(candidate)
        if len(selected) == count:
            return sorted(selected, key=lambda r: priority(split_salt, r["key_id"]))
    raise ValueError(f"Only {len(selected)} valid new unique drawings")


def write_records(path, records):
    with path.with_suffix(".partial").open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
    path.with_suffix(".partial").replace(path)


def sample_category(word):
    path = DATA / f"{word}.ndjson"
    metadata_path = DATA / f"{word}.json"
    if path.exists() and metadata_path.exists():
        details = json.loads(metadata_path.read_text(encoding="utf-8"))
        if details["sha256"] == sha256(path):
            return details
    candidates, details = candidate_records(word)
    needed = sum(SPLIT_COUNTS.values())
    selected = pick_unique(candidates, needed, [], "sample", "split")
    write_records(path, selected)
    details.update(selected=needed, sha256=sha256(path))
    json_file(metadata_path, details)
    print(f"{word:10s} {len(candidates):5d} usable records, {needed} sampled", flush=True)
    return details


def raster(strokes):
    points = [np.asarray(stroke, dtype=np.float64).T for stroke in strokes]
    all_points = np.concatenate(points)
    middle = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
    scale = (SIZE - 9) / max(float(np.ptp(all_points, axis=0).max()), 1.0)
    supersample = 2
    image = Image.new("L", (SIZE * supersample,) * 2)
    draw = ImageDraw.Draw(image)
    radius = 1.5
    for stroke in points:
        points_hr = ((stroke - middle) * scale + (SIZE - 1) / 2) * supersample
        xy = [tuple(point) for point in points_hr]
        if len(xy) > 1:
            draw.line(xy, fill=255, width=4, joint="curve")
        for x, y in (xy[0], xy[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def load_records(counts=SPLIT_COUNTS, prefix=""):
    partitions = {split: [] for split in counts}
    seen = set()
    for label, word in enumerate(CLASSES):
        with (DATA / f"{prefix}{word}.ndjson").open(encoding="utf-8") as source:
            for split, count in counts.items():
                for _ in range(count):
                    record = json.loads(next(source))
                    key = record["key_id"]
                    if key in seen or record["word"] != word:
                        raise ValueError(f"Invalid or duplicate key {key}")
                    seen.add(key)
                    partitions[split].append((label, record))
            if next(source, None) is not None:
                raise ValueError(f"Unexpected extra records: {word}")
    return partitions


def render_partition(split, records):
    path = DATA / f"{split}.npz"
    images = np.empty((len(records), CAP, SIZE, SIZE), dtype=np.uint8)
    labels, lengths, keys = [], [], []
    for index, (label, record) in enumerate(records):
        strokes = record["drawing"]
        end = min(len(strokes), CAP)
        for t in range(end):
            images[index, t] = raster(strokes[:t + 1])
        images[index, end:] = images[index, end - 1]
        labels.append(label)
        lengths.append(len(strokes))
        keys.append(int(record["key_id"]))
    np.savez(path.with_suffix(".partial.npz"), x=images, y=np.array(labels),
             length=np.array(lengths), key=np.array(keys))
    path.with_suffix(".partial.npz").replace(path)
    print(split, images.shape, flush=True)


def main():
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        sources = list(pool.map(sample_category, CLASSES))
    partitions = load_records()
    for split, records in partitions.items():
        render_partition(split, records)
    json_file(DATA / "manifest.json", {
        "copyright": "Google, Inc.; Quick, Draw! Dataset; CC BY 4.0",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "https://github.com/googlecreativelab/quickdraw-dataset",
        "classes": CLASSES, "per_class_split": SPLIT_COUNTS, "cap": CAP, "canvas": SIZE,
        "sources": sources,
        "raster_sha256": {split: sha256(DATA / f"{split}.npz") for split in partitions},
    })


if __name__ == "__main__":
    main()
