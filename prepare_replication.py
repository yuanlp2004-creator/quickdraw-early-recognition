"""An additional independent sample for the first-stroke comparison only."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prepare_data import (CLASSES, DATA, candidate_records, drawing_signature, json_file,
                          load_records, pick_unique, raster, sha256, write_records)

PER_CLASS = 600
PREFIX = "first-"
PRIOR = ("", "followup-", "waiting-", "scale-")


def sample(word):
    path = DATA / f"{PREFIX}{word}.ndjson"
    meta = path.with_suffix(".json")
    prior = [DATA / f"{prefix}{word}.ndjson" for prefix in PRIOR]
    hashes = {p.name: sha256(p) for p in prior}
    old = [json.loads(s) for p in prior for s in p.read_text(encoding="utf-8").splitlines()]
    if path.exists() and meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info["sha256"] != sha256(path) or info["excluded_files"] != hashes:
            raise ValueError(f"Changed replication data for {word}")
    else:
        candidates, info = candidate_records(word, windows=6)
        records = pick_unique(candidates, PER_CLASS, old, "first-sample", "first-order")
        write_records(path, records)
        info.update(selected=PER_CLASS, excluded_files=hashes, sha256=sha256(path))
        json_file(meta, info)
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    signatures = {drawing_signature(r["drawing"]) for r in old}
    new = {drawing_signature(r["drawing"]) for r in rows}
    if len(new) != PER_CLASS or new & signatures:
        raise ValueError(f"Duplicate full-drawing geometry for {word}")
    print(word, len(rows), "checked", flush=True)
    return info, [int(r["key_id"]) for r in old]


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(sample, CLASSES))
    prior = {k for _, keys in entries for k in keys}
    records = load_records({"first_test": PER_CLASS}, prefix=PREFIX)["first_test"]
    keys = np.array([int(r["key_id"]) for _, r in records])
    if set(keys) & prior or len(prior) != 121000:
        raise ValueError("Drawing IDs overlap")
    images = np.stack([raster(record["drawing"][:1]) for _, record in records])
    path = DATA / "first_test.npz"
    np.savez(path, x=images, key=keys, y=np.array([y for y, _ in records]))
    json_file(DATA / "first_manifest.json", dict(sources=[d for d, _ in entries],
              prior_ids=len(prior), new_ids=len(keys), raster_sha256=sha256(path)))
    print(path, images.shape, flush=True)


if __name__ == "__main__":
    main()
