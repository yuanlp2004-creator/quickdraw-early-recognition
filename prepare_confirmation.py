"""Draw additional disjoint calibration and confirmation sets from Quick, Draw!."""
from concurrent.futures import ThreadPoolExecutor
import json

from prepare_data import (CLASSES, DATA, candidate_records, json_file, load_records, pick_unique,
                          render_partition, sha256, write_records)


COUNTS = {"score_val": 100, "confirm": 300}
PREFIX = "followup-"


def sample(word):
    source = DATA / f"{word}.ndjson"
    path = DATA / f"{PREFIX}{word}.ndjson"
    meta = DATA / f"{PREFIX}{word}.json"
    initial_hash = sha256(source)
    if path.exists() and meta.exists():
        details = json.loads(meta.read_text(encoding="utf-8"))
        if details["initial_sha256"] == initial_hash and details["sha256"] == sha256(path):
            return details
    initial = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    candidates, details = candidate_records(word)
    selected = pick_unique(candidates, sum(COUNTS.values()), initial, "followup-sample", "followup-split")
    write_records(path, selected)
    details.update(selected=len(selected), initial_sha256=initial_hash, sha256=sha256(path))
    json_file(meta, details)
    print(f"{word}: {len(selected)} additional independent records", flush=True)
    return details


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        sources = list(pool.map(sample, CLASSES))
    partitions = load_records(COUNTS, prefix=PREFIX)
    initial_keys = {r["key_id"] for partition in load_records().values() for _, r in partition}
    new_keys = {r["key_id"] for partition in partitions.values() for _, r in partition}
    assert len(new_keys) == sum(COUNTS.values()) * len(CLASSES) and initial_keys.isdisjoint(new_keys)
    for split, records in partitions.items():
        render_partition(split, records)
    json_file(DATA / "confirmation_manifest.json", {
        "initial_manifest_sha256": sha256(DATA / "manifest.json"),
        "per_class_split": COUNTS, "sources": sources,
        "raster_sha256": {name: sha256(DATA / f"{name}.npz") for name in partitions},
    })


if __name__ == "__main__":
    main()
