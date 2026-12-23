"""Sample disjoint data for fitting and testing the waiting-value policy."""
from concurrent.futures import ThreadPoolExecutor
import json

from prepare_confirmation import COUNTS as CONFIRM_COUNTS, PREFIX as CONFIRM_PREFIX
from prepare_data import (CAP, CLASSES, DATA, candidate_records, json_file, load_records,
                          pick_unique, render_partition, sha256, write_records)


COUNTS = {"value_fit": 1200, "value_val": 200, "value_test": 600}
PREFIX = "waiting-"


def sample(word):
    category = DATA / f"{PREFIX}{word}.ndjson"
    metadata_path = category.with_suffix(".json")
    previous_files = [DATA / f"{name}{word}.ndjson" for name in ("", CONFIRM_PREFIX)]
    previous_hashes = {path.name: sha256(path) for path in previous_files}
    if category.exists() and metadata_path.exists():
        details = json.loads(metadata_path.read_text(encoding="utf-8"))
        if details["excluded_files"] == previous_hashes and details["sha256"] == sha256(category):
            return details
    previous = [json.loads(line) for path in previous_files
                for line in path.read_text(encoding="utf-8").splitlines()]
    candidates, details = candidate_records(word)
    selected = pick_unique(candidates, sum(COUNTS.values()), previous,
                           "waiting-sample", "waiting-split")
    write_records(category, selected)
    details.update(excluded_files=previous_hashes, selected=len(selected), sha256=sha256(category))
    json_file(metadata_path, details)
    print(f"{word}: {len(selected)} additional drawings", flush=True)
    return details


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        sources = list(pool.map(sample, CLASSES))
    partitions = load_records(COUNTS, prefix=PREFIX)
    occupied = {r["key_id"] for split in load_records().values() for _, r in split}
    occupied.update(r["key_id"] for split in load_records(CONFIRM_COUNTS, CONFIRM_PREFIX).values()
                    for _, r in split)
    for split, records in partitions.items():
        keys = {record["key_id"] for _, record in records}
        if not occupied.isdisjoint(keys):
            raise ValueError(f"Overlapping keys in {split}")
        occupied.update(keys)
        render_partition(split, records)
    json_file(DATA / "value_manifest.json", {
        "original_manifest_sha256": sha256(DATA / "manifest.json"),
        "calibration_manifest_sha256": sha256(DATA / "confirmation_manifest.json"),
        "per_class_split": COUNTS, "cap": CAP, "sources": sources,
        "raster_sha256": {name: sha256(DATA / f"{name}.npz") for name in partitions},
    })


if __name__ == "__main__":
    main()
