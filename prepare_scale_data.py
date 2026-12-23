"""Expand supervision to 80,000 drawings and reserve a 10,000-drawing final test."""
from concurrent.futures import ThreadPoolExecutor
import json

from prepare_confirmation import PREFIX as FOLLOWUP_PREFIX
from prepare_data import (CAP, CLASSES, DATA, candidate_records, json_file, load_records,
                          pick_unique, render_partition, sha256, write_records)
from prepare_value_data import PREFIX as WAITING_PREFIX


COUNTS = {"additional_train": 5600, "additional_model_val": 100, "final_test": 1000}
PREFIX = "scale-"


def sample(word):
    category = DATA / f"{PREFIX}{word}.ndjson"
    metadata_path = category.with_suffix(".json")
    prior = [DATA / f"{prefix}{word}.ndjson" for prefix in ("", FOLLOWUP_PREFIX, WAITING_PREFIX)]
    excluded = {path.name: sha256(path) for path in prior}
    if category.exists() and metadata_path.exists():
        details = json.loads(metadata_path.read_text(encoding="utf-8"))
        if details["excluded_files"] == excluded and details["sha256"] == sha256(category):
            return details
    previous = [json.loads(line) for path in prior
                for line in path.read_text(encoding="utf-8").splitlines()]
    candidates, details = candidate_records(word, windows=36)
    records = pick_unique(candidates, sum(COUNTS.values()), previous, "scale-sample", "scale-split")
    write_records(category, records)
    details.update(excluded_files=excluded, selected=len(records), sha256=sha256(category))
    json_file(metadata_path, details)
    print(f"{word}: {len(records)} new drawings, {len(candidates)} eligible source IDs", flush=True)
    return details


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        sources = list(pool.map(sample, CLASSES))
    partitions = load_records(COUNTS, prefix=PREFIX)
    original = load_records()
    # The same hardware-independent validation set is used by both enlarged models.
    sets = {"scale_train": original["train"] + partitions["additional_train"],
            "scale_model_val": original["model_val"] + partitions["additional_model_val"],
            "final_test": partitions["final_test"]}
    for split, records in sets.items():
        render_partition(split, records)
    json_file(DATA / "scale_manifest.json", {
        "original_manifest_sha256": sha256(DATA / "manifest.json"),
        "waiting_manifest_sha256": sha256(DATA / "value_manifest.json"),
        "new_per_class_split": COUNTS, "cap": CAP, "sources": sources,
        "raster_sha256": {name: sha256(DATA / f"{name}.npz") for name in sets},
    })


if __name__ == "__main__":
    main()
