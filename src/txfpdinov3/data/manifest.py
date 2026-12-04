"""Manifest generation and dataset summaries."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from txfpdinov3.constants import SIG53_CLASSES

from .lmdb_dataset import Sig53LMDB, Sig53Record

MANIFEST_FIELDS = ("split", "index", "class_index", "class_name", "snr")


def write_manifest(records: Iterable[Sig53Record], split: str, path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_FIELDS)
        for record in records:
            writer.writerow((split, record.index, record.class_index, record.class_name, record.snr))
            count += 1
    return count


def summarize(
    records_by_split: dict[str, list[Sig53Record]],
    class_names: list[str] | tuple[str, ...] | None = None,
) -> dict:
    names = list(class_names or SIG53_CLASSES)
    summary: dict = {
        "class_names": names,
        "splits": {},
        "total_samples": sum(len(records) for records in records_by_split.values()),
    }
    for split, records in records_by_split.items():
        class_counts = Counter(record.class_index for record in records)
        snr_counts = Counter(record.snr for record in records)
        summary["splits"][split] = {
            "samples": len(records),
            "classes_present": len(class_counts),
            "snr_levels": sorted(snr_counts),
            "class_counts": {
                names[index]: class_counts.get(index, 0) for index in range(len(names))
            },
            "snr_counts": {f"{snr:g}": count for snr, count in sorted(snr_counts.items())},
        }
    return summary


def class_snr_table(records: Iterable[Sig53Record], class_names: list[str] | tuple[str, ...] = SIG53_CLASSES) -> list[list[int]]:
    snr_levels = sorted({record.snr for record in records})
    snr_index = {snr: position for position, snr in enumerate(snr_levels)}
    table = [[0 for _ in snr_levels] for _ in class_names]
    for record in records:
        if 0 <= record.class_index < len(class_names):
            table[record.class_index][snr_index[record.snr]] += 1
    return table


def write_summary(summary: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def write_label_map(path: str | Path, class_names: list[str] | tuple[str, ...] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(class_names or SIG53_CLASSES)
    payload = {
        "class_names": names,
        "class_index_to_name": {str(index): name for index, name in enumerate(names)},
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def infer_splits(
    data_root: str | Path,
    split_dirs: dict[str, str | None],
    limit: int | None = None,
) -> dict[str, Sig53LMDB]:
    root = Path(data_root)
    datasets: dict[str, Sig53LMDB] = {}
    for split, subdir in split_dirs.items():
        if not subdir:
            continue
        path = root / subdir
        if path.is_dir():
            datasets[split] = Sig53LMDB(path)
            if limit is not None:
                print(f"{split}: {len(datasets[split])} samples (scan limited to {limit})")
    if not datasets:
        raise FileNotFoundError(
            f"No Sig53 LMDB splits found under {root}. "
            "Expected subdirectories such as narrowband_impaired_train / narrowband_impaired_val."
        )
    return datasets


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def counters_from_manifest(rows: Iterable[dict]) -> tuple[Counter, Counter]:
    class_counts: Counter = Counter()
    snr_counts: Counter = Counter()
    for row in rows:
        class_counts[int(row["class_index"])] += 1
        snr_counts[float(row["snr"])] += 1
    return class_counts, snr_counts


def split_manifest_rows(rows: Iterable[dict], val_test_fraction: float, seed: int = 42) -> dict[str, list[dict]]:
    """Split an official val manifest into val/test deterministically.

    The holdout is derived from a stable hash of the sample index, so rerunning
    the command produces the same split without storing extra state.
    """
    import hashlib

    buckets: dict[str, list[dict]] = defaultdict(list)
    threshold = int(round(val_test_fraction * 10_000))
    for row in rows:
        key = f"{seed}:{row['index']}".encode("utf-8")
        bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) % 10_000
        buckets["test" if bucket < threshold else "val"].append(row)
    return dict(buckets)
