"""Read a local Sig53 source and record its relationship to paired IQ captures."""

from __future__ import annotations

import csv
import json
import pickle
import re
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path

import h5py
import lmdb
import numpy as np

from txfpdinov3.constants import SIG53_CLASSES

from .lmdb_dataset import Sig53LMDB


SAMPLE_RATE_HZ = 1_000_000
PROVENANCE_FILE = "sig53_provenance.csv"
PROVENANCE_FIELDS = (
    "row_index", "scene_id", "base_id", "condition", "variant", "experiment_split",
    "sig53_release", "sig53_lmdb_relpath", "sig53_split", "sig53_index", "source_iq_sha256",
    "profile_id", "profile_sha256", "fp_mask",
)
EXPERIMENT_SPLITS = ("train", "val", "test")


def _source_files(root: Path) -> tuple[Path, Path, dict, tuple[str, ...]]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Sig53 数据待就绪：{root}")
    descriptor = root / "sig53.json"
    if not descriptor.is_file():
        raise ValueError(
            f"Sig53 数据待就绪：缺少 {descriptor}。请记录 release、variant=clean、train_lmdb，"
            "以及 sample_rate_hz=1000000 或 normalized_iq=true。"
        )
    metadata = json.loads(descriptor.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Sig53 descriptor must be a JSON object: {descriptor}")
    release = metadata.get("release")
    train_lmdb = metadata.get("train_lmdb")
    if not isinstance(release, str) or not release.strip() or not isinstance(train_lmdb, str) or not train_lmdb:
        raise ValueError(f"Sig53 descriptor requires release and train_lmdb: {descriptor}")
    if metadata.get("variant") != "clean":
        raise ValueError("Sig53 requires the documented clean training split")
    source_rate = metadata.get("sample_rate_hz")
    if source_rate != SAMPLE_RATE_HZ and not (source_rate is None and metadata.get("normalized_iq") is True):
        raise ValueError("Sig53 requires 1 MHz IQ or documented normalized IQ without a physical sample rate")
    split_path = (root / train_lmdb).resolve()
    if root not in split_path.parents or Path(train_lmdb).is_absolute():
        raise ValueError("Sig53 train_lmdb must be a relative directory within the dataset root")
    data_file = split_path / "data.mdb"
    if not data_file.is_file() or data_file.resolve().parent != split_path:
        raise ValueError(f"Sig53 training LMDB is missing or outside its split: {data_file}")
    raw_names = metadata.get("class_names", SIG53_CLASSES)
    if not isinstance(raw_names, (list, tuple)) or not raw_names or any(
        not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in raw_names
    ) or len(set(raw_names)) != len(raw_names):
        raise ValueError("Sig53 class_names must list unique modulation identifiers in LMDB label order")
    return root, data_file, metadata, tuple(raw_names)


@lru_cache(maxsize=4)
def _label_counts(data_file: Path, class_names: tuple[str, ...], file_identity: tuple[int, int]) -> dict[str, int]:
    with Sig53LMDB(data_file.parent, class_names) as split:
        counts = Counter(row.class_name for row in split.iter_labels())
    stat = data_file.stat()
    if (stat.st_size, stat.st_mtime_ns) != file_identity or not counts.keys() <= set(class_names):
        raise ValueError("Sig53 labels changed during inventory or contain an undeclared class")
    return dict(counts)


def read_inventory(root: Path) -> dict:
    """Describe the mounted clean training split without reading IQ payloads."""
    root, data_file, metadata, class_names = _source_files(root)
    stat = data_file.stat()
    try:
        with Sig53LMDB(data_file.parent, class_names) as split:
            total = len(split)
    except lmdb.Error as error:
        raise ValueError(f"Cannot open Sig53 LMDB {data_file.parent}: {error}") from error
    generation = metadata.get("generation") or {}
    counts = generation.get("class_counts") if isinstance(generation, dict) else None
    if not isinstance(counts, dict) or not counts.keys() <= set(class_names) or any(
        type(value) is not int or value < 0 for value in counts.values()
    ) or sum(counts.values()) != total:
        try:
            counts = _label_counts(data_file, class_names, (stat.st_size, stat.st_mtime_ns))
        except (lmdb.Error, pickle.UnpicklingError, TypeError) as error:
            raise ValueError(f"Cannot read Sig53 labels in {data_file.parent}: {error}") from error
    return {
        "root": str(root), "release": metadata["release"].strip(), "variant": metadata["variant"],
        "split": "train", "samples": total, "sample_rate_hz": metadata.get("sample_rate_hz"),
        "normalized_iq": metadata.get("normalized_iq") is True,
        "iq_length": generation.get("iq_samples_per_record")
        if isinstance(generation, dict) else None,
        "class_counts": {name: counts[name] for name in class_names if counts.get(name, 0)},
    }


def read_sample(root: Path, index: int) -> tuple[dict, np.ndarray]:
    """Read one original record by LMDB index without running the experiment."""
    _, data_file, metadata, class_names = _source_files(root)
    try:
        with Sig53LMDB(data_file.parent, class_names) as split:
            if not 0 <= index < len(split):
                raise IndexError(f"Sig53 index must be between 0 and {len(split) - 1}")
            iq, class_index, snr = split[index]
            if not np.isfinite(iq).all():
                raise ValueError(f"Sig53 index {index} contains invalid IQ values")
            return {
                "sig53_index": index, "split": "train", "release": metadata["release"].strip(),
                "modulation": split.class_name(class_index), "class_index": class_index,
                "snr_db": float(snr) if np.isfinite(snr) else None, "iq_length": len(iq),
            }, iq
    except (lmdb.Error, pickle.UnpicklingError, EOFError, TypeError) as error:
        raise ValueError(f"Cannot read Sig53 index {index}: {error}") from error


def read_selection(
    root: Path, count: int, length: int, seed: int, modulation: str = "qpsk", *,
    indices: list[int] | tuple[int, ...] | None = None,
) -> tuple[np.ndarray, dict]:
    """Read one modulation by seeded selection or explicit LMDB indices."""
    root, data_file, metadata, class_names = _source_files(root)
    split_path = data_file.parent
    modulation = modulation.strip().lower()
    if modulation not in class_names:
        raise ValueError(f"Unknown Sig53 modulation: {modulation}")
    if count < 1 or length < 1 or seed < 0:
        raise ValueError("Sig53 selection requires a positive scene count and length and a nonnegative seed")
    if indices is not None and (len(indices) != count or len(set(indices)) != count):
        raise ValueError("Sig53 needs one distinct source index per scene")

    initial_stat = data_file.stat()
    samples = []
    waveforms = []
    effective_hashes = set()
    try:
        with Sig53LMDB(split_path, class_names) as split:
            target = class_names.index(modulation)
            if count > len(split):
                raise ValueError(f"Sig53 needs {count} records but the split contains only {len(split)}")
            if indices is not None and any(type(index) is not int or not 0 <= index < len(split) for index in indices):
                raise ValueError(f"Sig53 indices must be between 0 and {len(split) - 1}")
            candidates = indices if indices is not None else np.random.default_rng(seed).permutation(len(split))
            for index in candidates:
                class_index, snr = split.read_label(index)
                if class_index != target:
                    if indices is not None:
                        raise ValueError(f"Sig53 index {index} is {split.class_name(class_index)}, expected {modulation}")
                    continue
                source = split.read_iq(index)
                if len(source) < length or not np.isfinite(source).all():
                    continue
                prefix = np.asarray(source[:length], dtype="<c8")
                with np.errstate(over="ignore", under="ignore"):
                    power = np.mean(np.abs(prefix) ** 2)
                if not np.isfinite(power) or power <= 0:
                    continue
                effective_hash = sha256((prefix / np.sqrt(power)).tobytes()).hexdigest()
                if effective_hash in effective_hashes:
                    continue
                effective_hashes.add(effective_hash)
                samples.append({
                    "base_id": len(samples), "sig53_index": int(index), "class_index": int(class_index),
                    "modulation": modulation, "source_snr_db": float(snr) if np.isfinite(snr) else None,
                    "source_iq_sha256": sha256(np.asarray(source, dtype="<c8").tobytes()).hexdigest(),
                })
                waveforms.append(prefix.copy())
                if len(samples) == count:
                    break
    except (lmdb.Error, IndexError, pickle.UnpicklingError, EOFError, TypeError) as error:
        raise ValueError(f"Cannot read Sig53 training LMDB {split_path}: {error}") from error
    if len(samples) != count:
        raise ValueError(f"Sig53 requires {count} distinct usable clean {modulation} samples, found {len(samples)}")
    final_stat = data_file.stat()
    if (initial_stat.st_size, initial_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError("Sig53 training LMDB changed during selection")

    matrix = np.stack(waveforms)
    provenance = {
        "schema_version": 1,
        "source": "sig53",
        "sig53_root": str(root),
        "sig53_release": metadata["release"].strip(),
        "sig53_split": "train",
        "sig53_lmdb_relpath": split_path.relative_to(root).as_posix(),
        "lmdb_size_bytes": initial_stat.st_size,
        "lmdb_mtime_ns": initial_stat.st_mtime_ns,
        "source_sample_rate_hz": metadata.get("sample_rate_hz"),
        "effective_sample_rate_hz": SAMPLE_RATE_HZ,
        "selection_seed": seed,
        "source_count": count,
        "iq_length": length,
        "waveform_sha256": sha256(matrix.tobytes()).hexdigest(),
        "samples": samples,
    }
    if indices is not None:
        provenance["requested_indices"] = list(indices)
    provenance["selection_sha256"] = sha256(
        json.dumps(provenance, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return matrix, provenance


def write_pool(pool: Path, matrix: np.ndarray, source: dict) -> None:
    pool.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(pool, "w") as handle:
        handle.create_dataset("iq", data=matrix)
        handle.attrs.update(modulation=source["samples"][0]["modulation"], source="sig53", sample_rate_hz=SAMPLE_RATE_HZ)
    pool.with_suffix(".json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")


def provenance_rows(dataset: h5py.File, source: dict):
    samples = source["samples"]
    if len(samples) != source["source_count"] or [sample["base_id"] for sample in samples] != list(range(len(samples))):
        raise ValueError("Invalid Sig53 base_id mapping")
    keys = ("scene_id", "base_id", "condition", "variant", "split", "fp_mask")
    profile_id = str(dataset.attrs["profile_id"])
    profile_sha256 = str(dataset.attrs["profile_sha256"])
    splits_by_source = {}
    used_bases = set()
    for row_index, values in enumerate(zip(*(dataset[key][:] for key in keys), strict=True)):
        scene_id, base_id, condition, variant, split, mask = values
        if not 0 <= base_id < len(samples) or not 0 <= split < len(EXPERIMENT_SPLITS):
            raise ValueError(f"Invalid Sig53 base_id or experiment split at row {row_index}")
        sample = samples[base_id]
        source_key = (source["sig53_lmdb_relpath"], sample["sig53_index"])
        for key in (source_key, sample["source_iq_sha256"]):
            if splits_by_source.setdefault(key, split) != split:
                raise ValueError(f"Sig53 source appears in multiple experiment splits at row {row_index}")
        used_bases.add(int(base_id))
        yield (
            str(row_index), str(scene_id), str(base_id), condition.decode(), variant.decode(), EXPERIMENT_SPLITS[split],
            source["sig53_release"], source["sig53_lmdb_relpath"], source["sig53_split"], str(sample["sig53_index"]),
            sample["source_iq_sha256"], profile_id, profile_sha256, mask.decode(),
        )
    if used_bases != set(range(len(samples))):
        raise ValueError("Dataset does not cover the selected Sig53 sources")


def write_provenance(dataset: Path, source: dict, destination: Path) -> None:
    with h5py.File(dataset, "r") as handle, destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(PROVENANCE_FIELDS)
        writer.writerows(provenance_rows(handle, source))


def validate_provenance(dataset: Path, pool: Path, destination: Path, selection_sha256: str) -> None:
    source = json.loads(pool.with_suffix(".json").read_text(encoding="utf-8"))
    recorded = source.pop("selection_sha256")
    digest = sha256(json.dumps(source, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if source["source"] != "sig53" or recorded != selection_sha256 or digest != selection_sha256:
        raise ValueError("Sig53 source mapping does not match the approved selection")
    dataset_metadata = json.loads(dataset.with_suffix(".json").read_text(encoding="utf-8"))
    expected_source = {key: value for key, value in source.items() if key != "samples"}
    expected_source["selection_sha256"] = recorded
    if dataset_metadata["baseband_source"] != expected_source:
        raise ValueError("Dataset metadata does not match the approved Sig53 source")
    with h5py.File(pool, "r") as handle:
        iq = handle["iq"]
        modulation = handle.attrs.get("modulation")
        if not modulation or {sample["modulation"] for sample in source["samples"]} != {modulation}:
            raise ValueError("Sig53 source pool modulation does not match its source mapping")
        if iq.shape != (source["source_count"], source["iq_length"]) or iq.dtype != np.dtype("<c8"):
            raise ValueError("Sig53 source pool has unexpected IQ shape or dtype")
        matrix_digest = sha256()
        for start in range(0, len(iq), 128):
            matrix_digest.update(iq[start:start + 128].tobytes())
        if matrix_digest.hexdigest() != source["waveform_sha256"]:
            raise ValueError("Sig53 source pool waveform hash mismatch")

    with h5py.File(dataset, "r") as handle, destination.open(newline="", encoding="utf-8") as stream:
        if handle.attrs.get("modulation") != modulation:
            raise ValueError("Dataset modulation does not match the Sig53 source pool")
        if handle.attrs.get("source_pool_sha256") != source["waveform_sha256"]:
            raise ValueError("Dataset does not reference the validated Sig53 source pool")
        rows = csv.reader(stream)
        if next(rows, []) != list(PROVENANCE_FIELDS):
            raise ValueError("Sig53 provenance CSV has an invalid header")
        for expected in provenance_rows(handle, source):
            if next(rows, None) != list(expected):
                raise ValueError(f"Sig53 provenance CSV mismatch at dataset row {expected[0]}")
        if next(rows, None) is not None:
            raise ValueError("Sig53 provenance CSV contains extra rows")
        with destination.open("rb") as data:
            if dataset_metadata["provenance"] != {
                "path": destination.name, "rows": len(handle["iq"]), "sha256": file_digest(data, "sha256").hexdigest(),
            }:
                raise ValueError("Dataset metadata does not match the Sig53 provenance CSV")
