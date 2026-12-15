"""Validate artifacts against the shared RF fingerprint contract.

Subcommands check the three handoff points of the pipeline:
  dataset  -> HDF5 produced by rf-signal-synthesis
  cache    -> DINOv3 token cache produced by rf-fingerprint-detect featurize
  result   -> result JSON produced by rf-fingerprint-detect train/score

Exit code is 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "contracts.json"


def load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _labels(dataset) -> np.ndarray:
    values = dataset[:]
    if values.dtype.kind == "S":
        return np.array([v.decode("utf-8") for v in values])
    return values.astype(str)


def check_dataset(path: Path, contract: dict) -> list[str]:
    import h5py

    errors: list[str] = []
    features = contract["features"]
    conditions = contract["conditions"]
    expected_variants = [contract["variants"]["positive"]] + [
        contract["variants"]["negative_prefix"] + f for f in features
    ]

    with h5py.File(path, "r") as handle:
        for name in contract["dataset"]["required_datasets"]:
            if name not in handle:
                errors.append(f"missing dataset: {name}")
        for name in contract["dataset"]["required_attrs"]:
            if name not in handle.attrs:
                errors.append(f"missing attribute: {name}")

        # Provenance format checks do not depend on the rest of the schema, so
        # report malformed metadata even when another required field is absent.
        if "source_pool_sha256" in handle.attrs:
            digest = str(handle.attrs["source_pool_sha256"])
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                errors.append(
                    "source_pool_sha256 must be 64 lowercase hexadecimal characters"
                )

        if errors:
            return errors

        # Profile provenance is optional so datasets produced before profiles
        # existed remain valid, but never accept a partial or malformed record.
        has_id = "profile_id" in handle.attrs
        has_hash = "profile_sha256" in handle.attrs
        if has_id != has_hash:
            errors.append("profile_id and profile_sha256 must be written together")
        if has_hash:
            digest = str(handle.attrs["profile_sha256"])
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                errors.append("profile_sha256 must be 64 lowercase hexadecimal characters")

        variant = _labels(handle["variant"])
        observed = set(variant.tolist())
        if observed != set(expected_variants):
            missing = sorted(set(expected_variants) - observed)
            extra = sorted(observed - set(expected_variants))
            if missing:
                errors.append(f"variant names missing (truncated?): {missing}")
            if extra:
                errors.append(f"unexpected variant names: {extra}")

        scene = handle["scene_id"][:].astype(np.int64)
        condition = _labels(handle["condition"])
        split = handle["split"][:].astype(np.int8)
        base = handle["base_id"][:].astype(np.int64)

        # every scene must carry one split, and one base waveform
        for value in np.unique(scene):
            mask = scene == value
            if np.unique(split[mask]).size != 1:
                errors.append(f"scene {value} spans multiple splits")
                break
            if np.unique(base[mask]).size != 1:
                errors.append(f"scene {value} spans multiple base waveforms")
                break

        # no base waveform may appear in two splits
        pairs = {}
        for b, s in zip(base.tolist(), split.tolist()):
            pairs.setdefault(b, set()).add(s)
        shared = [b for b, s in pairs.items() if len(s) > 1]
        if shared:
            errors.append(f"base waveforms shared across splits: {shared[:5]}")

        # each scene/condition needs exactly the seven detection variants
        keys = {}
        for sc, cd, va in zip(scene.tolist(), condition.tolist(), variant.tolist()):
            keys.setdefault((sc, cd), set()).add(va)
        incomplete = [k for k, v in keys.items() if v != set(expected_variants)]
        if incomplete:
            errors.append(
                f"{len(incomplete)} scene/condition groups lack the 7 variants, "
                f"e.g. {incomplete[:3]}"
            )

        unknown = sorted(set(condition.tolist()) - set(conditions))
        if unknown:
            errors.append(f"unexpected conditions: {unknown}")

        names = _labels(handle["feature_names"])
        if names.tolist() != features:
            errors.append(f"feature_names order mismatch: {names.tolist()}")

        # pairing invariant: all_on activates 6, without_X deactivates only X
        active = handle["fp_active"][:]
        index_of = {f: i for i, f in enumerate(features)}
        for name in expected_variants:
            rows = np.nonzero(variant == name)[0]
            if rows.size == 0:
                continue
            block = active[rows]
            if name == contract["variants"]["positive"]:
                if not np.all(block == 1):
                    errors.append("all_on rows are not fully active")
                    break
            else:
                feature = name[len(contract["variants"]["negative_prefix"]) :]
                expected = np.ones(len(features), dtype=np.int8)
                expected[index_of[feature]] = 0
                if not np.all(block == expected):
                    errors.append(f"{name} does not cancel exactly {feature}")
                    break
    return errors


def check_cache(
    cache_dir: Path,
    condition: str,
    contract: dict,
    data_path: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    patterns = contract["token_cache"]["files"]
    paths = {
        key: cache_dir / value.format(condition=condition)
        for key, value in patterns.items()
    }
    for key, path in paths.items():
        if not path.exists():
            errors.append(f"missing {key} file: {path.name}")
    if errors:
        return errors

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    tokens = np.load(paths["tokens"], mmap_mode="r")
    rows = np.load(paths["rows"])

    for key in ("profile_id", "profile_sha256"):
        meta_value = meta.get(key)
        if meta_value is not None:
            if not isinstance(meta_value, str) or not meta_value:
                errors.append(f"cache meta {key} must be a non-empty string or null")
        if data_path is None:
            continue
    if meta.get("complete") is not True:
        errors.append("cache is not marked complete")
    if meta.get("condition") != condition:
        errors.append(f"meta condition is {meta.get('condition')!r}")
    if rows.ndim != 1 or rows.size != int(meta.get("rows", -1)):
        errors.append(f"row map size {rows.size} != meta rows {meta.get('rows')}")
    if rows.size and (np.any(np.diff(rows) <= 0) or rows.min() < 0):
        errors.append("row map is not strictly increasing")

    duration = int(meta.get("tokens_per_branch", -1))
    branches = len(contract["token_cache"]["branches"])
    hidden = int(meta.get("hidden_size", -1))
    expected = (rows.size, branches, duration, hidden)
    if list(tokens.shape) != list(expected):
        errors.append(f"token shape {tokens.shape} != {expected}")
    if str(tokens.dtype) != contract["token_cache"]["dtype"]:
        errors.append(f"token dtype {tokens.dtype} != contract dtype")

    if data_path is not None:
        import h5py

        with h5py.File(data_path, "r") as handle:
            dataset_profile = {
                key: (
                    str(handle.attrs[key]) if key in handle.attrs else None
                )
                for key in ("profile_id", "profile_sha256")
            }
            for key, value in dataset_profile.items():
                if meta.get(key) != value:
                    errors.append(
                        f"cache {key} {meta.get(key)!r} does not match dataset {value!r}"
                    )
            labels = _labels(handle["condition"])
            expected_rows = np.nonzero(labels == condition)[0].astype(np.int64)
            if expected_rows.size != rows.size or not np.array_equal(
                expected_rows, rows
            ):
                errors.append(
                    f"cache covers {rows.size} of {expected_rows.size} rows for "
                    f"{condition}; a partial cache cannot be used for paired training"
                )

            if rows.size:
                scene = handle["scene_id"][:][rows].astype(np.int64)
                variant = _labels(handle["variant"])[rows]
                expected_variants = {contract["variants"]["positive"]} | {
                    contract["variants"]["negative_prefix"] + f
                    for f in contract["features"]
                }
                groups: dict[int, set[str]] = {}
                for sc, va in zip(scene.tolist(), variant.tolist()):
                    groups.setdefault(sc, set()).add(va)
                incomplete = [
                    sc for sc, names in groups.items() if names != expected_variants
                ]
                if incomplete:
                    errors.append(
                        f"{len(incomplete)} scene(s) in this cache lack the seven "
                        f"paired variants, e.g. {incomplete[:3]}"
                    )
    return errors


def check_result(path: Path, contract: dict) -> list[str]:
    errors: list[str] = []
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in contract["result"]["top_level_keys"]:
        if key not in payload:
            errors.append(f"missing top-level key: {key}")
    if errors:
        return errors

    features = contract["features"]
    for condition, entry in payload["conditions"].items():
        for key in contract["result"]["condition_keys"]:
            if key not in entry:
                errors.append(f"{condition}: missing {key}")
        got = set(entry.get("features", {}))
        if got != set(features):
            errors.append(f"{condition}: feature set mismatch")
            continue
        for feature, values in entry["features"].items():
            for key in contract["result"]["feature_keys"]:
                if key not in values:
                    errors.append(f"{condition}/{feature}: missing {key}")
            for key in ("auc", "pd", "pfa"):
                if key not in values:
                    errors.append(f"{condition}/{feature}: missing {key}")
                    continue
                if not 0.0 <= float(values[key]) <= 1.0:
                    errors.append(f"{condition}/{feature}: {key} out of [0,1]")
        for macro, key in (
            ("macro_auc", "auc"),
            ("macro_pd", "pd"),
            ("macro_pfa", "pfa"),
        ):
            # A hand-edited or truncated result can drop a macro field; report
            # it as a schema error instead of raising KeyError, which would turn
            # a diagnosable artifact fault into an opaque validator crash.
            if macro not in entry:
                errors.append(f"{condition}: missing {macro}")
                continue
            expected = float(np.mean([v[key] for v in entry["features"].values()]))
            if abs(float(entry[macro]) - expected) > 1e-9:
                errors.append(f"{condition}: {macro} does not match feature mean")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dataset = sub.add_parser("dataset", help="validate a generated HDF5 dataset")
    p_dataset.add_argument("path", type=Path)

    p_cache = sub.add_parser("cache", help="validate one condition token cache")
    p_cache.add_argument("cache_dir", type=Path)
    p_cache.add_argument("--condition", required=True)
    p_cache.add_argument(
        "--data",
        type=Path,
        help="dataset the cache was built from; enables coverage and pairing checks",
    )

    p_result = sub.add_parser("result", help="validate a result JSON file")
    p_result.add_argument("path", type=Path)

    args = parser.parse_args()
    contract = load_contract()

    if args.command == "dataset":
        errors = check_dataset(args.path, contract)
        label = f"dataset {args.path.name}"
    elif args.command == "cache":
        errors = check_cache(
            args.cache_dir, args.condition, contract, args.data
        )
        label = f"cache {args.condition}"
    else:
        errors = check_result(args.path, contract)
        label = f"result {args.path.name}"

    if errors:
        print(f"FAIL {label}")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"OK {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
