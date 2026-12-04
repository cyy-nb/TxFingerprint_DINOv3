"""Score the mean-power shortcut on the 3000-scene token experiment.

This is a single-feature reference detector, not a second model. It reads the
same HDF5, the same scene-level split and the same matched ``all_on`` versus
``without_X`` pairs as ``22_token_cross_attention.py``.

The power score is ``log10(mean |y|^2)``. Its direction is chosen on the
validation split only, and the 5% PFA threshold is taken from validation
negatives and then frozen for the test split. Reporting an unsigned AUC would
hide a sign flip, so the direction is stored in the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parents[2]
FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


def pair_groups(
    variant: np.ndarray,
    split: np.ndarray,
    scene: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, dict[str, np.ndarray]] = {}
    for split_id, name in ((0, "train"), (1, "val"), (2, "test")):
        by_scene: dict[int, dict[str, int]] = {}
        for index in np.nonzero(split == split_id)[0]:
            by_scene.setdefault(int(scene[index]), {})[str(variant[index])] = int(index)
        scenes = [
            s
            for s, mapping in by_scene.items()
            if "all_on" in mapping
            and all(f"without_{f}" in mapping for f in FEATURES)
        ]
        groups[name] = {
            "scenes": np.asarray(scenes, dtype=np.int64),
            "all_on": np.asarray([by_scene[s]["all_on"] for s in scenes], dtype=np.int64),
            "without": np.asarray(
                [[by_scene[s][f"without_{f}"] for f in FEATURES] for s in scenes],
                dtype=np.int64,
            ),
        }
    return groups


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    margin = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [float(max(0.0, centre - margin)), float(min(1.0, centre + margin))]


def scores_for(power: np.ndarray, group: dict[str, np.ndarray], feature_index: int) -> tuple[np.ndarray, np.ndarray]:
    positives = power[group["all_on"]]
    negatives = power[group["without"][:, feature_index]]
    return positives, negatives


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5")
    parser.add_argument(
        "--out",
        default="results/tx_fingerprint/token_cross_attention/power_baseline.json",
    )
    parser.add_argument("--target-pfa", type=float, default=0.05)
    args = parser.parse_args()

    data_path = _ROOT / args.data
    out_path = _ROOT / args.out

    with h5py.File(data_path, "r") as handle:
        iq = handle["iq"]
        variant = np.array([value.decode() for value in handle["variant"][:]])
        condition = np.array([value.decode() for value in handle["condition"][:]])
        split = np.asarray(handle["split"][:], dtype=np.int8)
        scene = np.asarray(handle["scene_id"][:], dtype=np.int64)

        power = np.empty(len(iq), dtype=np.float64)
        chunk = 4096
        for start in range(0, len(iq), chunk):
            block = np.asarray(iq[start : start + chunk])
            power[start : start + chunk] = np.log10(
                np.mean(np.abs(block.astype(np.complex128)) ** 2, axis=1)
            )

    results: dict[str, dict] = {}
    for condition_name in CONDITIONS:
        rows = np.nonzero(condition == condition_name)[0]
        local = np.full(len(power), -1, dtype=np.int64)
        local[rows] = np.arange(len(rows))
        groups = pair_groups(variant[rows], split[rows], scene[rows])

        condition_result = {"condition": condition_name, "features": {}}
        for feature_index, feature in enumerate(FEATURES):
            val_pos, val_neg = scores_for(power[rows], groups["val"], feature_index)
            train_pos, train_neg = scores_for(power[rows], groups["train"], feature_index)
            test_pos, test_neg = scores_for(power[rows], groups["test"], feature_index)

            val_auc = float(roc_auc_score(
                np.concatenate([np.ones(len(val_pos)), np.zeros(len(val_neg))]),
                np.concatenate([val_pos, val_neg]),
            ))
            direction = 1.0 if val_auc >= 0.5 else -1.0

            # A direction flip must be learned from validation, not chosen on test.
            val_pos, val_neg = val_pos * direction, val_neg * direction
            train_pos, train_neg = train_pos * direction, train_neg * direction
            test_pos, test_neg = test_pos * direction, test_neg * direction

            threshold = float(np.quantile(val_neg, 1.0 - args.target_pfa))
            test_labels = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
            test_scores = np.concatenate([test_pos, test_neg])
            test_auc = float(roc_auc_score(test_labels, test_scores))
            pd_hits = int(np.sum(test_pos > threshold))
            pfa_hits = int(np.sum(test_neg > threshold))

            condition_result["features"][feature] = {
                "auc": test_auc,
                "direction": direction,
                "threshold": threshold,
                "pd": pd_hits / len(test_pos),
                "pfa": pfa_hits / len(test_neg),
                "pd_count": [pd_hits, len(test_pos)],
                "pfa_count": [pfa_hits, len(test_neg)],
                "pd_ci95": wilson_interval(pd_hits, len(test_pos)),
                "pfa_ci95": wilson_interval(pfa_hits, len(test_neg)),
                "train_auc": float(roc_auc_score(
                    np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))]),
                    np.concatenate([train_pos, train_neg]),
                )),
                "val_auc_before_direction": val_auc,
            }
        condition_result["macro_auc"] = float(
            np.mean([v["auc"] for v in condition_result["features"].values()])
        )
        results[condition_name] = condition_result
        print(f"{condition_name}: macro AUC {condition_result['macro_auc']:.4f}", flush=True)

    payload = {
        "protocol": {
            "score": "log10(mean |y|^2) over the 2048 complex samples",
            "direction": "chosen on the validation split; 1.0 or -1.0 per feature/condition",
            "threshold": "validation-negative quantile at 1 - target_pfa",
            "target_pfa": args.target_pfa,
            "data": str(data_path.relative_to(_ROOT)),
            "note": "Single-feature reference only; it does not use DINOv3 features.",
        },
        "conditions": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
