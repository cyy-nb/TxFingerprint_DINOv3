"""Paired bootstrap: two-branch vs three-branch late feature fusion.

Reuses the regularisation strength already chosen on validation by
``15_feature_fusion.py``. Test labels are only used for the final AUC and the
paired bootstrap resampling itself.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(_ROOT / "work" / "cache" / "numba"))

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
CACHE = _ROOT / "work" / "tx_fingerprint" / "02_feature_cache"
DATA = _ROOT / "datasets" / "tx_fingerprint" / "formal_2048_600scene.h5"
SOURCE = _ROOT / "results" / "tx_fingerprint" / "03_results_comparison" / "source"


def load_branch(name: str, feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    stem = CACHE / f"formal_{name}_cls_patch"
    arrays = np.load(stem.with_suffix(".npz"))
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if feature_set == "cls":
        matrix = arrays["cls_out"]
    else:
        matrix = np.concatenate([arrays["cls_out"], arrays["patch_out"]], axis=1)
    return np.asarray(meta["rows"], dtype=np.int64), matrix.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-set", choices=("cls", "cls_patch"), default="cls_patch"
    )
    parser.add_argument(
        "--results",
        default="results/tx_fingerprint/03_results_comparison/source/feature_fusion.json",
    )
    parser.add_argument(
        "--out",
        default="results/tx_fingerprint/03_results_comparison/source/feature_fusion_bootstrap.json",
    )
    args = parser.parse_args()
    results = json.loads((_ROOT / args.results).read_text(encoding="utf-8"))
    branches: dict[str, np.ndarray] = {}
    rows_ref = None
    for name in ("constellation", "raw_iq", "i_only", "q_only"):
        rows, matrix = load_branch(name, args.feature_set)
        if rows_ref is None:
            rows_ref = rows
        elif not np.array_equal(rows, rows_ref):
            raise RuntimeError(f"{name} rows do not match")
        branches[name] = matrix
    assert rows_ref is not None

    with h5py.File(DATA, "r") as handle:
        scene = handle["scene_id"][:].astype(np.int64)[rows_ref]
        split = handle["split"][:].astype(np.int8)[rows_ref]
        condition = np.array([v.decode() for v in handle["condition"][:]])[rows_ref]
        variant = np.array([v.decode() for v in handle["variant"][:]])[rows_ref]

    two = np.concatenate([branches["constellation"], branches["raw_iq"]], axis=1)
    three = np.concatenate(
        [branches["constellation"], branches["i_only"], branches["q_only"]], axis=1
    )
    rng = np.random.default_rng(20261127)
    n_boot = 3000
    boot: dict[tuple[str, str], np.ndarray] = {}
    rows_out: list[dict] = []

    for condition_name in CONDITIONS:
        mask = condition == condition_name
        for feature in FEATURES:
            pos = np.nonzero(mask & (variant == "all_on"))[0]
            lookup = {
                int(scene[i]): i
                for i in np.nonzero(mask & (variant == f"without_{feature}"))[0]
            }
            neg = np.array([lookup[int(scene[i])] for i in pos])
            pair_split = split[pos]
            train, val, test = pair_split == 0, pair_split == 1, pair_split == 2

            def scores(matrix: np.ndarray, strategy: str) -> tuple[np.ndarray, np.ndarray]:
                def stack(part):
                    x = np.concatenate([matrix[pos[part]], matrix[neg[part]]])
                    y = np.concatenate(
                        [np.ones(int(part.sum())), np.zeros(int(part.sum()))]
                    )
                    return x, y

                x_train, y_train = stack(train)
                x_val, y_val = stack(val)
                x_test, y_test = stack(test)
                scaler = StandardScaler().fit(x_train)
                c = float(
                    results["strategies"][condition_name][feature][strategy]["C"]
                )
                model = LogisticRegression(
                    max_iter=5000, C=c, class_weight="balanced"
                ).fit(scaler.transform(x_train), y_train)
                return (
                    model.predict_proba(scaler.transform(x_test))[:, 1],
                    y_test,
                )

            score_two, y_test = scores(two, "late_constellation_iq")
            score_three, _ = scores(three, "late_three_branch")
            count = int(test.sum())
            p2, n2 = score_two[:count], score_two[count:]
            p3, n3 = score_three[:count], score_three[count:]
            labels = np.concatenate([np.ones(count), np.zeros(count)])
            draws = np.empty(n_boot)
            for i in range(n_boot):
                pick = rng.integers(0, count, count)
                draws[i] = roc_auc_score(
                    labels, np.concatenate([p3[pick], n3[pick]])
                ) - roc_auc_score(labels, np.concatenate([p2[pick], n2[pick]]))
            low, high = np.percentile(draws, [2.5, 97.5])
            boot[(condition_name, feature)] = draws
            rows_out.append(
                {
                    "condition": condition_name,
                    "feature": feature,
                    "auc_two": float(roc_auc_score(y_test, score_two)),
                    "auc_three": float(roc_auc_score(y_test, score_three)),
                    "delta": float(draws.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "excludes_zero": bool(low > 0 or high < 0),
                }
            )
            print(
                condition_name,
                feature,
                f"{rows_out[-1]['auc_two']:.4f} -> {rows_out[-1]['auc_three']:.4f}",
                f"Δ={rows_out[-1]['delta']:+.4f} [{low:+.4f},{high:+.4f}]",
                flush=True,
            )

    summary = {}
    for feature in FEATURES:
        mean_draws = np.mean(
            np.stack([boot[(c, feature)] for c in CONDITIONS]), axis=0
        )
        low, high = np.percentile(mean_draws, [2.5, 97.5])
        auc_two = np.mean(
            [r["auc_two"] for r in rows_out if r["feature"] == feature]
        )
        auc_three = np.mean(
            [r["auc_three"] for r in rows_out if r["feature"] == feature]
        )
        summary[feature] = {
            "mean_auc_two": float(auc_two),
            "mean_auc_three": float(auc_three),
            "delta": float(mean_draws.mean()),
            "ci95": [float(low), float(high)],
            "excludes_zero": bool(low > 0 or high < 0),
        }
        print(
            f"{feature}: {auc_two:.4f} -> {auc_three:.4f} "
            f"Δ={mean_draws.mean():+.4f} [{low:+.4f},{high:+.4f}]"
        )

    payload = {
        "protocol": "paired scene bootstrap over test positives/negatives",
        "bootstrap": n_boot,
        "summary": summary,
        "rows": rows_out,
    }
    out = _ROOT / args.out
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
