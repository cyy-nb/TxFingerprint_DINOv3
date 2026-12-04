"""Paired bootstrap: decision fusion versus feature fusion.

Both methods use the same validation-selected branch/feature probes and the
same test pairs.  Precomputed decision scores come from
``17_decision_fusion.py``; feature-fusion scores are recomputed here with the
already selected ``C`` and frozen protocol.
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


def load_branch(cache_dir: Path, name: str, feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    stem = cache_dir / f"formal_{name}_cls_patch"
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
        "--data", default="datasets/tx_fingerprint/formal_2048_600scene.h5"
    )
    parser.add_argument(
        "--cache-dir", default="work/tx_fingerprint/02_feature_cache"
    )
    parser.add_argument(
        "--decision",
        default=(
            "results/tx_fingerprint/03_results_comparison/source/"
            "decision_fusion.json"
        ),
    )
    parser.add_argument(
        "--feature",
        default=(
            "results/tx_fingerprint/03_results_comparison/source/"
            "feature_fusion.json"
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--out",
        default=(
            "results/tx_fingerprint/03_results_comparison/source/"
            "decision_fusion_bootstrap.json"
        ),
    )
    args = parser.parse_args()

    decision = json.loads((_ROOT / args.decision).read_text(encoding="utf-8"))
    feature = json.loads((_ROOT / args.feature).read_text(encoding="utf-8"))
    branches: dict[str, np.ndarray] = {}
    rows_ref = None
    for name in ("constellation", "raw_iq", "i_only", "q_only"):
        rows, matrix = load_branch(
            _ROOT / args.cache_dir, name, decision["feature_set"]
        )
        if rows_ref is None:
            rows_ref = rows
        elif not np.array_equal(rows, rows_ref):
            raise RuntimeError(f"{name} cache rows do not match")
        branches[name] = matrix
    assert rows_ref is not None

    with h5py.File(_ROOT / args.data, "r") as handle:
        scene = handle["scene_id"][:].astype(np.int64)[rows_ref]
        split = handle["split"][:].astype(np.int8)[rows_ref]
        condition = np.array(
            [value.decode() for value in handle["condition"][:]]
        )[rows_ref]
        variant = np.array(
            [value.decode() for value in handle["variant"][:]]
        )[rows_ref]

    rng = np.random.default_rng(args.seed)
    draws_by_feature: dict[tuple[str, str], np.ndarray] = {}
    rows_out: list[dict] = []

    for condition_name in CONDITIONS:
        condition_mask = condition == condition_name
        for feature_name in FEATURES:
            positive = np.nonzero(condition_mask & (variant == "all_on"))[0]
            lookup = {
                int(scene[index]): index
                for index in np.nonzero(
                    condition_mask & (variant == f"without_{feature_name}")
                )[0]
            }
            negative = np.array([lookup[int(scene[index])] for index in positive])
            pair_split = split[positive]
            train = pair_split == 0
            val = pair_split == 1
            test = pair_split == 2
            count = int(test.sum())
            labels = np.concatenate([np.ones(count), np.zeros(count)])

            def feature_test_score(names: tuple[str, ...], strategy: str) -> np.ndarray:
                matrix = np.concatenate([branches[name] for name in names], axis=1)

                def stack(part: np.ndarray) -> np.ndarray:
                    return np.concatenate(
                        [matrix[positive[part]], matrix[negative[part]]]
                    )

                x_train = stack(train)
                x_val = stack(val)
                y_train = np.concatenate(
                    [np.ones(int(train.sum())), np.zeros(int(train.sum()))]
                )
                y_val = np.concatenate(
                    [np.ones(int(val.sum())), np.zeros(int(val.sum()))]
                )
                scaler = StandardScaler().fit(x_train)
                c = float(
                    feature["strategies"][condition_name][feature_name][strategy]["C"]
                )
                model = LogisticRegression(
                    max_iter=5000, C=c, class_weight="balanced"
                ).fit(scaler.transform(x_train), y_train)
                # Touch validation labels here only to mirror the frozen
                # protocol; no further model choice is allowed.
                del y_val
                return model.predict_proba(scaler.transform(stack(test)))[:, 1]

            for width, names, feature_strategy in (
                ("two", ("constellation", "raw_iq"), "late_constellation_iq"),
                (
                    "three",
                    ("constellation", "i_only", "q_only"),
                    "late_three_branch",
                ),
            ):
                feature_score = feature_test_score(names, feature_strategy)
                for mode in ("equal", "learned"):
                    strategy = f"{width}_decision_{mode}"
                    decision_score = np.asarray(
                        decision["results"][condition_name][feature_name]["scores"][
                            strategy
                        ]["test"],
                        dtype=np.float64,
                    )
                    auc_decision = float(roc_auc_score(labels, decision_score))
                    auc_feature = float(roc_auc_score(labels, feature_score))
                    draws = np.empty(args.bootstrap)
                    for draw in range(args.bootstrap):
                        pick = rng.integers(0, count, count)
                        bootstrap_labels = np.concatenate(
                            [np.ones(count), np.zeros(count)]
                        )
                        decision_draw = np.concatenate(
                            [decision_score[pick], decision_score[count + pick]]
                        )
                        feature_draw = np.concatenate(
                            [feature_score[pick], feature_score[count + pick]]
                        )
                        draws[draw] = roc_auc_score(
                            bootstrap_labels, decision_draw
                        ) - roc_auc_score(bootstrap_labels, feature_draw)
                    key = (strategy, feature_name)
                    if key not in draws_by_feature:
                        draws_by_feature[key] = np.zeros(
                            (args.bootstrap, len(CONDITIONS))
                        )
                    draws_by_feature[key][
                        :, CONDITIONS.index(condition_name)
                    ] = draws
                    low, high = np.percentile(draws, [2.5, 97.5])
                    rows_out.append(
                        {
                            "condition": condition_name,
                            "feature": feature_name,
                            "strategy": strategy,
                            "auc_feature": auc_feature,
                            "auc_decision": auc_decision,
                            "delta": auc_decision - auc_feature,
                            "ci95": [float(low), float(high)],
                            "excludes_zero": bool(low > 0 or high < 0),
                        }
                    )
                    print(
                        condition_name,
                        feature_name,
                        strategy,
                        f"{auc_feature:.4f} -> {auc_decision:.4f}",
                        f"Δ={auc_decision - auc_feature:+.4f} "
                        f"[{low:+.4f},{high:+.4f}]",
                        flush=True,
                    )

    summary: dict = {}
    for strategy in (
        "two_decision_equal",
        "two_decision_learned",
        "three_decision_equal",
        "three_decision_learned",
    ):
        summary[strategy] = {}
        for feature_name in FEATURES:
            rows = [
                row
                for row in rows_out
                if row["strategy"] == strategy and row["feature"] == feature_name
            ]
            per_condition_draws = draws_by_feature[(strategy, feature_name)]
            mean_draws = per_condition_draws.mean(axis=1)
            low, high = np.percentile(mean_draws, [2.5, 97.5])
            summary[strategy][feature_name] = {
                "mean_auc_feature": float(
                    np.mean([row["auc_feature"] for row in rows])
                ),
                "mean_auc_decision": float(
                    np.mean([row["auc_decision"] for row in rows])
                ),
                "delta": float(mean_draws.mean()),
                "ci95": [float(low), float(high)],
                "excludes_zero": bool(low > 0 or high < 0),
            }

    out = _ROOT / args.out
    out.write_text(
        json.dumps(
            {
                "protocol": (
                    "paired scene bootstrap over identical test pairs; "
                    "decision scores from 17_decision_fusion.py; feature "
                    "scores recomputed with frozen feature-fusion C"
                ),
                "bootstrap": args.bootstrap,
                "summary": summary,
                "rows": rows_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
