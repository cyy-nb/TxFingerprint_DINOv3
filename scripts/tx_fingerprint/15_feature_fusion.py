"""Late feature fusion: encode each input form separately, then combine.

Compares three fusion strategies on the same split, frozen backbone and probe:

* ``constellation``             : density only (single form)
* ``raw_iq``                    : I/Q only (single form)
* ``constellation+raw_iq``      : late fusion of the two form-specific features
* ``constellation+i_only+q_only``: late fusion of three form-specific features
* ``constellation_iq``          : early fusion (the original three-channel image)

Each branch is standardised with statistics fitted on the training split only.
The concatenated vector is much wider than the per-branch vector, so the
regularisation strength is chosen on the validation split and then frozen
before the test split is scored.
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
FEATURE_LABELS = {
    "iq_amplitude": "IQ 幅度",
    "iq_phase": "IQ 相位",
    "dc_offset": "DC 偏置",
    "cfo": "CFO",
    "phase_noise": "相位噪声",
    "nonlinear_amplifier": "功放非线性",
}
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
CONDITION_LABELS = {
    "awgn": "AWGN",
    "rayleigh": "瑞利",
    "rician_k0": "莱斯 K=0",
    "rician_k6": "莱斯 K=6",
    "rician_k12": "莱斯 K=12",
}


def load_branch(
    cache_dir: Path, name: str, feature_set: str
) -> tuple[np.ndarray, np.ndarray]:
    stem = cache_dir / f"formal_{name}_cls_patch"
    arrays = np.load(stem.with_suffix(".npz"))
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if feature_set == "cls":
        matrix = arrays["cls_out"]
    else:
        matrix = np.concatenate([arrays["cls_out"], arrays["patch_out"]], axis=1)
    return np.asarray(meta["rows"], dtype=np.int64), matrix.astype(np.float32)


def concatenate(branches: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([branches[name] for name in names], axis=1)


def fit_and_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    c_values: tuple[float, ...],
) -> dict:
    """Standardise per branch, pick regularisation on validation, score test."""
    scaler = StandardScaler().fit(x_train)
    x_train_s = scaler.transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)

    best_c = c_values[0]
    best_val = -np.inf
    for c in c_values:
        model = LogisticRegression(
            max_iter=5000, C=c, class_weight="balanced"
        ).fit(x_train_s, y_train)
        score = float(roc_auc_score(y_val, model.predict_proba(x_val_s)[:, 1]))
        if score > best_val:
            best_val, best_c = score, c

    model = LogisticRegression(
        max_iter=5000, C=best_c, class_weight="balanced"
    ).fit(x_train_s, y_train)
    val_score = model.predict_proba(x_val_s)[:, 1]
    test_score = model.predict_proba(x_test_s)[:, 1]
    return {
        "val_auc": best_val,
        "C": best_c,
        "test_score": test_score,
        "val_score": val_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/tx_fingerprint/formal_2048_600scene.h5")
    parser.add_argument("--cache-dir", default="work/tx_fingerprint/02_feature_cache")
    parser.add_argument(
        "--out",
        default="results/tx_fingerprint/03_results_comparison/source/feature_fusion.json",
    )
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument(
        "--feature-set",
        choices=("cls", "cls_patch"),
        default="cls_patch",
        help="cls uses only the CLS vector; cls_patch concatenates CLS and patch mean",
    )
    args = parser.parse_args()

    cache_dir = _ROOT / args.cache_dir
    available = {
        path.name[len("formal_") : -len("_cls_patch.npz")]
        for path in cache_dir.glob("formal_*_cls_patch.npz")
    }

    strategies: dict[str, tuple[str, ...]] = {
        "constellation": ("constellation",),
        "raw_iq": ("raw_iq",),
        "early_fusion": ("constellation_iq",),
        "late_constellation_iq": ("constellation", "raw_iq"),
    }
    if {"i_only", "q_only"} <= available:
        strategies["i_only"] = ("i_only",)
        strategies["q_only"] = ("q_only",)
        strategies["late_three_branch"] = ("constellation", "i_only", "q_only")
    else:
        print("i_only/q_only caches missing; skipping the three-branch strategy")

    needed = sorted({name for branches in strategies.values() for name in branches})
    rows_ref = None
    branches: dict[str, np.ndarray] = {}
    for name in needed:
        rows, matrix = load_branch(cache_dir, name, args.feature_set)
        if rows_ref is None:
            rows_ref = rows
        elif not np.array_equal(rows, rows_ref):
            raise RuntimeError(f"{name} rows do not match")
        branches[name] = matrix
    assert rows_ref is not None

    with h5py.File(_ROOT / args.data, "r") as handle:
        scene = handle["scene_id"][:].astype(np.int64)[rows_ref]
        split = handle["split"][:].astype(np.int8)[rows_ref]
        condition = np.array([v.decode() for v in handle["condition"][:]])[rows_ref]
        variant = np.array([v.decode() for v in handle["variant"][:]])[rows_ref]

    c_values = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    rng = np.random.default_rng(args.seed)
    payload: dict = {
        "protocol": (
            "late fusion of frozen DINOv3 features; per-branch train-only "
            "standardisation; C chosen on validation; test scored once"
        ),
        "target_pfa": args.target_pfa,
        "strategies": {},
    }
    boot: dict[tuple[str, str], np.ndarray] = {}

    for condition_name in CONDITIONS:
        condition_mask = condition == condition_name
        payload["strategies"][condition_name] = {}
        for feature in FEATURES:
            pos = np.nonzero(condition_mask & (variant == "all_on"))[0]
            lookup = {
                int(scene[i]): i
                for i in np.nonzero(condition_mask & (variant == f"without_{feature}"))[0]
            }
            neg = np.array([lookup[int(scene[i])] for i in pos])
            pair_split = split[pos]
            train = pair_split == 0
            val = pair_split == 1
            test = pair_split == 2
            payload["strategies"][condition_name][feature] = {}
            scores: dict[str, dict] = {}

            for strategy, names in strategies.items():
                matrix = concatenate(branches, names)

                def stack(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    x = np.concatenate([matrix[pos[mask]], matrix[neg[mask]]])
                    y = np.concatenate(
                        [np.ones(int(mask.sum())), np.zeros(int(mask.sum()))]
                    )
                    return x, y

                x_train, y_train = stack(train)
                x_val, y_val = stack(val)
                x_test, y_test = stack(test)
                result = fit_and_score(
                    x_train, y_train, x_val, y_val, x_test, c_values
                )
                threshold = float(
                    np.quantile(result["val_score"][y_val == 0], 1.0 - args.target_pfa)
                )
                pos_test = result["test_score"][y_test == 1]
                neg_test = result["test_score"][y_test == 0]
                entry = {
                    "auc": float(roc_auc_score(y_test, result["test_score"])),
                    "val_auc": float(result["val_auc"]),
                    "C": float(result["C"]),
                    "pd": float((pos_test >= threshold).mean()),
                    "pfa": float((neg_test >= threshold).mean()),
                }
                payload["strategies"][condition_name][feature][strategy] = entry
                scores[strategy] = {"pos": pos_test, "neg": neg_test}

            count = len(scores["constellation"]["pos"])
            labels = np.concatenate([np.ones(count), np.zeros(count)])
            for strategy in strategies:
                if strategy == "constellation":
                    continue
                draws = np.empty(args.bootstrap)
                for i in range(args.bootstrap):
                    pick = rng.integers(0, count, count)
                    auc_base = roc_auc_score(
                        labels,
                        np.concatenate(
                            [
                                scores["constellation"]["pos"][pick],
                                scores["constellation"]["neg"][pick],
                            ]
                        ),
                    )
                    auc_new = roc_auc_score(
                        labels,
                        np.concatenate(
                            [scores[strategy]["pos"][pick], scores[strategy]["neg"][pick]]
                        ),
                    )
                    draws[i] = auc_new - auc_base
                boot[(strategy, condition_name, feature)] = draws

    summary: dict = {}
    for strategy in strategies:
        summary[strategy] = {}
        for feature in FEATURES:
            per_condition = [
                payload["strategies"][c][feature][strategy]["auc"] for c in CONDITIONS
            ]
            entry = {
                "mean_auc": float(np.mean(per_condition)),
                "per_condition": {
                    c: payload["strategies"][c][feature][strategy]["auc"]
                    for c in CONDITIONS
                },
            }
            if strategy != "constellation":
                draws = np.mean(
                    np.stack(
                        [boot[(strategy, c, feature)] for c in CONDITIONS]
                    ),
                    axis=0,
                )
                low, high = np.percentile(draws, [2.5, 97.5])
                entry["delta_vs_constellation"] = float(draws.mean())
                entry["ci95"] = [float(low), float(high)]
                entry["excludes_zero"] = bool(low > 0 or high < 0)
            summary[strategy][feature] = entry
        summary[strategy]["macro_auc"] = float(
            np.mean([summary[strategy][f]["mean_auc"] for f in FEATURES])
        )
    payload["summary"] = summary

    out = _ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("macro AUC")
    for strategy in strategies:
        print(f"  {strategy:28s} {summary[strategy]['macro_auc']:.4f}")
    for feature in FEATURES:
        print(feature)
        for strategy in strategies:
            entry = summary[strategy][feature]
            if strategy == "constellation":
                print(f"  {strategy:28s} {entry['mean_auc']:.4f}")
            else:
                low, high = entry["ci95"]
                print(
                    f"  {strategy:28s} {entry['mean_auc']:.4f} "
                    f"Δ={entry['delta_vs_constellation']:+.4f} "
                    f"[{low:+.4f},{high:+.4f}]"
                )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
