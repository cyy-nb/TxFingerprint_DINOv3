"""Score test captures with an existing checkpoint, without retraining.

Same threshold protocol as training: the operating point comes from validation
negatives at the target PFA and is frozen before the single test pass.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch


def project_root() -> Path:
    """Locate the experiment repository from an env var or by walking upward."""
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "scripts" / "tx_fingerprint"
        ).is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
sys.path.insert(0, str(ROOT / "src"))

TRAIN_SCRIPT = ROOT / "scripts" / "tx_fingerprint" / "22_token_cross_attention.py"


def resolve(path: str) -> Path:
    """Send an absolute path through unchanged; anchor a relative one."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_trainer():
    spec = importlib.util.spec_from_file_location("tx_token_trainer", TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--token-stride", type=int, default=1)
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    module = load_trainer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = module.load_cache(resolve(args.cache_dir), args.condition, args.token_stride)

    payload = torch.load(resolve(args.checkpoint), map_location=device)
    if payload.get("condition") != args.condition:
        raise SystemExit(
            f"checkpoint is for {payload.get('condition')!r}, not {args.condition!r}"
        )
    if int(payload.get("tokens_per_branch", -1)) != int(cache["token_count"]):
        raise SystemExit("checkpoint token count does not match cache")

    model = module.CrossAttentionFusion(
        hidden=int(cache["meta"]["hidden_size"]),
        heads=int(payload.get("heads", 6)),
        dropout=0.0,
        token_limit=cache["token_count"],
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    from sklearn.metrics import roc_auc_score

    with h5py.File(resolve(args.data), "r") as handle:
        profile = {
            "profile_id": (
                str(handle.attrs["profile_id"])
                if "profile_id" in handle.attrs
                else None
            ),
            "profile_sha256": (
                str(handle.attrs["profile_sha256"])
                if "profile_sha256" in handle.attrs
                else None
            ),
        }
        if (
            cache["meta"].get("profile_id") != profile["profile_id"]
            or cache["meta"].get("profile_sha256") != profile["profile_sha256"]
        ):
            raise SystemExit("token cache profile does not match the dataset")
        groups = module.scene_groups(cache["rows"], handle)
        result = {"condition": args.condition, "features": {}}
        for feature in module.FEATURES:
            index = module.FEATURES.index(feature)
            val_neg = groups["val"]["without"][:, index]
            val_scores = module.predict(
                model, cache, val_neg, feature, device, args.eval_batch_size
            )
            threshold = float(np.quantile(val_scores, 1.0 - args.target_pfa))

            test_pos = module.predict(
                model,
                cache,
                groups["test"]["all_on"],
                feature,
                device,
                args.eval_batch_size,
            )
            test_neg = module.predict(
                model,
                cache,
                groups["test"]["without"][:, index],
                feature,
                device,
                args.eval_batch_size,
            )
            labels = np.concatenate(
                [np.ones(len(test_pos)), np.zeros(len(test_neg))]
            )
            scores = np.concatenate([test_pos, test_neg])
            tp = int(np.sum(test_pos >= threshold))
            fp = int(np.sum(test_neg >= threshold))
            result["features"][feature] = {
                "auc": float(roc_auc_score(labels, scores)),
                "pd": tp / len(test_pos),
                "pfa": fp / len(test_neg),
                "pd_count": [tp, len(test_pos)],
                "pfa_count": [fp, len(test_neg)],
                "pd_ci95": module.wilson(tp, len(test_pos)),
                "pfa_ci95": module.wilson(fp, len(test_neg)),
                "threshold": threshold,
                "val_pfa": float(np.mean(val_scores >= threshold)),
            }

    result["macro_auc"] = float(
        np.mean([v["auc"] for v in result["features"].values()])
    )
    result["macro_pd"] = float(
        np.mean([v["pd"] for v in result["features"].values()])
    )
    result["macro_pfa"] = float(
        np.mean([v["pfa"] for v in result["features"].values()])
    )
    combined = {
        "conditions": {args.condition: result},
        "protocol": {
            "fusion": "two-way token cross-attention",
            "mode": "inference-only from checkpoint",
            "checkpoint": str(Path(args.checkpoint).as_posix()),
            "token_stride": args.token_stride,
            "tokens_per_branch": cache["token_count"],
            "target_pfa": args.target_pfa,
            "threshold_source": "validation negatives",
            "scoring_mode": "eval (dropout disabled)",
            **profile,
            "conditions": [args.condition],
        },
    }
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
