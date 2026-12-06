"""Two-branch token-level cross-attention detector.

Protocol:

* Branch A is the constellation-density image.
* Branch B is the raw-I/raw-Q image.
* Both frozen DINOv3 encoders provide all 784 spatial patch tokens.
* A two-way cross-attention block lets each branch read the other's tokens.
* Per-branch learned query tokens then attend over the updated patch tokens.
* Six sigmoid heads detect the six transmitter fingerprints.

The task is presence detection, not device classification. For each feature the
positive is ``all_on`` and the paired negative is ``without_X`` from the same
scene. Only that feature's loss is active for a ``without_X`` sample; the other
five labels are masked. Validation negatives set a 5% PFA threshold, which is
frozen before one test pass.

``--token-stride`` exists only for a fast pipeline smoke test. The formal run
uses stride 1, i.e. all 784 spatial tokens from each branch.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

_ROOT = Path(__file__).resolve().parents[2]
FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        dropout: float,
        queries_per_branch: int = 4,
        token_limit: int | None = None,
    ) -> None:
        super().__init__()
        self.constellation_norm = nn.LayerNorm(hidden)
        self.iq_norm = nn.LayerNorm(hidden)
        self.constellation_to_iq = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.iq_to_constellation = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.constellation_out = nn.LayerNorm(hidden)
        self.iq_out = nn.LayerNorm(hidden)
        self.constellation_ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.iq_ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.cross_norm = nn.LayerNorm(hidden)
        self.iq_cross_norm = nn.LayerNorm(hidden)
        self.constellation_queries = nn.Parameter(
            torch.randn(1, queries_per_branch, hidden) * 0.02
        )
        self.iq_queries = nn.Parameter(
            torch.randn(1, queries_per_branch, hidden) * 0.02
        )
        self.constellation_pool = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.iq_pool = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2 * queries_per_branch),
            nn.Linear(hidden * 2 * queries_per_branch, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(FEATURES)),
        )
        self.token_limit = token_limit

    def forward(
        self, constellation: torch.Tensor, iq: torch.Tensor
    ) -> torch.Tensor:
        c = self.constellation_norm(constellation)
        q = self.iq_norm(iq)
        c_cross = self.constellation_to_iq(c, q, q, need_weights=False)[0]
        q_cross = self.iq_to_constellation(q, c, c, need_weights=False)[0]
        c = self.constellation_out(c + c_cross)
        q = self.iq_out(q + q_cross)
        c = self.cross_norm(c + self.constellation_ffn(c))
        q = self.iq_cross_norm(q + self.iq_ffn(q))
        c_queries = self.constellation_queries.expand(c.shape[0], -1, -1)
        q_queries = self.iq_queries.expand(q.shape[0], -1, -1)
        c_summary = self.constellation_pool(
            c_queries, c, c, need_weights=False
        )[0]
        q_summary = self.iq_pool(q_queries, q, q, need_weights=False)[0]
        pooled = torch.cat(
            [
                c_summary.reshape(c.shape[0], -1),
                q_summary.reshape(q.shape[0], -1),
            ],
            dim=-1,
        )
        return self.head(pooled)


def load_cache(cache_dir: Path, condition: str, stride: int) -> dict:
    tokens = np.load(
        cache_dir / f"{condition}_tokens_fp16.npy", mmap_mode="r"
    )
    cls = np.load(cache_dir / f"{condition}_cls_fp16.npy", mmap_mode="r")
    rows = np.load(cache_dir / f"{condition}_rows.npy")
    meta = json.loads(
        (cache_dir / f"{condition}_meta.json").read_text(encoding="utf-8")
    )
    grid = int(meta["patch_grid"][0])
    if stride > 1:
        keep = np.arange(0, grid, stride)
        index = (keep[:, None] * grid + keep[None, :]).reshape(-1)
        tokens = np.asarray(tokens[:, :, index, :])
    return {
        "tokens": tokens,
        "cls": cls,
        "rows": rows,
        "meta": meta,
        "grid": grid,
        "token_count": int(tokens.shape[2]),
    }


def batch_tokens(
    cache: dict, scene_rows: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    stacked = torch.from_numpy(
        np.asarray(cache["tokens"][scene_rows], dtype=np.float16)
    ).to(device, non_blocking=True)
    return stacked[:, 0].float(), stacked[:, 1].float()


def scene_groups(
    cache_rows: np.ndarray,
    handle: h5py.File,
) -> dict[str, dict[str, np.ndarray]]:
    """Return one seven-capture group per scene and split.

    Group order is ``all_on`` followed by the six ``without_X`` captures. This
    is exactly the same paired protocol as scoring each feature separately, but
    the shared ``all_on`` capture is encoded once per scene instead of six
    times.
    """
    scene = handle["scene_id"][:][cache_rows].astype(np.int64)
    variant = np.array([v.decode() for v in handle["variant"][:]])[cache_rows]
    split = handle["split"][:][cache_rows].astype(np.int8)
    groups = {}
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
            "all_on": np.asarray(
                [by_scene[s]["all_on"] for s in scenes], dtype=np.int64
            ),
            "without": np.asarray(
                [
                    [by_scene[s][f"without_{f}"] for f in FEATURES]
                    for s in scenes
                ],
                dtype=np.int64,
            ),
        }
    return groups


def group_batch(
    group: dict[str, np.ndarray],
    scene_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten a batch of scenes into seven rows plus labels and masks."""
    rows = []
    labels = []
    masks = []
    lookups = {
        int(scene): i for i, scene in enumerate(group["scenes"])
    }
    for scene in scene_ids:
        i = lookups[int(scene)]
        rows.append(group["all_on"][i])
        labels.append(np.ones(len(FEATURES), dtype=np.float32))
        masks.append(np.ones(len(FEATURES), dtype=np.float32))
        for feature_index in range(len(FEATURES)):
            rows.append(group["without"][i, feature_index])
            negative = np.zeros(len(FEATURES), dtype=np.float32)
            active_feature = np.zeros(len(FEATURES), dtype=np.float32)
            active_feature[feature_index] = 1.0
            labels.append(negative)
            masks.append(active_feature)
    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(labels, dtype=np.float32),
        np.asarray(masks, dtype=np.float32),
    )


def train_model(
    cache: dict,
    pairs: dict,
    device: torch.device,
    args,
) -> tuple[nn.Module, dict]:
    model = CrossAttentionFusion(
        hidden=int(cache["meta"]["hidden_size"]),
        heads=args.heads,
        dropout=args.dropout,
        token_limit=cache["token_count"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    rng = np.random.default_rng(args.seed)
    best_state = None
    best_auc = -math.inf
    best_epoch = 0
    bad_epochs = 0
    history = []
    epochs_completed = 0

    for epoch in range(args.epochs):
        model.train()
        losses = []
        order = rng.permutation(len(pairs["train"]["scenes"]))
        for start in range(0, len(order), args.batch_size):
            scene_ids = pairs["train"]["scenes"][
                order[start : start + args.batch_size]
            ]
            rows, labels, masks = group_batch(pairs["train"], scene_ids)
            c, q = batch_tokens(cache, rows, device)
            logits = model(c, q)
            target = torch.from_numpy(labels).to(device)
            mask = torch.from_numpy(masks).to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            loss = (loss * mask).sum() / mask.sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        epochs_completed = epoch + 1
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"loss {np.mean(losses):.4f}",
            flush=True,
        )

        entry = {"epoch": epochs_completed, "train_loss": float(np.mean(losses))}
        if args.early_stop_patience > 0:
            # Inference-side scoring must run with dropout disabled. Leaving the
            # model in train() mode makes validation scores depend on random
            # dropout masks, which corrupts early stopping.
            model.eval()
            val_auc, val_by_feature = validation_macro_auc(
                model,
                cache,
                pairs["val"],
                device,
                args.eval_batch_size,
            )
            model.train()
            improved = val_auc > best_auc + args.min_delta
            entry.update(
                {
                    "val_macro_auc": val_auc,
                    "val_auc_by_feature": val_by_feature,
                    "is_best": bool(improved),
                }
            )
            print(
                f"epoch {epochs_completed} val macro AUC {val_auc:.4f}"
                + (" (best)" if improved else ""),
                flush=True,
            )
            if improved:
                best_auc = val_auc
                best_epoch = epochs_completed
                bad_epochs = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                bad_epochs += 1
                if bad_epochs >= args.early_stop_patience:
                    print(
                        f"early stop after {epochs_completed} epochs; "
                        f"best epoch {best_epoch}",
                        flush=True,
                    )
                    history.append(entry)
                    break
        history.append(entry)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    training = {
        "epochs_completed": epochs_completed,
        "best_epoch": best_epoch,
        "best_val_macro_auc": (
            float(best_auc) if best_state is not None else None
        ),
        "early_stop_patience": args.early_stop_patience,
        "min_delta": args.min_delta,
        "history": history,
    }
    return model, training


@torch.inference_mode()
def predict_all(
    model: nn.Module,
    cache: dict,
    rows: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    output = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        c, q = batch_tokens(cache, chunk, device)
        output.append(model(c, q).float().cpu().numpy())
    return np.concatenate(output)


def predict(
    model: nn.Module,
    cache: dict,
    rows: np.ndarray,
    feature: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    index = FEATURES.index(feature)
    return predict_all(model, cache, rows, device, batch_size)[:, index]


def validation_macro_auc(
    model: nn.Module,
    cache: dict,
    group: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> tuple[float, dict[str, float]]:
    positives = group["all_on"]
    negatives = group["without"].reshape(-1)
    rows = np.concatenate([positives, negatives])
    scores = predict_all(model, cache, rows, device, batch_size)
    positive_count = len(positives)
    by_feature = {}
    for index, feature in enumerate(FEATURES):
        feature_negatives = scores[
            positive_count + index :: len(FEATURES), index
        ]
        labels = np.concatenate(
            [
                np.ones(positive_count, dtype=np.float32),
                np.zeros(len(feature_negatives), dtype=np.float32),
            ]
        )
        values = np.concatenate(
            [scores[:positive_count, index], feature_negatives]
        )
        by_feature[feature] = float(roc_auc_score(labels, values))
    return float(np.mean(list(by_feature.values()))), by_feature


def wilson(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [float("nan"), float("nan")]
    p = successes / total
    z = 1.96
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = (
        z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denom
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


def run_condition(
    condition: str,
    cache: dict,
    handle: h5py.File,
    args,
    device: torch.device,
    checkpoint_dir: Path,
) -> dict:
    groups = scene_groups(cache["rows"], handle)
    model, training = train_model(cache, groups, device, args)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "condition": condition,
            "heads": args.heads,
            "token_stride": args.token_stride,
            "tokens_per_branch": cache["token_count"],
            "features": list(FEATURES),
            "training": training,
        },
        checkpoint_dir / f"{condition}{args.checkpoint_suffix}.pt",
    )
    result = {"condition": condition, "features": {}, "training": training}
    # Threshold selection and the single test pass are inference, so dropout
    # must be off. Without this, thresholds and metrics change on every run.
    model.eval()
    for feature in FEATURES:
        index = FEATURES.index(feature)
        val_pos = groups["val"]["all_on"]
        val_neg = groups["val"]["without"][:, index]
        test_pos = groups["test"]["all_on"]
        test_neg = groups["test"]["without"][:, index]
        val_pos_scores = predict(
            model, cache, val_pos, feature, device, args.eval_batch_size
        )
        val_neg_scores = predict(
            model, cache, val_neg, feature, device, args.eval_batch_size
        )
        threshold = float(
            np.quantile(val_neg_scores, 1.0 - args.target_pfa)
        )
        test_pos_scores = predict(
            model, cache, test_pos, feature, device, args.eval_batch_size
        )
        test_neg_scores = predict(
            model, cache, test_neg, feature, device, args.eval_batch_size
        )
        test_scores = np.concatenate([test_pos_scores, test_neg_scores])
        test_labels = np.concatenate(
            [
                np.ones(len(test_pos_scores), dtype=np.float32),
                np.zeros(len(test_neg_scores), dtype=np.float32),
            ]
        )
        tp = int(np.sum(test_pos_scores >= threshold))
        fp = int(np.sum(test_neg_scores >= threshold))
        result["features"][feature] = {
            "auc": float(roc_auc_score(test_labels, test_scores)),
            "pd": tp / len(test_pos_scores),
            "pfa": fp / len(test_neg_scores),
            "pd_count": [tp, len(test_pos_scores)],
            "pfa_count": [fp, len(test_neg_scores)],
            "pd_ci95": wilson(tp, len(test_pos_scores)),
            "pfa_ci95": wilson(fp, len(test_neg_scores)),
            "threshold": threshold,
            "val_pfa": float(
                np.mean(val_neg_scores >= threshold)
            ),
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
    return result


def write_markdown(path: Path, combined: dict) -> None:
    feature_labels = {
        "iq_amplitude": "IQ 幅度",
        "iq_phase": "IQ 相位",
        "dc_offset": "DC 偏置",
        "cfo": "CFO",
        "phase_noise": "相位噪声",
        "nonlinear_amplifier": "功放非线性",
    }
    condition_labels = {
        "awgn": "AWGN",
        "rayleigh": "瑞利",
        "rician_k0": "莱斯 K=0",
        "rician_k6": "莱斯 K=6",
        "rician_k12": "莱斯 K=12",
    }
    lines = [
        "# Token 级交叉注意力检测结果",
        "",
        "两分支分别编码星座密度图和原始 I/Q 图，冻结 DINOv3 提供每支 784 个 patch token。",
        "检测头使用双向交叉注意力和每支 4 个可学习查询 token；验证集负样本选 5% PFA 阈值，测试集只评一次。",
        "",
        "| 信道 | 指纹 | AUC | PD | PFA | PD 计数 | PFA 计数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition, entry in combined["conditions"].items():
        for feature, metrics in entry["features"].items():
            lines.append(
                f"| {condition_labels.get(condition, condition)} "
                f"| {feature_labels.get(feature, feature)} "
                f"| {metrics['auc']:.4f} | {metrics['pd']:.4f} "
                f"| {metrics['pfa']:.4f} "
                f"| {metrics['pd_count'][0]}/{metrics['pd_count'][1]} "
                f"| {metrics['pfa_count'][0]}/{metrics['pfa_count'][1]} |"
            )
    lines.extend(["", "## 信道宏平均", "", "| 信道 | 宏平均 AUC | 宏平均 PD | 宏平均 PFA |", "| --- | ---: | ---: | ---: |"])
    for condition, entry in combined["conditions"].items():
        lines.append(
            f"| {condition_labels.get(condition, condition)} "
            f"| {entry['macro_auc']:.4f} | {entry['macro_pd']:.4f} "
            f"| {entry['macro_pfa']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(path: Path, combined: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    conditions = list(combined["conditions"])
    features = list(FEATURES)
    matrix = np.asarray(
        [
            [
                combined["conditions"][condition]["features"][feature]["pd"]
                for feature in features
            ]
            for condition in conditions
        ]
    )
    figure, axis = plt.subplots(figsize=(10.5, 4.2), dpi=180)
    image = axis.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(features)))
    axis.set_xticklabels(
        ["IQ 幅度", "IQ 相位", "DC", "CFO", "相位噪声", "功放"], fontsize=9
    )
    axis.set_yticks(range(len(conditions)))
    axis.set_yticklabels(conditions, fontsize=9)
    axis.set_title("Token cross-attention detection rate (PD)", fontsize=11)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if matrix[row, column] < 0.6 else "white",
            )
    figure.colorbar(image, ax=axis, label="PD")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.8, 4.2), dpi=180)
    for condition in conditions:
        axis.plot(
            range(len(features)),
            [
                combined["conditions"][condition]["features"][feature]["pfa"]
                for feature in features
            ],
            marker="o",
            linewidth=1.4,
            markersize=4,
            label=condition,
        )
    axis.axhline(0.05, color="black", linestyle="--", linewidth=1, alpha=0.7)
    axis.set_xticks(range(len(features)))
    axis.set_xticklabels(
        ["IQ 幅度", "IQ 相位", "DC", "CFO", "相位噪声", "功放"], fontsize=9
    )
    axis.set_ylabel("Test PFA")
    axis.set_title("Test false-alarm rate by fingerprint", fontsize=11)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(path.with_name(path.stem + "_pfa.png"))
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5"
    )
    parser.add_argument(
        "--cache-dir", default="work/tx_fingerprint/token_cache"
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="work/tx_fingerprint/token_checkpoints",
        help="where per-condition checkpoints are written",
    )
    parser.add_argument("--condition", default="awgn")
    parser.add_argument(
        "--conditions",
        default="awgn,rayleigh,rician_k0,rician_k6,rician_k12",
        help="comma-separated condition list; ignored when --condition is set alone",
    )
    parser.add_argument(
        "--token-stride",
        type=int,
        default=1,
        help="1 uses all 784 spatial tokens; >1 exists only for smoke tests",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="0 keeps fixed-epoch training; >0 selects by validation macro AUC",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="minimum validation macro AUC improvement",
    )
    parser.add_argument(
        "--checkpoint-suffix",
        default="",
        help="optional suffix so an early-stop run does not overwrite the baseline",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="number of scenes; each scene expands to seven detector examples",
    )
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--out",
        default="results/tx_fingerprint/token_cross_attention/awgn_stride2.json",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditions = [value for value in args.conditions.split(",") if value]
    combined = {"conditions": {}, "protocol": {}}
    with h5py.File(_ROOT / args.data, "r") as handle:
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
        for condition in conditions:
            cache = load_cache(_ROOT / args.cache_dir, condition, args.token_stride)
            if (
                cache["meta"].get("profile_id") != profile["profile_id"]
                or cache["meta"].get("profile_sha256") != profile["profile_sha256"]
            ):
                raise SystemExit(
                    f"{condition}: token cache profile does not match the dataset"
                )
            combined["conditions"][condition] = run_condition(
                condition,
                cache,
                handle,
                args,
                device,
                _ROOT / args.checkpoint_dir,
            )
    combined["protocol"] = {
        "fusion": "two-way token cross-attention",
        "branches": ["constellation", "raw_iq"],
        "token_stride": args.token_stride,
        "tokens_per_branch": cache["token_count"],
        "epochs": args.epochs,
        "early_stop_patience": args.early_stop_patience,
        "min_delta": args.min_delta,
        "model_selection": (
            "best validation macro AUC"
            if args.early_stop_patience > 0
            else "final epoch"
        ),
        "batch_size": args.batch_size,
        "target_pfa": args.target_pfa,
        "scoring_mode": "eval (dropout disabled before threshold selection and test)",
        **profile,
        "conditions": conditions,
    }
    out = _ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    write_markdown(out.with_suffix(".md"), combined)
    plot_results(out.with_suffix(".png"), combined)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
