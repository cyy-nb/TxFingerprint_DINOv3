"""Classification metrics and analysis plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from txfpdinov3.constants import SIG53_CLASSES


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snr: np.ndarray,
    class_names: list[str] | tuple[str, ...] | None = None,
    output_dir: str | Path | None = None,
    prefix: str = "eval",
) -> dict:
    names = list(class_names or SIG53_CLASSES)
    labels = list(range(len(names)))
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        names[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index in range(len(names))
    }

    per_snr: dict[str, dict] = {}
    for level in sorted(np.unique(snr)):
        mask = snr == level
        per_snr[f"{level:g}"] = {
            "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
            "macro_f1": float(
                f1_score(y_true[mask], y_pred[mask], labels=labels, average="macro", zero_division=0)
            ),
        }

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    flat = np.dstack(np.unravel_index(np.argsort(off_diagonal.ravel())[::-1][:20], off_diagonal.shape))[0]
    top_confusions = [
        {"true": names[int(row)], "predicted": names[int(col)], "count": int(off_diagonal[row, col])}
        for row, col in flat
        if off_diagonal[row, col] > 0
    ]

    result = {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": per_class,
        "per_snr": per_snr,
        "top_confusions": top_confusions,
        "confusion_matrix": matrix.tolist(),
    }

    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        _save_tables(result, matrix, names, output, prefix)
        _plot_confusion(matrix, names, output / f"{prefix}_confusion_matrix.png")
        _plot_snr(per_snr, output / f"{prefix}_accuracy_by_snr.png")
        with (output / f"{prefix}_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def _save_tables(result: dict, matrix: np.ndarray, names: list[str], output: Path, prefix: str) -> None:
    with (output / f"{prefix}_per_class.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("class_index", "class_name", "precision", "recall", "f1", "support"))
        for index, name in enumerate(names):
            row = result["per_class"][name]
            writer.writerow((index, name, row["precision"], row["recall"], row["f1"], row["support"]))

    with (output / f"{prefix}_per_snr.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("snr_db", "samples", "accuracy", "macro_f1"))
        for level, row in result["per_snr"].items():
            writer.writerow((level, row["samples"], row["accuracy"], row["macro_f1"]))

    np.savetxt(output / f"{prefix}_confusion_matrix.csv", matrix, fmt="%d", delimiter=",")


def _plot_confusion(matrix: np.ndarray, names: list[str], path: Path, dpi: int = 160) -> None:
    normalized = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(normalized, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(names)))
    axis.set_yticks(range(len(names)))
    axis.set_xticklabels(names, rotation=90, fontsize=6)
    axis.set_yticklabels(names, fontsize=6)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Row-normalized confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def _plot_snr(per_snr: dict[str, dict], path: Path, dpi: int = 160) -> None:
    levels = [float(key) for key in per_snr]
    accuracy = [per_snr[key]["accuracy"] for key in per_snr]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(levels, accuracy, marker="o", linewidth=1.8)
    axis.set_xlabel("SNR (dB)")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
