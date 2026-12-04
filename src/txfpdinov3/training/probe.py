"""Train a lightweight classifier on frozen DINOv3 features."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score

from txfpdinov3.config import Config, project_path
from txfpdinov3.evaluation.metrics import evaluate_predictions


class FeatureProbe(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _standardize(train: torch.Tensor, others: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (train - mean) / std, [(other - mean) / std for other in others]


@torch.inference_mode()
def _predict(
    model: nn.Module,
    features: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_parts: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size].to(device, non_blocking=True)
        logits_parts.append(model(batch).float().cpu().numpy())
    logits = np.concatenate(logits_parts, axis=0)
    return logits.argmax(axis=1), logits


def train_probe(
    train_payload: dict,
    val_payload: dict,
    config: Config,
    output_dir: str | Path,
    test_payload: dict | None = None,
    run_name: str = "dinov3_probe",
    max_epochs: int | None = None,
    batch_size: int | None = None,
    device: torch.device | None = None,
    log=print,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = batch_size or int(config.probe.batch_size)
    epochs = max_epochs or int(config.probe.epochs)

    train_x = train_payload["features"].float()
    val_x = val_payload["features"].float()
    extra = [val_x]
    if test_payload is not None:
        extra.append(test_payload["features"].float())
    train_x, extra = _standardize(train_x, extra)
    val_x = extra[0]
    test_x = extra[1] if test_payload is not None else None

    train_y = train_payload["class_index"].long()
    val_y = val_payload["class_index"].long()
    test_y = test_payload["class_index"].long() if test_payload is not None else None
    class_names = list(train_payload["meta"].get("class_names", []))
    observed_max = max(int(train_y.max()), int(val_y.max()))
    if test_y is not None:
        observed_max = max(observed_max, int(test_y.max()))
    num_classes = max(len(class_names), observed_max + 1, 1)

    model = FeatureProbe(
        input_dim=train_x.shape[1],
        num_classes=num_classes,
        hidden_dim=int(config.probe.hidden_dim),
        dropout=float(config.probe.dropout),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config.probe.lr),
        weight_decay=float(config.probe.weight_decay),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()
    patience = int(config.probe.patience)
    grad_clip = float(config.probe.grad_clip)

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch_index = order[start : start + batch_size]
            batch_x = train_x[batch_index].to(device, non_blocking=True)
            batch_y = train_y[batch_index].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_index)

        val_pred, _ = _predict(model, val_x, batch_size, device)
        val_true = val_y.numpy()
        val_acc = float((val_pred == val_true).mean())
        val_f1 = float(
            f1_score(val_true, val_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
        )
        row = {
            "epoch": epoch,
            "loss": total_loss / max(len(train_x), 1),
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        log(
            f"epoch {epoch:02d} | loss {row['loss']:.4f} | "
            f"val acc {val_acc:.4f} | val macro-F1 {val_f1:.4f}"
        )
        scheduler.step()

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
            checkpoint = project_path(config, "checkpoints_dir") / f"{run_name}_best.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": best_state,
                    "epoch": best_epoch,
                    "val_macro_f1": best_f1,
                    "input_dim": int(train_x.shape[1]),
                    "num_classes": num_classes,
                    "config": dict(config),
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= patience:
                log(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pred, _ = _predict(model, val_x, batch_size, device)
    metrics = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "history": history,
        "val": evaluate_predictions(
            val_y.numpy(),
            val_pred,
            val_payload["snr"].numpy(),
            class_names=train_payload["meta"].get("class_names"),
            output_dir=output_dir,
            prefix="val",
        ),
    }
    if test_payload is not None and test_x is not None and test_y is not None:
        test_pred, _ = _predict(model, test_x, batch_size, device)
        metrics["test"] = evaluate_predictions(
            test_y.numpy(),
            test_pred,
            test_payload["snr"].numpy(),
            class_names=train_payload["meta"].get("class_names"),
            output_dir=output_dir,
            prefix="test",
        )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    return metrics
