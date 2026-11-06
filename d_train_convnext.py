"""Supervised ConvNeXt V2 classifier for breast density (A-D) on MammoBench.

The network always has 1 input channel and receives per-image min-max
normalized grayscale images in [0, 1], the same convention as the SSL stage.
Two initializations are supported:
  * SSL encoder saved by ``c_train_mae_convnextv2.py``.
  * timm ImageNet weights, whose stem timm adapts to 1 channel (used when the
    SSL checkpoint does not exist).

The training logic lives in :func:`fit`, which is reused by
``c_optuna_convnext.py``. Run this file directly for a full training run,
optionally with ``--params-json best_params_cls.json`` from the Optuna study.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path

import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm

from d_train_mae_convnextv2 import (
    SCHEDULERS,
    build_scheduler,
    get_device,
    seed_everything,
)
from d_dataset_manage import (
    AUGMENT_LEVELS,
    MammoDataset,
    cls_val_transforms,
    load_gray_tensor,
)

logger = logging.getLogger(__name__)

NUM_CLASSES = 4


def ssl_available(ssl_checkpoint: str | Path | None) -> bool:
    """Return True when a usable SSL checkpoint file exists."""
    return ssl_checkpoint is not None and Path(ssl_checkpoint).is_file()


def build_model(
    num_classes: int = NUM_CLASSES,
    ssl_checkpoint: str | Path | None = None,
    drop_path_rate: float = 0.0,
    head_dropout: float = 0.3,
    encoder: str = "convnextv2_base.fcmae",
    imagenet_model: str = "convnextv2_base.fcmae_ft_in22k_in1k",
    grad_checkpointing: bool = False,
) -> nn.Module:
    """Build a ConvNeXt V2 classifier with a Dropout + Linear head.

    The network always has 1 input channel. With an SSL checkpoint the encoder
    weights come from SimMIM pretraining (``encoder`` must match the
    architecture used there). Otherwise the supervised ImageNet weights from
    timm are used, with the stem adapted to 1 channel by timm. In both cases
    the final layer is ``head.fc``.
    """
    if ssl_available(ssl_checkpoint):
        model = timm.create_model(
            encoder,
            pretrained=False,
            num_classes=num_classes,
            in_chans=1,
            drop_path_rate=drop_path_rate,
        )
        state = torch.load(ssl_checkpoint, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Only the classification layer may be missing; anything else means the
        # checkpoint does not match the architecture and would be silently
        # left randomly initialized.
        fatal_missing = [k for k in missing if not k.startswith("head.")]
        if fatal_missing or unexpected:
            raise RuntimeError(
                "SSL checkpoint does not match the model. "
                f"Missing: {fatal_missing[:5]} | Unexpected: {list(unexpected)[:5]}"
            )
        logger.info(f"SSL weights loaded from: {ssl_checkpoint}")
        logger.info(f"Keys left at their initial values: {missing}")
    else:
        if ssl_checkpoint is not None:
            logger.warning(
                f"SSL checkpoint not found at '{ssl_checkpoint}'; using the "
                f"ImageNet weights of '{imagenet_model}' (stem adapted to 1 channel)."
            )
        model = timm.create_model(
            imagenet_model,
            pretrained=True,
            num_classes=num_classes,
            in_chans=1,
            drop_path_rate=drop_path_rate,
        )

    if grad_checkpointing:
        model.set_grad_checkpointing(True)

    in_features = model.head.fc.in_features
    model.head.fc = nn.Sequential(
        nn.Dropout(p=head_dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.05,
) -> torch.optim.AdamW:
    """Use a smaller learning rate for the backbone than for the final layer."""
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        (head_params if "head.fc" in name else backbone_params).append(param)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )


def preprocess_image(image_path: Path, device: torch.device) -> torch.Tensor:
    """Load, min-max normalize, pad and move one image to the device (inference)."""
    image = cls_val_transforms(load_gray_tensor(image_path))
    return image.unsqueeze(0).to(device)


@torch.inference_mode()
def infer(model: nn.Module, image_tensor: torch.Tensor) -> torch.Tensor:
    """Run inference for an image tensor."""
    model.eval()
    return model(image_tensor)


class EarlyStopping:
    """Stop when validation loss has not improved for ``patience`` epochs.

    Optionally keeps (on CPU) the weights of the best epoch.
    """

    def __init__(
        self, patience: int | None = 7, min_delta: float = 1e-4, keep_state: bool = True
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.keep_state = keep_state
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module, epoch: int = 0) -> bool:
        """Update the state and return whether training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.keep_state:
                self.best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        else:
            self.counter += 1
        return self.patience is not None and self.counter >= self.patience


def compute_metrics(y_true, y_pred, num_classes: int = NUM_CLASSES) -> dict:
    """Multiclass metrics; macro average because the classes are imbalanced."""
    acc = accuracy_score(y_true, y_pred) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return {
        "accuracy": acc,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "confusion_matrix": cm,
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    scheduler=None,
    step_per_batch: bool = False,
    grad_clip: float = 0.0,
    show_progress: bool = True,
) -> float:
    """Train for one epoch (mixed precision on CUDA) and return the mean loss."""
    model.train()
    amp_enabled = device.type == "cuda"
    running_loss, total = 0.0, 0

    for images, labels in tqdm(loader, desc="Training", unit="batch", disable=not show_progress, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu", enabled=amp_enabled
        ):
            logits = model(images)
        loss = criterion(logits.float(), labels)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None and step_per_batch:
            scheduler.step()

        running_loss += loss.item() * images.size(0)
        total += images.size(0)

    return running_loss / max(total, 1)


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    num_classes: int = NUM_CLASSES,
    show_progress: bool = True,
):
    """Return the mean validation loss and the classification metrics."""
    model.eval()
    amp_enabled = device.type == "cuda"
    running_loss, total = 0.0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(
        loader, desc="Validating", unit="batch", disable=not show_progress, leave=False
    ):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu", enabled=amp_enabled
        ):
            logits = model(images)
        loss = criterion(logits.float(), labels)

        running_loss += loss.item() * images.size(0)
        total += images.size(0)
        all_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds, num_classes=num_classes)
    return running_loss / max(total, 1), metrics


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    *,
    max_epochs: int,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.05,
    scheduler_name: str = "plateau",
    warmup_epochs: int = 0,
    grad_clip: float = 0.0,
    label_smoothing: float = 0.0,
    patience: int | None = None,
    keep_state: bool = True,
    on_epoch_end: Callable[[int, float, dict], None] | None = None,
    show_progress: bool = True,
) -> dict:
    """Train with the given hyperparameters.

    Early stopping and the restored checkpoint use the validation loss.
    ``on_epoch_end(epoch, val_loss, metrics)`` may raise (e.g. TrialPruned).
    Returns best_val_loss, best_loss_epoch, best_f1 (max over epochs) and
    best_state.
    """
    optimizer = get_optimizer(model, backbone_lr, head_lr, weight_decay)
    scheduler, step_mode = build_scheduler(
        scheduler_name,
        optimizer,
        epochs=max_epochs,
        steps_per_epoch=len(train_loader),
        warmup_epochs=warmup_epochs,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-4, keep_state=keep_state)
    best_f1 = 0.0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            scheduler=scheduler,
            step_per_batch=(step_mode == "batch"),
            grad_clip=grad_clip,
            show_progress=show_progress,
        )
        val_loss, metrics = validate(
            model, val_loader, criterion, device, show_progress=show_progress
        )

        if step_mode == "epoch":
            scheduler.step()
        elif step_mode == "plateau":
            scheduler.step(val_loss)

        logger.info(
            f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {metrics['accuracy']:.2f}% | "
            f"Val F1(macro): {metrics['f1']:.2f}% | "
            f"lr(backbone/head): {optimizer.param_groups[0]['lr']:.2e}/"
            f"{optimizer.param_groups[1]['lr']:.2e}"
        )

        if on_epoch_end is not None:
            on_epoch_end(epoch, val_loss, metrics)

        if not math.isfinite(val_loss):
            logger.warning("Non-finite validation loss; stopping.")
            break

        best_f1 = max(best_f1, metrics["f1"])
        if early_stopping.step(val_loss, model, epoch):
            logger.info(
                f"Early stopping at epoch {epoch} (no improvement for {patience} "
                f"epochs). Best Val Loss: {early_stopping.best_loss:.4f}"
            )
            break

    return {
        "best_val_loss": early_stopping.best_loss,
        "best_loss_epoch": early_stopping.best_epoch,
        "best_f1": best_f1,
        "best_state": early_stopping.best_state,
        "criterion": criterion,
    }


def run(args: argparse.Namespace) -> None:
    """Train, validate, and save the ConvNeXt V2 classifier."""
    seed_everything(args.seed)
    device = get_device()
    logger.info(f"Using device: {device}")
    logger.info(f"Hyperparameters: {vars(args)}")

    dataset = MammoDataset(csv_file=Path(args.csv))
    logger.info(
        f"Images available for classification: {len(dataset)} "
        "(1-channel, per-image min-max [0,1] input)"
    )
    if len(dataset) == 0:
        raise RuntimeError("The dataset is empty. Check the CSV path and that the files exist.")

    train_loader, val_loader = dataset.get_loader(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=args.augment,
    )

    model = build_model(
        num_classes=NUM_CLASSES,
        ssl_checkpoint=args.ssl_checkpoint,
        drop_path_rate=args.drop_path,
        head_dropout=args.head_dropout,
        encoder=args.encoder,
        grad_checkpointing=args.grad_checkpointing,
    ).to(device)

    result = fit(
        model,
        train_loader,
        val_loader,
        device,
        max_epochs=args.epochs,
        backbone_lr=args.lr,
        head_lr=args.lr * args.head_lr_mult,
        weight_decay=args.weight_decay,
        scheduler_name=args.scheduler,
        warmup_epochs=args.warmup_epochs,
        grad_clip=args.grad_clip,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
    )

    if result["best_state"] is not None:
        model.load_state_dict(result["best_state"])
        logger.info(f"Restored best weights from epoch {result['best_loss_epoch']}.")
    torch.save(model.state_dict(), args.out)
    logger.info(f"Saved classifier to: {args.out}")

    # Evaluation with the plain (unsmoothed) loss so it is comparable.
    final_loss, final_metrics = validate(
        model, val_loader, nn.CrossEntropyLoss(), device
    )
    logger.info(
        f"Validation Stage (best model) -> Loss: {final_loss:.4f} | "
        f"Accuracy: {final_metrics['accuracy']:.4f}% | "
        f"Precision(macro): {final_metrics['precision']:.4f}% | "
        f"Recall(macro): {final_metrics['recall']:.4f}% | "
        f"F1(macro): {final_metrics['f1']:.4f}%"
    )
    logger.info(
        "Confusion matrix (rows=true, columns=predicted, order A, B, C, D):\n"
        f"{final_metrics['confusion_matrix']}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervised ConvNeXt V2 breast-density classifier on MammoBench."
    )
    parser.add_argument(
        "--csv", type=str, default="../Experimentos/Mammo_Bench_v2/mammo-bench.csv"
    )
    parser.add_argument(
        "--ssl_checkpoint", type=str, default="convnextv2_base_mae_encoder.pth"
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="convnextv2_base.fcmae",
        help="Architecture used with the SSL checkpoint (must match pretraining).",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5, help="Backbone learning rate.")
    parser.add_argument(
        "--head-lr-mult", type=float, default=10.0, help="Head lr = lr * this."
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=SCHEDULERS, default="plateau")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--head-dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--augment", choices=AUGMENT_LEVELS, default="light")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument(
        "--params-json",
        type=str,
        default=None,
        help="JSON with hyperparameters (e.g. best_params_cls.json from Optuna) "
        "that override the command-line values.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="convnextv2_base_density.pth")
    parser.add_argument("--log-file", type=str, default="ejecucionClass_standar.log")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.params_json:
        with open(args.params_json) as fh:
            for key, value in json.load(fh).items():
                if not hasattr(args, key):
                    raise KeyError(f"Unknown hyperparameter in JSON: {key}")
                setattr(args, key, value)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s:%(name)s: %(message)s",
        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()],
    )
    run(args)
