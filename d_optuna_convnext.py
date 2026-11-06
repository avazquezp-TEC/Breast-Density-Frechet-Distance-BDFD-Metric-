"""Optuna study to tune the supervised ConvNeXt V2 density classifier.

Each trial trains for a few epochs on a fixed random subset of the training
split and is scored on a fixed validation subset. The default objective is the
macro F1 (maximize), because the four density classes are imbalanced; use
``--metric loss`` to minimize the validation loss instead.

The initialization (SSL checkpoint vs ImageNet weights) is NOT searched: it is
decided by ``--ssl_checkpoint``. To compare both, run the study twice with
different ``--study-name`` / ``--best-json`` (and a non-existent checkpoint path
for the ImageNet run).

Usage:
    python d_optuna_convnext.py --csv /Users/angelvazquez/Library/CloudStorage/OneDrive-InstitutoTecnologicoydeEstudiosSuperioresdeMonterrey/NAS4Health/mammography_validation/Experimentos/Mammo_Bench_v2/mammo-bench.csv --n-trials 2 --epochs 1 --train-samples 50 --val-samples 5 --batch-sizes 4 2
    it was 40
    python d_train_convnext.py --params-json best_params_cls.json
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
from pathlib import Path

import optuna
import torch

from d_train_convnext import NUM_CLASSES, build_model, fit, ssl_available
from d_train_mae_convnextv2 import get_device, seed_everything
from d_dataset_manage import MammoDataset

logger = logging.getLogger(__name__)


def suggest_params(trial: optuna.Trial, batch_sizes: list[int]) -> dict:
    """Search space. Keys match the CLI argument names of c_train_convnext."""
    params = {
        "lr": trial.suggest_float("lr", 1e-6, 1e-4, log=True),  # Backbone lr.
        "head_lr_mult": trial.suggest_float("head_lr_mult", 1.0, 100.0, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True),
        "scheduler": trial.suggest_categorical(
            "scheduler", ["cosine", "linear", "onecycle", "plateau"]
        ),
        "drop_path": trial.suggest_float("drop_path", 0.0, 0.4, step=0.05),
        "head_dropout": trial.suggest_float("head_dropout", 0.0, 0.5, step=0.1),
        "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1]),
        "augment": trial.suggest_categorical("augment", ["none", "light", "medium"]),
        "grad_clip": trial.suggest_categorical("grad_clip", [0.0, 1.0]),
        "batch_size": trial.suggest_categorical("batch_size", batch_sizes),
    }
    if params["scheduler"] in ("cosine", "linear"):
        params["warmup_epochs"] = trial.suggest_int("warmup_epochs", 0, 3)
    else:
        params["warmup_epochs"] = 0
    return params


def make_objective(dataset: MammoDataset, args: argparse.Namespace, device: torch.device):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, args.batch_sizes)
        logger.info(f"Trial {trial.number}: {params}")

        seed_everything(args.seed)  # Same split, sampler and head init in every trial.
        train_loader, val_loader = dataset.get_loader(
            seed=args.seed,
            batch_size=params["batch_size"],
            num_workers=args.num_workers,
            max_train_samples=args.train_samples,
            max_val_samples=args.val_samples,
            augment=params["augment"],
        )

        def on_epoch_end(epoch: int, val_loss: float, metrics: dict) -> None:
            value = metrics["f1"] if args.metric == "f1" else val_loss
            if not math.isfinite(value):
                raise optuna.TrialPruned()
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model = None
        result = None
        try:
            model = build_model(
                num_classes=NUM_CLASSES,
                ssl_checkpoint=args.ssl_checkpoint,
                drop_path_rate=params["drop_path"],
                head_dropout=params["head_dropout"],
                encoder=args.encoder,
                grad_checkpointing=args.grad_checkpointing,
            ).to(device)
            result = fit(
                model,
                train_loader,
                val_loader,
                device,
                max_epochs=args.epochs,
                backbone_lr=params["lr"],
                head_lr=params["lr"] * params["head_lr_mult"],
                weight_decay=params["weight_decay"],
                scheduler_name=params["scheduler"],
                warmup_epochs=params["warmup_epochs"],
                grad_clip=params["grad_clip"],
                label_smoothing=params["label_smoothing"],
                patience=None,
                keep_state=False,
                on_epoch_end=on_epoch_end,
                show_progress=False,
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"Trial {trial.number}: CUDA out of memory -> pruned.")
            result = None
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if result is None:
            raise optuna.TrialPruned()

        value = result["best_f1"] if args.metric == "f1" else result["best_val_loss"]
        if not math.isfinite(value):
            raise optuna.TrialPruned()
        trial.set_user_attr("best_val_loss", result["best_val_loss"])
        trial.set_user_attr("best_f1", result["best_f1"])
        return value

    return objective


def main(args: argparse.Namespace) -> None:
    device = get_device()
    logger.info(f"Using device: {device}")

    use_ssl = ssl_available(args.ssl_checkpoint)
    logger.info(
        "Initialization: "
        + (f"SSL checkpoint {args.ssl_checkpoint}" if use_ssl else "ImageNet weights")
    )
    # Build the dataset once: scanning the disk for image files is slow.
    dataset = MammoDataset(csv_file=Path(args.csv))
    logger.info(f"Images available for classification: {len(dataset)}")

    direction = "maximize" if args.metric == "f1" else "minimize"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction=direction,
        sampler=optuna.samplers.TPESampler(
            seed=args.seed, multivariate=True, n_startup_trials=args.startup_trials
        ),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=args.startup_trials, n_warmup_steps=3
        ),
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        # Original configuration of c_train_convnext.py as a baseline trial.
        study.enqueue_trial(
            {
                "lr": 1e-5,
                "head_lr_mult": 10.0,
                "weight_decay": 0.01,
                "scheduler": "plateau",
                "drop_path": 0.0,
                "head_dropout": 0.3,
                "label_smoothing": 0.0,
                "augment": "none",
                "grad_clip": 0.0,
                "batch_size": args.batch_sizes[0],
            }
        )

    study.optimize(
        make_objective(dataset, args, device),
        n_trials=args.n_trials,
        timeout=args.timeout,
        gc_after_trial=True,
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        logger.warning("No trial completed; nothing to report.")
        return

    best = study.best_trial
    logger.info(f"Best trial: #{best.number} | {args.metric} = {best.value:.4f}")
    logger.info(f"Best params: {best.params}")

    best_params = dict(best.params)
    best_params.setdefault("warmup_epochs", 0)
    with open(args.best_json, "w") as fh:
        json.dump(best_params, fh, indent=2)
    study.trials_dataframe().to_csv(args.trials_csv, index=False)
    logger.info(f"Saved {args.best_json} and {args.trials_csv}")

    try:
        logger.info(f"Parameter importances: {optuna.importance.get_param_importances(study)}")
    except Exception as exc:
        logger.info(f"Could not compute parameter importances: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optuna search for the density classifier.")
    parser.add_argument(
        "--csv", type=str, default="../Experimentos/Mammo_Bench_v2/mammo-bench.csv"
    )
    parser.add_argument(
        "--ssl_checkpoint", type=str, default="convnextv2_base_mae_encoder.pth"
    )
    parser.add_argument("--encoder", type=str, default="convnextv2_base.fcmae")
    parser.add_argument("--metric", choices=["f1", "loss"], default="f1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=None, help="Seconds.")
    parser.add_argument("--startup-trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per trial.")
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 8])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--study-name", type=str, default="convnextv2_base_density")
    parser.add_argument("--storage", type=str, default="sqlite:///optuna_cls.db")
    parser.add_argument("--best-json", type=str, default="best_params_cls.json")
    parser.add_argument("--trials-csv", type=str, default="optuna_trials_cls.csv")
    parser.add_argument("--log-file", type=str, default="optuna_cls.log")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s:%(name)s: %(message)s",
        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()],
    )
    main(args)
