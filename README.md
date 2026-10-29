# Self-Supervised Mammography Pretraining with ConvNeXt V2

> **Experimental research code — not for clinical use.** This repository contains an in-progress self-supervised learning (SSL) workflow for mammography images. It has not been clinically validated and must not be used for diagnosis, screening, patient management, or any other medical decision.

This project pretrains a grayscale ConvNeXt V2 encoder from mammography DICOM images using dense SimMIM-style masked-image reconstruction. Its purpose is to learn image representations from unlabeled data that can later be transferred to downstream tasks, such as breast-density classification or distributional image-quality analysis.

## What is included

| File | Role |
|---|---|
| `d_dataset_manage.py` | Loads and validates DICOM data, applies preprocessing and augmentations, and creates reproducible train/validation data loaders. It also includes support for supervised density-classification data loading. |
| `d_train_mae_convnextv2.py` | Defines the ConvNeXt V2 + SimMIM model, mask generator, loss function, training loop, schedulers, early stopping, and command-line training interface. |
| `d_optuna_ssl.py` | Runs an Optuna study to search SSL hyperparameters on fixed subsets of the training and validation data. |

## Method overview

The SSL pipeline performs the following steps for each DICOM image:

1. Reads a two-dimensional grayscale DICOM image.
2. Converts pixels to `float32` and applies per-image min-max normalization to the $[0, 1]$ range.
3. Inverts `MONOCHROME1` images so that all images use a consistent polarity.
4. Resizes the image while preserving aspect ratio and zero-pads it to $512 \times 512$ pixels.
5. During training only, applies random rotation and horizontal/vertical flips.
6. Randomly masks image patches and trains the model to reconstruct only the masked regions using L1 loss.

Validation uses deterministic padding without random geometric augmentations. It also uses a fixed, seeded mask sequence so validation loss remains comparable across epochs and Optuna trials.

## Requirements

The scripts use Python 3.11+ and the following packages:

```bash
pip install torch torchvision timm numpy pandas pydicom pillow tqdm optuna
```

PyTorch should be installed with a build compatible with your hardware. The training script automatically selects CUDA when available, then Apple Metal Performance Shaders (MPS), and otherwise CPU.

## Dataset layout

For SSL pretraining, pass a CSV file containing at least the following columns:

- `study_id`
- `image_id`

The DICOM files must be stored relative to the CSV location using this structure:

```text
path/to/dataset/
├── breast-level_annotations.csv
└── images/
    └── <study_id>/
        └── <image_id>.dicom
```

For example, if the CSV is located at `data/breast-level_annotations.csv`, the image for `study_id=123` and `image_id=456` is expected at:

```text
data/images/123/456.dicom
```

At initialization, the dataset loader checks that each DICOM file exists, can be read, and contains a two-dimensional pixel array. Missing, unreadable, or incompatible files are omitted and reported in the logs.

### Supervised data-loading mode

`MammoDataset` also supports supervised density classification. In that mode, the CSV is expected to include:

- `preprocessed_image_path`
- `view`
- `density`

Density labels are mapped as `A → 0`, `B → 1`, `C → 2`, and `D → 3`. The current classification loader excludes `MLO` views and uses an inverse-frequency `WeightedRandomSampler` for the training split.

## Quick start: SSL pretraining

Run a full SimMIM pretraining experiment with the default ConvNeXt V2 Base encoder:

```bash
python d_train_mae_convnextv2.py \
  --csv path/to/breast-level_annotations.csv \
  --out outputs/convnextv2_base_mae_encoder.pth
```

Create the output directory before running the command if it does not already exist.

A more explicit example is:

```bash
python d_train_mae_convnextv2.py \
  --csv path/to/breast-level_annotations.csv \
  --encoder convnextv2_base.fcmae \
  --epochs 200 \
  --patience 14 \
  --batch-size 16 \
  --num-workers 4 \
  --lr 1e-4 \
  --weight-decay 0.05 \
  --mask-ratio 0.60 \
  --mask-patch-size 32 \
  --scheduler cosine \
  --out outputs/convnextv2_base_mae_encoder.pth \
  --log-file outputs/ssl_training.log
```

The script saves the best encoder state according to validation reconstruction loss. The saved `.pth` file contains the encoder weights only; it does not store the decoder, optimizer, scheduler, or complete training state.

## Training arguments

| Argument | Default | Description |
|---|---:|---|
| `--csv` | `../Experimentos/Mammo_Bench_v2/breast-level_annotations.csv` | Path to the dataset CSV file. |
| `--encoder` | `convnextv2_base.fcmae` | `timm` ConvNeXt V2 encoder name. |
| `--seed` | `42` | Random seed for dataset splitting and initialization. |
| `--epochs` | `200` | Maximum number of training epochs. |
| `--patience` | `14` | Early-stopping patience based on validation loss. |
| `--batch-size` | `16` | Batch size. Reduce this value if memory is insufficient. |
| `--num-workers` | `4` | Data-loader worker processes. |
| `--lr` | `1e-4` | AdamW learning rate. |
| `--weight-decay` | `0.05` | AdamW weight decay. |
| `--mask-ratio` | `0.6` | Fraction of image patches masked during training. |
| `--mask-patch-size` | encoder stride | Mask patch size; it must be a multiple of the encoder stride. |
| `--scheduler` | `cosine` | Learning-rate scheduler: `cosine`, `linear`, `onecycle`, or `plateau`. |
| `--warmup-epochs` | `0` | Warm-up epochs for cosine or linear scheduling. |
| `--grad-clip` | `0.0` | Gradient-norm clipping threshold; `0.0` disables it. |
| `--drop-path` | `0.0` | Stochastic-depth rate in the encoder. |
| `--val-mask-ratio` | `0.6` | Fixed validation masking ratio. |
| `--grad-checkpointing` | off | Enables encoder gradient checkpointing to reduce memory use. |
| `--params-json` | none | JSON file whose values override command-line hyperparameters. |
| `--out` | `convnextv2_base_mae_encoder.pth` | Destination for the best encoder state dictionary. |
| `--log-file` | `ejecucionSSL_standar.log` | Training log destination. |

## Hyperparameter search with Optuna

`d_optuna_ssl.py` evaluates candidate configurations using a fixed random training subset and a fixed validation subset. Trials are ranked by masked-region reconstruction loss on validation data.

Example:

```bash
python d_optuna_ssl.py \
  --csv path/to/breast-level_annotations.csv \
  --n-trials 40 \
  --epochs 12 \
  --train-samples 3000 \
  --val-samples 400 \
  --batch-sizes 8 16 \
  --storage sqlite:///outputs/optuna_ssl.db \
  --best-json outputs/best_params.json \
  --trials-csv outputs/optuna_trials.csv \
  --log-file outputs/optuna_ssl.log
```

The study uses a TPE sampler and median pruning. It searches over:

- Learning rate: $2\times10^{-5}$ to $5\times10^{-4}$.
- Weight decay: $10^{-3}$ to $10^{-1}$.
- Training mask ratio: 0.40 to 0.85.
- Mask patch size: 32 or 64.
- Scheduler: cosine, linear, one-cycle, or plateau.
- Drop-path rate, gradient clipping, batch size, and—when applicable—warm-up epochs.

The SQLite storage file enables a study to resume after an interruption. On completion, the script writes the best hyperparameters to JSON and exports all trial records to CSV.

## Training with optimized parameters

After reviewing the Optuna output, use the exported JSON file for a full run:

```bash
python d_train_mae_convnextv2.py \
  --csv path/to/breast-level_annotations.csv \
  --params-json outputs/best_params.json \
  --epochs 200 \
  --patience 14 \
  --out outputs/convnextv2_base_mae_encoder.pth \
  --log-file outputs/ssl_training.log
```

Values from `--params-json` override command-line values when keys match known training arguments. Use this only after verifying that the Optuna study and full-training script use the same code path, data split protocol, and preprocessing configuration.

## Reproducibility and evaluation notes

The code seeds Python, NumPy, and PyTorch random number generators. It uses a seeded random 80/20 image-level train/validation split. This helps repeat experiments under the same environment, but it does **not** establish clinical or scientific reproducibility by itself.

For rigorous reporting, record at minimum:

- Dataset version, inclusion and exclusion criteria, and DICOM preprocessing details.
- Exact CSV file or a stable identifier for the data manifest.
- Random seed, software versions, hardware, and device type.
- Train/validation/test split strategy, preferably with patient-level separation where applicable.
- All hyperparameters, early-stopping criteria, and selected checkpoint epoch.
- Confidence intervals, repeated runs, and evaluation on a held-out external dataset before making comparative claims.

## Limitations

- The SSL objective measures masked reconstruction loss; it does not by itself demonstrate downstream classification performance or clinical utility.
- The default split is image-level and may not prevent leakage between images from the same study or patient.
- Input data are expected to be valid two-dimensional grayscale DICOM mammograms following the required directory convention.
- Pretrained encoder availability, execution time, and memory usage depend on the local environment and hardware.
- No inference, classification, or clinical decision pipeline should be inferred from the SSL checkpoint alone.

## Responsible use

Use this repository only for research and development under the appropriate data-governance, privacy, and institutional-review requirements. Do not use the code, its outputs, or derived models as a medical device or as a basis for patient-care decisions.
