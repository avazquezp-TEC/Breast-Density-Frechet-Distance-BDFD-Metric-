"""Métricas distribucionales para mamografías reales y generadas.

Usa un ConvNeXt V2 Base monocanal ya afinado para densidad mamaria como
extractor de características. La capa clasificadora se sustituye por Identity,
por lo que las métricas se calculan sobre embeddings del dominio mamográfico.

Las dos fuentes pueden ser carpetas de imágenes o CSV con una columna de rutas.
pip install -U pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
Por debajo, librerías como PyTorch, NumPy y SciPy utilizan motores matemáticos escritos en C/C++ (OpenMP, Intel MKL y OpenBLAS) para ejecutar operaciones de álgebra lineal y manipulaciones de arreglos. Por defecto, cada vez que llamas a una operación en CPU, estos motores intentan usar todos los núcleos disponibles de tu procesador de forma automática
probando el 01/12/2026
python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_21.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_29.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAmachine21_RSNAmachine29 \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_29.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_48.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAmachine29_RSNAmachine48 \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_29.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_48.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAmachine29_RSNAmachine48 \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_49_set_1.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_machine_49_set_3.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAmachine491_RSNAmachine493 \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_birads_1_set_1.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_birads_1_set_2.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAbirads1_1_RSNAbirads1_2 \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_density_b_set_1.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_density_c_set_1.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAdensityB_RSNAdensityC \
--kid-subset-size 1000 \
--kid-n-subsets 100

python e_frechet_metrics2.py \
--reference-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_density_c_set_1.csv \
--candidate-source /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/RSNA_CSV_machine_birads_density/rsna_cc_density_c_set_2.csv \
--checkpoint /home/angel/model_test/mammography_validation/Breast-Density-Frechet-Distance-BDFD-Metric-/convnextv2_base_density.pth \
--reference-mode csv \
--candidate-mode csv \
--reference-root train_curated \
--out-dir resultados_RSNAdensityC1_RSNAdensityC2 \
--kid-subset-size 1000 \
--kid-n-subsets 100
"""

from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from scipy import linalg
from sklearn.manifold import MDS
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.covariance import LedoitWolf

from e_dataset import FeatureImageDataset

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# X) Extraer el state_dict, admitiendo checkpoints directos o empaquetados.
def unwrap_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("El checkpoint no contiene un state_dict válido.")

    state = dict(checkpoint)
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
    return state


# 2) Reconstruir el clasificador Base monocanal y eliminar su última capa.
def load_feature_extractor( checkpoint_path: str | Path, num_classes: int = 4, model_name: str = "convnextv2_base.fcmae", device: torch.device | None = None) -> nn.Module:
    """Carga el clasificador afinado y devuelve sus embeddings pre-clasificación."""
    device = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = unwrap_state_dict(checkpoint)

    # Caso 1: checkpoint MAE.
    if "convnextv2_base_mae_encoder.pth" in str(checkpoint_path):
        # num_classes=0 elimina la capa clasificadora y devuelve embeddings.
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            in_chans=1,
        )

        # El checkpoint MAE ya contiene únicamente los pesos del encoder,
        # sin los prefijos "encoder.", "decoder." ni "mask_token".
        model.load_state_dict(unwrap_state_dict(checkpoint), strict=True)

        model.eval()
        return model.to(device)

    # Caso 2: checkpoint del modelo fine-tuned.
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes, in_chans=1)
    in_features = model.head.fc.in_features
    model.head.fc = nn.Sequential(nn.Dropout(p=0.0), nn.Linear(in_features, num_classes))
    
    model.load_state_dict(unwrap_state_dict(checkpoint), strict=True)

    # 2.1) Identity conserva el embedding del backbone en lugar de los logits A-D.
    model.head.fc = nn.Identity()
    model.eval()
    return model.to(device)


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, list[str]]:
    """Extrae un embedding por imagen y conserva la ruta para resultados trazables."""
    all_features: list[np.ndarray] = []
    all_paths: list[str] = []
    for images, paths in tqdm(loader, desc="Extrayendo características", unit="batch"):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            features = model(images)
        # features = model(images.to(device, non_blocking=True))
        all_features.append(features.cpu().numpy())
        all_paths.extend(paths)
    return np.concatenate(all_features, axis=0).astype(np.float64), all_paths


# X) Resumir cada conjunto mediante su centroide y matriz de covarianza.
# def compute_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
#     return features.mean(axis=0), np.cov(features, rowvar=False)
# def flag_anomalies(
#     features_ref: np.ndarray,
#     features_cand: np.ndarray,
#     centroid_ref: np.ndarray,
#     covariance_ref: np.ndarray,
#     percentile: float = 95.0,
# ) -> tuple[np.ndarray, np.ndarray, float]:
#     """Marca candidatas cuya distancia supera el percentil de la referencia."""
#     distances_ref = mahalanobis_distances(features_ref, centroid_ref, covariance_ref)
#     threshold = float(np.percentile(distances_ref, percentile))
#     distances_cand = mahalanobis_distances(features_cand, centroid_ref, covariance_ref)
#     return distances_cand, distances_cand > threshold, threshold
def compute_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lw = LedoitWolf().fit(features)
    return lw.location_, lw.covariance_

def flag_anomalies(
    features_ref: np.ndarray,
    features_cand: np.ndarray,
    centroid_ref: np.ndarray,
    covariance_ref: np.ndarray,
    percentile: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Marca candidatas cuya distancia supera el percentil de la referencia."""
    distances_ref = mahalanobis_distances(features_ref, centroid_ref, covariance_ref)
    threshold = float(np.percentile(distances_ref, percentile))
    distances_cand = mahalanobis_distances(features_cand, centroid_ref, covariance_ref)
    return distances_cand, distances_cand > threshold, threshold



def frechet_distance(
    mu_ref: np.ndarray,
    sigma_ref: np.ndarray,
    mu_cand: np.ndarray,
    sigma_cand: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Calcula Fréchet entre dos gaussianas ajustadas a los embeddings."""
    diff = mu_ref - mu_cand
    covmean = linalg.sqrtm(sigma_ref.dot(sigma_cand))
    if not np.isfinite(covmean).all():
        logger.warning("La raíz de covarianzas no fue finita; se regulariza con eps=%g.", eps)
        offset = np.eye(sigma_ref.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_ref + offset).dot(sigma_cand + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma_ref) + np.trace(sigma_cand) - 2 * np.trace(covmean))


# X) Definir kernels y el estimador insesgado MMD² que usa KID y CMMD-style.
def polynomial_kernel(
    x: np.ndarray,
    y: np.ndarray,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0,
) -> np.ndarray:
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    return (gamma * x @ y.T + coef0) ** degree


def rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    x_sq = np.sum(x**2, axis=1)[:, None]
    y_sq = np.sum(y**2, axis=1)[None, :]
    squared_distances = np.clip(x_sq + y_sq - 2 * x @ y.T, a_min=0, a_max=None)
    return np.exp(-gamma * squared_distances)


def mmd2_unbiased(x: np.ndarray, y: np.ndarray, kernel_fn, **kernel_kwargs) -> float:
    if x.shape[0] < 2 or y.shape[0] < 2:
        raise ValueError("KID y CMMD-style requieren al menos dos imágenes por conjunto.")
    k_xx = kernel_fn(x, x, **kernel_kwargs)
    k_yy = kernel_fn(y, y, **kernel_kwargs)
    k_xy = kernel_fn(x, y, **kernel_kwargs)
    np.fill_diagonal(k_xx, 0)
    np.fill_diagonal(k_yy, 0)
    term_xx = k_xx.sum() / (x.shape[0] * (x.shape[0] - 1))
    term_yy = k_yy.sum() / (y.shape[0] * (y.shape[0] - 1))
    term_xy = k_xy.sum() / (x.shape[0] * y.shape[0])
    return float(term_xx + term_yy - 2 * term_xy)


def kid_with_subsets(
    features_ref: np.ndarray,
    features_cand: np.ndarray,
    subset_size: int = 1000,
    n_subsets: int = 100,
    seed: int = 42,
) -> tuple[float, float, int]:
    """Calcula KID polinomial en subconjuntos y devuelve media, desviación y tamaño."""
    subset_size = min(subset_size, len(features_ref), len(features_cand))
    if subset_size < 2:
        raise ValueError("KID requiere al menos dos imágenes por conjunto.")
    rng = np.random.default_rng(seed)
    scores = np.empty(n_subsets, dtype=np.float64)
    for index in range(n_subsets):
        ref_idx = rng.choice(len(features_ref), size=subset_size, replace=False)
        cand_idx = rng.choice(len(features_cand), size=subset_size, replace=False)
        scores[index] = mmd2_unbiased(
            features_ref[ref_idx],
            features_cand[cand_idx],
            polynomial_kernel,
            degree=3,
            coef0=1.0,
        )
    return float(scores.mean()), float(scores.std()), subset_size


def l2_normalize(features: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, a_min=eps, a_max=None)


def median_heuristic_gamma(
    features_ref: np.ndarray,
    features_cand: np.ndarray,
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    combined = np.concatenate([features_ref, features_cand], axis=0)
    rng = np.random.default_rng(seed)
    if len(combined) > max_samples:
        combined = combined[rng.choice(len(combined), size=max_samples, replace=False)]
    squared = np.sum(combined**2, axis=1)[:, None] + np.sum(combined**2, axis=1)[None, :] - 2 * combined @ combined.T
    squared = np.clip(squared[np.triu_indices_from(squared, k=1)], a_min=1e-12, a_max=None)
    return float(1.0 / np.median(squared))


def cmmd_style_distance(
    features_ref: np.ndarray,
    features_cand: np.ndarray,
    scale: float = 1000.0,
) -> tuple[float, float]:
    """Calcula MMD-RBF sobre embeddings normalizados, análoga a CMMD."""
    ref_normalized = l2_normalize(features_ref)
    cand_normalized = l2_normalize(features_cand)
    gamma = median_heuristic_gamma(ref_normalized, cand_normalized)
    score = mmd2_unbiased(ref_normalized, cand_normalized, rbf_kernel, gamma=gamma)
    return score * scale, gamma


# X) Calibrar Mahalanobis con el conjunto de referencia y su percentil empírico.
def mahalanobis_distances(
    features: np.ndarray,
    centroid_ref: np.ndarray,
    covariance_ref: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Mide distancia al centroide de referencia considerando correlaciones."""
    inverse_covariance = np.linalg.pinv(
        covariance_ref + eps * np.eye(covariance_ref.shape[0])
    )
    difference = features - centroid_ref
    squared_distance = np.einsum("ij,jk,ik->i", difference, inverse_covariance, difference)
    return np.sqrt(np.clip(squared_distance, a_min=0, a_max=None))





# X) Reducir conjuntamente ambos grupos para una visualización MDS consistente.
def project_mds(
    features_ref: np.ndarray,
    features_cand: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    combined = np.concatenate([features_ref, features_cand], axis=0).astype(np.float32)
    coordinates = MDS(
        n_components=2,
        metric="euclidean",
        n_init=4,
        n_jobs=4,
        init="random",
        random_state=random_state,
    ).fit_transform(combined)
    return coordinates[: len(features_ref)], coordinates[len(features_ref):]


def plot_mds(
    coordinates_ref: np.ndarray,
    coordinates_cand: np.ndarray,
    is_anomaly: np.ndarray,
    out_path: str | Path,
) -> None:
    """Guarda MDS y rodea en rojo las candidatas marcadas como anómalas."""
    plt.figure(figsize=(8, 8))
    plt.scatter(coordinates_ref[:, 0], coordinates_ref[:, 1], c="tab:blue", alpha=0.6, s=20, label="Referencia")
    plt.scatter(coordinates_cand[:, 0], coordinates_cand[:, 1], c="tab:orange", alpha=0.6, s=20, label="Candidata")
    if is_anomaly.any():
        plt.scatter(
            coordinates_cand[is_anomaly, 0],
            coordinates_cand[is_anomaly, 1],
            facecolors="none",
            edgecolors="red",
            s=90,
            linewidths=1.5,
            label="Candidata anómala",
        )
    plt.title("MDS de embeddings ConvNeXt V2 Base")
    plt.xlabel("Dimensión MDS 1")
    plt.ylabel("Dimensión MDS 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# Orquestar carga, embeddings, métricas, anomalías y archivos de salida.
def main(
    reference_source: str,
    candidate_source: str,
    checkpoint: str,
    *,
    reference_mode: str = "auto",
    candidate_mode: str = "auto",
    reference_path_column: str | None = None,
    candidate_path_column: str | None = None,
    reference_root: str | None = None,
    candidate_root: str | None = None,
    model_name: str = "convnextv2_base.fcmae",
    num_classes: int = 4,
    batch_size: int = 32,
    num_workers: int = 16,
    out_dir: str = "resultados_frechet",
    anomaly_percentile: float = 95.0,
    kid_subset_size: int = 1000,
    kid_n_subsets: int = 100,
) -> dict:
    if not 0 < anomaly_percentile < 100:
        raise ValueError("anomaly_percentile debe estar estrictamente entre 0 y 100.")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    logger.info("Dispositivo: %s", device)

    # 1) Construir datasets equivalentes para fuente de referencia y candidatas y asigna los data transformers.
    reference_dataset = FeatureImageDataset(reference_source, source_mode=reference_mode, path_column=reference_path_column, root_dir=reference_root) 
    candidate_dataset = FeatureImageDataset(candidate_source, source_mode=candidate_mode, path_column=candidate_path_column, root_dir=candidate_root)
    # configura como se cargan los datos en lotes, con o sin barajado, y con el número de trabajadores para la carga paralela a GPU
    loader_options = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": device.type == "cuda", "persistent_workers": num_workers > 0, "prefetch_factor": 2 if num_workers > 0 else None}
    reference_loader = DataLoader(reference_dataset, shuffle=False, **loader_options)
    candidate_loader = DataLoader(candidate_dataset, shuffle=False, **loader_options)

    model = load_feature_extractor(checkpoint, num_classes=num_classes, model_name=model_name, device=device)
    features_ref, paths_ref = extract_features(model, reference_loader, device)
    features_cand, paths_cand = extract_features(model, candidate_loader, device)
    feature_dim = features_ref.shape[1]
    logger.info(
        "Referencia: %d | Candidata: %d | Dimensión del embedding: %d",
        len(features_ref), len(features_cand), feature_dim,
    )

    if len(features_ref) < feature_dim or len(features_cand) < feature_dim:
        logger.warning(
            "Hay menos imágenes que dimensiones (%d). La covarianza será singular; "
            "Fréchet y Mahalanobis se regularizan, pero deben interpretarse con cautela.",
            feature_dim,
        )

    # 11) Usar exclusivamente la referencia para definir centroide y umbral p95.
    centroid_ref, covariance_ref = compute_stats(features_ref)
    centroid_path = output_dir / "reference_centroid.npy"
    np.save(centroid_path, centroid_ref)
    centroid_cand, covariance_cand = compute_stats(features_cand)

    frechet = frechet_distance(centroid_ref, covariance_ref, centroid_cand, covariance_cand)
    kid_mean, kid_std, kid_subset_used = kid_with_subsets(
        features_ref,
        features_cand,
        subset_size=kid_subset_size,
        n_subsets=kid_n_subsets,
    )
    cmmd, cmmd_gamma = cmmd_style_distance(features_ref, features_cand)
    distances_cand, is_anomaly, threshold = flag_anomalies(
        features_ref,
        features_cand,
        centroid_ref,
        covariance_ref,
        percentile=anomaly_percentile,
    )

    logger.info("Distancia Fréchet: %.4f", frechet)
    logger.info("KID: %.6f +/- %.6f", kid_mean, kid_std)
    logger.info("CMMD-style: %.4f (gamma=%.4g)", cmmd, cmmd_gamma)
    logger.info(
        "Anómalas respecto al percentil %.1f de la referencia: %d/%d (umbral=%.4f)",
        anomaly_percentile,
        int(is_anomaly.sum()),
        len(is_anomaly),
        threshold,
    )

    # 12) Guardar el ranking de candidatas y la proyección visual con sus anomalías.
    scores = pd.DataFrame(
        {
            "candidate_path": paths_cand,
            "mahalanobis_distance_to_reference": distances_cand,
            "is_anomaly": is_anomaly,
        }
    ).sort_values("mahalanobis_distance_to_reference", ascending=False)
    scores_path = output_dir / "anomaly_scores.csv"
    scores.to_csv(scores_path, index=False)

    coordinates_ref, coordinates_cand = project_mds(features_ref, features_cand)
    mds_path = output_dir / "mds_plot.png"
    plot_mds(coordinates_ref, coordinates_cand, is_anomaly, mds_path)

    summary = {
        "reference_source": str(reference_source),
        "candidate_source": str(candidate_source),
        "n_reference": int(len(features_ref)),
        "n_candidate": int(len(features_cand)),
        "feature_dim": int(feature_dim),
        "model_name": model_name,
        "in_chans": 1,
        "frechet_distance": frechet,
        "kid_polynomial_mean": kid_mean,
        "kid_polynomial_std": kid_std,
        "kid_subset_size": kid_subset_used,
        "kid_n_subsets": kid_n_subsets,
        "cmmd_style": cmmd,
        "cmmd_gamma": cmmd_gamma,
        "anomaly_percentile": anomaly_percentile,
        "mahalanobis_threshold": threshold,
        "n_anomalies": int(is_anomaly.sum()),
        "reference_centroid_file": str(centroid_path),
        "anomaly_scores_file": str(scores_path),
        "mds_plot_file": str(mds_path),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return summary


# 13) Exponer opciones para carpeta o CSV sin exigir un preprocesamiento adicional.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fréchet/KID/CMMD y anomalías de mamografías con ConvNeXt V2 Base monocanal."
    )
    parser.add_argument("--reference-source", required=True, help="Carpeta o CSV que define el conjunto real/de prueba.")
    parser.add_argument("--candidate-source", required=True, help="Carpeta o CSV de imágenes que se evaluarán contra la referencia.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pth del clasificador ConvNeXt V2 Base monocanal.")
    parser.add_argument("--reference-mode", choices=("auto", "folder", "csv"), default="auto")
    parser.add_argument("--candidate-mode", choices=("auto", "folder", "csv"), default="auto")
    parser.add_argument("--reference-path-column", default=None, help="Columna de rutas en el CSV de referencia.")
    parser.add_argument("--candidate-path-column", default=None, help="Columna de rutas en el CSV candidato.")
    parser.add_argument("--reference-root", default=None, help="Raíz de rutas relativas en el CSV de referencia.")
    parser.add_argument("--candidate-root", default=None, help="Raíz de rutas relativas en el CSV candidato.")
    parser.add_argument("--model-name", default="convnextv2_base.fcmae", help="Nombre timm que debe coincidir con el checkpoint.")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)#mas de 128 no ayuda a mejorar tiempos aunque el procesador y ram lo permitan
    parser.add_argument("--num-workers", type=int, default=20) # 0 si es lineal para debug, >0 para carga paralela a GPU
    parser.add_argument("--out-dir", default="resultados_frechet")
    parser.add_argument("--anomaly-percentile", type=float, default=95.0)
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--kid-n-subsets", type=int, default=100)
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s:%(name)s: %(message)s",
    )
    args = build_parser().parse_args()
    main(
        reference_source=args.reference_source,
        candidate_source=args.candidate_source,
        checkpoint=args.checkpoint,
        reference_mode=args.reference_mode,
        candidate_mode=args.candidate_mode,
        reference_path_column=args.reference_path_column,
        candidate_path_column=args.candidate_path_column,
        reference_root=args.reference_root,
        candidate_root=args.candidate_root,
        model_name=args.model_name,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        out_dir=args.out_dir,
        anomaly_percentile=args.anomaly_percentile,
        kid_subset_size=args.kid_subset_size,
        kid_n_subsets=args.kid_n_subsets,
    )
