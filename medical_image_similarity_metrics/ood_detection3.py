"""Comparación global de métodos de detección OOD en mamografías (v3).

Características principales:
1. RadImageNet: verifica explícitamente missing_keys y unexpected_keys al cargar
   el checkpoint en InceptionV3 para evitar evaluaciones silenciosas con pesos aleatorios.
2. Radiomics: mantiene la llamada doble original a convert_radiomic_dfs_to_vectors
   (referencia vs test_id y referencia vs test_ood) sin alterar radiomics_utils.py,
   asegurando previamente la intersección de columnas numéricas válidas entre los tres
   conjuntos.
3. Métricas de distancia configurables (--distance-metric):
   - l2 (default): distancia Euclidiana original al centroide (Konz et al.).
   - mahalanobis: distancia de Mahalanobis con covarianza regularizada de Ledoit-Wolf.
4. Visualización MDS 2D y trazabilidad por imagen: guarda el gráfico MDS de cada método
   y las distancias individuales de test_id y test_ood en CSV.
5. Caché persistente por fuente y método (<nombre_csv>_<metodo>.npz / .pkl):
   reutiliza automáticamente las matrices extraídas sin importar la métrica elegida.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.manifold import MDS
from sklearn.metrics import roc_auc_score, pairwise_distances
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from e_dataset import FeatureImageDataset
from e_frechet_metrics2 import (
    extract_features,
    get_device,
    load_feature_extractor,
    mahalanobis_distances,
)
from src.radiomics.radiomics_utils import (
    compute_radiomics_from_paths,
    convert_radiomic_dfs_to_vectors,
)

CONVNEXT_NAME = "convnextv2_base.fcmae"

METHOD_CACHE_TAGS = {
    "ConvNeXtV2-Mammo": "convnextv2base",
    "ImageNet": "imagenet",
    "RadImageNet": "radimagenet",
    "Radiomics": "radiomics",
}

QUALITY_METRICS = ("auc", "accuracy", "tpr", "tnr")
DISPLAY_COLUMNS = {
    "auc": "AUC ↑",
    "accuracy": "Accuracy ↑",
    "tpr": "Sensibilidad/TPR ↑",
    "tnr": "Especificidad/TNR ↑",
    "threshold": "Umbral p95 (referencia)",
    "n_reference": "N referencia",
    "n_test_id": "N prueba ID",
    "n_test_ood": "N prueba OOD",
    "embedding_dim": "Dimensión embedding",
    "mean_rank": "Puesto medio ↓",
}


def get_cache_file_path(
    source: str,
    method: str,
    cache_dir: str | None = None,
) -> Path:
    """Construye la ruta estándar <nombre_csv>_<metodo>.(npz|pkl)."""
    source_path = Path(source).expanduser().resolve()
    method_tag = METHOD_CACHE_TAGS[method]
    ext = ".pkl" if method == "Radiomics" else ".npz"

    if source_path.is_file():
        base_name = source_path.stem
        target_dir = Path(cache_dir).expanduser().resolve() if cache_dir else source_path.parent
    else:
        base_name = source_path.name
        target_dir = Path(cache_dir).expanduser().resolve() if cache_dir else source_path.parent

    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{base_name}_{method_tag}{ext}"


def load_cached_embeddings(
    cache_path: Path,
    expected_paths: list[str],
    expected_checkpoint: str | None = None,
) -> tuple[np.ndarray, list[str]] | None:
    """Carga embeddings cacheados (.npz) si coinciden exactamente con las rutas actuales."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float64)
            cached_paths = [str(p) for p in data["paths"].tolist()]
            cached_ckpt = str(data["checkpoint"].item()) if "checkpoint" in data else ""

        if cached_paths != expected_paths:
            print(f"[Caché] Descartando {cache_path.name}: las rutas de imágenes cambiaron.")
            return None
        if expected_checkpoint is not None:
            norm_expected = str(Path(expected_checkpoint).expanduser().resolve())
            if cached_ckpt and cached_ckpt != norm_expected:
                print(f"[Caché] Descartando {cache_path.name}: cambió el checkpoint del modelo.")
                return None

        print(f"[Caché] Cargado desde {cache_path} ({features.shape[0]}x{features.shape[1]})")
        return features, cached_paths
    except Exception as exc:
        print(f"[Caché] No se pudo leer {cache_path.name} ({exc}); se recalculará.")
        return None


def save_cached_embeddings(
    cache_path: Path,
    features: np.ndarray,
    paths: list[str],
    checkpoint: str | None = None,
) -> None:
    """Guarda embeddings (.npz) junto con sus rutas para verificación futura."""
    norm_ckpt = str(Path(checkpoint).expanduser().resolve()) if checkpoint else ""
    np.savez(
        cache_path,
        features=np.asarray(features, dtype=np.float64),
        paths=np.asarray(paths, dtype=str),
        checkpoint=np.asarray(norm_ckpt, dtype=str),
    )
    print(f"[Caché] Guardado en {cache_path} ({features.shape[0]}x{features.shape[1]})")


def load_cached_radiomics_df(
    cache_path: Path,
    expected_paths: list[str],
) -> pd.DataFrame | None:
    """Carga el DataFrame crudo de PyRadiomics (.pkl) si coincide con las rutas actuales."""
    if not cache_path.is_file():
        return None
    try:
        payload = pd.read_pickle(cache_path)
        if not isinstance(payload, dict) or "df" not in payload or "paths" not in payload:
            return None
        if [str(p) for p in payload["paths"]] != expected_paths:
            print(f"[Caché] Descartando {cache_path.name}: las rutas de imágenes cambiaron.")
            return None
        df = payload["df"]
        print(f"[Caché] Radiomics cargado desde {cache_path} ({df.shape[0]}x{df.shape[1]})")
        return df
    except Exception as exc:
        print(f"[Caché] No se pudo leer {cache_path.name} ({exc}); se recalculará.")
        return None


def save_cached_radiomics_df(
    cache_path: Path,
    df: pd.DataFrame,
    paths: list[str],
) -> None:
    """Guarda el DataFrame crudo de PyRadiomics (.pkl) antes del filtrado por pares."""
    pd.to_pickle({"df": df, "paths": [str(p) for p in paths]}, cache_path)
    print(f"[Caché] Radiomics guardado en {cache_path} ({df.shape[0]}x{df.shape[1]})")


def project_and_plot_ood_mds(
    reference_features: np.ndarray,
    test_id_features: np.ndarray,
    test_ood_features: np.ndarray,
    id_predicted_ood: np.ndarray,
    ood_predicted_ood: np.ndarray,
    method_name: str,
    distance_metric: str,
    out_path: Path,
    random_state: int = 42,
) -> None:
    """Proyecta ref, test_id y test_ood con MDS 2D y resalta en rojo las anomalías detectadas."""
    n_ref = len(reference_features)
    n_id = len(test_id_features)
    n_ood = len(test_ood_features)

    combined = np.concatenate([reference_features, test_id_features, test_ood_features], axis=0).astype(np.float64)

    if not np.isfinite(combined).all():
        n_nan = np.isnan(combined).sum()
        n_inf = np.isinf(combined).sum()
        raise ValueError(
            f"Los embeddings contienen valores no finitos: "
            f"NaN={n_nan}, Inf={n_inf}"
        )

    # Calcular matriz de distancias
    if distance_metric == "l2":
        distances = pairwise_distances(
            combined,
            metric="euclidean"
        )

    elif distance_metric == "mahalanobis":
        cov_estimator = LedoitWolf().fit(combined)

        distances = pairwise_distances(
            combined,
            metric="mahalanobis",
            VI=cov_estimator.precision_
        )

    else:
        raise ValueError(
            f"Unsupported distance metric: {distance_metric}"
        )

    # Garantizar simetría y diagonal nula
    distances = (distances + distances.T) / 2.0
    np.fill_diagonal(distances, 0.0)

    # Proyección MDS
    coords = MDS(
        n_components=2,
        metric=True,
        dissimilarity="precomputed",
        n_init=1,
        n_jobs=1,
        random_state=random_state,
    ).fit_transform(distances)

    coords_ref = coords[:n_ref]
    coords_id = coords[n_ref : n_ref + n_id]
    coords_ood = coords[n_ref + n_id :]

    plt.figure(figsize=(8.5, 8.5))
    plt.scatter(
        coords_ref[:, 0],
        coords_ref[:, 1],
        color="#0072B2",
        marker="o",
        alpha=0.45,
        s=18,
        label = rf"$D_{{ID}}$ ($N={n_ref}$)",
    )
    plt.scatter(
        coords_id[:, 0],
        coords_id[:, 1],
        color="#56B4E9",
        marker="^",
        alpha=0.55,
        s=20,
        label = rf"$D_{{ID}}^{{test}}$ ($N={n_id}$)",
    )
    plt.scatter(
        coords_ood[:, 0],
        coords_ood[:, 1],
        color="#E69F00",
        marker="D",
        alpha=0.55,
        s=20,
        label = rf"$D_{{OOD}}^{{test}}$ ($N={len(test_ood_features)}$)"    )

    # Marcar con aro negro todas las imágenes de prueba clasificadas como OOD (> umbral p95)
    anomaly_coords = []
    if id_predicted_ood.any():
        anomaly_coords.append(coords_id[id_predicted_ood])
    if ood_predicted_ood.any():
        anomaly_coords.append(coords_ood[ood_predicted_ood])

    if anomaly_coords:
        all_anomalies = np.concatenate(anomaly_coords, axis=0)
        plt.scatter(
            all_anomalies[:, 0],
            all_anomalies[:, 1],
            facecolors="none",
            edgecolors="#000000",
            s=80,
            linewidths=1.2,
            label=rf"Detected OOD ($> p_{{95}}$, $N={len(all_anomalies)}$)",
        )

    plt.title(f"MDS Projection — {method_name} ({distance_metric.upper()})", fontsize=48)
    plt.xlabel("MDS Dimension 1", fontsize=46)
    plt.ylabel("MDS Dimension 2", fontsize=46)
    plt.xticks(fontsize=40)
    plt.yticks(fontsize=40)
    plt.legend(loc="best", framealpha=0.9, fontsize=40, markerscale=2.0)
    plt.tight_layout()
    plt.savefig(out_path, format="eps", bbox_inches="tight")
    plt.close()


def build_comparison_tables(
    results: dict[str, dict[str, float | int]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Calcula rankings y crea una tabla legible sin alterar las métricas base."""
    numeric = pd.DataFrame(results).T
    if numeric.empty:
        raise ValueError("No hay resultados para construir la comparación global.")

    for metric in QUALITY_METRICS:
        numeric[f"{metric}_rank"] = numeric[metric].rank(
            ascending=False, method="min"
        )
    numeric["mean_rank"] = numeric[[f"{metric}_rank" for metric in QUALITY_METRICS]].mean(axis=1)
    numeric = numeric.sort_values(["mean_rank", "auc"], ascending=[True, False])
    best_methods = {
        metric: numeric.index[np.isclose(numeric[metric], numeric[metric].max())].tolist()
        for metric in QUALITY_METRICS
    }

    display_columns = [
        "auc", "accuracy", "tpr", "tnr", "threshold",
        "n_reference", "n_test_id", "n_test_ood", "embedding_dim", "mean_rank",
    ]
    display = numeric[display_columns].copy()
    for metric in QUALITY_METRICS:
        display[metric] = display[metric].map(
            lambda value, metric=metric: (
                f"{value:.4f}" + (" ★" if np.isclose(value, numeric[metric].max()) else "")
            )
        )
    display["threshold"] = display["threshold"].map(lambda value: f"{value:.4f}")
    for column in ("n_reference", "n_test_id", "n_test_ood", "embedding_dim"):
        display[column] = display[column].map(lambda value: f"{int(value)}")
    display["mean_rank"] = display["mean_rank"].map(lambda value: f"{value:.2f}")
    display = display.rename(columns=DISPLAY_COLUMNS)
    display.index.name = "Método"
    return numeric, display, best_methods


def save_experiment(
    results: dict[str, dict[str, float | int]],
    per_image_tables: dict[str, pd.DataFrame],
    run_config: dict[str, Any],
    out_dir: str,
) -> dict[str, Path]:
    """Guarda métricas globales, configuración y CSV de distancias por imagen."""
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    distance_metric = run_config["distance_metric"]
    run_dir = Path(out_dir).expanduser() / f"ood_{distance_metric}_{run_timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    numeric, _, best_methods = build_comparison_tables(results)
    numeric["distance_metric"] = distance_metric

    summary_csv = run_dir / "summary.csv"
    summary_json = run_dir / "summary.json"
    config_json = run_dir / "run_config.json"
    numeric.to_csv(summary_csv, index_label="method")

    for method, df_scores in per_image_tables.items():
        safe_name = method.lower().replace("-", "_")
        df_scores.to_csv(run_dir / f"distances_{safe_name}_{distance_metric}.csv", index=False)

    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "distance_metric": distance_metric,
                "metric_direction": {
                    "auc": "higher_is_better",
                    "accuracy": "higher_is_better",
                    "tpr": "higher_is_better",
                    "tnr": "higher_is_better",
                    "threshold": "calibration_value_not_ranked",
                },
                "best_methods": best_methods,
                "results": results,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
    with config_json.open("w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2, ensure_ascii=False)
    return {"run_dir": run_dir, "summary_csv": summary_csv, "summary_json": summary_json, "config_json": config_json}


def set_seed(seed: int) -> None:
    """Fija la semilla de los particionados de referencia reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auc_deviation(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mantiene la utilidad pública del script original."""
    return 2.0 * (roc_auc_score(labels, scores) - 0.5)


def _make_imagenet_dataset(
    source: str,
    source_mode: str,
    path_column: str | None,
    root_dir: str | None,
) -> FeatureImageDataset:
    """Carga rutas de carpeta o CSV y adapta mamografías de 1 a 3 canales."""
    def inception_transform(image: torch.Tensor) -> torch.Tensor:
        image = F.interpolate(
            image.unsqueeze(0),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        return image.repeat(3, 1, 1)

    return FeatureImageDataset(
        source=source,
        source_mode=source_mode,
        path_column=path_column,
        root_dir=root_dir,
        transform=inception_transform,
    )


def _load_radimagenet_inception(radimagenet_path: Path) -> nn.Module:
    """Carga RadImageNet InceptionV3 verificando explícitamente las llaves."""
    if not radimagenet_path.is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint RadImageNet: {radimagenet_path}")

    base_model = models.inception_v3(weights=None, aux_logits=False)
    encoder_layers = list(base_model.children())
    backbone = nn.Sequential(*encoder_layers[:-1])
    new_names = [name for name, _ in base_model.named_children()][:-1]
    original_names = [name for name, _ in backbone.named_children()]

    raw_checkpoint = torch.load(radimagenet_path, map_location="cpu", weights_only=True)
    if isinstance(raw_checkpoint, dict) and "state_dict" in raw_checkpoint:
        original_state_dict = raw_checkpoint["state_dict"]
    else:
        original_state_dict = raw_checkpoint

    new_state_dict: dict[str, torch.Tensor] = {}
    unmapped_keys: list[str] = []
    for key, value in original_state_dict.items():
        new_key = key.removeprefix("module.").removeprefix("backbone.")
        old_name = new_key.split(".")[0]
        if old_name in original_names:
            new_name = new_names[original_names.index(old_name)]
            new_state_dict[new_key.replace(old_name, new_name, 1)] = value
        else:
            unmapped_keys.append(key)

    incompatible = base_model.load_state_dict(new_state_dict, strict=False)

    backbone_missing = [
        k for k in incompatible.missing_keys if not k.startswith("fc.")
    ]
    print(
        f"[RadImageNet] Llaves cargadas: {len(new_state_dict)} | "
        f"Missing (excl. fc): {len(backbone_missing)} | "
        f"Unexpected: {len(incompatible.unexpected_keys)} | "
        f"No mapeadas del ckpt: {len(unmapped_keys)}"
    )
    if backbone_missing:
        raise RuntimeError(
            f"Fallo crítico al cargar pesos de RadImageNet. Faltan {len(backbone_missing)} "
            f"llaves del backbone. Ejemplos: {backbone_missing[:10]}"
        )
    if len(new_state_dict) == 0:
        raise RuntimeError(
            "No se mapeó ninguna llave del checkpoint RadImageNet. "
            f"Primeras llaves del archivo: {list(original_state_dict.keys())[:5]}"
        )
    return base_model


def get_imagenet_features(
    reference_source: str,
    test_id_source: str,
    test_ood_source: str,
    weights: str,
    batch_size: int = 16,
    *,
    reference_mode: str = "auto",
    test_id_mode: str = "auto",
    test_ood_mode: str = "auto",
    reference_path_column: str | None = None,
    test_id_path_column: str | None = None,
    test_ood_path_column: str | None = None,
    reference_root: str | None = None,
    test_id_root: str | None = None,
    test_ood_root: str | None = None,
    cache_dir: str | None = None,
    force_recompute: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[list[str], list[str], list[str]]]:
    """Extrae features InceptionV3 usando caché por archivo cuando esté disponible."""
    sources_info = (
        (reference_source, reference_mode, reference_path_column, reference_root),
        (test_id_source, test_id_mode, test_id_path_column, test_id_root),
        (test_ood_source, test_ood_mode, test_ood_path_column, test_ood_root),
    )

    datasets = [
        _make_imagenet_dataset(source, mode, path_column, root_dir)
        for source, mode, path_column, root_dir in sources_info
    ]
    expected_paths_list = [[str(p) for p in ds.paths] for ds in datasets]
    cache_paths = [
        get_cache_file_path(source, weights, cache_dir=cache_dir)
        for source, _, _, _ in sources_info
    ]

    cached_results: list[tuple[np.ndarray, list[str]] | None] = [
        None if force_recompute else load_cached_embeddings(c_path, exp_paths)
        for c_path, exp_paths in zip(cache_paths, expected_paths_list)
    ]

    if any(item is None for item in cached_results):
        device = get_device()
        if weights == "ImageNet":
            try:
                model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
            except AttributeError:
                model = models.inception_v3(pretrained=True)
        elif weights == "RadImageNet":
            radimagenet_path = (
                Path(__file__).resolve().parent
                / "src"
                / "gan-metrics-pytorch"
                / "models"
                / "RadImageNet_InceptionV3.pt"
            )
            model = _load_radimagenet_inception(radimagenet_path)
        else:
            raise ValueError("weights debe ser 'ImageNet' o 'RadImageNet'.")

        model.eval().to(device)
        activations: list[torch.Tensor] = []

        def capture_avgpool(_: nn.Module, __: tuple[Any, ...], output: torch.Tensor) -> None:
            activations.append(output.detach())

        hook = model.avgpool.register_forward_hook(capture_avgpool)
        try:
            with torch.inference_mode():
                for idx, dataset in enumerate(datasets):
                    if cached_results[idx] is not None:
                        continue
                    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                    chunks: list[torch.Tensor] = []
                    batch_paths: list[str] = []
                    for images, paths in tqdm(loader, desc=f"Extrayendo {weights}", unit="batch"):
                        _ = model(images.to(device))
                        chunks.append(activations.pop().cpu().flatten(start_dim=1))
                        batch_paths.extend(str(p) for p in paths)
                    if not chunks:
                        raise RuntimeError(f"No se extrajeron imágenes para {weights}.")
                    feats = torch.cat(chunks, dim=0).numpy().astype(np.float64)
                    save_cached_embeddings(cache_paths[idx], feats, batch_paths)
                    cached_results[idx] = (feats, batch_paths)
        finally:
            hook.remove()

    assert cached_results[0] is not None and cached_results[1] is not None and cached_results[2] is not None
    return (
        (cached_results[0][0], cached_results[1][0], cached_results[2][0]),
        (cached_results[0][1], cached_results[1][1], cached_results[2][1]),
    )


def _resolve_source_paths(
    source: str,
    source_mode: str,
    path_column: str | None,
    root_dir: str | None,
) -> list[str]:
    """Obtiene rutas válidas para Radiomics con la misma semántica que ConvNeXt."""
    dataset = FeatureImageDataset(
        source=source,
        source_mode=source_mode,
        path_column=path_column,
        root_dir=root_dir,
    )
    return [str(path) for path in dataset.paths]


def _align_radiomics_dataframes(
    df_ref: pd.DataFrame,
    df_id: pd.DataFrame,
    df_ood: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Asegura que los tres DataFrames conserven exactamente las mismas columnas válidas."""
    common_cols = [
        col for col in df_ref.columns
        if col in df_id.columns and col in df_ood.columns
    ]

    valid_cols: list[str] = []
    for col in common_cols:
        if not pd.api.types.is_numeric_dtype(df_ref[col]):
            valid_cols.append(col)
            continue

        s_ref = pd.to_numeric(df_ref[col], errors="coerce")
        s_id = pd.to_numeric(df_id[col], errors="coerce")
        s_ood = pd.to_numeric(df_ood[col], errors="coerce")

        has_invalid = (
            not np.isfinite(s_ref.to_numpy(dtype=np.float64)).all()
            or not np.isfinite(s_id.to_numpy(dtype=np.float64)).all()
            or not np.isfinite(s_ood.to_numpy(dtype=np.float64)).all()
        )
        if has_invalid:
            continue

        if np.isclose(s_ref.std(ddof=0), 0.0):
            continue

        valid_cols.append(col)

    return (
        df_ref[valid_cols].copy(),
        df_id[valid_cols].copy(),
        df_ood[valid_cols].copy(),
    )


def get_radiomics_features(
    reference_source: str,
    test_id_source: str,
    test_ood_source: str,
    *,
    reference_mode: str = "auto",
    test_id_mode: str = "auto",
    test_ood_mode: str = "auto",
    reference_path_column: str | None = None,
    test_id_path_column: str | None = None,
    test_ood_path_column: str | None = None,
    reference_root: str | None = None,
    test_id_root: str | None = None,
    test_ood_root: str | None = None,
    num_workers: int = 0,
    cache_dir: str | None = None,
    force_recompute: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[list[str], list[str], list[str]]]:
    """Calcula Radiomics con caché de tablas crudas (.pkl) por fuente."""
    sources = (
        (reference_source, reference_mode, reference_path_column, reference_root, "referencia ID"),
        (test_id_source, test_id_mode, test_id_path_column, test_id_root, "prueba ID"),
        (test_ood_source, test_ood_mode, test_ood_path_column, test_ood_root, "prueba OOD"),
    )
    tables: list[pd.DataFrame] = []
    source_paths: list[list[str]] = []
    for source, mode, path_column, root_dir, label in sources:
        paths = _resolve_source_paths(source, mode, path_column, root_dir)
        source_paths.append(paths)
        cache_path = get_cache_file_path(source, "Radiomics", cache_dir=cache_dir)

        cached_df = None if force_recompute else load_cached_radiomics_df(cache_path, paths)
        if cached_df is not None:
            tables.append(cached_df)
        else:
            print(f"Calculando Radiomics para {label}: {len(paths)} imágenes")
            df_computed = compute_radiomics_from_paths(paths, num_workers=num_workers)
            save_cached_radiomics_df(cache_path, df_computed, paths)
            tables.append(df_computed)

    raw_cols = tables[0].shape[1]
    df_ref, df_id, df_ood = _align_radiomics_dataframes(tables[0], tables[1], tables[2])

    reference_id, test_id, ref_fnames, id_fnames = convert_radiomic_dfs_to_vectors(
        df_ref, df_id, match_sample_count=False, return_image_fnames=True
    )
    reference_ood, test_ood, _, ood_fnames = convert_radiomic_dfs_to_vectors(
        df_ref, df_ood, match_sample_count=False, return_image_fnames=True
    )

    ref_id_arr = np.asarray(reference_id, dtype=np.float64)
    ref_ood_arr = np.asarray(reference_ood, dtype=np.float64)
    test_id_arr = np.asarray(test_id, dtype=np.float64)
    test_ood_arr = np.asarray(test_ood, dtype=np.float64)

    if not (ref_id_arr.shape[1] == ref_ood_arr.shape[1] == test_id_arr.shape[1] == test_ood_arr.shape[1]):
        raise RuntimeError(
            "Desalineación de columnas tras convert_radiomic_dfs_to_vectors: "
            f"ref_id={ref_id_arr.shape[1]}, ref_ood={ref_ood_arr.shape[1]}, "
            f"test_id={test_id_arr.shape[1]}, test_ood={test_ood_arr.shape[1]}"
        )

    if not np.allclose(ref_id_arr, ref_ood_arr, rtol=1e-5, atol=1e-6):
        print(
            "[Radiomics][Advertencia] La normalización de la referencia difiere ligeramente "
            "entre el par (ref, test_id) y (ref, test_ood) porque convert_radiomic_dfs_to_vectors "
            "escala por pares."
        )

    print(
        f"[Radiomics] Columnas crudas: {raw_cols} -> Pre-alineadas: {df_ref.shape[1]} -> "
        f"Vectores finales: {ref_id_arr.shape[1]}"
    )

    final_ref_paths = [str(p) for p in ref_fnames] if len(ref_fnames) == len(ref_id_arr) else source_paths[0]
    final_id_paths = [str(p) for p in id_fnames] if len(id_fnames) == len(test_id_arr) else source_paths[1]
    final_ood_paths = [str(p) for p in ood_fnames] if len(ood_fnames) == len(test_ood_arr) else source_paths[2]

    return (ref_id_arr, test_id_arr, test_ood_arr), (final_ref_paths, final_id_paths, final_ood_paths)


def _build_convnext_loader(
    dataset: FeatureImageDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2
    return DataLoader(dataset, **options)


def get_convnextv2_features(
    reference_source: str,
    test_id_source: str,
    test_ood_source: str,
    checkpoint: str,
    *,
    reference_mode: str = "auto",
    test_id_mode: str = "auto",
    test_ood_mode: str = "auto",
    reference_path_column: str | None = None,
    test_id_path_column: str | None = None,
    test_ood_path_column: str | None = None,
    reference_root: str | None = None,
    test_id_root: str | None = None,
    test_ood_root: str | None = None,
    model_name: str = CONVNEXT_NAME,
    num_classes: int = 4,
    batch_size: int = 32,
    num_workers: int = 0,
    cache_dir: str | None = None,
    force_recompute: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[list[str], list[str], list[str]]]:
    """Extrae embeddings ConvNeXtV2 Base monocanal usando caché por archivo."""
    sources_info = (
        (reference_source, reference_mode, reference_path_column, reference_root),
        (test_id_source, test_id_mode, test_id_path_column, test_id_root),
        (test_ood_source, test_ood_mode, test_ood_path_column, test_ood_root),
    )

    datasets = [
        FeatureImageDataset(
            source=source,
            source_mode=mode,
            path_column=path_column,
            root_dir=root_dir,
        )
        for source, mode, path_column, root_dir in sources_info
    ]
    expected_paths_list = [[str(p) for p in ds.paths] for ds in datasets]
    cache_paths = [
        get_cache_file_path(source, "ConvNeXtV2-Mammo", cache_dir=cache_dir)
        for source, _, _, _ in sources_info
    ]

    cached_results: list[tuple[np.ndarray, list[str]] | None] = [
        None
        if force_recompute
        else load_cached_embeddings(c_path, exp_paths, expected_checkpoint=checkpoint)
        for c_path, exp_paths in zip(cache_paths, expected_paths_list)
    ]

    if any(item is None for item in cached_results):
        device = get_device()
        model = load_feature_extractor(
            checkpoint_path=checkpoint,
            num_classes=num_classes,
            model_name=model_name,
            device=device,
        )
        for idx, dataset in enumerate(datasets):
            if cached_results[idx] is not None:
                continue
            loader = _build_convnext_loader(dataset, batch_size, num_workers, device)
            feats, paths = extract_features(model, loader, device)
            str_paths = [str(p) for p in paths]
            save_cached_embeddings(cache_paths[idx], feats, str_paths, checkpoint=checkpoint)
            cached_results[idx] = (feats, str_paths)

    assert cached_results[0] is not None and cached_results[1] is not None and cached_results[2] is not None
    return (
        (cached_results[0][0], cached_results[1][0], cached_results[2][0]),
        (cached_results[0][1], cached_results[1][1], cached_results[2][1]),
    )


def evaluate_representation(
    reference_features: np.ndarray,
    test_id_features: np.ndarray,
    test_ood_features: np.ndarray,
    test_id_paths: list[str],
    test_ood_paths: list[str],
    method_name: str,
    *,
    distance_metric: str = "l2",
    val_frac: float = 0.1,
    use_val_set: bool = False,
    seed: int = 1338,
) -> tuple[dict[str, float | int], pd.DataFrame, np.ndarray, np.ndarray]:
    """Evalúa AUC y umbral p95 con distancia L2 original o Mahalanobis + Ledoit-Wolf."""
    if distance_metric not in {"l2", "mahalanobis"}:
        raise ValueError(f"distance_metric debe ser 'l2' o 'mahalanobis', recibido: {distance_metric}")

    reference_features = np.asarray(reference_features, dtype=np.float64)
    test_id_features = np.asarray(test_id_features, dtype=np.float64)
    test_ood_features = np.asarray(test_ood_features, dtype=np.float64)

    if reference_features.ndim != 2:
        raise ValueError("La referencia debe tener forma (n_muestras, n_features).")
    if test_id_features.ndim != 2 or test_ood_features.ndim != 2:
        raise ValueError("Los conjuntos de prueba deben tener forma (n_muestras, n_features).")
    if len(reference_features) < 2:
        raise ValueError("Se requieren al menos dos muestras de referencia.")
    if len(test_id_features) == 0 or len(test_ood_features) == 0:
        raise ValueError("Los conjuntos ID y OOD de prueba no pueden estar vacíos.")
    if not 0 < val_frac < 1:
        raise ValueError("--val-frac debe estar estrictamente entre 0 y 1.")

    rng = np.random.default_rng(seed)
    n_validation = min(
        max(1, int(round(val_frac * len(reference_features)))),
        len(reference_features) - 1,
    )
    validation_indices = rng.choice(
        len(reference_features), size=n_validation, replace=False
    )
    training_mask = np.ones(len(reference_features), dtype=bool)
    training_mask[validation_indices] = False
    training_features = reference_features[training_mask]
    validation_features = reference_features[validation_indices]
    if not use_val_set:
        validation_features = training_features

    if distance_metric == "l2":
        # Protocolo original (Konz et al.): media empírica y distancia Euclidiana L2 pura
        centroid = training_features.mean(axis=0)
        id_distances = np.linalg.norm(test_id_features - centroid, axis=1)
        ood_distances = np.linalg.norm(test_ood_features - centroid, axis=1)
        validation_distances = np.linalg.norm(validation_features - centroid, axis=1)
    else:
        # Mejora propuesta: estimador de covarianza regularizada Ledoit-Wolf + distancia de Mahalanobis
        lw = LedoitWolf().fit(training_features)
        centroid = lw.location_
        covariance = lw.covariance_
        id_distances = mahalanobis_distances(test_id_features, centroid, covariance)
        ood_distances = mahalanobis_distances(test_ood_features, centroid, covariance)
        validation_distances = mahalanobis_distances(validation_features, centroid, covariance)

    scores = np.concatenate([id_distances, ood_distances])
    labels = np.concatenate([
        np.zeros(len(id_distances), dtype=np.int64),
        np.ones(len(ood_distances), dtype=np.int64),
    ])
    threshold = float(np.percentile(validation_distances, 95))
    predictions = (scores > threshold).astype(np.int64)
    id_pred_ood = (id_distances > threshold)
    ood_pred_ood = (ood_distances > threshold)

    false_positive_rate = float(np.mean(predictions[labels == 0] == 1))
    true_positive_rate = float(np.mean(predictions[labels == 1] == 1))

    all_paths = list(test_id_paths) + list(test_ood_paths)
    splits = (["test_id"] * len(id_distances)) + (["test_ood"] * len(ood_distances))
    per_image_df = pd.DataFrame(
        {
            "method": method_name,
            "distance_metric": distance_metric,
            "split": splits,
            "image_path": all_paths,
            "true_label": labels,
            "distance": scores,
            "threshold_p95": threshold,
            "predicted_ood": predictions.astype(bool),
        }
    ).sort_values("distance", ascending=False).reset_index(drop=True)

    metrics = {
        "auc": float(roc_auc_score(labels, scores)),
        "threshold": threshold,
        "accuracy": float(np.mean(predictions == labels)),
        "tpr": true_positive_rate,
        "tnr": float(1.0 - false_positive_rate),
        "n_reference": int(len(reference_features)),
        "n_test_id": int(len(test_id_features)),
        "n_test_ood": int(len(test_ood_features)),
        "embedding_dim": int(reference_features.shape[1]),
    }
    return metrics, per_image_df, id_pred_ood, ood_pred_ood


def main(
    reference_source: str,
    test_id_source: str,
    test_ood_source: str,
    checkpoint: str | None = None,
    *,
    only: list[str] | None = None,
    distance_metric: str = "l2",
    val_frac: float = 0.1,
    use_val_set: bool = False,
    seed: int = 1338,
    reference_mode: str = "auto",
    test_id_mode: str = "auto",
    test_ood_mode: str = "auto",
    reference_path_column: str | None = None,
    test_id_path_column: str | None = None,
    test_ood_path_column: str | None = None,
    reference_root: str | None = None,
    test_id_root: str | None = None,
    test_ood_root: str | None = None,
    model_name: str = CONVNEXT_NAME,
    num_classes: int = 4,
    batch_size: int = 32,
    num_workers: int = 0,
    radiomics_workers: int = 0,
    cache_dir: str | None = None,
    force_recompute: bool = False,
    out_dir: str = "resultados_ood",
) -> dict[str, dict[str, float | int]]:
    """Compara las representaciones seleccionadas con L2 original o Mahalanobis + Ledoit-Wolf."""
    available_methods = ("Radiomics", "ConvNeXtV2-Mammo", "ImageNet", "RadImageNet")
    selected_methods = list(available_methods if only is None else only)
    invalid_methods = sorted(set(selected_methods).difference(available_methods))
    if invalid_methods:
        raise ValueError(
            f"Métodos desconocidos: {invalid_methods}. Opciones: {list(available_methods)}"
        )
    if not selected_methods:
        raise ValueError("Debe seleccionar al menos un método.")
    if "ConvNeXtV2-Mammo" in selected_methods and not checkpoint:
        raise ValueError("ConvNeXtV2-Mammo requiere --checkpoint.")

    set_seed(seed)
    results: dict[str, dict[str, float | int]] = {}
    per_image_tables: dict[str, pd.DataFrame] = {}
    mds_payloads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for method in selected_methods:
        print(f"\n=== Resultados usando {method} [distancia: {distance_metric}] ===")
        if method in {"ImageNet", "RadImageNet"}:
            features, paths = get_imagenet_features(
                reference_source,
                test_id_source,
                test_ood_source,
                method,
                batch_size=batch_size,
                reference_mode=reference_mode,
                test_id_mode=test_id_mode,
                test_ood_mode=test_ood_mode,
                reference_path_column=reference_path_column,
                test_id_path_column=test_id_path_column,
                test_ood_path_column=test_ood_path_column,
                reference_root=reference_root,
                test_id_root=test_id_root,
                test_ood_root=test_ood_root,
                cache_dir=cache_dir,
                force_recompute=force_recompute,
            )
        elif method == "Radiomics":
            features, paths = get_radiomics_features(
                reference_source,
                test_id_source,
                test_ood_source,
                reference_mode=reference_mode,
                test_id_mode=test_id_mode,
                test_ood_mode=test_ood_mode,
                reference_path_column=reference_path_column,
                test_id_path_column=test_id_path_column,
                test_ood_path_column=test_ood_path_column,
                reference_root=reference_root,
                test_id_root=test_id_root,
                test_ood_root=test_ood_root,
                num_workers=radiomics_workers,
                cache_dir=cache_dir,
                force_recompute=force_recompute,
            )
        else:
            features, paths = get_convnextv2_features(
                reference_source,
                test_id_source,
                test_ood_source,
                checkpoint,  # type: ignore[arg-type]
                reference_mode=reference_mode,
                test_id_mode=test_id_mode,
                test_ood_mode=test_ood_mode,
                reference_path_column=reference_path_column,
                test_id_path_column=test_id_path_column,
                test_ood_path_column=test_ood_path_column,
                reference_root=reference_root,
                test_id_root=test_id_root,
                test_ood_root=test_ood_root,
                model_name=model_name,
                num_classes=num_classes,
                batch_size=batch_size,
                num_workers=num_workers,
                cache_dir=cache_dir,
                force_recompute=force_recompute,
            )

        result, per_image_df, id_pred_ood, ood_pred_ood = evaluate_representation(
            *features,
            test_id_paths=paths[1],
            test_ood_paths=paths[2],
            method_name=method,
            distance_metric=distance_metric,
            val_frac=val_frac,
            use_val_set=use_val_set,
            seed=seed,
        )
        results[method] = result
        per_image_tables[method] = per_image_df
        mds_payloads[method] = (
            features[0],
            features[1],
            features[2],
            id_pred_ood,
            ood_pred_ood,
        )
        print(
            f"AUC={result['auc']:.3f} | Accuracy={result['accuracy']:.3f} | "
            f"TPR/sensibilidad={result['tpr']:.3f} | "
            f"TNR/especificidad={result['tnr']:.3f} | "
            f"umbral p95={result['threshold']:.4f}"
        )

    missing_methods = [method for method in selected_methods if method not in results]
    if missing_methods:
        raise RuntimeError(
            "La comparación no se completó para: "
            f"{missing_methods}. No se generará un resumen parcial."
        )

    run_config = {
        "reference_source": reference_source,
        "test_id_source": test_id_source,
        "test_ood_source": test_ood_source,
        "checkpoint": checkpoint,
        "methods": selected_methods,
        "distance_metric": distance_metric,
        "reference_mode": reference_mode,
        "test_id_mode": test_id_mode,
        "test_ood_mode": test_ood_mode,
        "reference_path_column": reference_path_column,
        "test_id_path_column": test_id_path_column,
        "test_ood_path_column": test_ood_path_column,
        "reference_root": reference_root,
        "test_id_root": test_id_root,
        "test_ood_root": test_ood_root,
        "model_name": model_name,
        "num_classes": num_classes,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "radiomics_workers": radiomics_workers,
        "cache_dir": cache_dir,
        "force_recompute": force_recompute,
        "val_frac": val_frac,
        "use_val_set": use_val_set,
        "seed": seed,
    }
    _, display_table, best_methods = build_comparison_tables(results)
    files = save_experiment(results, per_image_tables, run_config, out_dir)

    for method, (ref_f, id_f, ood_f, id_anom, ood_anom) in mds_payloads.items():
        safe_name = method.lower().replace("-", "_")
        mds_path = files["run_dir"] / f"mds_{safe_name}_{distance_metric}.eps"
        project_and_plot_ood_mds(
            reference_features=ref_f,
            test_id_features=id_f,
            test_ood_features=ood_f,
            id_predicted_ood=id_anom,
            ood_predicted_ood=ood_anom,
            method_name=method,
            distance_metric=distance_metric,
            out_path=mds_path,
            random_state=seed,
        )

    print(f"\n=== Comparación global [{distance_metric.upper()}] (↑ mayor es mejor; ★ mejor valor por métrica) ===")
    print(display_table.to_string())
    print("Mejor método por métrica: " + "; ".join(
        f"{DISPLAY_COLUMNS[metric]}: {', '.join(methods)}"
        for metric, methods in best_methods.items()
    ))
    print(f"Registro del experimento: {files['run_dir']}")
    print(f"Resumen numérico: {files['summary_csv']}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Comparación OOD: ImageNet, RadImageNet, Radiomics y ConvNeXtV2-Mammo.")
    parser.add_argument("--reference-source", "--img-folder-ref-id", "--img_folder_ref_id", dest="reference_source", required=True, help="Carpeta o CSV del conjunto de referencia ID.")
    parser.add_argument("--test-id-source", "--img-folder-test-id", "--img_folder_test_id", dest="test_id_source", required=True, help="Carpeta o CSV del conjunto de prueba ID.")
    parser.add_argument("--test-ood-source", "--img-folder-test-ood", "--img_folder_test_ood", dest="test_ood_source", required=True, help="Carpeta o CSV del conjunto de prueba OOD.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint ConvNeXtV2 Base monocanal.")
    parser.add_argument("--only", default=None, help="Métodos separados por coma. Por defecto: Radiomics,ConvNeXtV2-Mammo,ImageNet,RadImageNet.")
    parser.add_argument(
        "--distance-metric",
        choices=("l2", "mahalanobis"),
        default="l2",
        help="Métrica de distancia al centroide de referencia: 'l2' (default, distancia Euclidiana original de Konz et al.) o 'mahalanobis' (covarianza regularizada Ledoit-Wolf).",
    )
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--use-val-set", action="store_true")
    parser.add_argument("--seed", type=int, default=1338)
    parser.add_argument("--reference-mode", choices=("auto", "folder", "csv"), default="auto")
    parser.add_argument("--test-id-mode", choices=("auto", "folder", "csv"), default="auto")
    parser.add_argument("--test-ood-mode", choices=("auto", "folder", "csv"), default="auto")
    parser.add_argument("--reference-path-column", default=None)
    parser.add_argument("--test-id-path-column", default=None)
    parser.add_argument("--test-ood-path-column", default=None)
    parser.add_argument("--reference-root", default=None)
    parser.add_argument("--test-id-root", default=None)
    parser.add_argument("--test-ood-root", default=None)
    parser.add_argument("--model-name", default=CONVNEXT_NAME)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--radiomics-workers", type=int, default=24, help="Procesos para Radiomics; 0 procesa en serie.")
    parser.add_argument("--cache-dir", default=None, help="Carpeta opcional para guardar/leer los archivos de caché. Por defecto se guardan junto a cada CSV.")
    parser.add_argument("--force-recompute", action="store_true", help="Ignora los archivos cacheados y recalcula las características.")
    parser.add_argument("--out-dir", default="resultados_ood", help="Carpeta base donde se guardará una subcarpeta por ejecución.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    arguments = vars(args)
    only_value = arguments.pop("only")
    selected = [name.strip() for name in only_value.split(",")] if only_value else None
    main(**arguments, only=selected)