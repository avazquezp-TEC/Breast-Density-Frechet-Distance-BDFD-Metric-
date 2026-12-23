"""Utilidades de carga para métricas distribucionales de mamografías.

Este módulo prepara imágenes de un canal para el extractor ConvNeXt V2. Puede
leer archivos PNG/JPG/TIFF/BMP o DICOM, ya sea buscando recursivamente en una
carpeta o tomando las rutas desde una columna de un CSV.
Este archivo no es evolución de d_dataset_manage.py, sino que es un reemplazo
unicamente para calcular las versiones de frechet y KID


probando el 01/12/2026

"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

# 1) Configuración común: tamaño de entrada usado por el clasificador ConvNeXt.
IMAGE_SIZE = 512
IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm", ".dicom",
}
PATH_COLUMN_CANDIDATES = (
    "image_path",
    "path",
    "filepath",
    "file_path",
    "preprocessed_image_path",
    "ruta_imagen",
    "ruta",
)


def minmax_normalize(image: torch.Tensor) -> torch.Tensor:
    """Normaliza una imagen individual al intervalo [0, 1]."""
    minimum = image.amin()
    maximum = image.amax()
    if maximum > minimum:
        return (image - minimum) / (maximum - minimum)
    return torch.zeros_like(image)


# 2) Conversión DICOM: conserva profundidad de bits y unifica MONOCHROME1.
def dicom_to_gray_tensor(dataset: pydicom.dataset.FileDataset) -> torch.Tensor:
    """Convierte un DICOM 2D en tensor float32 de forma (1, H, W)."""
    pixels = dataset.pixel_array.astype(np.float32)
    if pixels.ndim != 2:
        raise ValueError(
            f"Se esperaba un DICOM monocanal 2D; se obtuvo pixel_array con forma {pixels.shape}."
        )

    tensor = minmax_normalize(torch.from_numpy(np.ascontiguousarray(pixels))).unsqueeze(0)
    photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric.upper() == "MONOCHROME1":
        tensor = 1.0 - tensor
    return tensor


# 3) Conversión de imágenes convencionales: no cuantiza imágenes de 16 bits.
def load_gray_tensor(image_path: str | Path) -> torch.Tensor:
    """Lee una imagen no DICOM como tensor monocanal float32 normalizado."""
    image_path = Path(image_path)
    with Image.open(image_path) as image_file:
        if image_file.mode.startswith("I") or image_file.mode == "F":
            array = np.asarray(image_file, dtype=np.float32)
        else:
            array = np.asarray(image_file.convert("L"), dtype=np.float32)
    return minmax_normalize(torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0))


# 4) Punto único de carga: selecciona automáticamente DICOM o formato de imagen.
def load_mammogram_tensor(image_path: str | Path) -> torch.Tensor:
    """Lee una mamografía y devuelve (1, H, W) en [0, 1]."""
    image_path = Path(image_path)
    if image_path.suffix.lower() in {".dcm", ".dicom"}:
        logging.debug("Cargando DICOM: %s", image_path)
        return dicom_to_gray_tensor(pydicom.dcmread(image_path))
    return load_gray_tensor(image_path)


class PadToSquareTensor:
    """Redimensiona sin deformar y completa con ceros hasta un cuadrado."""

    def __init__(self, size: int = IMAGE_SIZE, fill: float = 0.0) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 3 or image.shape[0] != 1:
            raise ValueError(
                f"Se esperaba un tensor monocanal (1, H, W); se obtuvo {tuple(image.shape)}."
            )
        _, height, width = image.shape
        scale = self.size / max(height, width)
        new_h = max(1, round(height * scale))
        new_w = max(1, round(width * scale))
        if (new_h, new_w) != (height, width):
            image = F.interpolate(
                image.unsqueeze(0),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0).clamp_(0.0, 1.0)

        pad_h = self.size - new_h
        pad_w = self.size - new_w
        pads = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
        return F.pad(image, pads, mode="constant", value=self.fill)


# 5) Transformación determinista para evaluación: no añade aumentos aleatorios.
feature_transforms = PadToSquareTensor(IMAGE_SIZE, fill=0.0) #transformación a tensor y normalización a [0,1] y redimensionamiento a 512x512


class FeatureImageDataset(Dataset):
    """Dataset para extraer embeddings desde una carpeta o un CSV de rutas.

    Parámetros
    ----------
    source:
        Directorio de imágenes o archivo CSV.
    source_mode:
        ``"folder"``, ``"csv"`` o ``"auto"``. En automático, un directorio
        se trata como carpeta y un archivo ``.csv`` como tabla de rutas.
    path_column:
        Nombre de la columna de rutas en un CSV. Si se omite, se busca una
        columna habitual, por ejemplo ``image_path`` o ``preprocessed_image_path``.
    root_dir:
        Raíz para las rutas relativas del CSV. Por defecto es la carpeta del CSV.
    """
    # 0) Inicialización: determina la fuente y carga las rutas válidas.
    def __init__(
        self,
        source: str | Path,
        source_mode: str = "auto",
        path_column: str | None = None,
        root_dir: str | Path | None = None,
        transform=feature_transforms,
    ) -> None:
        self.logger = logging.getLogger(__name__)
        self.source = Path(source).expanduser()
        self.source_mode = self._resolve_mode(source_mode)
        self.transform = transform

        # 6) Reunir rutas válidas según la fuente elegida; no filtra por categorías.
        if self.source_mode == "folder":
            self.paths = self._paths_from_folder()
        else:
            self.paths = self._paths_from_csv(path_column=path_column, root_dir=root_dir)

        if not self.paths:
            raise RuntimeError(f"No se encontraron imágenes válidas en: {self.source}")

    def _resolve_mode(self, source_mode: str) -> str:
        if source_mode not in {"auto", "folder", "csv"}:
            raise ValueError("source_mode debe ser 'auto', 'folder' o 'csv'.")
        if source_mode != "auto":
            return source_mode
        if self.source.is_dir():
            return "folder"
        if self.source.suffix.lower() == ".csv":
            return "csv"
        raise ValueError(
            f"No se pudo inferir el tipo de fuente para '{self.source}'. "
            "Use source_mode='folder' o source_mode='csv'."
        )

    def _paths_from_folder(self) -> list[Path]:
        if not self.source.is_dir():
            raise FileNotFoundError(f"La carpeta no existe: {self.source}")
        return sorted(
            path for path in self.source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _paths_from_csv(
        self,
        path_column: str | None,
        root_dir: str | Path | None,
    ) -> list[Path]:
        if not self.source.is_file():
            raise FileNotFoundError(f"El CSV no existe: {self.source}")
        table = pd.read_csv(self.source)
        column = self._resolve_path_column(table, path_column)
        base_dir = Path(root_dir).expanduser() if root_dir is not None else self.source.parent

        resolved_paths: list[Path] = []
        missing_paths: list[Path] = []
        for value in table[column]:
            if pd.isna(value) or not str(value).strip():
                continue
            path = Path(str(value)).expanduser()
            path = path if path.is_absolute() else base_dir / path
            if path.is_file():
                resolved_paths.append(path)
            elif len(missing_paths) < 10:
                missing_paths.append(path)

        omitted = len(table) - len(resolved_paths)
        if omitted:
            examples = "; ".join(str(path) for path in missing_paths)
            self.logger.warning(
                "Se omitieron %d filas del CSV por rutas vacías o inexistentes. Ejemplos: %s",
                omitted,
                examples or "no disponibles",
            )
        return resolved_paths

    @staticmethod
    def _resolve_path_column(table: pd.DataFrame, path_column: str | None) -> str:
        if path_column is not None:
            if path_column not in table.columns:
                raise KeyError(
                    f"La columna '{path_column}' no existe. Columnas disponibles: {list(table.columns)}"
                )
            return path_column

        candidates = [column for column in PATH_COLUMN_CANDIDATES if column in table.columns]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise KeyError(
                "No se detectó una columna de rutas. Use --reference-path-column o "
                "--candidate-path-column. Columnas disponibles: "
                f"{list(table.columns)}"
            )
        raise KeyError(
            "Hay varias columnas candidatas de rutas: "
            f"{candidates}. Indique explícitamente la columna que desea usar."
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        # 7) Cargar, normalizar y redimensionar la imagen; también devolver su ruta.
        path = self.paths[idx]
        image = load_mammogram_tensor(path)
        return self.transform(image), str(path)

if __name__ == "__main__":
    t_tif = load_gray_tensor("/home/angel/model_test/mammography_validation/Experimentos_FID/artifitial_Jorge/image_002_CC.tiff")
    t_dcm = dicom_to_gray_tensor(pydicom.dcmread("/home/angel/model_test/mammography_validation/Experimentos_FID/RSNA/train_curated/10038/1967300488.dcm"))
    print("DICOM:", t_dcm.dtype, t_dcm.shape, t_dcm.min().item(), t_dcm.max().item(), t_dcm.mean().item(), t_dcm.std().item())
    print("TIFF :", t_tif.dtype, t_tif.shape, t_tif.min().item(), t_tif.max().item(), t_tif.mean().item(), t_tif.std().item())