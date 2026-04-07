import json
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import cv2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

IMG_WIDTH = 3200.0
IMG_HEIGHT = 1800.0
INPUT_SCALE = np.array([IMG_WIDTH, IMG_HEIGHT], dtype=np.float64)
OUTPUT_SCALE = np.array([IMG_WIDTH, IMG_HEIGHT], dtype=np.float64)


def get_root_path() -> Path:
    """Возвращает корневую папку проекта."""
    # script_dir = Path(__file__).resolve().parent
    script_dir = Path.cwd()
    return script_dir


def read_json(path: Path):
    """Читает JSON-файл и возвращает его содержимое."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split(dataset_root: Path) -> Dict[str, List[str]]:
    """Загружает разделение train/val из split.json."""
    split_path = dataset_root / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"split.json not found at {split_path}")
    return read_json(split_path)


def load_source_points(dataset_root: Path, session_paths: List[str], source: str) -> Tuple[np.ndarray, np.ndarray]:
    """Загружает совпадающие координаты source -> door2 из сессий"""
    source = source.lower()
    if source not in {"top", "bottom"}:
        raise ValueError("source must be 'top' or 'bottom'")

    xs: List[Tuple[float, float]] = []
    ys: List[Tuple[float, float]] = []

    for relative_path in session_paths:
        session_dir = dataset_root / relative_path
        coords_path = session_dir / f"coords_{source}.json"
        if not coords_path.exists():
            continue

        data = read_json(coords_path)
        for item in data:
            door2 = {point["number"]: (point["x"], point["y"]) for point in item["image1_coordinates"]}
            source_coords = {point["number"]: (point["x"], point["y"]) for point in item["image2_coordinates"]}
            common_keys = sorted(set(door2) & set(source_coords))
            for key in common_keys:
                xs.append(source_coords[key])
                ys.append(door2[key])

    if not xs:
        raise ValueError(f"No coordinate pairs found for source={source}")

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Нормализует координаты в диапазон [0, 1] по размеру изображения"""
    return points / INPUT_SCALE


def estimate_homography(src_points: np.ndarray, dst_points: np.ndarray, ransac_thresh: float = 8.0):
    """Оценивает матрицу гомографии из точек source -> door2"""
    if src_points.shape[0] < 4 or dst_points.shape[0] < 4:
        raise ValueError("must 4 point correspondences are required for homography")
    H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, ransac_thresh)
    if H is None:
        raise RuntimeError("Could not estimate homography")
    return H, mask.reshape(-1)


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Применяет матрицу гомографии к набору точек Nx2"""
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(" array must have shape (N, 2)")

    homogeneous = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    transformed = homogeneous @ H.T
    transformed = transformed[:, :2] / transformed[:, 2:3]
    return transformed


def denormalize_points(points: np.ndarray) -> np.ndarray:
    """Приводит нормализованные точки обратно к пиксельным координатам."""
    return points * OUTPUT_SCALE


def build_mapper(degree: int = 2, alpha: float = 1.0) -> Pipeline:
    """Строит полиномиальную модель с регуляризацией Ridge."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("ridge", Ridge(alpha=alpha, random_state=42)),
        ]
    )


def fit_source_mapper(X: np.ndarray, Y: np.ndarray, degree: int = 2, alpha: float = 1.0) -> Pipeline:
    """Обучает полиномиальную регрессионную модель source->door2."""
    model = build_mapper(degree=degree, alpha=alpha)
    model.fit(normalize_points(X), normalize_points(Y))
    return model


def build_knn_mapper(n_neighbors: int = 20, weights: Literal['uniform', 'distance'] = 'distance') -> KNeighborsRegressor:
    """Возвращает KNN регрессор с заданными параметрами."""
    return KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights)


def fit_knn_mapper(X: np.ndarray, Y: np.ndarray, n_neighbors: int = 20, weights: Literal['uniform', 'distance'] = 'distance'):
    """Обучает KNN модель"""
    model = build_knn_mapper(n_neighbors=n_neighbors, weights=weights)
    model.fit(X, Y)
    return model


def evaluate_med(model, X: np.ndarray, Y: np.ndarray) -> float:
    """Вычисляет MED"""
    predictions = model.predict(X)
    predictions = np.asarray(predictions)
    errors = np.linalg.norm(predictions - Y, axis=1)
    return float(np.mean(errors))
