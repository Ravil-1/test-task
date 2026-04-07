import argparse
from pathlib import Path
from typing import Optional, Tuple
import joblib
import numpy as np
import cv2
from .utils.config import config

IMG_WIDTH: int = config.config['image'].getint("IMG_WIDTH", 3200)
IMG_HEIGHT: int = config.config['image'].getint("IMG_HEIGHT", 1800)


def get_model_path(source: str) -> Path:
    source = source.lower()
    if source not in {"top", "bottom"}:
        raise ValueError("source must be 'top' or 'bottom'")
    script_dir = Path(__file__).resolve().parent
    return script_dir / "models" / f"{source}.joblib"


def load_model(source: str):
    """Загружает обученную модель KNN."""
    model_path = get_model_path(source)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def extract_histogram(image_path: str, x: float, y: float, patch_size: int = 32) -> np.ndarray:
    """
    Извлекает локальную гистограмму вокруг координаты в изображении.
    
    Args:
        image_path: Путь к изображению
        x, y: Координаты центра патча
        patch_size: Размер патча в пиксельных единицах
        
    Returns:
        16-бинная гистограмма (нормализованная)
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros(16, dtype=np.float64)
        x1 = max(0, int(x - patch_size // 2))
        x2 = min(img.shape[1], int(x + patch_size // 2))
        y1 = max(0, int(y - patch_size // 2))
        y2 = min(img.shape[0], int(y + patch_size // 2))
        patch = img[y1:y2, x1:x2]
        if patch.size < (patch_size // 2) ** 2:
            return np.zeros(16, dtype=np.float64)
        hist = cv2.calcHist([patch], [0], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        return hist
    except Exception:
        return np.zeros(16, dtype=np.float64)


def predict(x: float, y: float, source: str, image_path: Optional[str] = None) -> Tuple[float, float]:
    """
    Предсказывает координаты door2 камеры из координат source камеры.
    
    Args:
        x, y: Координаты в source камере (top или bottom)
        source: 'top' или 'bottom'
        image_path: Опционально – путь к изображению для извлечения гистограммы 
        Если не задан, использует приблизительную нулевую гистограмму
    
    Returns:
        (x_door2, y_door2) – координаты в door2 камере
    """
    model = load_model(source)
    if image_path and Path(image_path).exists():
        hist = extract_histogram(image_path, x, y)
    else:
        hist = np.zeros(16, dtype=np.float64)
    

    feature = np.concatenate([
        [float(x), float(y)],
        [x / IMG_WIDTH, y / IMG_HEIGHT],
        hist,
    ]).reshape(1, -1)
    
    predicted = model.predict(feature)[0]
    return float(predicted[0]), float(predicted[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict door2 coordinates from top/bottom camera coordinates"
    )
    parser.add_argument("x", type=float, help="Координата X на исходном изображении (0-3200)")
    parser.add_argument("y", type=float, help="Координата Y на исходном изображении (0-1800)")
    parser.add_argument(
        "source",
        choices=["top", "bottom"],
        help="Source camera: 'top'  or 'bottom'"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Дополнительный путь к исходному изображению с камеры для лучшего извлечения гистограммы"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        x_door2, y_door2 = predict(args.x, args.y, args.source, args.image)
        print(f"Input:  {args.source} camera ({args.x:.1f}, {args.y:.1f})")
        print(f"Output: door2 camera ({x_door2:.1f}, {y_door2:.1f})")
    except Exception as e:
        print(f"Error: {e}")
        import sys
        sys.exit(1)

if __name__ == "__main__":
    main()
