import json
from pathlib import Path
import argparse
import joblib
import numpy as np
import cv2
from sklearn.neighbors import KNeighborsRegressor
from .utils.utils import get_root_path, load_split
from .utils.config import config

IMG_WIDTH: int = config.config['image'].getint("IMG_WIDTH", 3200)
IMG_HEIGHT: int = config.config['image'].getint("IMG_HEIGHT", 1800)

def load_training_data_simple(dataset_root: Path, session_paths, source: str):
    """Загружает данные"""
    X, Y = [], []
    patch_size = 32
    
    for relative_path in session_paths:
        session_dir = dataset_root / relative_path
        coords_path = session_dir / f'coords_{source}.json'
        if not coords_path.exists():
            continue
        with open(coords_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        source_files = list((session_dir / source).glob('*.jpg'))
        if not source_files:
            continue
        source_img = cv2.imread(str(source_files[0]), cv2.IMREAD_GRAYSCALE)
        if source_img is None:
            continue
        for item in data:
            door2_points = {p['number']: (p['x'], p['y']) for p in item['image1_coordinates']}
            source_points = {p['number']: (p['x'], p['y']) for p in item['image2_coordinates']}
            for k in sorted(set(door2_points) & set(source_points)):
                src_x, src_y = source_points[k]
                door2_x, door2_y = door2_points[k]
                x1 = max(0, int(src_x - patch_size // 2))
                x2 = min(source_img.shape[1], int(src_x + patch_size // 2))
                y1 = max(0, int(src_y - patch_size // 2))
                y2 = min(source_img.shape[0], int(src_y + patch_size // 2))
                patch = source_img[y1:y2, x1:x2]
                if patch.size < (patch_size // 2) ** 2:
                    continue
                hist = cv2.calcHist([patch], [0], None, [16], [0, 256]).flatten()
                hist = hist / (hist.sum() + 1e-6)
                feature = np.concatenate([
                    [src_x, src_y],
                    [src_x / IMG_WIDTH, src_y / IMG_HEIGHT],
                    hist,
                ])
                X.append(feature)
                Y.append([door2_x, door2_y])
    return np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)


def save_model(model, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def save_metrics(metrics: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)


def evaluate_med(model, X: np.ndarray, Y: np.ndarray) -> float:
    predictions = model.predict(X)
    errors = np.linalg.norm(predictions - Y, axis=1)
    return float(np.mean(errors))


def run_training(dataset_root: Path, model_dir: Path, metrics_path: Path) -> None:
    split = load_split(dataset_root)
    train_paths = split['train']
    val_paths = split['val']
    metrics = {}
    config = {
        'top': 30,
        'bottom': 30,
    }
    
    for source in ['top', 'bottom']:
        print(f"Training model for source={source}")
        X_train, Y_train = load_training_data_simple(dataset_root, train_paths, source)
        if len(X_train) == 0:
            print(f"  No training data for {source}")
            continue
        # KNN с оптимальным k
        k = config[source]
        model = KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=-1)
        model.fit(X_train, Y_train)
        save_model(model, model_dir / f'{source}.joblib')
        
        X_val, Y_val = load_training_data_simple(dataset_root, val_paths, source)
        if len(X_val) > 0:
            med = evaluate_med(model, X_val, Y_val)
            metrics[f'{source}_to_door2_med'] = round(med, 4)
            metrics[f'{source}_train_pairs'] = int(X_train.shape[0])
            metrics[f'{source}_val_pairs'] = int(X_val.shape[0])
            print(f"  {source} MED on validation: {med:.4f} px (k={k})")
        else:
            print(f"No validation data for {source}")

    save_metrics(metrics, metrics_path)
    print(f"\nSaved models to {model_dir}")
    print(f"\nSaved metrics to {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train source-to-door2 coordinate mapping models')
    parser.add_argument(
        '--dataset-root',
        type=Path,
        default=get_root_path() / "src",
        help='Корневой каталог набора данных, содержащий split.json, train/ и val/',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=get_root_path() / 'solution' / 'models',
        help='Каталог, в котором сохраняются обученные модели'
    )
    parser.add_argument(
        '--metrics-path',
        type=Path,
        default=get_root_path() / 'solution' / 'metrics.json',
        help='Путь к файлу с метриками',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training(
        dataset_root=args.dataset_root,
        model_dir=args.output_dir,
        metrics_path=args.metrics_path,
    )


if __name__ == '__main__':
    main()




