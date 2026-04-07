""" гомография + KNN для локального уточнения"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from solution.utils.utils import get_root_path, load_split, load_source_points, estimate_homography, apply_homography


def fit_hybrid_model(dataset_root: Path, source: str, output_dir: Path) -> None:
    """Обучает гомография + KNN """
    train_paths = load_split(dataset_root)['train']
    X_train, Y_train = load_source_points(dataset_root, train_paths, source)

    H, mask = estimate_homography(X_train, Y_train)
    print(f"Estimated homography with {int(mask.sum())}/{len(mask)} inliers ({int(mask.sum())/len(mask)*100:.1f}%)")

    Y_pred_homography = apply_homography(H, X_train)
    residuals = Y_train - Y_pred_homography  
    
    knn = KNeighborsRegressor(n_neighbors=30, weights='distance', n_jobs=-1)
    knn.fit(X_train, residuals)

    output_dir.mkdir(parents=True, exist_ok=True)
    hybrid_model = {
        'homography': H,
        'knn_residuals': knn
    }
    joblib.dump(hybrid_model, output_dir / f'{source}_hybrid.joblib')

def evaluate_hybrid_model(dataset_root: Path, source: str, model_path: Path) -> None:
    """Оценивает гибридную модель на валидационных данных."""
    val_paths = load_split(dataset_root)['val']
    X_val, Y_val = load_source_points(dataset_root, val_paths, source)

    hybrid_model = joblib.load(model_path)
    H = hybrid_model['homography']
    knn = hybrid_model['knn_residuals']

    Y_pred_homography = apply_homography(H, X_val)
    residuals_pred = knn.predict(X_val)
    Y_pred_hybrid = Y_pred_homography + residuals_pred

    errors_homography = np.linalg.norm(Y_pred_homography - Y_val, axis=1)
    errors_hybrid = np.linalg.norm(Y_pred_hybrid - Y_val, axis=1)

    print(f"=== Результаты для {source} ===")
    print(f"Homography MED: {errors_homography.mean():.4f} px")
    print(f"Homography + KNN MED: {errors_hybrid.mean():.4f} px")



def predict_hybrid(x: float, y: float, model_path: Path) -> tuple:
    """Предсказывает координаты с помощью гибридной модели."""
    hybrid_model = joblib.load(model_path)
    H = hybrid_model['homography']
    knn = hybrid_model['knn_residuals']
    point = np.array([[x, y]], dtype=np.float64)

    # Глоблаьная гомография
    pred_homography = apply_homography(H, point)[0]

    # KNN
    residual = knn.predict(point)[0]

    final_pred = pred_homography + residual
    return float(final_pred[0]), float(final_pred[1])


def parse_args():
    """Парсит аргументы командной строки для гибридного модуля"""
    parser = argparse.ArgumentParser(description='Hybrid homography + KNN model for door2 mapping')
    parser.add_argument('mode', choices=['fit', 'eval', 'predict'], help='Mode of operation')
    parser.add_argument('--source', choices=['top', 'bottom'], required=True, help='Source camera')
    parser.add_argument('--output-dir', type=Path, default=get_root_path() / 'solution' / 'models', help='Directory for model files')
    parser.add_argument('--x', type=float, help='X coordinate for prediction')
    parser.add_argument('--y', type=float, help='Y coordinate for prediction')
    return parser.parse_args()


def main():
    """Запускает режим работы гибридного модуля на основе переданных аргументов."""
    args = parse_args()
    dataset_root = get_root_path()
    model_path = args.output_dir / f"{args.source}_hybrid.joblib"

    if args.mode == 'fit':
        fit_hybrid_model(dataset_root, args.source, args.output_dir)
    elif args.mode == 'eval':
        if not model_path.exists():
            raise FileNotFoundError(f"Hybrid model not found: {model_path}")
        evaluate_hybrid_model(dataset_root, args.source, model_path)
    elif args.mode == 'predict':
        if args.x is None or args.y is None:
            raise ValueError('Prediction mode requires --x and --y')
        if not model_path.exists():
            raise FileNotFoundError(f"Hybrid model not found: {model_path}")
        x_out, y_out = predict_hybrid(args.x, args.y, model_path)
        print(f"{args.source} ({args.x}, {args.y}) -> door2 ({x_out:.4f}, {y_out:.4f})")


if __name__ == '__main__':
    main()
