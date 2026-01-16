"""
Модуль обучения моделей с walk-forward валидацией.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from loguru import logger
from pathlib import Path
import json
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.lgbm_model import LGBMDirectionPredictor, train_lgbm_model
from src.models.base_model import evaluate_baselines
from config import MODELS_DIR, PROCESSED_DATA_DIR, TRAIN_TEST_SPLIT_DATE


def time_based_split(
    df: pd.DataFrame,
    split_date: str = None,
    train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Разделить данные по времени.

    Args:
        df: DataFrame с DatetimeIndex
        split_date: Дата разделения (строка или datetime)
        train_ratio: Доля train если split_date не указан

    Returns:
        (train_df, test_df)
    """
    if split_date:
        split_dt = pd.to_datetime(split_date)
        train_df = df[df.index < split_dt]
        test_df = df[df.index >= split_dt]
    else:
        split_idx = int(len(df) * train_ratio)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

    logger.info(f"Split: train={len(train_df)}, test={len(test_df)}")
    logger.info(f"Train period: {train_df.index.min()} to {train_df.index.max()}")
    logger.info(f"Test period: {test_df.index.min()} to {test_df.index.max()}")

    return train_df, test_df


def walk_forward_validation(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    horizon: int,
    initial_train_months: int = 12,
    test_months: int = 1,
) -> List[Dict]:
    """
    Walk-forward валидация.

    Пример для initial_train_months=12, test_months=1:
    - Train: месяцы 1-12, Test: месяц 13
    - Train: месяцы 1-13, Test: месяц 14
    - ...

    Args:
        df: DataFrame с фичами и таргетом
        feature_cols: Список колонок с фичами
        target_col: Колонка с таргетом
        horizon: Горизонт прогноза
        initial_train_months: Минимальное количество месяцев для обучения
        test_months: Количество месяцев для теста в каждом фолде

    Returns:
        Список результатов для каждого фолда
    """
    results = []
    df = df.dropna(subset=[target_col])

    # Группируем по месяцам
    df["year_month"] = df.index.to_period("M")
    months = df["year_month"].unique()

    logger.info(f"Walk-forward validation: {len(months)} months available")
    logger.info(f"Initial train: {initial_train_months} months, test: {test_months} month(s)")

    n_folds = len(months) - initial_train_months - test_months + 1

    for i in range(initial_train_months, len(months) - test_months + 1):
        train_months = months[:i]
        test_months_list = months[i:i + test_months]

        train_mask = df["year_month"].isin(train_months)
        test_mask = df["year_month"].isin(test_months_list)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, target_col]
        X_test = df.loc[test_mask, feature_cols]
        y_test = df.loc[test_mask, target_col]

        if len(X_train) < 100 or len(X_test) < 5:
            continue

        # Обучение
        model = LGBMDirectionPredictor(horizon=horizon)
        model.fit(X_train, y_train)

        # Оценка
        predictions = [model.predict(X_test.iloc[[j]]) for j in range(len(X_test))]
        accuracy = (np.array(predictions) == y_test.values).mean()

        fold_result = {
            "fold": i - initial_train_months + 1,
            "train_end": str(train_months[-1]),
            "test_period": str(test_months_list[0]),
            "train_size": len(y_train),
            "test_size": len(y_test),
            "accuracy": float(accuracy),
        }

        results.append(fold_result)
        logger.debug(f"Fold {fold_result['fold']}: accuracy={accuracy:.3f}")

    # Итоговая статистика
    accuracies = [r["accuracy"] for r in results]
    logger.info(f"Walk-forward results ({len(results)} folds):")
    logger.info(f"  Mean accuracy: {np.mean(accuracies):.3f} (+/- {np.std(accuracies):.3f})")
    logger.info(f"  Min: {np.min(accuracies):.3f}, Max: {np.max(accuracies):.3f}")

    # Убираем временную колонку
    df.drop("year_month", axis=1, inplace=True)

    return results


class ModelTrainer:
    """Класс для обучения и сохранения моделей."""

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or MODELS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: Dict = {}

    def train_all_horizons(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        horizons: List[int] = [1, 7, 30],
        split_date: str = None
    ) -> Dict:
        """
        Обучить модели для всех горизонтов.

        Args:
            df: DataFrame с фичами и таргетами
            feature_cols: Список фичей
            horizons: Список горизонтов
            split_date: Дата разделения train/test
        """
        all_results = {}

        for horizon in horizons:
            target_col = f"target_{horizon}d"
            if target_col not in df.columns:
                logger.warning(f"Target {target_col} not found, skipping")
                continue

            logger.info(f"\n{'='*50}")
            logger.info(f"Training for horizon: {horizon} days")
            logger.info(f"{'='*50}")

            # Подготовка данных
            df_clean = df.dropna(subset=[target_col] + feature_cols)
            train_df, test_df = time_based_split(df_clean, split_date)

            X_train = train_df[feature_cols]
            y_train = train_df[target_col]
            X_test = test_df[feature_cols]
            y_test = test_df[target_col]

            # Baseline
            logger.info("Evaluating baselines...")
            baseline_results = evaluate_baselines(X_train, y_train, X_test, y_test, horizon)

            # LightGBM
            logger.info("Training LightGBM...")
            model, lgbm_metrics = train_lgbm_model(X_train, y_train, X_test, y_test, horizon)

            # Сохраняем модель
            model_path = self.output_dir / f"lgbm_{horizon}d.pkl"
            model.save(model_path)

            # Результаты
            all_results[horizon] = {
                "baseline": baseline_results,
                "lgbm": lgbm_metrics,
                "improvement_over_majority": (
                    lgbm_metrics["accuracy"] - baseline_results["majority"]["accuracy"]
                ),
                "model_path": str(model_path),
            }

            logger.info(f"Results for {horizon}d:")
            logger.info(f"  Baseline (majority): {baseline_results['majority']['accuracy']:.3f}")
            logger.info(f"  LightGBM: {lgbm_metrics['accuracy']:.3f}")
            logger.info(f"  Improvement: {all_results[horizon]['improvement_over_majority']:.3f}")

        self.results = all_results
        self._save_results()

        return all_results

    def _save_results(self):
        """Сохранить результаты обучения."""
        results_path = self.output_dir / "training_results.json"

        # Преобразуем numpy типы и tuple ключи в Python типы
        def convert(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                # Конвертируем tuple ключи в строки
                return {
                    (str(k) if isinstance(k, tuple) else k): convert(v)
                    for k, v in obj.items()
                }
            elif isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj

        results_clean = convert(self.results)

        with open(results_path, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "results": results_clean,
            }, f, indent=2)

        logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    # Тест с синтетическими данными
    import numpy as np

    np.random.seed(42)
    n = 730  # ~2 года

    dates = pd.date_range("2023-01-01", periods=n, freq="D")

    df = pd.DataFrame({
        "feature1": np.random.randn(n),
        "feature2": np.random.randn(n),
        "feature3": np.random.randn(n),
        "target_7d": np.random.choice(["up", "down", "flat"], n, p=[0.3, 0.25, 0.45]),
    }, index=dates)

    # Walk-forward validation
    results = walk_forward_validation(
        df,
        feature_cols=["feature1", "feature2", "feature3"],
        target_col="target_7d",
        horizon=7,
        initial_train_months=12,
        test_months=1,
    )

    print("\nWalk-forward results:")
    for r in results[-5:]:
        print(f"  {r['test_period']}: {r['accuracy']:.3f}")
