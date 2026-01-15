"""
LightGBM классификатор для предсказания направления USD/UZS.
"""
import lightgbm as lgb
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.base_model import BasePredictor
from config import LGBM_PARAMS, LABEL_MAP, LABEL_MAP_INVERSE, RANDOM_STATE


class LGBMDirectionPredictor(BasePredictor):
    """
    LightGBM классификатор для прогнозирования направления курса.
    """

    def __init__(
        self,
        horizon: int,
        params: Dict = None,
        early_stopping_rounds: int = 50
    ):
        super().__init__(horizon, name=f"lgbm_{horizon}d")
        self.params = params or LGBM_PARAMS.copy()
        self.early_stopping_rounds = early_stopping_rounds
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_importance_: Optional[pd.DataFrame] = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> "LGBMDirectionPredictor":
        """
        Обучить модель.

        Args:
            X: Фичи для обучения
            y: Таргет (up/down/flat)
            X_val: Валидационные фичи (опционально)
            y_val: Валидационный таргет (опционально)
        """
        self.feature_names = X.columns.tolist()

        # Кодируем таргет
        y_encoded = y.map(LABEL_MAP)

        # Создаём модель
        self.model = lgb.LGBMClassifier(**self.params)

        # Обучение
        if X_val is not None and y_val is not None:
            y_val_encoded = y_val.map(LABEL_MAP)
            self.model.fit(
                X, y_encoded,
                eval_set=[(X_val, y_val_encoded)],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=0)
                ]
            )
        else:
            self.model.fit(X, y_encoded)

        # Сохраняем feature importance
        self.feature_importance_ = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

        self.is_fitted = True

        # Логируем топ-10 фичей
        logger.info(f"Model fitted. Top features:\n{self.feature_importance_.head(10)}")

        return self

    def predict(self, X: pd.DataFrame) -> str:
        """Предсказать направление."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        proba = self.predict_proba(X)
        return max(proba, key=proba.get)

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """
        Предсказать вероятности для каждого класса.

        Returns:
            {"down": 0.15, "flat": 0.27, "up": 0.58}
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        # Убеждаемся, что X имеет правильные колонки
        X = X[self.feature_names] if len(X.columns) > len(self.feature_names) else X

        probs = self.model.predict_proba(X)

        # probs shape: (n_samples, 3) -> down(0), flat(1), up(2)
        if len(probs.shape) == 1:
            probs = probs.reshape(1, -1)

        return {
            "down": float(probs[0, 0]),
            "flat": float(probs[0, 1]),
            "up": float(probs[0, 2]),
        }

    def predict_batch(self, X: pd.DataFrame) -> List[Dict[str, float]]:
        """Предсказать вероятности для батча."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        X = X[self.feature_names] if len(X.columns) > len(self.feature_names) else X
        probs = self.model.predict_proba(X)

        results = []
        for i in range(len(probs)):
            results.append({
                "down": float(probs[i, 0]),
                "flat": float(probs[i, 1]),
                "up": float(probs[i, 2]),
            })
        return results

    def get_feature_importance(self) -> pd.DataFrame:
        """Получить важность фичей."""
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted")
        return self.feature_importance_.copy()

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Расширенная оценка модели."""
        base_metrics = super().evaluate(X, y)

        # Добавляем специфичные метрики
        predictions = base_metrics["predictions"]

        # Per-class accuracy
        per_class = {}
        for cls in ["up", "down", "flat"]:
            mask = y == cls
            if mask.sum() > 0:
                per_class[cls] = np.mean(np.array(predictions)[mask.values] == cls)

        base_metrics["per_class_accuracy"] = per_class

        # Confusion matrix counts
        from collections import Counter
        confusion = Counter(zip(y.values, predictions))
        base_metrics["confusion"] = dict(confusion)

        return base_metrics


def train_lgbm_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    horizon: int,
    params: Dict = None
) -> Tuple[LGBMDirectionPredictor, Dict]:
    """
    Обучить и оценить LightGBM модель.

    Returns:
        (модель, метрики)
    """
    logger.info(f"Training LightGBM model for {horizon}d horizon")
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Создаём validation set из конца train
    val_size = int(len(X_train) * 0.1)
    X_val = X_train.iloc[-val_size:]
    y_val = y_train.iloc[-val_size:]
    X_train_fit = X_train.iloc[:-val_size]
    y_train_fit = y_train.iloc[:-val_size]

    # Обучаем
    model = LGBMDirectionPredictor(horizon=horizon, params=params)
    model.fit(X_train_fit, y_train_fit, X_val, y_val)

    # Оцениваем на тесте
    test_metrics = model.evaluate(X_test, y_test)

    logger.info(f"Test accuracy: {test_metrics['accuracy']:.3f}")
    if test_metrics['binary_accuracy']:
        logger.info(f"Binary accuracy (no flat): {test_metrics['binary_accuracy']:.3f}")

    return model, test_metrics


if __name__ == "__main__":
    # Тест
    import numpy as np

    np.random.seed(42)
    n = 1000

    # Создаём синтетические данные
    X = pd.DataFrame({
        f"feature_{i}": np.random.randn(n) for i in range(20)
    })

    # Делаем таргет немного зависимым от фичей
    score = X["feature_0"] * 0.3 + X["feature_1"] * 0.2 + np.random.randn(n) * 0.5
    y = pd.Series(["flat"] * n)
    y[score > 0.5] = "up"
    y[score < -0.5] = "down"

    # Split
    split_idx = int(n * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Train
    model, metrics = train_lgbm_model(X_train, y_train, X_test, y_test, horizon=7)

    print("\nTest metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Binary accuracy: {metrics['binary_accuracy']:.3f}")

    print("\nTop features:")
    print(model.get_feature_importance().head(5))
