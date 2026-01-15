"""
Базовый класс для моделей прогнозирования.
"""
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
import joblib
from pathlib import Path


class BasePredictor(ABC):
    """Абстрактный базовый класс для предикторов."""

    def __init__(self, horizon: int, name: str = "base"):
        self.horizon = horizon
        self.name = name
        self.is_fitted = False
        self.feature_names: Optional[List[str]] = None
        self.train_metrics: Dict = {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BasePredictor":
        """Обучить модель."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> str:
        """Предсказать направление."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """Предсказать вероятности для каждого класса."""
        pass

    def save(self, path: Path):
        """Сохранить модель."""
        joblib.dump(self, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "BasePredictor":
        """Загрузить модель."""
        model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return model

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Оценить модель на данных."""
        predictions = [self.predict(X.iloc[[i]]) for i in range(len(X))]

        accuracy = np.mean(np.array(predictions) == y.values)

        # Accuracy без flat
        mask = y != "flat"
        if mask.sum() > 0:
            binary_acc = np.mean(
                np.array(predictions)[mask.values] == y[mask].values
            )
        else:
            binary_acc = None

        return {
            "accuracy": float(accuracy),
            "binary_accuracy": float(binary_acc) if binary_acc else None,
            "n_samples": len(y),
            "predictions": predictions,
        }


class NaiveBaseline(BasePredictor):
    """
    Naive baseline: предсказывает flat (нет изменений).

    Это минимальный baseline для сравнения.
    """

    def __init__(self, horizon: int):
        super().__init__(horizon, name="naive_baseline")
        self.class_distribution: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NaiveBaseline":
        """Запомнить распределение классов."""
        self.feature_names = X.columns.tolist()

        # Считаем распределение классов
        counts = y.value_counts(normalize=True)
        self.class_distribution = counts.to_dict()

        self.is_fitted = True
        logger.info(f"Naive baseline fitted. Class distribution: {self.class_distribution}")
        return self

    def predict(self, X: pd.DataFrame) -> str:
        """Всегда предсказывать flat."""
        return "flat"

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """Вернуть исторические вероятности классов."""
        return {
            "up": self.class_distribution.get("up", 0.33),
            "flat": self.class_distribution.get("flat", 0.34),
            "down": self.class_distribution.get("down", 0.33),
        }


class MajorityClassBaseline(BasePredictor):
    """
    Baseline: всегда предсказывать самый частый класс.
    """

    def __init__(self, horizon: int):
        super().__init__(horizon, name="majority_class")
        self.majority_class: str = "flat"
        self.class_distribution: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MajorityClassBaseline":
        """Найти самый частый класс."""
        self.feature_names = X.columns.tolist()

        counts = y.value_counts(normalize=True)
        self.class_distribution = counts.to_dict()
        self.majority_class = counts.idxmax()

        self.is_fitted = True
        logger.info(f"Majority class baseline: {self.majority_class}")
        return self

    def predict(self, X: pd.DataFrame) -> str:
        """Предсказать самый частый класс."""
        return self.majority_class

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """Вернуть исторические вероятности."""
        return {
            "up": self.class_distribution.get("up", 0.33),
            "flat": self.class_distribution.get("flat", 0.34),
            "down": self.class_distribution.get("down", 0.33),
        }


class RandomBaseline(BasePredictor):
    """
    Random baseline: случайное предсказание с учётом распределения.
    """

    def __init__(self, horizon: int, seed: int = 42):
        super().__init__(horizon, name="random")
        self.class_distribution: Dict[str, float] = {}
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomBaseline":
        """Запомнить распределение классов."""
        self.feature_names = X.columns.tolist()

        counts = y.value_counts(normalize=True)
        self.class_distribution = counts.to_dict()

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> str:
        """Случайное предсказание."""
        classes = list(self.class_distribution.keys())
        probs = [self.class_distribution[c] for c in classes]
        return self.rng.choice(classes, p=probs)

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """Вернуть исторические вероятности."""
        return {
            "up": self.class_distribution.get("up", 0.33),
            "flat": self.class_distribution.get("flat", 0.34),
            "down": self.class_distribution.get("down", 0.33),
        }


def evaluate_baselines(X_train, y_train, X_test, y_test, horizon: int) -> Dict:
    """
    Оценить все baseline модели.

    Returns:
        Словарь с результатами для каждого baseline.
    """
    results = {}

    # 1. Naive (always flat)
    naive = NaiveBaseline(horizon)
    naive.fit(X_train, y_train)
    results["naive"] = naive.evaluate(X_test, y_test)

    # 2. Majority class
    majority = MajorityClassBaseline(horizon)
    majority.fit(X_train, y_train)
    results["majority"] = majority.evaluate(X_test, y_test)

    # 3. Random
    random_bl = RandomBaseline(horizon)
    random_bl.fit(X_train, y_train)
    results["random"] = random_bl.evaluate(X_test, y_test)

    logger.info("Baseline results:")
    for name, metrics in results.items():
        logger.info(f"  {name}: accuracy={metrics['accuracy']:.3f}")

    return results


if __name__ == "__main__":
    # Тест
    import numpy as np

    np.random.seed(42)
    n = 500

    X = pd.DataFrame({
        "feature1": np.random.randn(n),
        "feature2": np.random.randn(n),
    })

    y = pd.Series(np.random.choice(["up", "down", "flat"], n, p=[0.3, 0.25, 0.45]))

    # Split
    split_idx = int(n * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Evaluate
    results = evaluate_baselines(X_train, y_train, X_test, y_test, horizon=7)

    print("\nBaseline Results:")
    for name, metrics in results.items():
        print(f"  {name}: {metrics['accuracy']:.3f}")
