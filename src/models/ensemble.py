"""
Ансамбль моделей и калибровка вероятностей.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.base_model import BasePredictor
from src.models.lgbm_model import LGBMDirectionPredictor


@dataclass
class PredictionResult:
    """Результат предсказания."""
    direction: str
    probabilities: Dict[str, float]
    confidence: str
    expected_range_pct: Tuple[float, float]

    def to_dict(self) -> Dict:
        return {
            "direction": self.direction,
            "probabilities": self.probabilities,
            "confidence": self.confidence,
            "expected_range_pct": list(self.expected_range_pct),
        }


class ProbabilityCalibrator:
    """Калибровка вероятностей с использованием Platt scaling."""

    def __init__(self):
        self.is_calibrated = False
        self.calibration_map: Dict[str, List[Tuple[float, float]]] = {}

    def calibrate(
        self,
        predicted_probs: List[Dict[str, float]],
        true_labels: List[str]
    ) -> "ProbabilityCalibrator":
        """
        Калибровать вероятности на основе истории предсказаний.

        Args:
            predicted_probs: Список предсказанных вероятностей
            true_labels: Список истинных меток
        """
        # Группируем предсказания по бинам вероятностей
        for cls in ["up", "down", "flat"]:
            bins = np.linspace(0, 1, 11)  # 10 бинов
            bin_probs = []
            bin_actual = []

            for pred, true in zip(predicted_probs, true_labels):
                prob = pred[cls]
                actual = 1 if true == cls else 0

                for i in range(len(bins) - 1):
                    if bins[i] <= prob < bins[i + 1]:
                        bin_probs.append((bins[i] + bins[i + 1]) / 2)
                        bin_actual.append(actual)
                        break

            # Средняя вероятность vs средняя реальность для каждого бина
            self.calibration_map[cls] = list(zip(bin_probs, bin_actual))

        self.is_calibrated = True
        return self

    def get_calibration_error(self) -> float:
        """Рассчитать Expected Calibration Error (ECE)."""
        if not self.is_calibrated:
            return 0.0

        total_error = 0
        total_samples = 0

        for cls, data in self.calibration_map.items():
            if not data:
                continue
            probs, actuals = zip(*data)
            error = abs(np.mean(probs) - np.mean(actuals))
            total_error += error * len(data)
            total_samples += len(data)

        return total_error / total_samples if total_samples > 0 else 0.0


class ConfidenceEstimator:
    """Оценка уверенности предсказания."""

    @staticmethod
    def estimate(probabilities: Dict[str, float]) -> str:
        """
        Оценить уровень уверенности.

        Returns:
            "low", "medium", или "high"
        """
        max_prob = max(probabilities.values())

        if max_prob >= 0.7:
            return "high"
        elif max_prob >= 0.5:
            return "medium"
        else:
            return "low"

    @staticmethod
    def estimate_with_entropy(probabilities: Dict[str, float]) -> str:
        """
        Оценить уверенность с учётом энтропии распределения.
        """
        probs = np.array(list(probabilities.values()))
        probs = probs / probs.sum()  # нормализация

        # Энтропия
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(3)  # для 3 классов

        normalized_entropy = entropy / max_entropy

        if normalized_entropy < 0.5:
            return "high"
        elif normalized_entropy < 0.8:
            return "medium"
        else:
            return "low"


class RangeEstimator:
    """Оценка ожидаемого диапазона изменения курса."""

    def __init__(self):
        self.historical_changes: Dict[str, List[float]] = {
            "up": [],
            "down": [],
            "flat": [],
        }

    def fit(self, df: pd.DataFrame, horizon: int, price_col: str = "usd_uzs"):
        """
        Обучить на исторических данных.

        Args:
            df: DataFrame с ценами
            horizon: Горизонт прогноза
            price_col: Колонка с ценой
        """
        if price_col not in df.columns:
            logger.warning(f"Column {price_col} not found")
            return self

        target_col = f"target_{horizon}d"
        if target_col not in df.columns:
            logger.warning(f"Column {target_col} not found")
            return self

        # Рассчитываем фактические изменения
        pct_change = df[price_col].pct_change(horizon) * 100

        for direction in ["up", "down", "flat"]:
            mask = df[target_col] == direction
            changes = pct_change[mask].dropna().values
            if len(changes) > 0:
                self.historical_changes[direction] = list(changes)

        logger.info(f"Range estimator fitted: {len(pct_change)} samples")
        return self

    def estimate_range(
        self,
        direction: str,
        confidence_level: float = 0.8
    ) -> Tuple[float, float]:
        """
        Оценить ожидаемый диапазон изменения.

        Args:
            direction: Предсказанное направление
            confidence_level: Уровень доверия (0-1)

        Returns:
            (lower_bound, upper_bound) в процентах
        """
        changes = self.historical_changes.get(direction, [])

        if not changes:
            # Дефолтные значения
            defaults = {
                "up": (0.0, 2.0),
                "down": (-2.0, 0.0),
                "flat": (-0.5, 0.5),
            }
            return defaults.get(direction, (-1.0, 1.0))

        alpha = (1 - confidence_level) / 2
        lower = np.percentile(changes, alpha * 100)
        upper = np.percentile(changes, (1 - alpha) * 100)

        return (round(lower, 2), round(upper, 2))


class EnsemblePredictor(BasePredictor):
    """
    Ансамбль моделей с калибровкой и оценкой диапазонов.
    """

    def __init__(
        self,
        horizon: int,
        models: List[Tuple[BasePredictor, float]] = None
    ):
        """
        Args:
            horizon: Горизонт прогноза
            models: Список кортежей (модель, вес)
        """
        super().__init__(horizon, name=f"ensemble_{horizon}d")
        self.models = models or []
        self.confidence_estimator = ConfidenceEstimator()
        self.range_estimator = RangeEstimator()
        self.calibrator = ProbabilityCalibrator()

    def add_model(self, model: BasePredictor, weight: float = 1.0):
        """Добавить модель в ансамбль."""
        self.models.append((model, weight))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnsemblePredictor":
        """Обучить все модели в ансамбле."""
        self.feature_names = X.columns.tolist()

        for model, _ in self.models:
            if not model.is_fitted:
                model.fit(X, y)

        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        """Взвешенное усреднение вероятностей."""
        if not self.models:
            return {"up": 0.33, "flat": 0.34, "down": 0.33}

        total_weight = sum(w for _, w in self.models)
        combined = {"up": 0.0, "flat": 0.0, "down": 0.0}

        for model, weight in self.models:
            probs = model.predict_proba(X)
            for cls in combined:
                combined[cls] += probs[cls] * weight / total_weight

        return combined

    def predict(self, X: pd.DataFrame) -> str:
        """Предсказать направление."""
        probs = self.predict_proba(X)
        return max(probs, key=probs.get)

    def predict_full(self, X: pd.DataFrame) -> PredictionResult:
        """
        Полное предсказание с вероятностями, уверенностью и диапазоном.
        """
        probs = self.predict_proba(X)
        direction = max(probs, key=probs.get)
        confidence = self.confidence_estimator.estimate_with_entropy(probs)
        expected_range = self.range_estimator.estimate_range(direction)

        return PredictionResult(
            direction=direction,
            probabilities=probs,
            confidence=confidence,
            expected_range_pct=expected_range,
        )

    def fit_range_estimator(self, df: pd.DataFrame, price_col: str = "usd_uzs"):
        """Обучить оценщик диапазонов."""
        self.range_estimator.fit(df, self.horizon, price_col)
        return self


def create_ensemble_from_lgbm(
    model_path: Path,
    horizon: int
) -> EnsemblePredictor:
    """
    Создать ансамбль из одной LightGBM модели.

    Это обёртка для единообразного интерфейса.
    """
    lgbm = LGBMDirectionPredictor.load(model_path)

    ensemble = EnsemblePredictor(horizon)
    ensemble.add_model(lgbm, weight=1.0)
    ensemble.is_fitted = lgbm.is_fitted
    ensemble.feature_names = lgbm.feature_names

    return ensemble


if __name__ == "__main__":
    # Тест
    import numpy as np

    np.random.seed(42)

    # Тест ConfidenceEstimator
    estimator = ConfidenceEstimator()

    probs1 = {"up": 0.8, "down": 0.1, "flat": 0.1}
    print(f"High confidence probs: {estimator.estimate(probs1)}")

    probs2 = {"up": 0.4, "down": 0.35, "flat": 0.25}
    print(f"Low confidence probs: {estimator.estimate(probs2)}")

    # Тест RangeEstimator
    range_est = RangeEstimator()
    range_est.historical_changes = {
        "up": list(np.random.uniform(0.2, 2.0, 100)),
        "down": list(np.random.uniform(-2.0, -0.2, 100)),
        "flat": list(np.random.uniform(-0.3, 0.3, 100)),
    }

    print(f"Up range: {range_est.estimate_range('up')}")
    print(f"Down range: {range_est.estimate_range('down')}")
    print(f"Flat range: {range_est.estimate_range('flat')}")
