"""
Валидатор данных для проверки на data leakage.
"""
import pandas as pd
import numpy as np
from loguru import logger
from typing import List, Tuple, Optional


class DataLeakageValidator:
    """Валидатор для обнаружения data leakage."""

    def __init__(self, target_col: str = "target", horizon: int = 7):
        self.target_col = target_col
        self.horizon = horizon
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def validate(self, df: pd.DataFrame, feature_cols: List[str]) -> bool:
        """
        Полная валидация датасета.

        Args:
            df: DataFrame с фичами и таргетом
            feature_cols: Список колонок с фичами

        Returns:
            True если валидация прошла успешно
        """
        self.errors = []
        self.warnings = []

        logger.info("Starting data leakage validation...")

        # 1. Проверка наличия target
        if self.target_col not in df.columns:
            self.errors.append(f"Target column '{self.target_col}' not found")
            return False

        # 2. Проверка корреляции фичей с таргетом
        self._check_high_correlation(df, feature_cols)

        # 3. Проверка на будущие данные в фичах
        self._check_future_data(df, feature_cols)

        # 4. Проверка временной последовательности
        self._check_time_sequence(df)

        # 5. Проверка пропусков в конце (где должен быть NaN target)
        self._check_target_nulls(df)

        # Выводим результаты
        if self.errors:
            logger.error(f"Validation FAILED with {len(self.errors)} errors:")
            for error in self.errors:
                logger.error(f"  - {error}")
        else:
            logger.success("Validation PASSED")

        if self.warnings:
            logger.warning(f"Found {len(self.warnings)} warnings:")
            for warning in self.warnings:
                logger.warning(f"  - {warning}")

        return len(self.errors) == 0

    def _check_high_correlation(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        threshold: float = 0.95
    ):
        """Проверить подозрительно высокую корреляцию."""
        # Кодируем target для корреляции
        target_numeric = df[self.target_col].map({"down": 0, "flat": 1, "up": 2})

        if target_numeric.isnull().all():
            return

        for col in feature_cols:
            if col not in df.columns:
                continue
            if df[col].dtype not in ["float64", "int64"]:
                continue

            try:
                corr = df[col].corr(target_numeric)
                if abs(corr) > threshold:
                    self.errors.append(
                        f"High correlation ({corr:.3f}) between '{col}' and target - "
                        f"possible data leakage!"
                    )
                elif abs(corr) > 0.8:
                    self.warnings.append(
                        f"Moderate correlation ({corr:.3f}) between '{col}' and target"
                    )
            except Exception:
                pass

    def _check_future_data(self, df: pd.DataFrame, feature_cols: List[str]):
        """Проверить, что фичи не используют будущие данные."""
        # Проверяем имена колонок на подозрительные паттерны
        suspicious_patterns = ["future", "next", "forward", "target", "y_"]

        for col in feature_cols:
            for pattern in suspicious_patterns:
                if pattern in col.lower():
                    self.warnings.append(
                        f"Column '{col}' has suspicious name pattern '{pattern}'"
                    )

    def _check_time_sequence(self, df: pd.DataFrame):
        """Проверить корректность временной последовательности."""
        if not isinstance(df.index, pd.DatetimeIndex):
            self.warnings.append("Index is not DatetimeIndex")
            return

        # Проверяем монотонность
        if not df.index.is_monotonic_increasing:
            self.warnings.append("Index is not monotonically increasing")

        # Проверяем пропуски в датах
        date_diff = df.index.to_series().diff()
        max_gap = date_diff.max()
        if max_gap and max_gap > pd.Timedelta(days=7):
            self.warnings.append(f"Large gap in dates: {max_gap}")

    def _check_target_nulls(self, df: pd.DataFrame):
        """Проверить, что последние horizon строк имеют NaN target."""
        # Target должен быть NaN для последних horizon дней
        # (нет будущих данных для расчёта)
        last_targets = df[self.target_col].tail(self.horizon)

        non_null_count = last_targets.notna().sum()
        if non_null_count > 0:
            self.warnings.append(
                f"Last {self.horizon} rows should have NaN target, "
                f"but found {non_null_count} non-null values"
            )


def validate_train_test_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "target"
) -> bool:
    """
    Валидация train/test split.

    Args:
        train_df: Тренировочный набор
        test_df: Тестовый набор
        target_col: Колонка с таргетом

    Returns:
        True если валидация прошла успешно
    """
    errors = []

    # 1. Проверка, что test идёт после train
    train_end = train_df.index.max()
    test_start = test_df.index.min()

    if test_start <= train_end:
        errors.append(
            f"Data leakage: test starts ({test_start}) before train ends ({train_end})"
        )

    # 2. Проверка, что нет пересечения
    overlap = train_df.index.intersection(test_df.index)
    if len(overlap) > 0:
        errors.append(f"Train and test have {len(overlap)} overlapping dates")

    # 3. Проверка размеров
    total = len(train_df) + len(test_df)
    train_ratio = len(train_df) / total
    if train_ratio < 0.5:
        logger.warning(f"Train ratio is low: {train_ratio:.2%}")
    if train_ratio > 0.95:
        logger.warning(f"Train ratio is very high: {train_ratio:.2%}")

    if errors:
        for error in errors:
            logger.error(error)
        return False

    logger.success(
        f"Train/test split valid: train={len(train_df)}, test={len(test_df)}, "
        f"ratio={train_ratio:.1%}"
    )
    return True


def check_feature_leakage(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    horizon: int
) -> bool:
    """
    Проверить конкретную фичу на leakage.

    Фича не должна содержать информацию из будущего относительно
    момента прогноза.

    Args:
        df: DataFrame
        feature_col: Колонка с фичей
        target_col: Колонка с таргетом
        horizon: Горизонт прогноза

    Returns:
        True если leakage обнаружен
    """
    # Простая проверка: корреляция со сдвинутым таргетом
    # Если фича коррелирует с будущим таргетом лучше, чем с текущим -
    # это признак leakage

    if feature_col not in df.columns or target_col not in df.columns:
        return False

    target_numeric = df[target_col].map({"down": 0, "flat": 1, "up": 2})

    try:
        corr_current = df[feature_col].corr(target_numeric)
        corr_future = df[feature_col].corr(target_numeric.shift(-horizon))

        if abs(corr_future) > abs(corr_current) * 1.5:
            logger.warning(
                f"Possible leakage in '{feature_col}': "
                f"corr with future target ({corr_future:.3f}) > "
                f"corr with current ({corr_current:.3f})"
            )
            return True
    except Exception:
        pass

    return False


if __name__ == "__main__":
    # Тест
    dates = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    np.random.seed(42)

    df = pd.DataFrame({
        "feature1": np.random.randn(len(dates)),
        "feature2": np.random.randn(len(dates)),
        "target": np.random.choice(["up", "down", "flat"], len(dates)),
    }, index=dates)

    # Последние 7 дней - NaN target
    df.loc[df.index[-7:], "target"] = None

    validator = DataLeakageValidator(target_col="target", horizon=7)
    is_valid = validator.validate(df, ["feature1", "feature2"])
    print(f"\nValidation passed: {is_valid}")
