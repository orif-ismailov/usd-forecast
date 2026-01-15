"""
Feature Engineering для прогнозирования направления USD/UZS.

ВАЖНО: Все фичи должны быть доступны на момент прогноза (T).
Нельзя использовать данные из будущего!
"""
import pandas as pd
import numpy as np
from loguru import logger
from typing import List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import DIRECTION_THRESHOLD, HORIZONS


def create_price_features(df: pd.DataFrame, price_col: str = "usd_uzs") -> pd.DataFrame:
    """
    Создать фичи на основе цены.

    Все фичи используют данные на момент T или раньше.
    """
    if price_col not in df.columns:
        logger.warning(f"Column {price_col} not found")
        return df

    result = df.copy()

    # Процентные изменения (за прошлые периоды)
    result[f"{price_col}_pct_1d"] = result[price_col].pct_change(1) * 100
    result[f"{price_col}_pct_7d"] = result[price_col].pct_change(7) * 100
    result[f"{price_col}_pct_30d"] = result[price_col].pct_change(30) * 100

    # Скользящие средние
    result[f"{price_col}_ma_7"] = result[price_col].rolling(window=7).mean()
    result[f"{price_col}_ma_30"] = result[price_col].rolling(window=30).mean()

    # Отношение к скользящим средним
    result[f"{price_col}_ma7_ratio"] = result[price_col] / result[f"{price_col}_ma_7"]
    result[f"{price_col}_ma30_ratio"] = result[price_col] / result[f"{price_col}_ma_30"]

    # Волатильность (rolling std)
    result[f"{price_col}_volatility"] = result[price_col].pct_change().rolling(window=14).std() * 100

    # Momentum
    result[f"{price_col}_momentum_7"] = result[price_col] - result[price_col].shift(7)
    result[f"{price_col}_momentum_30"] = result[price_col] - result[price_col].shift(30)

    # RSI (Relative Strength Index)
    delta = result[price_col].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    result[f"{price_col}_rsi"] = 100 - (100 / (1 + rs))

    logger.info(f"Created {9} price features for {price_col}")
    return result


def create_global_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создать фичи на основе глобальных данных.
    """
    result = df.copy()

    # DXY features
    if "dxy" in df.columns:
        result["dxy_pct_7d"] = result["dxy"].pct_change(7) * 100
        result["dxy_pct_30d"] = result["dxy"].pct_change(30) * 100

    # Gold features
    if "gold" in df.columns:
        result["gold_pct_7d"] = result["gold"].pct_change(7) * 100
        result["gold_pct_30d"] = result["gold"].pct_change(30) * 100

    # Oil features
    if "oil_brent" in df.columns:
        result["oil_pct_7d"] = result["oil_brent"].pct_change(7) * 100
        result["oil_pct_30d"] = result["oil_brent"].pct_change(30) * 100

    # VIX level (уже готовый индекс)
    if "vix" in df.columns:
        result["vix_level"] = result["vix"]
        result["vix_ma_7"] = result["vix"].rolling(window=7).mean()
        result["vix_high"] = (result["vix"] > 25).astype(int)

    # Rate spread (ставка ЦБ УЗ - ставка ФРС)
    if "fed_rate" in df.columns and "uzb_rate" in df.columns:
        result["rate_spread"] = result["uzb_rate"] - result["fed_rate"]

    logger.info("Created global features")
    return result


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создать временные признаки.
    """
    result = df.copy()

    if not isinstance(result.index, pd.DatetimeIndex):
        logger.warning("Index is not DatetimeIndex, skipping temporal features")
        return result

    # День недели (0 = понедельник, 6 = воскресенье)
    result["day_of_week"] = result.index.dayofweek

    # День месяца
    result["day_of_month"] = result.index.day

    # Месяц
    result["month"] = result.index.month

    # Квартал
    result["quarter"] = result.index.quarter

    # Конец месяца (последние 3 дня)
    result["is_month_end"] = (result.index.is_month_end |
                              (result.index + pd.Timedelta(days=1)).is_month_end |
                              (result.index + pd.Timedelta(days=2)).is_month_end).astype(int)

    # Начало месяца (первые 3 дня)
    result["is_month_start"] = (result.index.is_month_start |
                                 (result.index - pd.Timedelta(days=1)).is_month_start |
                                 (result.index - pd.Timedelta(days=2)).is_month_start).astype(int)

    # Конец квартала
    result["is_quarter_end"] = result.index.is_quarter_end.astype(int)

    # Понедельник (часто есть паттерн начала недели)
    result["is_monday"] = (result.index.dayofweek == 0).astype(int)

    # Пятница
    result["is_friday"] = (result.index.dayofweek == 4).astype(int)

    logger.info("Created temporal features")
    return result


def create_lag_features(
    df: pd.DataFrame,
    columns: List[str],
    lags: List[int] = [1, 2, 3, 5, 7]
) -> pd.DataFrame:
    """
    Создать лаговые признаки.

    Args:
        df: DataFrame
        columns: Колонки для создания лагов
        lags: Список лагов (дней назад)
    """
    result = df.copy()

    for col in columns:
        if col not in df.columns:
            continue
        for lag in lags:
            result[f"{col}_lag_{lag}"] = result[col].shift(lag)

    logger.info(f"Created lag features for {len(columns)} columns")
    return result


def create_target(
    df: pd.DataFrame,
    horizon: int,
    price_col: str = "usd_uzs",
    threshold: float = None
) -> pd.DataFrame:
    """
    Создать целевую переменную.

    ВАЖНО: target = направление ЧЕРЕЗ horizon дней от текущей даты.
    Это НЕ leakage, потому что при обучении мы используем только
    прошлые данные для фичей и будущее направление для таргета.

    Args:
        df: DataFrame с ценой
        horizon: Горизонт прогноза в днях
        price_col: Колонка с ценой
        threshold: Порог для определения направления (по умолчанию из config)

    Returns:
        DataFrame с добавленной колонкой target_{horizon}d
    """
    if threshold is None:
        threshold = DIRECTION_THRESHOLD

    result = df.copy()

    if price_col not in result.columns:
        logger.error(f"Column {price_col} not found")
        return result

    # Изменение цены через horizon дней
    future_price = result[price_col].shift(-horizon)
    current_price = result[price_col]
    pct_change = (future_price - current_price) / current_price

    # Классификация
    target_col = f"target_{horizon}d"
    result[target_col] = "flat"
    result.loc[pct_change > threshold, target_col] = "up"
    result.loc[pct_change < -threshold, target_col] = "down"

    # Последние horizon строк не имеют таргета (нет будущего)
    result.loc[result.index[-horizon:], target_col] = None

    # Статистика
    counts = result[target_col].value_counts()
    logger.info(f"Target {target_col} distribution: {counts.to_dict()}")

    return result


def create_all_features(
    df: pd.DataFrame,
    horizons: List[int] = None
) -> pd.DataFrame:
    """
    Полный пайплайн создания фичей.

    Args:
        df: Сырой DataFrame с данными
        horizons: Горизонты прогноза (по умолчанию из config)

    Returns:
        DataFrame со всеми фичами и таргетами
    """
    if horizons is None:
        horizons = HORIZONS

    logger.info(f"Creating features. Input shape: {df.shape}")

    # 1. Ценовые фичи
    result = create_price_features(df, "usd_uzs")

    # 2. Глобальные фичи
    result = create_global_features(result)

    # 3. Временные фичи
    result = create_temporal_features(result)

    # 4. Создаём таргеты для всех горизонтов
    for horizon in horizons:
        result = create_target(result, horizon)

    # 5. Удаляем строки с NaN в ключевых фичах (первые ~30 дней)
    # Это нормально из-за rolling windows

    logger.info(f"Feature engineering complete. Output shape: {result.shape}")
    logger.info(f"Columns: {list(result.columns)}")

    return result


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Получить список колонок с фичами (без таргетов и сырых данных)."""
    exclude_patterns = [
        "target",
        "usd_uzs",  # сырая цена
        "dxy",      # сырой DXY
        "gold",     # сырое золото
        "oil_brent",
        "vix",
        "fed_rate",
        "uzb_rate",
    ]

    feature_cols = []
    for col in df.columns:
        is_feature = True
        for pattern in exclude_patterns:
            if col == pattern or col.startswith(f"{pattern}_"):
                # Но пропускаем pct, ma, lag и т.д.
                if any(x in col for x in ["_pct_", "_ma_", "_lag_", "_ratio", "_momentum", "_rsi", "_volatility"]):
                    is_feature = True
                    break
                elif col in ["rate_spread", "vix_level", "vix_high", "vix_ma_7"]:
                    is_feature = True
                    break
                else:
                    is_feature = False
                    break

        if is_feature and not col.startswith("target"):
            feature_cols.append(col)

    return feature_cols


def prepare_dataset(
    df: pd.DataFrame,
    horizon: int,
    feature_cols: List[str] = None
) -> tuple:
    """
    Подготовить датасет для обучения.

    Args:
        df: DataFrame с фичами и таргетом
        horizon: Горизонт прогноза
        feature_cols: Список фичей (по умолчанию автоопределение)

    Returns:
        (X, y) - фичи и таргет
    """
    target_col = f"target_{horizon}d"

    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not found")

    if feature_cols is None:
        feature_cols = get_feature_columns(df)

    # Фильтруем только существующие колонки
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Убираем строки с NaN в таргете
    df_clean = df.dropna(subset=[target_col])

    # Убираем строки с NaN в фичах
    df_clean = df_clean.dropna(subset=feature_cols)

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    logger.info(f"Prepared dataset: X={X.shape}, y={y.shape}")
    logger.info(f"Features: {feature_cols}")

    return X, y


if __name__ == "__main__":
    # Тест
    import numpy as np

    # Создаём тестовые данные
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")

    df = pd.DataFrame({
        "usd_uzs": 12000 + np.cumsum(np.random.randn(len(dates)) * 10),
        "dxy": 100 + np.cumsum(np.random.randn(len(dates)) * 0.1),
        "gold": 1900 + np.cumsum(np.random.randn(len(dates)) * 5),
        "oil_brent": 80 + np.cumsum(np.random.randn(len(dates)) * 0.5),
        "vix": 15 + np.abs(np.random.randn(len(dates)) * 5),
        "fed_rate": 5.25,
        "uzb_rate": 14.0,
    }, index=dates)

    # Создаём все фичи
    df_features = create_all_features(df)

    print("\nDataset shape:", df_features.shape)
    print("\nColumns:", list(df_features.columns))
    print("\nFirst rows:")
    print(df_features.head())

    # Подготавливаем для обучения
    X, y = prepare_dataset(df_features, horizon=7)
    print(f"\nPrepared: X={X.shape}, y={y.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
