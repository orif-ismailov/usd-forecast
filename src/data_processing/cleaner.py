"""
Модуль очистки и подготовки данных.
"""
import pandas as pd
import numpy as np
from loguru import logger
from typing import Optional


def remove_outliers(
    df: pd.DataFrame,
    column: str,
    n_std: float = 3.0
) -> pd.DataFrame:
    """
    Удалить выбросы на основе стандартного отклонения.

    Args:
        df: DataFrame
        column: Колонка для проверки
        n_std: Количество стандартных отклонений

    Returns:
        DataFrame без выбросов
    """
    if column not in df.columns:
        return df

    mean = df[column].mean()
    std = df[column].std()

    lower = mean - n_std * std
    upper = mean + n_std * std

    original_len = len(df)
    df_clean = df[(df[column] >= lower) & (df[column] <= upper)]

    removed = original_len - len(df_clean)
    if removed > 0:
        logger.info(f"Removed {removed} outliers from {column}")

    return df_clean


def remove_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    factor: float = 1.5
) -> pd.DataFrame:
    """
    Удалить выбросы на основе IQR (межквартильного размаха).

    Args:
        df: DataFrame
        column: Колонка для проверки
        factor: Множитель IQR

    Returns:
        DataFrame без выбросов
    """
    if column not in df.columns:
        return df

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR

    original_len = len(df)
    df_clean = df[(df[column] >= lower) & (df[column] <= upper)]

    removed = original_len - len(df_clean)
    if removed > 0:
        logger.info(f"Removed {removed} outliers (IQR) from {column}")

    return df_clean


def fill_missing_values(
    df: pd.DataFrame,
    method: str = "ffill",
    limit: int = None
) -> pd.DataFrame:
    """
    Заполнить пропущенные значения.

    Args:
        df: DataFrame
        method: Метод заполнения (ffill, bfill, interpolate)
        limit: Максимальное количество последовательных заполнений

    Returns:
        DataFrame с заполненными значениями
    """
    df_filled = df.copy()

    for col in df_filled.columns:
        missing_before = df_filled[col].isnull().sum()

        if method == "ffill":
            df_filled[col] = df_filled[col].ffill(limit=limit)
        elif method == "bfill":
            df_filled[col] = df_filled[col].bfill(limit=limit)
        elif method == "interpolate":
            df_filled[col] = df_filled[col].interpolate(method="time", limit=limit)

        missing_after = df_filled[col].isnull().sum()
        filled = missing_before - missing_after
        if filled > 0:
            logger.debug(f"Filled {filled} missing values in {col}")

    return df_filled


def align_to_business_days(
    df: pd.DataFrame,
    fill_method: str = "ffill"
) -> pd.DataFrame:
    """
    Выровнять данные по рабочим дням.

    Args:
        df: DataFrame с DatetimeIndex
        fill_method: Метод заполнения пропусков

    Returns:
        DataFrame с рабочими днями
    """
    # Создаём индекс рабочих дней
    start = df.index.min()
    end = df.index.max()
    business_days = pd.date_range(start=start, end=end, freq="B")

    # Reindex
    df_aligned = df.reindex(business_days)

    # Заполняем пропуски
    if fill_method == "ffill":
        df_aligned = df_aligned.ffill()
    elif fill_method == "bfill":
        df_aligned = df_aligned.bfill()

    logger.info(f"Aligned to {len(df_aligned)} business days")
    return df_aligned


def align_to_calendar_days(
    df: pd.DataFrame,
    fill_method: str = "ffill"
) -> pd.DataFrame:
    """
    Выровнять данные по календарным дням.

    Args:
        df: DataFrame с DatetimeIndex
        fill_method: Метод заполнения пропусков

    Returns:
        DataFrame с календарными днями
    """
    start = df.index.min()
    end = df.index.max()
    calendar_days = pd.date_range(start=start, end=end, freq="D")

    df_aligned = df.reindex(calendar_days)

    if fill_method == "ffill":
        df_aligned = df_aligned.ffill()
    elif fill_method == "bfill":
        df_aligned = df_aligned.bfill()

    df_aligned.index.name = "date"
    logger.info(f"Aligned to {len(df_aligned)} calendar days")
    return df_aligned


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Полный пайплайн очистки данных.

    Args:
        df: Сырой DataFrame

    Returns:
        Очищенный DataFrame
    """
    logger.info(f"Starting data cleaning. Shape: {df.shape}")

    # 1. Сортируем по индексу
    df = df.sort_index()

    # 2. Удаляем дубликаты индекса
    df = df[~df.index.duplicated(keep="first")]

    # 3. Выравниваем по календарным дням
    df = align_to_calendar_days(df)

    # 4. Forward fill для пропусков (финансовые данные)
    df = fill_missing_values(df, method="ffill", limit=5)

    # 5. Backward fill для оставшихся пропусков в начале
    df = fill_missing_values(df, method="bfill", limit=5)

    # 6. Удаляем строки с пропусками в ключевой колонке
    if "usd_uzs" in df.columns:
        initial_len = len(df)
        df = df.dropna(subset=["usd_uzs"])
        dropped = initial_len - len(df)
        if dropped > 0:
            logger.info(f"Dropped {dropped} rows with missing usd_uzs")

    logger.info(f"Cleaning complete. Final shape: {df.shape}")
    logger.info(f"Missing values after cleaning:\n{df.isnull().sum()}")

    return df


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Проверить качество данных.

    Returns:
        Словарь с метриками качества
    """
    quality = {
        "total_rows": len(df),
        "columns": list(df.columns),
        "missing_by_column": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "date_range": {
            "start": str(df.index.min()),
            "end": str(df.index.max()),
        },
        "duplicates": df.index.duplicated().sum(),
    }

    # Проверка на большие пропуски
    max_consecutive_missing = {}
    for col in df.columns:
        mask = df[col].isnull()
        if mask.any():
            groups = (mask != mask.shift()).cumsum()
            max_gap = mask.groupby(groups).sum().max()
            max_consecutive_missing[col] = int(max_gap)
    quality["max_consecutive_missing"] = max_consecutive_missing

    return quality


if __name__ == "__main__":
    # Тест
    import numpy as np

    # Создаём тестовые данные
    dates = pd.date_range("2024-01-01", "2024-01-31", freq="D")
    df = pd.DataFrame({
        "usd_uzs": np.random.uniform(12000, 13000, len(dates)),
        "dxy": np.random.uniform(100, 105, len(dates)),
    }, index=dates)

    # Добавляем пропуски
    df.loc["2024-01-10":"2024-01-12", "dxy"] = np.nan

    print("Before cleaning:")
    print(df.isnull().sum())

    df_clean = clean_data(df)

    print("\nAfter cleaning:")
    print(df_clean.isnull().sum())

    quality = check_data_quality(df_clean)
    print("\nData quality:")
    print(quality)
