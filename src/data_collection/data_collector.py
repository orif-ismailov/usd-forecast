"""
Объединение всех источников данных.
"""
import pandas as pd
from datetime import date
from pathlib import Path
from loguru import logger
import sys

# Добавляем путь к проекту
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data_collection.cbu_fetcher import fetch_usd_uzs_history
from src.data_collection.yahoo_fetcher import fetch_global_data
from src.data_collection.fred_fetcher import fetch_fed_rate, fetch_uzbek_rate_fallback
from config import RAW_DATA_DIR, DATA_START_DATE, DATA_END_DATE


def collect_all_data(
    start_date: date = None,
    end_date: date = None,
    save: bool = True
) -> pd.DataFrame:
    """
    Собрать все данные из всех источников.

    Args:
        start_date: Начальная дата (по умолчанию из config)
        end_date: Конечная дата (по умолчанию из config)
        save: Сохранить в файлы

    Returns:
        Объединённый DataFrame
    """
    if start_date is None:
        start_date = DATA_START_DATE
    if end_date is None:
        end_date = DATA_END_DATE

    logger.info(f"Collecting data from {start_date} to {end_date}")

    # 1. Курс USD/UZS
    logger.info("Fetching USD/UZS rates...")
    df_usd = fetch_usd_uzs_history(start_date, end_date)

    # 2. Глобальные данные (Yahoo Finance)
    logger.info("Fetching global data...")
    df_global = fetch_global_data(start_date, end_date)

    # 3. Ставка ФРС
    logger.info("Fetching Fed rate...")
    df_fed = fetch_fed_rate(start_date, end_date)

    # 4. Ставка ЦБ Узбекистана
    logger.info("Fetching UZB rate...")
    df_uzb = fetch_uzbek_rate_fallback(start_date, end_date)

    # Объединение
    logger.info("Merging all data...")

    # Начинаем с курса USD/UZS
    df = df_usd.copy()

    # Добавляем глобальные данные (outer join по датам)
    if not df_global.empty:
        df = df.join(df_global, how="outer")

    # Добавляем ставки
    if not df_fed.empty:
        df = df.join(df_fed, how="outer")

    if not df_uzb.empty:
        df = df.join(df_uzb, how="outer")

    # Сортируем по дате
    df = df.sort_index()

    # Фильтруем по периоду
    df = df.loc[str(start_date):str(end_date)]

    logger.info(f"Merged data shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")

    # Сохраняем
    if save:
        save_raw_data(df, df_usd, df_global, df_fed, df_uzb)

    return df


def save_raw_data(
    df_merged: pd.DataFrame,
    df_usd: pd.DataFrame,
    df_global: pd.DataFrame,
    df_fed: pd.DataFrame,
    df_uzb: pd.DataFrame
):
    """Сохранить все данные в raw директорию."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Сохраняем отдельные источники
    if not df_usd.empty:
        path = RAW_DATA_DIR / "usd_uzs.csv"
        df_usd.to_csv(path)
        logger.info(f"Saved: {path}")

    if not df_global.empty:
        path = RAW_DATA_DIR / "global_data.csv"
        df_global.to_csv(path)
        logger.info(f"Saved: {path}")

    if not df_fed.empty:
        path = RAW_DATA_DIR / "fed_rate.csv"
        df_fed.to_csv(path)
        logger.info(f"Saved: {path}")

    if not df_uzb.empty:
        path = RAW_DATA_DIR / "uzb_rate.csv"
        df_uzb.to_csv(path)
        logger.info(f"Saved: {path}")

    # Сохраняем объединённые данные
    path = RAW_DATA_DIR / "all_data_raw.csv"
    df_merged.to_csv(path)
    logger.info(f"Saved merged data: {path}")


def load_raw_data() -> pd.DataFrame:
    """Загрузить сохранённые сырые данные."""
    path = RAW_DATA_DIR / "all_data_raw.csv"
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    df = pd.read_csv(path, index_col="date", parse_dates=True)
    logger.info(f"Loaded raw data: {df.shape}")
    return df


if __name__ == "__main__":
    # Сбор данных
    df = collect_all_data()
    print("\nData summary:")
    print(df.describe())
    print("\nFirst rows:")
    print(df.head())
    print("\nLast rows:")
    print(df.tail())
