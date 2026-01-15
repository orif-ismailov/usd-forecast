"""
Загрузчик данных с FRED (Federal Reserve Economic Data).
Используется для получения ставки ФРС.

Примечание: FRED API требует API ключ для полного доступа.
Альтернативно можно использовать yfinance для получения Treasury rates.
"""
import pandas as pd
from datetime import date
from loguru import logger
from typing import Optional
import os

try:
    from fredapi import Fred
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False
    logger.warning("fredapi not installed. Using fallback method.")


# FRED Series IDs
FRED_SERIES = {
    "fed_rate": "FEDFUNDS",      # Federal Funds Rate
    "treasury_10y": "GS10",       # 10-Year Treasury Constant Maturity Rate
    "treasury_2y": "GS2",         # 2-Year Treasury Constant Maturity Rate
}


def get_fred_client() -> Optional["Fred"]:
    """Получить клиент FRED API."""
    if not FRED_AVAILABLE:
        return None

    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        logger.warning("FRED_API_KEY not set. Set it in environment variables.")
        return None

    return Fred(api_key=api_key)


def fetch_fed_rate_fred(start_date: date, end_date: date) -> pd.DataFrame:
    """Получить ставку ФРС через FRED API."""
    fred = get_fred_client()
    if fred is None:
        return pd.DataFrame()

    try:
        series = fred.get_series(
            FRED_SERIES["fed_rate"],
            observation_start=start_date,
            observation_end=end_date
        )
        df = pd.DataFrame({"fed_rate": series})
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        logger.info(f"Fetched {len(df)} Fed rate observations from FRED")
        return df
    except Exception as e:
        logger.error(f"Failed to fetch Fed rate from FRED: {e}")
        return pd.DataFrame()


def fetch_fed_rate_fallback(start_date: date, end_date: date) -> pd.DataFrame:
    """
    Fallback: использовать известные значения ставки ФРС.
    Ставка ФРС меняется нечасто, поэтому можно использовать исторические данные.
    """
    # Исторические значения ставки ФРС (верхняя граница диапазона)
    fed_rate_history = [
        ("2020-03-16", 0.25),   # COVID response
        ("2022-03-17", 0.50),   # Start of hiking cycle
        ("2022-05-05", 1.00),
        ("2022-06-16", 1.75),
        ("2022-07-28", 2.50),
        ("2022-09-22", 3.25),
        ("2022-11-03", 4.00),
        ("2022-12-15", 4.50),
        ("2023-02-02", 4.75),
        ("2023-03-23", 5.00),
        ("2023-05-04", 5.25),
        ("2023-07-27", 5.50),
        ("2024-09-19", 5.00),   # Start of cutting cycle
        ("2024-11-08", 4.75),
        ("2024-12-19", 4.50),
    ]

    # Создаём серию
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df = pd.DataFrame(index=dates)
    df.index.name = "date"

    # Заполняем ставкой
    df["fed_rate"] = None
    for rate_date, rate in fed_rate_history:
        rate_date = pd.to_datetime(rate_date)
        if rate_date >= pd.to_datetime(start_date):
            df.loc[df.index >= rate_date, "fed_rate"] = rate

    # Forward fill для пропусков
    df["fed_rate"] = df["fed_rate"].ffill()

    # Для дат до первого известного значения
    df["fed_rate"] = df["fed_rate"].bfill()

    logger.info(f"Created Fed rate fallback data: {len(df)} rows")
    return df


def fetch_fed_rate(start_date: date, end_date: date) -> pd.DataFrame:
    """
    Получить ставку ФРС.
    Пробует FRED API, если недоступен - использует fallback.
    """
    # Пробуем FRED API
    df = fetch_fed_rate_fred(start_date, end_date)
    if not df.empty:
        return df

    # Fallback
    logger.info("Using fallback Fed rate data")
    return fetch_fed_rate_fallback(start_date, end_date)


def fetch_uzbek_rate_fallback(start_date: date, end_date: date) -> pd.DataFrame:
    """
    Fallback для ставки ЦБ Узбекистана.
    Требуется парсинг сайта ЦБ или ручной ввод.
    """
    # Исторические значения ключевой ставки ЦБ Узбекистана
    uzb_rate_history = [
        ("2020-01-01", 16.0),
        ("2020-04-24", 15.0),
        ("2020-06-12", 14.0),
        ("2020-09-11", 14.0),
        ("2021-03-12", 14.0),
        ("2021-09-11", 14.0),
        ("2022-03-22", 17.0),  # Повышение из-за инфляции
        ("2022-09-09", 15.0),
        ("2023-03-17", 14.0),
        ("2023-12-08", 14.0),
        ("2024-07-26", 13.5),
        ("2024-12-13", 13.0),
    ]

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df = pd.DataFrame(index=dates)
    df.index.name = "date"
    df["uzb_rate"] = None

    for rate_date, rate in uzb_rate_history:
        rate_date = pd.to_datetime(rate_date)
        if rate_date >= pd.to_datetime(start_date):
            df.loc[df.index >= rate_date, "uzb_rate"] = rate

    df["uzb_rate"] = df["uzb_rate"].ffill().bfill()

    logger.info(f"Created UZB rate fallback data: {len(df)} rows")
    return df


if __name__ == "__main__":
    # Тест
    start = date(2023, 1, 1)
    end = date(2024, 12, 31)

    df_fed = fetch_fed_rate(start, end)
    print("Fed Rate:")
    print(df_fed.head(10))
    print(f"Unique values: {df_fed['fed_rate'].unique()}")

    df_uzb = fetch_uzbek_rate_fallback(start, end)
    print("\nUZB Rate:")
    print(df_uzb.head(10))
    print(f"Unique values: {df_uzb['uzb_rate'].unique()}")
