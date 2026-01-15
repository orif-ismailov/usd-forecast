"""
Загрузчик глобальных данных через yfinance.
"""
import yfinance as yf
import pandas as pd
from datetime import date
from loguru import logger
from typing import Dict

TICKERS = {
    "dxy": "DX-Y.NYB",      # Индекс доллара
    "gold": "GC=F",          # Золото
    "oil_brent": "BZ=F",     # Нефть Brent
    "vix": "^VIX",           # Индекс волатильности
}


def fetch_single_ticker(
    ticker: str,
    name: str,
    start_date: date,
    end_date: date
) -> pd.DataFrame:
    """Получить данные по одному тикеру."""
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if df.empty:
            logger.warning(f"No data for {name} ({ticker})")
            return pd.DataFrame()

        # yfinance может вернуть MultiIndex для колонок
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Close"]].rename(columns={"Close": name})
        logger.info(f"Fetched {len(df)} rows for {name}")
        return df
    except Exception as e:
        logger.error(f"Failed to fetch {name} ({ticker}): {e}")
        return pd.DataFrame()


def fetch_global_data(
    start_date: date,
    end_date: date,
    tickers: Dict[str, str] = None
) -> pd.DataFrame:
    """
    Получить все глобальные данные.

    Args:
        start_date: Начальная дата
        end_date: Конечная дата
        tickers: Словарь {name: ticker}, по умолчанию TICKERS

    Returns:
        DataFrame с колонками для каждого тикера
    """
    if tickers is None:
        tickers = TICKERS

    dfs = []
    for name, ticker in tickers.items():
        df = fetch_single_ticker(ticker, name, start_date, end_date)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        logger.error("No global data fetched!")
        return pd.DataFrame()

    result = pd.concat(dfs, axis=1)
    result.index = pd.to_datetime(result.index)
    result.index.name = "date"

    logger.info(f"Fetched global data: {len(result)} rows, columns: {list(result.columns)}")
    return result


def fetch_dxy(start_date: date, end_date: date) -> pd.DataFrame:
    """Получить индекс доллара DXY."""
    return fetch_single_ticker(TICKERS["dxy"], "dxy", start_date, end_date)


def fetch_gold(start_date: date, end_date: date) -> pd.DataFrame:
    """Получить цену золота."""
    return fetch_single_ticker(TICKERS["gold"], "gold", start_date, end_date)


def fetch_oil(start_date: date, end_date: date) -> pd.DataFrame:
    """Получить цену нефти Brent."""
    return fetch_single_ticker(TICKERS["oil_brent"], "oil_brent", start_date, end_date)


def fetch_vix(start_date: date, end_date: date) -> pd.DataFrame:
    """Получить индекс волатильности VIX."""
    return fetch_single_ticker(TICKERS["vix"], "vix", start_date, end_date)


if __name__ == "__main__":
    # Тест
    start = date(2024, 1, 1)
    end = date(2024, 1, 31)

    df = fetch_global_data(start, end)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
