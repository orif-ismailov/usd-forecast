"""
Загрузчик курса USD/UZS с сайта ЦБ Узбекистана.
API: https://cbu.uz/ru/arkhiv-kursov-valyut/json/
"""
import requests
import pandas as pd
from datetime import date, timedelta
from loguru import logger
from typing import Optional
import time

CBU_API_URL = "https://cbu.uz/ru/arkhiv-kursov-valyut/json/USD/"


def fetch_usd_uzs_rate(target_date: date) -> Optional[float]:
    """Получить курс на конкретную дату."""
    url = f"{CBU_API_URL}{target_date.strftime('%Y-%m-%d')}/"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if data:
            return float(data[0]["Rate"])
    except Exception as e:
        logger.warning(f"Failed to fetch rate for {target_date}: {e}")
    return None


def fetch_usd_uzs_history(
    start_date: date,
    end_date: date,
    delay: float = 0.1
) -> pd.DataFrame:
    """
    Получить историю курса за период.

    Args:
        start_date: Начальная дата
        end_date: Конечная дата
        delay: Задержка между запросами (секунды)

    Returns:
        DataFrame с колонками: date (index), usd_uzs
    """
    import sys

    rates = []
    current = start_date
    total_days = (end_date - start_date).days + 1
    processed = 0

    logger.info(f"Fetching USD/UZS rates from {start_date} to {end_date} ({total_days} days)")

    while current <= end_date:
        rate = fetch_usd_uzs_rate(current)
        if rate:
            rates.append({"date": current, "usd_uzs": rate})

        processed += 1
        percent = (processed / total_days) * 100

        # Прогресс-бар в консоли
        bar_length = 40
        filled = int(bar_length * processed / total_days)
        bar = "█" * filled + "░" * (bar_length - filled)

        sys.stdout.write(f"\r[{bar}] {percent:.1f}% ({processed}/{total_days}) - Записей: {len(rates)}")
        sys.stdout.flush()

        current += timedelta(days=1)
        time.sleep(delay)

    # Новая строка после завершения
    print()

    if not rates:
        logger.error("No rates fetched!")
        return pd.DataFrame(columns=["usd_uzs"])

    df = pd.DataFrame(rates)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")

    logger.info(f"Fetched {len(df)} USD/UZS rates")
    return df


def fetch_usd_uzs_bulk(start_date: date, end_date: date) -> pd.DataFrame:
    """
    Альтернативный метод: попытка получить данные одним запросом.
    ЦБ может не поддерживать bulk запросы, поэтому fallback на построчный.
    """
    try:
        # Пробуем получить данные за весь период
        url = f"https://cbu.uz/ru/arkhiv-kursov-valyut/json/"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()

        if data:
            # Если API вернул все данные
            df = pd.DataFrame(data)
            if "Date" in df.columns and "Rate" in df.columns:
                df["date"] = pd.to_datetime(df["Date"])
                df["usd_uzs"] = df["Rate"].astype(float)
                df = df[["date", "usd_uzs"]].set_index("date")
                df = df.loc[start_date:end_date]
                if len(df) > 100:
                    logger.info(f"Bulk fetch successful: {len(df)} rates")
                    return df
    except Exception as e:
        logger.info(f"Bulk fetch not available, using daily requests: {e}")

    # Fallback на ежедневные запросы
    return fetch_usd_uzs_history(start_date, end_date)


if __name__ == "__main__":
    # Тест
    from datetime import date

    test_date = date(2024, 1, 15)
    rate = fetch_usd_uzs_rate(test_date)
    print(f"Rate on {test_date}: {rate}")

    # Тест истории за неделю
    start = date(2024, 1, 1)
    end = date(2024, 1, 7)
    df = fetch_usd_uzs_history(start, end)
    print(df)
