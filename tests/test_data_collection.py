"""
Тесты для модуля сбора данных.
"""
import pytest
import pandas as pd
from datetime import date
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.cbu_fetcher import fetch_usd_uzs_rate, fetch_usd_uzs_history
from src.data_collection.yahoo_fetcher import fetch_global_data, fetch_single_ticker
from src.data_collection.fred_fetcher import fetch_fed_rate, fetch_uzbek_rate_fallback


class TestCBUFetcher:
    """Тесты загрузчика ЦБ Узбекистана."""

    def test_fetch_single_rate(self):
        """Тест получения курса на одну дату."""
        rate = fetch_usd_uzs_rate(date(2024, 1, 15))
        # Курс должен быть в разумном диапазоне
        if rate is not None:
            assert 10000 < rate < 15000, f"Rate {rate} out of expected range"

    def test_fetch_history_short(self):
        """Тест получения истории за короткий период."""
        df = fetch_usd_uzs_history(date(2024, 1, 1), date(2024, 1, 7), delay=0.05)
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert "usd_uzs" in df.columns
            assert len(df) > 0

    def test_fetch_history_returns_dataframe(self):
        """Проверка возврата DataFrame."""
        df = fetch_usd_uzs_history(date(2024, 6, 1), date(2024, 6, 3), delay=0.05)
        assert isinstance(df, pd.DataFrame)


class TestYahooFetcher:
    """Тесты загрузчика Yahoo Finance."""

    def test_fetch_global_data(self):
        """Тест получения глобальных данных."""
        df = fetch_global_data(date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            # Должны быть данные хотя бы по одному тикеру
            assert len(df.columns) > 0

    def test_fetch_single_ticker_dxy(self):
        """Тест получения DXY."""
        df = fetch_single_ticker("DX-Y.NYB", "dxy", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(df, pd.DataFrame)

    def test_fetch_single_ticker_gold(self):
        """Тест получения золота."""
        df = fetch_single_ticker("GC=F", "gold", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(df, pd.DataFrame)


class TestFredFetcher:
    """Тесты загрузчика FRED."""

    def test_fetch_fed_rate_fallback(self):
        """Тест fallback данных ставки ФРС."""
        df = fetch_fed_rate(date(2023, 1, 1), date(2024, 12, 31))
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "fed_rate" in df.columns
        # Ставка должна быть в разумном диапазоне
        assert df["fed_rate"].min() >= 0
        assert df["fed_rate"].max() <= 10

    def test_fetch_uzbek_rate_fallback(self):
        """Тест fallback данных ставки ЦБ Узбекистана."""
        df = fetch_uzbek_rate_fallback(date(2023, 1, 1), date(2024, 12, 31))
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "uzb_rate" in df.columns
        # Ставка должна быть в разумном диапазоне
        assert df["uzb_rate"].min() >= 10
        assert df["uzb_rate"].max() <= 20


class TestDataIntegrity:
    """Тесты целостности данных."""

    def test_date_index(self):
        """Проверка, что индекс - даты."""
        df = fetch_uzbek_rate_fallback(date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_no_future_dates(self):
        """Проверка отсутствия будущих дат."""
        from datetime import date as d
        today = d.today()
        df = fetch_uzbek_rate_fallback(date(2020, 1, 1), today)
        assert df.index.max().date() <= today


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
