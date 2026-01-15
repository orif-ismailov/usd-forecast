"""
Модуль сбора данных.
"""
from .cbu_fetcher import fetch_usd_uzs_rate, fetch_usd_uzs_history
from .yahoo_fetcher import fetch_global_data, fetch_single_ticker
from .fred_fetcher import fetch_fed_rate, fetch_uzbek_rate_fallback
from .data_collector import collect_all_data, load_raw_data

__all__ = [
    "fetch_usd_uzs_rate",
    "fetch_usd_uzs_history",
    "fetch_global_data",
    "fetch_single_ticker",
    "fetch_fed_rate",
    "fetch_uzbek_rate_fallback",
    "collect_all_data",
    "load_raw_data",
]
