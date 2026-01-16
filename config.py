"""
Конфигурация проекта прогнозирования USD/UZS.
"""
import os
from pathlib import Path
from datetime import date

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

# Data collection
DATA_START_DATE = date(2020, 1, 1)
DATA_END_DATE = date.today()

# Feature engineering
HORIZONS = [1, 7, 30]  # дни
DIRECTION_THRESHOLD = 0.003  # 0.3%

# Model
TRAIN_TEST_SPLIT_DATE = date(2024, 6, 1)  # всё до этой даты - train
RANDOM_STATE = 42

# API (можно переопределить через ENV)
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Data sources
CBU_API_URL = "https://cbu.uz/ru/arkhiv-kursov-valyut/json/USD/"

# Yahoo Finance tickers
YAHOO_TICKERS = {
    "dxy": "DX-Y.NYB",      # Индекс доллара
    "gold": "GC=F",          # Золото
    "oil_brent": "BZ=F",     # Нефть Brent
    "vix": "^VIX",           # Индекс волатильности
}

# FRED series
FRED_SERIES = {
    "fed_rate": "FEDFUNDS",  # Ставка ФРС
}

# Feature columns
FEATURE_COLUMNS = [
    # Курсовые
    "usd_uzs_pct_1d",
    "usd_uzs_pct_7d",
    "usd_uzs_pct_30d",
    "usd_uzs_ma_7",
    "usd_uzs_ma_30",
    "usd_uzs_volatility",
    # Глобальные
    "dxy_pct_7d",
    "gold_pct_7d",
    "oil_pct_7d",
    "vix_level",
    "rate_spread",
    # Временные
    "day_of_week",
    "day_of_month",
    "month",
    "is_month_end",
    "is_quarter_end",
]

# LightGBM parameters
LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "verbosity": -1,
    "seed": RANDOM_STATE,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 31,
}

# Label mapping
LABEL_MAP = {"down": 0, "flat": 1, "up": 2}
LABEL_MAP_INVERSE = {0: "down", 1: "flat", 2: "up"}
