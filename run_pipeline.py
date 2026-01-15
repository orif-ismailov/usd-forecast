#!/usr/bin/env python3
"""
Скрипт запуска полного пайплайна:
1. Сбор данных
2. Обработка и feature engineering
3. Обучение моделей
4. Сохранение результатов

Использование:
    python run_pipeline.py --full           # Полный пайплайн
    python run_pipeline.py --train-only     # Только обучение (данные уже есть)
    python run_pipeline.py --collect-only   # Только сбор данных
"""
import argparse
import sys
from pathlib import Path
from datetime import date
from loguru import logger

# Setup path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATA_START_DATE,
    DATA_END_DATE,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    HORIZONS,
    TRAIN_TEST_SPLIT_DATE,
)


def setup_logging():
    """Настройка логирования."""
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
        level="INFO"
    )
    logger.add(
        PROJECT_ROOT / "logs" / "pipeline_{time}.log",
        rotation="10 MB",
        level="DEBUG"
    )


def collect_data():
    """Этап 1: Сбор данных."""
    logger.info("=" * 50)
    logger.info("ЭТАП 1: Сбор данных")
    logger.info("=" * 50)

    from src.data_collection import collect_all_data

    logger.info(f"Период: {DATA_START_DATE} - {DATA_END_DATE}")

    df = collect_all_data(
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE,
        save=True
    )

    logger.info(f"Собрано {len(df)} записей")
    logger.info(f"Колонки: {list(df.columns)}")

    return df


def process_data(df=None):
    """Этап 2: Обработка данных и feature engineering."""
    logger.info("=" * 50)
    logger.info("ЭТАП 2: Обработка данных")
    logger.info("=" * 50)

    from src.data_processing import clean_data, create_all_features
    from src.data_collection import load_raw_data

    # Загружаем сырые данные если не переданы
    if df is None:
        df = load_raw_data()

    # Очистка
    logger.info("Очистка данных...")
    df = clean_data(df)

    # Feature engineering
    logger.info("Создание фичей...")
    df = create_all_features(df, horizons=HORIZONS)

    # Сохранение
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / "features.csv"
    df.to_csv(output_path)
    logger.info(f"Сохранено в {output_path}")

    logger.info(f"Итого: {len(df)} записей, {len(df.columns)} колонок")

    return df


def train_models(df=None):
    """Этап 3: Обучение моделей."""
    logger.info("=" * 50)
    logger.info("ЭТАП 3: Обучение моделей")
    logger.info("=" * 50)

    import pandas as pd
    from src.training.trainer import ModelTrainer
    from src.data_processing import get_feature_columns

    # Загружаем данные если не переданы
    if df is None:
        features_path = PROCESSED_DATA_DIR / "features.csv"
        if not features_path.exists():
            logger.error(f"Данные не найдены: {features_path}")
            logger.error("Сначала запустите сбор и обработку данных")
            return None

        df = pd.read_csv(features_path, index_col="date", parse_dates=True)

    # Получаем список фичей
    feature_cols = get_feature_columns(df)
    logger.info(f"Фичей: {len(feature_cols)}")

    # Фильтруем только числовые фичи без NaN
    feature_cols = [c for c in feature_cols if df[c].dtype in ['float64', 'int64']]

    # Обучаем
    trainer = ModelTrainer(output_dir=MODELS_DIR)
    results = trainer.train_all_horizons(
        df=df,
        feature_cols=feature_cols,
        horizons=HORIZONS,
        split_date=str(TRAIN_TEST_SPLIT_DATE)
    )

    # Выводим итоги
    logger.info("=" * 50)
    logger.info("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
    logger.info("=" * 50)

    for horizon, metrics in results.items():
        baseline_acc = metrics["baseline"]["majority"]["accuracy"]
        lgbm_acc = metrics["lgbm"]["accuracy"]
        improvement = metrics["improvement_over_majority"]

        logger.info(f"\nГоризонт {horizon}d:")
        logger.info(f"  Baseline (majority): {baseline_acc:.1%}")
        logger.info(f"  LightGBM:            {lgbm_acc:.1%}")
        logger.info(f"  Улучшение:           {improvement:+.1%}")

        if improvement > 0:
            logger.success(f"  Модель ПОБИЛА baseline!")
        else:
            logger.warning(f"  Модель НЕ побила baseline")

    return results


def run_full_pipeline():
    """Запуск полного пайплайна."""
    logger.info("=" * 60)
    logger.info("ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА")
    logger.info("=" * 60)

    # 1. Сбор данных
    df_raw = collect_data()

    # 2. Обработка
    df_features = process_data(df_raw)

    # 3. Обучение
    results = train_models(df_features)

    logger.info("=" * 60)
    logger.info("ПАЙПЛАЙН ЗАВЕРШЁН")
    logger.info("=" * 60)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="USD/UZS Forecast Pipeline"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Запустить полный пайплайн"
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Только сбор данных"
    )
    parser.add_argument(
        "--process-only",
        action="store_true",
        help="Только обработка данных"
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Только обучение моделей"
    )

    args = parser.parse_args()

    # Setup
    setup_logging()
    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)

    try:
        if args.full or not any([args.collect_only, args.process_only, args.train_only]):
            run_full_pipeline()
        elif args.collect_only:
            collect_data()
        elif args.process_only:
            process_data()
        elif args.train_only:
            train_models()
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
