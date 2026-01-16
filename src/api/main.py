"""
FastAPI приложение для прогнозирования USD/UZS.
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import pandas as pd
from datetime import datetime, date
from typing import Dict, Optional
from loguru import logger
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ErrorResponse,
    PredictionSchema,
    ProbabilitiesSchema,
    ModelInfoSchema,
    HorizonEnum,
    DirectionEnum,
    ConfidenceEnum,
    FeatureImportanceResponse,
)
from src.models.lgbm_model import LGBMDirectionPredictor
from src.models.ensemble import ConfidenceEstimator, RangeEstimator
from src.data_processing.feature_engineer import create_all_features, get_feature_columns
from src.data_processing.cleaner import clean_data
from config import MODELS_DIR, PROCESSED_DATA_DIR, API_HOST, API_PORT

# Global state
app_state = {
    "models": {},
    "data": None,
    "feature_cols": [],
    "start_time": None,
    "last_data_update": None,
    "range_estimator": None,
}

VERSION = "1.0.0"


def horizon_to_days(horizon: HorizonEnum) -> int:
    """Преобразовать enum в число дней."""
    mapping = {
        HorizonEnum.one_day: 1,
        HorizonEnum.seven_days: 7,
        HorizonEnum.thirty_days: 30,
    }
    return mapping[horizon]


def load_models():
    """Загрузить обученные модели."""
    models = {}
    for horizon in [1, 7, 30]:
        model_path = MODELS_DIR / f"lgbm_{horizon}d.pkl"
        if model_path.exists():
            try:
                models[horizon] = LGBMDirectionPredictor.load(model_path)
                logger.info(f"Loaded model for {horizon}d horizon")
            except Exception as e:
                logger.error(f"Failed to load model {model_path}: {e}")
        else:
            logger.warning(f"Model not found: {model_path}")
    return models


def load_data():
    """Загрузить обработанные данные."""
    data_path = PROCESSED_DATA_DIR / "features.csv"
    if data_path.exists():
        df = pd.read_csv(data_path, index_col="date", parse_dates=True)
        logger.info(f"Loaded data: {len(df)} rows")
        return df
    else:
        logger.warning(f"Data not found: {data_path}")
        return None


def get_latest_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Получить последнюю строку фичей для предсказания."""
    if df is None or df.empty:
        return None

    # Берём последнюю строку с валидными фичами
    df_valid = df.dropna(subset=feature_cols)
    if df_valid.empty:
        return None

    return df_valid[feature_cols].iloc[[-1]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle управление приложением."""
    # Startup
    logger.info("Starting USD/UZS Forecast API...")
    app_state["start_time"] = time.time()

    # Загружаем модели
    app_state["models"] = load_models()

    # Загружаем данные
    app_state["data"] = load_data()
    if app_state["data"] is not None:
        app_state["feature_cols"] = get_feature_columns(app_state["data"])
        app_state["last_data_update"] = str(app_state["data"].index.max().date())

        # Инициализируем range estimator
        range_est = RangeEstimator()
        range_est.fit(app_state["data"], horizon=7)
        app_state["range_estimator"] = range_est

    logger.info(f"Loaded {len(app_state['models'])} models")

    yield

    # Shutdown
    logger.info("Shutting down API...")


# Create app
app = FastAPI(
    title="USD/UZS Forecast API",
    description="API для прогнозирования направления курса USD/UZS",
    version=VERSION,
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
async def root():
    """Корневой endpoint."""
    return {
        "name": "USD/UZS Forecast API",
        "version": VERSION,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Проверка здоровья сервиса."""
    models_loaded = {
        f"{h}d": h in app_state["models"]
        for h in [1, 7, 30]
    }

    all_loaded = all(models_loaded.values())

    uptime = time.time() - app_state["start_time"] if app_state["start_time"] else None

    return HealthResponse(
        status="healthy" if all_loaded else "unhealthy",
        version=VERSION,
        models_loaded=models_loaded,
        last_data_update=app_state["last_data_update"],
        uptime_seconds=uptime,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Predictions"])
async def predict(request: PredictRequest):
    """
    Получить прогноз направления курса USD/UZS.

    - **horizon**: Горизонт прогноза (1d, 7d, 30d)
    - **include_features**: Включить значения фичей в ответ
    """
    horizon_days = horizon_to_days(request.horizon)

    # Проверяем наличие модели
    if horizon_days not in app_state["models"]:
        raise HTTPException(
            status_code=503,
            detail=f"Model for {request.horizon} not loaded"
        )

    model = app_state["models"][horizon_days]

    # Получаем фичи
    features = get_latest_features(app_state["data"], app_state["feature_cols"])
    if features is None:
        raise HTTPException(
            status_code=503,
            detail="No valid feature data available"
        )

    # Предсказание
    try:
        probs = model.predict_proba(features)
        direction = max(probs, key=probs.get)

        # Уверенность
        confidence = ConfidenceEstimator.estimate_with_entropy(probs)

        # Диапазон
        range_est = app_state["range_estimator"]
        if range_est:
            expected_range = range_est.estimate_range(direction)
        else:
            expected_range = (-1.0, 1.0)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # Текущий курс
    current_rate = None
    if app_state["data"] is not None and "usd_uzs" in app_state["data"].columns:
        current_rate = float(app_state["data"]["usd_uzs"].iloc[-1])

    # Формируем ответ
    response = PredictResponse(
        date=str(date.today()),
        horizon=request.horizon,
        current_rate=current_rate,
        prediction=PredictionSchema(
            direction=DirectionEnum(direction),
            probabilities=ProbabilitiesSchema(**probs),
            expected_range_pct=list(expected_range),
            confidence=ConfidenceEnum(confidence),
        ),
        model_info=ModelInfoSchema(
            version=VERSION,
            last_trained=app_state["last_data_update"],
        ),
        features=features.iloc[0].to_dict() if request.include_features else None,
    )

    return response


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictRequest):
    """
    Получить прогнозы для нескольких горизонтов одновременно.
    """
    predictions = {}

    for horizon in request.horizons:
        horizon_days = horizon_to_days(horizon)

        if horizon_days not in app_state["models"]:
            continue

        model = app_state["models"][horizon_days]
        features = get_latest_features(app_state["data"], app_state["feature_cols"])

        if features is None:
            continue

        try:
            probs = model.predict_proba(features)
            direction = max(probs, key=probs.get)
            confidence = ConfidenceEstimator.estimate_with_entropy(probs)

            range_est = app_state["range_estimator"]
            expected_range = range_est.estimate_range(direction) if range_est else (-1.0, 1.0)

            predictions[horizon.value] = PredictionSchema(
                direction=DirectionEnum(direction),
                probabilities=ProbabilitiesSchema(**probs),
                expected_range_pct=list(expected_range),
                confidence=ConfidenceEnum(confidence),
            )
        except Exception as e:
            logger.error(f"Prediction error for {horizon}: {e}")

    return BatchPredictResponse(
        date=str(date.today()),
        predictions=predictions,
        model_info=ModelInfoSchema(
            version=VERSION,
            last_trained=app_state["last_data_update"],
        ),
        disclaimer="Это вероятностная оценка, не финансовый совет.",
    )


@app.get(
    "/features/importance/{horizon}",
    response_model=FeatureImportanceResponse,
    tags=["Model Info"]
)
async def get_feature_importance(horizon: HorizonEnum):
    """Получить важность фичей для модели."""
    horizon_days = horizon_to_days(horizon)

    if horizon_days not in app_state["models"]:
        raise HTTPException(
            status_code=404,
            detail=f"Model for {horizon} not found"
        )

    model = app_state["models"][horizon_days]

    if model.feature_importance_ is None:
        raise HTTPException(
            status_code=404,
            detail="Feature importance not available"
        )

    importance = model.get_feature_importance()
    features = [
        {"feature": row["feature"], "importance": float(row["importance"])}
        for _, row in importance.head(20).iterrows()
    ]

    return FeatureImportanceResponse(
        horizon=horizon.value,
        features=features,
    )


@app.get("/rate/current", tags=["Data"])
async def get_current_rate():
    """Получить текущий курс USD/UZS."""
    if app_state["data"] is None or "usd_uzs" not in app_state["data"].columns:
        raise HTTPException(status_code=503, detail="Rate data not available")

    rate = float(app_state["data"]["usd_uzs"].iloc[-1])
    rate_date = str(app_state["data"].index[-1].date())

    return {
        "rate": rate,
        "date": rate_date,
        "currency_pair": "USD/UZS",
    }


@app.get("/rate/history", tags=["Data"])
async def get_rate_history(
    days: int = Query(default=30, ge=1, le=365, description="Количество дней")
):
    """Получить историю курса."""
    if app_state["data"] is None or "usd_uzs" not in app_state["data"].columns:
        raise HTTPException(status_code=503, detail="Rate data not available")

    df = app_state["data"]["usd_uzs"].tail(days)

    history = [
        {"date": str(idx.date()), "rate": float(val)}
        for idx, val in df.items()
    ]

    return {
        "currency_pair": "USD/UZS",
        "days": len(history),
        "history": history,
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
