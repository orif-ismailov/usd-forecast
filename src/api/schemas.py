"""
Pydantic схемы для API.
"""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Literal
from datetime import date, datetime
from enum import Enum


class HorizonEnum(str, Enum):
    """Горизонты прогноза."""
    one_day = "1d"
    seven_days = "7d"
    thirty_days = "30d"


class DirectionEnum(str, Enum):
    """Направления движения курса."""
    up = "up"
    down = "down"
    flat = "flat"


class ConfidenceEnum(str, Enum):
    """Уровни уверенности."""
    low = "low"
    medium = "medium"
    high = "high"


# Request schemas

class PredictRequest(BaseModel):
    """Запрос на прогноз."""
    horizon: HorizonEnum = Field(
        default=HorizonEnum.seven_days,
        description="Горизонт прогноза: 1d, 7d, или 30d"
    )
    include_features: bool = Field(
        default=False,
        description="Включить значения фичей в ответ"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "horizon": "7d",
                    "include_features": False
                }
            ]
        }
    }


class BatchPredictRequest(BaseModel):
    """Запрос на батч-прогноз."""
    horizons: List[HorizonEnum] = Field(
        default=[HorizonEnum.one_day, HorizonEnum.seven_days, HorizonEnum.thirty_days],
        description="Список горизонтов для прогноза"
    )


# Response schemas

class ProbabilitiesSchema(BaseModel):
    """Вероятности для каждого направления."""
    up: float = Field(..., ge=0, le=1, description="Вероятность роста")
    flat: float = Field(..., ge=0, le=1, description="Вероятность флэта")
    down: float = Field(..., ge=0, le=1, description="Вероятность падения")


class PredictionSchema(BaseModel):
    """Результат предсказания."""
    direction: DirectionEnum = Field(..., description="Предсказанное направление")
    probabilities: ProbabilitiesSchema
    expected_range_pct: List[float] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Ожидаемый диапазон изменения в процентах [min, max]"
    )
    confidence: ConfidenceEnum = Field(..., description="Уровень уверенности")


class ModelInfoSchema(BaseModel):
    """Информация о модели."""
    version: str = Field(..., description="Версия модели")
    last_trained: Optional[str] = Field(None, description="Дата последнего обучения")
    train_accuracy: Optional[float] = Field(None, description="Accuracy на train")
    test_accuracy: Optional[float] = Field(None, description="Accuracy на test")


class PredictResponse(BaseModel):
    """Ответ на запрос прогноза."""
    date: str = Field(..., description="Дата прогноза")
    horizon: HorizonEnum = Field(..., description="Горизонт прогноза")
    current_rate: Optional[float] = Field(None, description="Текущий курс USD/UZS")
    prediction: PredictionSchema
    model_info: ModelInfoSchema
    disclaimer: str = Field(
        default="Это вероятностная оценка, не финансовый совет. Используйте на свой риск.",
        description="Отказ от ответственности"
    )
    features: Optional[Dict[str, float]] = Field(
        None,
        description="Значения фичей (если запрошено)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "date": "2025-01-15",
                    "horizon": "7d",
                    "current_rate": 12750.50,
                    "prediction": {
                        "direction": "up",
                        "probabilities": {
                            "up": 0.58,
                            "flat": 0.27,
                            "down": 0.15
                        },
                        "expected_range_pct": [-0.5, 1.8],
                        "confidence": "medium"
                    },
                    "model_info": {
                        "version": "1.0.0",
                        "last_trained": "2025-01-01",
                        "train_accuracy": 0.61,
                        "test_accuracy": 0.58
                    },
                    "disclaimer": "Это вероятностная оценка, не финансовый совет."
                }
            ]
        }
    }


class BatchPredictResponse(BaseModel):
    """Ответ на батч-прогноз."""
    date: str
    predictions: Dict[str, PredictionSchema]
    model_info: ModelInfoSchema
    disclaimer: str


class HealthResponse(BaseModel):
    """Ответ на health check."""
    status: Literal["healthy", "unhealthy"]
    version: str
    models_loaded: Dict[str, bool]
    last_data_update: Optional[str] = None
    uptime_seconds: Optional[float] = None


class ErrorResponse(BaseModel):
    """Ответ с ошибкой."""
    error: str
    detail: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class DataStatusResponse(BaseModel):
    """Статус данных."""
    last_update: Optional[str]
    data_range: Optional[Dict[str, str]]
    total_records: int
    missing_values: Dict[str, int]


class FeatureImportanceItem(BaseModel):
    """Элемент важности фичи."""
    feature: str
    importance: float


class FeatureImportanceResponse(BaseModel):
    """Важность фичей."""
    horizon: str
    features: List[FeatureImportanceItem]


if __name__ == "__main__":
    # Тест схем
    response = PredictResponse(
        date="2025-01-15",
        horizon=HorizonEnum.seven_days,
        current_rate=12750.50,
        prediction=PredictionSchema(
            direction=DirectionEnum.up,
            probabilities=ProbabilitiesSchema(up=0.58, flat=0.27, down=0.15),
            expected_range_pct=[-0.5, 1.8],
            confidence=ConfidenceEnum.medium
        ),
        model_info=ModelInfoSchema(
            version="1.0.0",
            last_trained="2025-01-01",
            train_accuracy=0.61
        )
    )

    print(response.model_dump_json(indent=2))
