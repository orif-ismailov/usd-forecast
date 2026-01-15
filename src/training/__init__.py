"""
Модуль обучения.
"""
from .trainer import (
    ModelTrainer,
    time_based_split,
    walk_forward_validation,
)

__all__ = [
    "ModelTrainer",
    "time_based_split",
    "walk_forward_validation",
]
