"""
Тесты для API.
"""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.main import app


@pytest.fixture
def client():
    """Тестовый клиент."""
    return TestClient(app)


class TestHealthEndpoint:
    """Тесты для /health."""

    def test_health_check(self, client):
        """Проверка health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "models_loaded" in data


class TestRootEndpoint:
    """Тесты для /."""

    def test_root(self, client):
        """Проверка корневого endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data


class TestPredictEndpoint:
    """Тесты для /predict."""

    def test_predict_default_horizon(self, client):
        """Тест предсказания с дефолтным горизонтом."""
        response = client.post("/predict", json={})
        # Может вернуть 503 если модель не загружена
        assert response.status_code in [200, 503]

    def test_predict_7d_horizon(self, client):
        """Тест предсказания на 7 дней."""
        response = client.post("/predict", json={"horizon": "7d"})
        assert response.status_code in [200, 503]

    def test_predict_with_features(self, client):
        """Тест предсказания с включением фичей."""
        response = client.post("/predict", json={
            "horizon": "7d",
            "include_features": True
        })
        assert response.status_code in [200, 503]

    def test_predict_invalid_horizon(self, client):
        """Тест с невалидным горизонтом."""
        response = client.post("/predict", json={"horizon": "invalid"})
        assert response.status_code == 422  # Validation error


class TestBatchPredictEndpoint:
    """Тесты для /predict/batch."""

    def test_batch_predict(self, client):
        """Тест батч-предсказания."""
        response = client.post("/predict/batch", json={
            "horizons": ["1d", "7d", "30d"]
        })
        assert response.status_code in [200, 503]


class TestRateEndpoints:
    """Тесты для endpoints курса."""

    def test_current_rate(self, client):
        """Тест текущего курса."""
        response = client.get("/rate/current")
        assert response.status_code in [200, 503]

    def test_rate_history(self, client):
        """Тест истории курса."""
        response = client.get("/rate/history?days=30")
        assert response.status_code in [200, 503]

    def test_rate_history_invalid_days(self, client):
        """Тест с невалидным количеством дней."""
        response = client.get("/rate/history?days=0")
        assert response.status_code == 422


class TestFeatureImportance:
    """Тесты для feature importance."""

    def test_feature_importance_7d(self, client):
        """Тест важности фичей для 7d."""
        response = client.get("/features/importance/7d")
        assert response.status_code in [200, 404, 503]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
