"""Tests for src.api (FastAPI endpoints)."""

from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def api_app() -> FastAPI:
    """Создает экземпляр FastAPI приложения с пустым словарем моделей."""
    import src.api

    src.api.models = {}
    return src.api.app


@pytest.fixture
def client(api_app: FastAPI) -> Generator[TestClient, None, None]:
    """Модели загружаются lifespan (если есть файлы)."""
    with TestClient(api_app) as c:
        yield c


@pytest.fixture
def client_with_models(
    api_app: FastAPI, fake_models: dict[str, MagicMock]
) -> Generator[TestClient, None, None]:
    """Модели подменяются после входа в TestClient."""
    import src.api

    with TestClient(api_app) as c:
        src.api.models = fake_models
        yield c


class TestHealth:
    """Тесты эндпоинта /health."""

    def test_health(self, client: TestClient) -> None:
        """Проверка работоспособности сервиса."""
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestHome:
    """Тесты главной страницы API."""

    def test_home(self, client: TestClient) -> None:
        """Проверка ответа главной страницы."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json() == {"message": "Sentiment API"}


class TestPredict:
    """Тесты эндпоинта /predict."""

    @pytest.mark.parametrize(
        "text, expected_in_detail",
        [
            ("", "пустым"),
            ("   ", "пустым"),
            ("Hi", "короткий"),
        ],
    )
    def test_invalid_text_400(
        self, client_with_models: TestClient, text: str, expected_in_detail: str
    ) -> None:
        """Проверка ошибки 400 при невалидном тексте."""
        resp = client_with_models.post("/predict", json={"text": text})
        assert resp.status_code == 400
        assert expected_in_detail in resp.json()["detail"]

    def test_no_models_503(self, client: TestClient) -> None:
        """Проверка ошибки 503 при отсутствии загруженных моделей."""
        import src.api

        src.api.models = {}  # принудительно очищаем словарь после запуска lifespan
        resp = client.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 503
        assert "не загружены" in resp.json()["detail"]

    def test_valid_text_200(self, client_with_models: TestClient) -> None:
        """Проверка успешного анализа тональности валидного текста."""
        resp = client_with_models.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["text"] == "Hello world"
        assert data["sentiment"] == "positive"
        assert data["confidence"] == 0.6

    def test_internal_error_500(self, client_with_models: TestClient) -> None:
        """Проверка ошибки 500 при внутреннем сбое модели."""
        import src.api

        with patch.object(
            src.api, "ensemble_predict", side_effect=RuntimeError("boom")
        ):
            resp = client_with_models.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 500
        assert "ошибка" in resp.json()["detail"].lower()

    def test_single_model_uses_predict(
        self, client: TestClient, fake_model: MagicMock
    ) -> None:
        """Проверка работы с одной моделью (вызов predict вместо ensemble_predict)."""
        import src.api

        src.api.models = {"LogisticRegression": fake_model}
        resp = client.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 200
        assert resp.json()["sentiment"] == "positive"
        assert resp.json()["confidence"] == 0.7
