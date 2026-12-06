"""Tests for src.api (FastAPI endpoints)."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_app():
    import src.api

    src.api.models = {}
    return src.api.app


@pytest.fixture
def client(api_app):
    """
    Модели загружаются lifespan (если есть файлы).
    """
    with TestClient(api_app) as c:
        yield c


@pytest.fixture
def client_with_models(api_app, fake_models):
    """
    Модели подменяются после входа в TestClient.
    """
    import src.api

    with TestClient(api_app) as c:
        src.api.models = fake_models
        yield c


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestHome:
    def test_home(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json() == {"message": "Sentiment API"}


class TestPredict:
    def test_empty_text_400(self, client_with_models):
        resp = client_with_models.post("/predict", json={"text": ""})
        assert resp.status_code == 400
        assert "пустым" in resp.json()["detail"]

    def test_whitespace_only_400(self, client_with_models):
        resp = client_with_models.post("/predict", json={"text": "   "})
        assert resp.status_code == 400

    def test_too_short_400(self, client_with_models):
        resp = client_with_models.post("/predict", json={"text": "Hi"})
        assert resp.status_code == 400
        assert "короткий" in resp.json()["detail"]

    def test_no_models_503(self, client):
        import src.api

        src.api.models = {}  # принудительно очищаем словарь после запуска lifespan
        resp = client.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 503
        assert "не загружены" in resp.json()["detail"]

    def test_valid_text_200(self, client_with_models):
        resp = client_with_models.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["text"] == "Hello world"
        assert data["sentiment"] == "positive"
        assert data["confidence"] == 0.6

    def test_internal_error_500(self, client_with_models):
        import src.api

        with patch.object(
            src.api, "ensemble_predict", side_effect=RuntimeError("boom")
        ):
            resp = client_with_models.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 500
        assert "ошибка" in resp.json()["detail"].lower()

    def test_single_model_uses_predict(self, client, fake_model):
        import src.api

        src.api.models = {"LogisticRegression": fake_model}
        resp = client.post("/predict", json={"text": "Hello world"})
        assert resp.status_code == 200
        assert resp.json()["sentiment"] == "positive"
        assert resp.json()["confidence"] == 0.7
