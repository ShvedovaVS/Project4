"""Tests for src.schemas (Pydantic models)."""
import pytest
from pydantic import ValidationError

from src.schemas import PredictionResponse, ReviewRequest


class TestReviewRequest:
    def test_valid(self):
        req = ReviewRequest(text="Hello world")
        assert req.text == "Hello world"

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            ReviewRequest()

    def test_empty_text_allowed(self):
        req = ReviewRequest(text="")
        assert req.text == ""


class TestPredictionResponse:
    def test_valid(self):
        resp = PredictionResponse(
            text="Hello", sentiment="positive", confidence=0.85
        )
        assert resp.text == "Hello"
        assert resp.sentiment == "positive"
        assert resp.confidence == 0.85

    def test_missing_fields_raises(self):
        with pytest.raises(ValidationError):
            PredictionResponse(text="Hello")

        with pytest.raises(ValidationError):
            PredictionResponse(text="Hello", sentiment="positive")
