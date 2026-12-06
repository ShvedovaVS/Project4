"""Tests for src.preprocessing."""

import pytest

from src.preprocessing import clean_text, validate_text


class TestCleanText:
    @pytest.mark.parametrize("text", ["", None, 123, []])
    def test_returns_empty_for_invalid_input(self, text):
        assert clean_text(text) == ""

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Hello\u200bWorld\u200c\u200d\ufeff\u2060", "HelloWorld"),
            ("Ｈｅｌｌｏ", "Hello"),
            ("Hello    world\t\ttest\nline", "Hello world test line"),
            ("   Hello world   ", "Hello world"),
            ("Привет, мир!", "Привет, мир!"),
        ],
    )
    def test_cleans_text_correctly(self, text, expected):
        assert clean_text(text) == expected

    def test_removes_urls(self):
        text = "Check http://example.com and https://test.org"
        result = clean_text(text)
        assert "http://" not in result
        assert "https://" not in result


class TestValidateText:
    @pytest.mark.parametrize(
        "text, kwargs, expected",
        [
            ("", {}, None),
            ("   \t\n", {}, None),
            ("Hello", {}, None),
            ("Hello world", {"min_words": 3}, None),
            ("Hello world", {}, "Hello world"),
            ("  Hello    world  ", {}, "Hello world"),
            ("Hello", {"min_words": 1}, "Hello"),
            ("Hello world test", {"min_words": 3}, "Hello world test"),
            ("Check http://example.com out", {}, "Check out"),
        ],
    )
    def test_validate_text_behavior(self, text, kwargs, expected):
        assert validate_text(text, **kwargs) == expected
