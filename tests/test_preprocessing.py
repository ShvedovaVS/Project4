"""Tests for src.preprocessing."""
import pytest

from src.preprocessing import clean_text, validate_text


class TestCleanText:
    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none(self):
        assert clean_text(None) == ""

    def test_not_string(self):
        assert clean_text(123) == ""
        assert clean_text([]) == ""

    def test_removes_urls(self):
        text = "Check http://example.com and https://test.org"
        result = clean_text(text)
        assert "http://" not in result
        assert "https://" not in result

    def test_removes_zero_width_chars(self):
        text = "Hello\u200bWorld\u200c\u200d\ufeff\u2060"
        assert clean_text(text) == "HelloWorld"

    def test_normalizes_unicode(self):
        assert clean_text("Ｈｅｌｌｏ") == "Hello"

    def test_removes_whitespace(self):
        assert clean_text("Hello    world\t\ttest\n\nline") == "Hello world test line"

    def test_strips_edges(self):
        assert clean_text("   Hello world   ") == "Hello world"

    def test_preserves_normal_text(self):
        assert clean_text("Привет, мир!") == "Привет, мир!"


class TestValidateText:
    def test_empty_string(self):
        assert validate_text("") is None

    def test_whitespace_only(self):
        assert validate_text("   \t\n  ") is None

    def test_too_short_default(self):
        assert validate_text("Hello") is None

    def test_valid_two_words(self):
        assert validate_text("Hello world") == "Hello world"

    def test_strips_before_validation(self):
        assert validate_text("  Hello    world  ") == "Hello world"

    def test_custom_min_words_one(self):
        assert validate_text("Hello", min_words=1) == "Hello"

    def test_custom_min_words_three_too_short(self):
        assert validate_text("Hello world", min_words=3) is None

    def test_custom_min_words_three_ok(self):
        assert validate_text("Hello world test", min_words=3) == "Hello world test"

    def test_url_removed_before_word_count(self):
        assert validate_text("Check http://example.com out") == "Check out"
