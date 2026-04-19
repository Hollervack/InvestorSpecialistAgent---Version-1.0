"""
Tests unitarios para src/features/indicators.py
"""
import pytest
import pandas as pd
import numpy as np

from src.features.indicators import (
    calculate_rsi,
    calculate_bollinger_bands,
    calculate_all_indicators,
)


def _make_df(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Crea un DataFrame OHLCV con DatetimeIndex para los tests."""
    rng   = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    index = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open":   close * rng.uniform(0.98, 1.00, n),
            "High":   close * rng.uniform(1.00, 1.02, n),
            "Low":    close * rng.uniform(0.97, 0.99, n),
            "Close":  close,
            "Volume": rng.integers(1_000, 10_000, n),
        },
        index=index,
    )


# ── RSI ────────────────────────────────────────────────────────────────────────

class TestCalculateRSI:
    def test_rsi_column_created(self):
        df = _make_df()
        result = calculate_rsi(df.copy(), period=14)
        assert "RSI" in result.columns

    def test_rsi_values_in_range(self):
        df = _make_df(100)
        result = calculate_rsi(df.copy(), period=14)
        valid = result["RSI"].dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_first_rows_are_nan(self):
        # diff() convierte NaN en 0 en la comparación where(), por lo que el
        # rolling de periodo 14 produce el primer valor válido en el índice 13.
        # Los primeros 13 valores (índices 0-12) son siempre NaN.
        df = _make_df(50)
        result = calculate_rsi(df.copy(), period=14)
        assert result["RSI"].iloc[:13].isna().all()

    def test_rsi_raises_without_close_column(self):
        df = pd.DataFrame({"Open": [1, 2, 3]})
        with pytest.raises(ValueError, match="Close"):
            calculate_rsi(df, period=14)

    def test_rsi_raises_when_too_few_rows(self):
        df = _make_df(10)
        with pytest.raises(ValueError, match="14"):
            calculate_rsi(df, period=14)


# ── Bollinger Bands ────────────────────────────────────────────────────────────

class TestCalculateBollingerBands:
    def test_columns_created(self):
        df = _make_df()
        result = calculate_bollinger_bands(df.copy(), period=20)
        for col in ("MA20", "BB_upper", "BB_lower"):
            assert col in result.columns

    def test_upper_always_above_lower(self):
        df = _make_df(100)
        result = calculate_bollinger_bands(df.copy(), period=20)
        valid = result.dropna()
        assert (valid["BB_upper"] >= valid["BB_lower"]).all()

    def test_ma20_between_bands(self):
        df = _make_df(100)
        result = calculate_bollinger_bands(df.copy(), period=20)
        valid = result.dropna()
        assert (valid["MA20"] <= valid["BB_upper"]).all()
        assert (valid["MA20"] >= valid["BB_lower"]).all()

    def test_raises_without_close_column(self):
        df = pd.DataFrame({"Volume": [1, 2, 3]})
        with pytest.raises(ValueError, match="Close"):
            calculate_bollinger_bands(df, period=20)

    def test_raises_when_too_few_rows(self):
        df = _make_df(5)
        with pytest.raises(ValueError, match="20"):
            calculate_bollinger_bands(df, period=20)


# ── calculate_all_indicators ───────────────────────────────────────────────────

class TestCalculateAllIndicators:
    def test_all_columns_present(self):
        df = _make_df(100)
        result = calculate_all_indicators(df.copy())
        for col in ("RSI", "MA20", "BB_upper", "BB_lower"):
            assert col in result.columns

    def test_no_nan_rows_in_result(self):
        df = _make_df(100)
        result = calculate_all_indicators(df.copy())
        assert not result.isnull().any().any()

    def test_raises_on_empty_dataframe(self):
        with pytest.raises(ValueError, match="vacío"):
            calculate_all_indicators(pd.DataFrame())

    def test_raises_on_none(self):
        with pytest.raises(ValueError):
            calculate_all_indicators(None)

    def test_result_shorter_than_input(self):
        df = _make_df(100)
        result = calculate_all_indicators(df.copy())
        assert len(result) < len(df)
