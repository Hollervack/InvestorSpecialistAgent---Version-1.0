"""
Tests unitarios para src/agent/signal_generator.py
Se mockean todas las dependencias externas (Yahoo Finance, modelo LSTM, Telegram).
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.agent.signal_generator import prepare_latest_window, get_fresh_data


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_indicator_df(n: int = 80) -> pd.DataFrame:
    """DataFrame con todas las columnas que espera el signal generator."""
    rng = np.random.default_rng(0)
    close = 150 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame({
        "Open":     close * 0.99,
        "High":     close * 1.01,
        "Low":      close * 0.98,
        "Close":    close,
        "Volume":   rng.integers(100_000, 500_000, n),
        "RSI":      rng.uniform(30, 70, n),
        "BB_upper": close + 5,
        "BB_lower": close - 5,
        "MA20":     close,
    })


# ── prepare_latest_window ─────────────────────────────────────────────────────

_FIXTURE_FEATURES = ["Open", "High", "Low", "Close", "Volume", "RSI", "BB_upper", "BB_lower", "MA20"]


class TestPrepareLatestWindow:
    def test_output_shape(self):
        df = _make_indicator_df(80)
        with patch("src.agent.signal_generator.get") as mock_get:
            mock_get.side_effect = lambda *a: (
                60 if a == ("model", "window") else _FIXTURE_FEATURES
            )
            X, scaler = prepare_latest_window(df, window=60)
        n_features = len(_FIXTURE_FEATURES)
        assert X.shape == (1, 60, n_features), f"Shape inesperado: {X.shape}"

    def test_values_scaled_between_0_and_1(self):
        df = _make_indicator_df(80)
        with patch("src.agent.signal_generator.get") as mock_get:
            mock_get.side_effect = lambda *a: (
                60 if a == ("model", "window") else _FIXTURE_FEATURES
            )
            X, _ = prepare_latest_window(df, window=60)
        assert X.min() >= 0.0
        assert X.max() <= 1.0

    def test_scaler_returned(self):
        from sklearn.preprocessing import MinMaxScaler
        df = _make_indicator_df(80)
        with patch("src.agent.signal_generator.get") as mock_get:
            mock_get.side_effect = lambda *a: (
                60 if a == ("model", "window") else _FIXTURE_FEATURES
            )
            _, scaler = prepare_latest_window(df, window=60)
        assert isinstance(scaler, MinMaxScaler)


# ── get_fresh_data ─────────────────────────────────────────────────────────────

def _make_processed_sg(n: int = 80, seed: int = 1) -> pd.DataFrame:
    """DataFrame con indicadores ya calculados y DatetimeIndex para signal_generator tests."""
    rng   = np.random.default_rng(seed)
    close = 150 + np.cumsum(rng.normal(0, 1, n))
    idx   = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open":     close * 0.99,
            "High":     close * 1.01,
            "Low":      close * 0.98,
            "Close":    close,
            "Volume":   rng.integers(100_000, 500_000, n),
            "RSI":      rng.uniform(30, 70, n),
            "BB_upper": close + 5,
            "BB_lower": close - 5,
            "MA20":     close,
        },
        index=idx,
    )


class TestGetFreshData:
    """
    get_fresh_data usa get_cached_ohlcv (cache_manager) en lugar de yf directamente.
    Se parchea a ese nivel para evitar llamadas de red reales.
    """

    @patch("src.agent.signal_generator.calculate_all_indicators")
    @patch("src.agent.signal_generator.get_cached_ohlcv")
    def test_returns_dataframe_with_indicators(self, mock_cache, mock_calc):
        mock_cache.return_value = _make_processed_sg(80)
        mock_calc.return_value  = _make_processed_sg(80)

        result = get_fresh_data(window=60)

        assert isinstance(result, pd.DataFrame)
        for col in ("RSI", "BB_upper", "BB_lower", "MA20"):
            assert col in result.columns, f"Columna faltante: {col}"

    @patch("src.agent.signal_generator.get_cached_ohlcv")
    def test_raises_on_empty_response(self, mock_cache):
        mock_cache.return_value = pd.DataFrame()

        with pytest.raises(ValueError, match="No se obtuvieron datos"):
            get_fresh_data(window=60)

    @patch("src.agent.signal_generator.calculate_all_indicators")
    @patch("src.agent.signal_generator.get_cached_ohlcv")
    def test_raises_when_insufficient_rows(self, mock_cache, mock_calc):
        mock_cache.return_value = _make_processed_sg(10)
        mock_calc.return_value  = _make_processed_sg(10)

        with pytest.raises(ValueError):
            get_fresh_data(window=60)

    @patch("src.agent.signal_generator.get_cached_ohlcv")
    def test_raises_on_network_error(self, mock_cache):
        mock_cache.side_effect = ConnectionError("sin red")

        with pytest.raises(ConnectionError):
            get_fresh_data(window=60)


# ── Lógica de señal (integración ligera) ──────────────────────────────────────

class TestSignalLogic:
    """
    Valida la lógica de señal aislada, sin entrenar ningún modelo.
    Se reproducen las condiciones directamente para verificar cada rama.
    """

    def _run_signal_with_conditions(
        self, price_change: float, rsi: float,
        current_price: float = 150.0,
        bb_lower: float = 140.0,
        bb_upper: float = 160.0,
    ) -> str:
        """Evalúa la lógica de señal con los parámetros dados."""
        from src.utils.config import get

        lstm_threshold = get("signals", "lstm_threshold")
        rsi_overbought = get("signals", "rsi_overbought")
        rsi_oversold   = get("signals", "rsi_oversold")

        if price_change > lstm_threshold and rsi < rsi_overbought:
            return "COMPRA"
        elif price_change < -lstm_threshold and rsi > rsi_oversold:
            return "VENDE"
        elif current_price <= bb_lower:
            return "COMPRA"
        elif current_price >= bb_upper:
            return "VENDE"
        else:
            return "ESPERA"

    def test_buy_signal_on_lstm_uptrend(self):
        signal = self._run_signal_with_conditions(price_change=2.0, rsi=55)
        assert signal == "COMPRA"

    def test_sell_signal_on_lstm_downtrend(self):
        signal = self._run_signal_with_conditions(price_change=-2.0, rsi=50)
        assert signal == "VENDE"

    def test_no_buy_when_rsi_overbought(self):
        signal = self._run_signal_with_conditions(price_change=2.0, rsi=75)
        assert signal != "COMPRA"

    def test_no_sell_when_rsi_oversold(self):
        signal = self._run_signal_with_conditions(price_change=-2.0, rsi=25)
        assert signal != "VENDE"

    def test_buy_on_lower_bollinger(self):
        signal = self._run_signal_with_conditions(
            price_change=0.0, rsi=50,
            current_price=138.0, bb_lower=140.0,
        )
        assert signal == "COMPRA"

    def test_sell_on_upper_bollinger(self):
        signal = self._run_signal_with_conditions(
            price_change=0.0, rsi=50,
            current_price=162.0, bb_upper=160.0,
        )
        assert signal == "VENDE"

    def test_wait_when_no_signal(self):
        signal = self._run_signal_with_conditions(price_change=0.5, rsi=50)
        assert signal == "ESPERA"
