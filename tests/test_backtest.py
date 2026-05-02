"""
Tests unitarios para src/backtesting/backtest.py
Se mockean Yahoo Finance y la base de datos.
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from src.backtesting.backtest import _apply_signal_rules, run_backtest


# ── _apply_signal_rules ────────────────────────────────────────────────────────

class TestApplySignalRules:
    def test_compra_when_price_at_lower_band(self):
        signal, _ = _apply_signal_rules(
            current_price=138.0, rsi=50, bb_upper=160.0, bb_lower=140.0
        )
        assert signal == "COMPRA"

    def test_vende_when_price_at_upper_band(self):
        signal, _ = _apply_signal_rules(
            current_price=162.0, rsi=50, bb_upper=160.0, bb_lower=140.0
        )
        assert signal == "VENDE"

    def test_compra_when_rsi_oversold(self):
        signal, _ = _apply_signal_rules(
            current_price=150.0, rsi=25.0, bb_upper=160.0, bb_lower=140.0,
            rsi_oversold=30.0
        )
        assert signal == "COMPRA"

    def test_vende_when_rsi_overbought(self):
        signal, _ = _apply_signal_rules(
            current_price=150.0, rsi=80.0, bb_upper=160.0, bb_lower=140.0,
            rsi_overbought=70.0
        )
        assert signal == "VENDE"

    def test_espera_when_no_trigger(self):
        signal, _ = _apply_signal_rules(
            current_price=150.0, rsi=50.0, bb_upper=160.0, bb_lower=140.0,
        )
        assert signal == "ESPERA"

    def test_bollinger_blocked_by_rsi_overbought(self):
        # Precio en banda inferior PERO RSI sobrecomprado → la guarda RSI impide la compra
        signal, _ = _apply_signal_rules(
            current_price=138.0, rsi=75.0, bb_upper=160.0, bb_lower=140.0,
            rsi_overbought=70.0
        )
        assert signal != "COMPRA"

    def test_bollinger_buys_when_rsi_not_overbought(self):
        # Precio en banda inferior y RSI normal → COMPRA
        signal, _ = _apply_signal_rules(
            current_price=138.0, rsi=55.0, bb_upper=160.0, bb_lower=140.0,
            rsi_overbought=70.0
        )
        assert signal == "COMPRA"


# ── run_backtest ───────────────────────────────────────────────────────────────

def _make_raw_df(n: int = 50, seed: int = 0) -> pd.DataFrame:
    """DataFrame OHLCV sintético para mockear la descarga de Yahoo Finance."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open":   close * 0.99,
        "High":   close * 1.01,
        "Low":    close * 0.98,
        "Close":  close,
        "Volume": rng.integers(100_000, 500_000, n),
    }, index=idx)


def _make_processed_df(n: int = 150, seed: int = 0) -> pd.DataFrame:
    """DataFrame ya procesado con indicadores, para mockear calculate_all_indicators.
    Evita dependencias de red (yfinance, sentiment, earnings) en los tests de backtest."""
    rng   = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    idx   = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "Open":     close * 0.99,
        "High":     close * 1.01,
        "Low":      close * 0.98,
        "Close":    close,
        "Volume":   rng.integers(100_000, 500_000, n),
        "RSI":      rng.uniform(25, 75, n),
        "BB_upper": close + 5,
        "BB_lower": close - 5,
        "MA20":     close,
    }, index=idx)


class TestRunBacktest:
    """
    El patch de _load_ensemble_models (side_effect=FileNotFoundError) fuerza
    run_backtest al modo RSI+Bollinger (use_ensemble=False), evitando la carga
    de modelos reales que causa segfault cuando los ficheros son stale.
    """

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.save_signal")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_returns_dict_with_expected_keys(self, mock_ticker, mock_save, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df()
        mock_calc.return_value = _make_processed_df()

        result = run_backtest(
            ticker="AAPL",
            start_date="2022-01-01",
            end_date="2022-12-31",
            save_to_db=False,
        )

        for key in ("ticker", "total_signals", "signals_breakdown",
                    "hit_rate_pct", "avg_return_pct", "total_return_pct"):
            assert key in result, f"Clave faltante: {key}"

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.save_signal")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_signals_breakdown_sums_to_total(self, mock_ticker, mock_save, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df()
        mock_calc.return_value = _make_processed_df()

        result = run_backtest("AAPL", save_to_db=False)
        bd = result["signals_breakdown"]
        assert bd["COMPRA"] + bd["VENDE"] + bd["ESPERA"] == result["total_signals"]

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.save_signal")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_hit_rate_between_0_and_100(self, mock_ticker, mock_save, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df()
        mock_calc.return_value = _make_processed_df()

        result = run_backtest("AAPL", save_to_db=False)
        assert 0.0 <= result["hit_rate_pct"] <= 100.0

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.save_signal")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_saves_to_db_when_enabled(self, mock_ticker, mock_save, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df()
        mock_calc.return_value = _make_processed_df()

        run_backtest("AAPL", save_to_db=True)
        assert mock_save.called

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.save_signal")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_no_db_calls_when_disabled(self, mock_ticker, mock_save, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df()
        mock_calc.return_value = _make_processed_df()

        run_backtest("AAPL", save_to_db=False)
        mock_save.assert_not_called()

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_raises_on_empty_data(self, mock_ticker, _):
        mock_ticker.return_value.history.return_value = pd.DataFrame()

        with pytest.raises(ValueError, match="No hay datos"):
            run_backtest("FAKE", save_to_db=False)

    @patch("src.backtesting.backtest._load_ensemble_models", side_effect=FileNotFoundError)
    @patch("src.backtesting.backtest.calculate_all_indicators")
    @patch("src.backtesting.backtest.yf.Ticker")
    def test_raises_when_too_few_rows(self, mock_ticker, mock_calc, _):
        mock_ticker.return_value.history.return_value = _make_raw_df(10)
        mock_calc.return_value = _make_processed_df(10)

        with pytest.raises(ValueError):
            run_backtest("AAPL", save_to_db=False)
