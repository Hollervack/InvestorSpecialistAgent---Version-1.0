"""
Tests para src/execution/alpaca_executor.py

Cubre:
  - _sold_today como dict por ticker (fix G3)
  - _consume_sell_budget: independencia entre tickers
  - Comportamiento de reset diario
"""
import os
import pytest
from datetime import date, timedelta
from unittest.mock import patch, MagicMock


@pytest.fixture()
def executor():
    """AlpacaExecutor con TradingClient mockeado — sin credenciales reales.

    TradingClient se importa dentro de __init__ (lazy), así que se parchea
    en su módulo de origen: alpaca.trading.client.TradingClient.
    """
    with patch("alpaca.trading.client.TradingClient"), \
         patch.dict(os.environ, {
             "ALPACA_API_KEY":    "test-key",
             "ALPACA_SECRET_KEY": "test-secret",
         }):
        from src.execution.alpaca_executor import AlpacaExecutor
        yield AlpacaExecutor(paper=True)


# ── Estructura interna ────────────────────────────────────────────────────────

class TestSoldTodayStructure:
    def test_sold_today_is_dict(self, executor):
        assert isinstance(executor._sold_today, dict)

    def test_sold_today_starts_empty(self, executor):
        assert executor._sold_today == {}

    def test_daily_reset_date_starts_none(self, executor):
        assert executor._daily_reset_date is None


# ── Independencia entre tickers ───────────────────────────────────────────────

class TestSellBudgetPerTicker:
    def test_two_tickers_can_sell_same_day(self, executor):
        """GOOGL y AAPL deben poder vender el mismo día de forma independiente."""
        frac_googl = executor._consume_sell_budget("GOOGL", 1.0)
        frac_aapl  = executor._consume_sell_budget("AAPL",  1.0)
        assert frac_googl == pytest.approx(1.0)
        assert frac_aapl  == pytest.approx(1.0)

    def test_nine_portfolio_tickers_all_independent(self, executor):
        """Los 9 tickers del portfolio deben poder vender de forma independiente."""
        tickers = ["GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"]
        fracs = [executor._consume_sell_budget(t, 1.0) for t in tickers]
        assert all(f == pytest.approx(1.0) for f in fracs)

    def test_same_ticker_blocked_after_sell(self, executor):
        """El mismo ticker no puede vender dos veces en el mismo día."""
        first  = executor._consume_sell_budget("GOOGL", 1.0)
        second = executor._consume_sell_budget("GOOGL", 1.0)
        assert first  == pytest.approx(1.0)
        assert second == pytest.approx(0.0)

    def test_partial_sell_blocks_subsequent(self, executor):
        """Una venta parcial (50%) también bloquea el siguiente intento."""
        first  = executor._consume_sell_budget("MSFT", 0.5)
        second = executor._consume_sell_budget("MSFT", 0.5)
        assert first  == pytest.approx(0.5)
        assert second == pytest.approx(0.0)

    def test_blocking_one_ticker_does_not_affect_others(self, executor):
        """Bloquear GOOGL no impide que AAPL venda."""
        executor._consume_sell_budget("GOOGL", 1.0)  # GOOGL bloqueado
        executor._consume_sell_budget("GOOGL", 1.0)  # segundo intento bloqueado

        frac_aapl = executor._consume_sell_budget("AAPL", 1.0)
        assert frac_aapl == pytest.approx(1.0)

    def test_fraction_preserved(self, executor):
        """La fracción solicitada se devuelve intacta en el primer intento."""
        assert executor._consume_sell_budget("XOM", 0.5)  == pytest.approx(0.5)
        assert executor._consume_sell_budget("JPM", 0.75) == pytest.approx(0.75)


# ── Reset diario ──────────────────────────────────────────────────────────────

class TestDailyReset:
    def test_resets_on_new_day(self, executor):
        """El dict se reinicia automáticamente en un nuevo día natural."""
        executor._consume_sell_budget("GOOGL", 1.0)
        assert executor._sold_today.get("GOOGL") is True

        # Simular que ha pasado un día
        executor._daily_reset_date = date.today() - timedelta(days=1)

        frac = executor._consume_sell_budget("GOOGL", 1.0)
        assert frac == pytest.approx(1.0)
        assert executor._sold_today == {"GOOGL": True}  # dict limpio tras reset

    def test_reset_date_updated_after_first_call(self, executor):
        """_daily_reset_date se inicializa con la fecha de hoy en la primera llamada."""
        assert executor._daily_reset_date is None
        executor._consume_sell_budget("GOOGL", 1.0)
        assert executor._daily_reset_date == date.today()

    def test_multiple_tickers_all_reset(self, executor):
        """Tras el reset, todos los tickers vuelven a poder vender."""
        tickers = ["GOOGL", "AAPL", "MSFT"]
        for t in tickers:
            executor._consume_sell_budget(t, 1.0)

        executor._daily_reset_date = date.today() - timedelta(days=1)

        for t in tickers:
            assert executor._consume_sell_budget(t, 1.0) == pytest.approx(1.0)
