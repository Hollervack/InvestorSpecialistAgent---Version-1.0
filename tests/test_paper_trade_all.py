"""
Tests para las funciones de paper-trade-all (G3):
  - _conviction_factor: mapeo prob_up → fracción de posición
  - _paper_trade_all_execute: Signal Gate + Hysteresis + Conviction Scaling
"""
import pytest
from unittest.mock import MagicMock, call

from src.main import _conviction_factor, _paper_trade_all_execute
from src.execution.alpaca_executor import OrderResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _order(side="BUY", notional=500.0):
    return OrderResult("GOOGL", side, 1.0, notional, "order-id", "accepted", False, "ok")


def _executor(market_value=0.0):
    """Executor mockeado con una posición opcional ya abierta."""
    ex = MagicMock()
    if market_value > 0:
        ex.get_position.return_value = {
            "market_value":    market_value,
            "qty":             market_value / 100.0,
            "unrealized_pl":   0.0,
            "unrealized_plpc": 0.0,
            "avg_entry":       100.0,
        }
    else:
        ex.get_position.return_value = None
    ex.place_order.return_value = _order("BUY")
    return ex


# ── _conviction_factor ────────────────────────────────────────────────────────

class TestConvictionFactor:
    def test_minimum_at_neutral_prob(self):
        """prob_up=0.50 → mínimo 0.30 (evita órdenes de centavos)."""
        assert _conviction_factor(0.50) == pytest.approx(0.30)

    def test_full_conviction_at_0_85(self):
        """prob_up=0.85 → conviction=1.00 (posición objetivo completa)."""
        assert _conviction_factor(0.85) == pytest.approx(1.00)

    def test_capped_at_one_above_0_85(self):
        """prob_up > 0.85 → capeado en 1.0."""
        assert _conviction_factor(0.90) == pytest.approx(1.00)
        assert _conviction_factor(1.00) == pytest.approx(1.00)

    def test_linear_midpoints(self):
        """Verifica puntos intermedios con la fórmula 0.30 + (prob_up-0.50)*2.0."""
        # 0.65 → 0.30 + 0.30 = 0.60
        assert _conviction_factor(0.65) == pytest.approx(0.60)
        # 0.75 → 0.30 + 0.50 = 0.80
        assert _conviction_factor(0.75) == pytest.approx(0.80)

    def test_monotone_increasing(self):
        """Mayor prob_up siempre da mayor conviction."""
        probs = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
        convictions = [_conviction_factor(p) for p in probs]
        assert convictions == sorted(convictions)

    def test_below_neutral_clamps_to_minimum(self):
        """prob_up < 0.50 no debe dar conviction negativa."""
        assert _conviction_factor(0.40) == pytest.approx(0.30)
        assert _conviction_factor(0.00) == pytest.approx(0.30)


# ── _paper_trade_all_execute — ESPERA ─────────────────────────────────────────

class TestEspera:
    def test_espera_returns_none(self):
        ex = _executor()
        result = _paper_trade_all_execute(
            ex, "GOOGL", "ESPERA", 0.55, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None
        ex.place_order.assert_not_called()

    def test_unknown_signal_returns_none(self):
        ex = _executor()
        result = _paper_trade_all_execute(
            ex, "GOOGL", "DESCONOCIDO", 0.55, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None


# ── _paper_trade_all_execute — BUY hysteresis ─────────────────────────────────

class TestBuyHysteresis:
    def test_buy_triggered_when_no_position(self):
        """Sin posición (0%) con target=10% → diff=10% > hyst=5% → orden."""
        ex = _executor(market_value=0.0)
        result = _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.70, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is not None
        ex.place_order.assert_called_once()

    def test_buy_skipped_when_at_target(self):
        """Posición=10% == target=10% → diff=0 < hyst=5% → sin orden."""
        ex = _executor(market_value=1_000.0)   # 10% de 10_000
        result = _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.70, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None

    def test_buy_skipped_within_hysteresis_band(self):
        """Posición=6%, target=10%, diff=4% < hyst=5% → sin orden."""
        ex = _executor(market_value=600.0)     # 6% de 10_000
        result = _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.70, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None

    def test_buy_triggered_outside_hysteresis_band(self):
        """Posición=4%, target=10%, diff=6% > hyst=5% → orden."""
        ex = _executor(market_value=400.0)     # 4% de 10_000
        result = _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.70, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is not None

    def test_compra_fuerte_also_respects_hysteresis(self):
        """COMPRA_FUERTE también se bloquea si ya está en target."""
        ex = _executor(market_value=1_000.0)
        result = _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA_FUERTE", 0.85, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None


# ── _paper_trade_all_execute — Conviction scaling ─────────────────────────────

class TestConvictionScaling:
    def test_position_size_scaled_by_conviction(self):
        """position_size_pct = weight × conviction(prob_up)."""
        prob_up = 0.70
        weight  = 0.10
        ex = _executor(market_value=0.0)
        _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", prob_up, 100.0,
            weight=weight, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        kwargs = ex.place_order.call_args[1]
        expected = weight * _conviction_factor(prob_up)
        assert kwargs["position_size_pct"] == pytest.approx(expected)

    def test_higher_prob_gives_larger_position(self):
        """Mayor prob_up → mayor position_size_pct."""
        weight = 0.10
        ex_high = _executor()
        ex_low  = _executor()

        _paper_trade_all_execute(
            ex_high, "GOOGL", "COMPRA_FUERTE", 0.85, 100.0,
            weight=weight, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        _paper_trade_all_execute(
            ex_low, "GOOGL", "COMPRA", 0.60, 100.0,
            weight=weight, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )

        size_high = ex_high.place_order.call_args[1]["position_size_pct"]
        size_low  = ex_low.place_order.call_args[1]["position_size_pct"]
        assert size_high > size_low

    def test_max_position_pct_capped(self):
        """max_position_pct nunca supera weight × 1.15 ni 0.80."""
        weight = 0.10
        ex = _executor()
        _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA_FUERTE", 0.95, 100.0,
            weight=weight, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        kwargs = ex.place_order.call_args[1]
        assert kwargs["max_position_pct"] <= min(weight * 1.15, 0.80) + 1e-9


# ── _paper_trade_all_execute — SELL hysteresis ────────────────────────────────

class TestSellHysteresis:
    def test_vende_fuerte_always_sells(self):
        """VENDE_FUERTE vende aunque la posición esté exactamente en el target."""
        ex = _executor(market_value=1_000.0)   # 10% == target
        ex.place_order.return_value = _order("SELL")
        result = _paper_trade_all_execute(
            ex, "GOOGL", "VENDE_FUERTE", 0.25, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is not None
        ex.place_order.assert_called_once()

    def test_vende_skipped_at_target(self):
        """VENDE con posición = target → diff=0 ≤ hyst=5% → sin orden."""
        ex = _executor(market_value=1_000.0)
        result = _paper_trade_all_execute(
            ex, "GOOGL", "VENDE", 0.40, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None

    def test_vende_skipped_within_hysteresis(self):
        """VENDE con posición=13%, target=10%, diff=3% < hyst=5% → sin orden."""
        ex = _executor(market_value=1_300.0)   # 13%
        result = _paper_trade_all_execute(
            ex, "GOOGL", "VENDE", 0.40, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is None

    def test_vende_triggered_when_overweight(self):
        """VENDE con posición=18%, target=10%, diff=8% > hyst=5% → vende."""
        ex = _executor(market_value=1_800.0)   # 18%
        ex.place_order.return_value = _order("SELL")
        result = _paper_trade_all_execute(
            ex, "GOOGL", "VENDE", 0.40, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        assert result is not None

    def test_vende_no_conviction_scaling(self):
        """Las ventas no usan conviction scaling: position_size_pct = weight."""
        weight = 0.10
        ex = _executor(market_value=1_800.0)
        ex.place_order.return_value = _order("SELL")
        _paper_trade_all_execute(
            ex, "GOOGL", "VENDE", 0.35, 100.0,
            weight=weight, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        kwargs = ex.place_order.call_args[1]
        assert kwargs["position_size_pct"] == pytest.approx(weight)


# ── dry_run ───────────────────────────────────────────────────────────────────

class TestDryRun:
    def test_dry_run_flag_passed_to_executor(self):
        ex = _executor()
        _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.75, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=True,
        )
        kwargs = ex.place_order.call_args[1]
        assert kwargs["dry_run"] is True

    def test_live_run_flag_passed_to_executor(self):
        ex = _executor()
        _paper_trade_all_execute(
            ex, "GOOGL", "COMPRA", 0.75, 100.0,
            weight=0.10, equity=10_000.0, hysteresis=0.05, dry_run=False,
        )
        kwargs = ex.place_order.call_args[1]
        assert kwargs["dry_run"] is False
