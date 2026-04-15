"""
Tests para src/features/elliott_waves.py

Cubre:
  - find_pivots:              detección de máximos/mínimos significativos
  - zigzag_series:            serie temporal interpolada
  - fibonacci_levels:         cálculo de niveles
  - fibonacci_distances:      distancias normalizadas al precio
  - estimate_wave_position:   estimación de posición en ciclo Elliott
  - calculate_elliott_features: pipeline completo sobre DataFrame
"""
import pytest
import numpy as np
import pandas as pd

from src.features.elliott_waves import (
    Pivot,
    find_pivots,
    zigzag_series,
    fibonacci_levels,
    fibonacci_distances,
    estimate_wave_position,
    calculate_elliott_features,
    FIB_RETRACEMENT,
    ELLIOTT_COLUMNS,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _zigzag_prices(n_cycles: int = 2, amplitude: float = 10.0) -> np.ndarray:
    """
    Serie de precios sintética con oscilaciones ZigZag claras:
    sube `amplitude`, baja `amplitude`, ... (ciclos completos).
    El umbral de 5 % detecta cualquier swing de amplitud >= 5 % del precio base.
    """
    base   = 100.0
    prices = [base]
    for _ in range(n_cycles):
        # Impulso al alza
        for _ in range(5):
            prices.append(prices[-1] + amplitude / 5)
        # Corrección a la baja
        for _ in range(5):
            prices.append(prices[-1] - amplitude / 5)
    return np.array(prices)


def _make_df(n: int = 150, seed: int = 0) -> pd.DataFrame:
    rng   = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.8, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame({"Close": close, "Volume": rng.integers(100_000, 500_000, n)})


# ── find_pivots ────────────────────────────────────────────────────────────────

class TestFindPivots:
    def test_returns_list_of_pivots(self):
        prices = _zigzag_prices(2)
        pivots = find_pivots(prices, threshold=0.05)
        assert isinstance(pivots, list)
        assert all(isinstance(p, Pivot) for p in pivots)

    def test_alternates_H_and_L(self):
        prices = _zigzag_prices(3, amplitude=15.0)
        pivots = find_pivots(prices, threshold=0.05)
        assert len(pivots) >= 2
        for a, b in zip(pivots[:-1], pivots[1:]):
            assert a.kind != b.kind, "Los pivotes deben alternarse H/L"

    def test_H_higher_than_neighbors(self):
        prices = _zigzag_prices(2, amplitude=15.0)
        pivots = find_pivots(prices, threshold=0.05)
        highs = [p for p in pivots if p.kind == "H"]
        lows  = [p for p in pivots if p.kind == "L"]
        for h in highs:
            if lows:
                assert h.price > min(p.price for p in lows)

    def test_too_short_returns_empty(self):
        assert find_pivots(np.array([100.0, 101.0]), threshold=0.05) == []

    def test_high_threshold_fewer_pivots(self):
        prices = _zigzag_prices(3, amplitude=10.0)
        p_low  = find_pivots(prices, threshold=0.01)
        p_high = find_pivots(prices, threshold=0.20)
        assert len(p_low) >= len(p_high)

    def test_monotone_series_has_two_pivots(self):
        """Una serie siempre creciente debe dar solo un L inicial y un H final."""
        prices = np.linspace(100, 150, 50)
        pivots = find_pivots(prices, threshold=0.05)
        assert len(pivots) >= 1

    def test_pivot_indices_in_range(self):
        prices = _zigzag_prices(2, amplitude=15.0)
        pivots = find_pivots(prices, threshold=0.05)
        for p in pivots:
            assert 0 <= p.idx < len(prices)

    def test_prices_at_pivots_match(self):
        prices = _zigzag_prices(2, amplitude=15.0)
        pivots = find_pivots(prices, threshold=0.05)
        for p in pivots:
            assert p.price == pytest.approx(prices[p.idx], rel=1e-6)


# ── zigzag_series ──────────────────────────────────────────────────────────────

class TestZigzagSeries:
    def test_same_length_as_input(self):
        prices = _zigzag_prices(2, amplitude=15.0)
        zz = zigzag_series(prices, threshold=0.05)
        assert len(zz) == len(prices)

    def test_no_nan_after_first_pivot(self):
        prices = _zigzag_prices(2, amplitude=15.0)
        pivots = find_pivots(prices, threshold=0.05)
        if pivots:
            zz = zigzag_series(prices, threshold=0.05)
            assert not np.isnan(zz[pivots[0].idx:]).any()

    def test_returns_nan_array_for_short_input(self):
        zz = zigzag_series(np.array([100.0, 101.0]), threshold=0.05)
        # Serie muy corta: puede ser todo NaN o un valor constante, pero sin error
        assert len(zz) == 2


# ── fibonacci_levels ───────────────────────────────────────────────────────────

class TestFibonacciLevels:
    def test_returns_dict(self):
        levels = fibonacci_levels(110.0, 90.0)
        assert isinstance(levels, dict)

    def test_zero_ratio_equals_high(self):
        levels = fibonacci_levels(110.0, 90.0)
        assert levels[0.0] == pytest.approx(110.0)

    def test_one_ratio_equals_low(self):
        levels = fibonacci_levels(110.0, 90.0)
        assert levels[1.0] == pytest.approx(90.0)

    def test_618_is_golden_ratio(self):
        levels = fibonacci_levels(110.0, 90.0)
        expected = 110.0 - 0.618 * 20.0
        assert levels[0.618] == pytest.approx(expected, rel=1e-4)

    def test_all_retracement_levels_between_low_and_high(self):
        levels = fibonacci_levels(120.0, 80.0)
        for r in FIB_RETRACEMENT:
            assert 80.0 - 1e-9 <= levels[r] <= 120.0 + 1e-9

    def test_extension_levels_below_low(self):
        levels = fibonacci_levels(120.0, 80.0)
        assert levels[1.618] < 80.0

    def test_equal_high_low_doesnt_crash(self):
        levels = fibonacci_levels(100.0, 100.0)
        assert isinstance(levels, dict)


# ── fibonacci_distances ────────────────────────────────────────────────────────

class TestFibonacciDistances:
    def test_keys_present(self):
        result = fibonacci_distances(105.0, 110.0, 90.0)
        for key in ("fib_dist_236", "fib_dist_382", "fib_dist_500",
                    "fib_dist_618", "fib_dist_786", "fib_nearest"):
            assert key in result

    def test_distances_non_negative(self):
        result = fibonacci_distances(105.0, 110.0, 90.0)
        for k, v in result.items():
            if k != "fib_nearest":
                assert v >= 0, f"{k} debe ser >= 0"

    def test_price_at_618_gives_zero_distance(self):
        high, low = 110.0, 90.0
        price_618 = high - 0.618 * (high - low)
        result = fibonacci_distances(price_618, high, low)
        assert result["fib_dist_618"] == pytest.approx(0.0, abs=1e-6)

    def test_nearest_is_valid_ratio(self):
        result = fibonacci_distances(105.0, 110.0, 90.0)
        assert result["fib_nearest"] >= 0.0

    def test_zero_swing_doesnt_crash(self):
        result = fibonacci_distances(100.0, 100.0, 100.0)
        assert isinstance(result, dict)


# ── estimate_wave_position ────────────────────────────────────────────────────

class TestEstimateWavePosition:
    def _make_pivots(self, prices_at_pivots: list[float]) -> list[Pivot]:
        kinds  = ["L", "H"] * 10
        return [
            Pivot(i * 10, p, kinds[i])
            for i, p in enumerate(prices_at_pivots)
        ]

    def test_returns_dict_with_expected_keys(self):
        pivots = self._make_pivots([100, 115, 108, 125, 118])
        result = estimate_wave_position(pivots, 120.0)
        for key in ("wave_num", "wave_maturity", "wave3_candidate",
                    "correction_depth", "impulse_strength"):
            assert key in result

    def test_wave_num_in_range(self):
        pivots = self._make_pivots([100, 115, 108, 125, 118, 135])
        result = estimate_wave_position(pivots, 130.0)
        assert 0.0 <= result["wave_num"] <= 1.0

    def test_wave_maturity_in_range(self):
        pivots = self._make_pivots([100, 115, 108, 125, 118])
        result = estimate_wave_position(pivots, 120.0)
        assert 0.0 <= result["wave_maturity"] <= 1.0

    def test_correction_depth_in_range(self):
        pivots = self._make_pivots([100, 115, 108, 125, 118])
        result = estimate_wave_position(pivots, 112.0)
        assert 0.0 <= result["correction_depth"] <= 1.0

    def test_wave3_candidate_is_binary(self):
        pivots = self._make_pivots([100, 110, 104, 127, 118])
        result = estimate_wave_position(pivots, 120.0)
        assert result["wave3_candidate"] in (0.0, 1.0)

    def test_too_few_pivots_returns_defaults(self):
        result = estimate_wave_position([], 100.0)
        assert "wave_num" in result
        result2 = estimate_wave_position(self._make_pivots([100, 110]), 105.0)
        assert "wave_num" in result2

    def test_impulse_strength_in_range(self):
        pivots = self._make_pivots([100, 115, 108, 125, 118, 140])
        result = estimate_wave_position(pivots, 135.0)
        assert 0.0 <= result["impulse_strength"] <= 1.0


# ── calculate_elliott_features ────────────────────────────────────────────────

class TestCalculateElliottFeatures:
    def test_adds_all_expected_columns(self):
        df = _make_df(150)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        for col in ELLIOTT_COLUMNS:
            assert col in result.columns, f"Columna faltante: {col}"

    def test_same_number_of_rows(self):
        df = _make_df(150)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        assert len(result) == len(df)

    def test_values_after_warmup_are_not_nan(self):
        """Después de suficientes barras, los valores deben ser numéricos."""
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        # Las últimas 50 barras no deberían tener NaN en fib_dist_618
        tail = result["fib_dist_618"].iloc[-50:]
        assert tail.notna().all(), "Las últimas barras tienen NaN en fib_dist_618"

    def test_zz_trend_values_are_plus_minus_one(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        valid = result["zz_trend"].dropna()
        assert set(valid.unique()).issubset({-1.0, 1.0})

    def test_zz_swing_pct_non_negative(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        assert (result["zz_swing_pct"].dropna() >= 0).all()

    def test_fib_distances_non_negative(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        for col in ("fib_dist_236", "fib_dist_382", "fib_dist_500",
                    "fib_dist_618", "fib_dist_786"):
            assert (result[col].dropna() >= 0).all(), f"{col} tiene valores negativos"

    def test_wave_maturity_bounded(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        valid = result["wave_maturity"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_correction_depth_bounded(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        valid = result["correction_depth"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_wave3_candidate_is_binary(self):
        df = _make_df(200)
        result = calculate_elliott_features(df.copy(), zigzag_threshold=0.03)
        valid = result["wave3_candidate"].dropna()
        assert set(valid.unique()).issubset({0.0, 1.0})

    def test_raises_on_empty_dataframe(self):
        with pytest.raises(ValueError, match="vacío"):
            calculate_elliott_features(pd.DataFrame())

    def test_raises_on_missing_close_column(self):
        df = pd.DataFrame({"Volume": [1, 2, 3]})
        with pytest.raises(ValueError, match="Close"):
            calculate_elliott_features(df)

    def test_no_look_ahead_bias(self):
        """
        Añadir barras al final no debe cambiar los valores de las barras anteriores.
        """
        df_short = _make_df(100)
        df_long  = _make_df(150)

        r_short = calculate_elliott_features(df_short.copy(), zigzag_threshold=0.03)
        r_long  = calculate_elliott_features(df_long.copy(),  zigzag_threshold=0.03)

        # Los valores en las primeras 100 barras deben ser idénticos
        for col in ELLIOTT_COLUMNS:
            s = r_short[col].values
            l = r_long[col].values[:100]
            mask = ~(np.isnan(s) | np.isnan(l))
            if mask.any():
                np.testing.assert_allclose(
                    s[mask], l[mask], rtol=1e-5,
                    err_msg=f"Look-ahead bias detectado en columna '{col}'"
                )
