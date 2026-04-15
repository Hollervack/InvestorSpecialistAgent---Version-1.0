"""
Features de régimen de mercado.

Los modelos entrenados en un bull market de baja volatilidad aprenden reglas
que se rompen en un bear market de alta volatilidad. Añadir features que
describen el régimen actual permite al LSTM condicionar sus predicciones
al entorno macro en el que opera el activo.

Features generadas:

  price_vs_ma200  — (Close - MA200) / MA200
                    Positivo = mercado alcista, negativo = bajista.
                    Es el indicador bull/bear de referencia para institucionales.

  ma50_vs_ma200   — (MA50 - MA200) / MA200
                    Golden cross (positivo) vs Death cross (negativo).
                    Cuanto mayor el valor, más consolidada la tendencia alcista.

  ma50_slope      — pct_change(5) de la MA50
                    Pendiente de la tendencia de medio plazo.
                    Un MA50 que sube confirma; uno que baja advierte.

  year_position   — (Close - min_52w) / (max_52w - min_52w)   ∈ [0, 1]
                    0 = precio en mínimos del año, 1 = máximos del año.
                    Complementa a Elliott Wave: ¿estamos en fase de acumulación
                    o de distribución?

  realized_vol    — std(returns, 20d) × √252   (volatilidad anualizada)
                    A diferencia del VIX (expectativa futura), esta mide la
                    volatilidad que realmente ha ocurrido en las últimas 4 semanas.

Nota: MA200 usa min_periods=50 y el rango de 52 semanas min_periods=60
para funcionar también con series más cortas (tests, datasets reducidos).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

REGIME_COLUMNS = [
    "price_vs_ma200",
    "ma50_vs_ma200",
    "ma50_slope",
    "year_position",
    "realized_vol",
]


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula features de régimen de mercado y las añade al DataFrame.

    Args:
        df: DataFrame con al menos la columna 'Close'.

    Returns:
        El mismo DataFrame con las columnas de REGIME_COLUMNS añadidas.
    """
    if df is None or df.empty:
        raise ValueError("El DataFrame de entrada está vacío.")
    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")

    close = df["Close"]

    # ── Medias móviles (min_periods para robustez con series cortas) ──────────
    ma50  = close.rolling(50,  min_periods=20).mean()
    ma200 = close.rolling(200, min_periods=50).mean()

    # ── Posición del precio respecto a las medias ─────────────────────────────
    ma200_safe = ma200.replace(0, np.nan)
    df["price_vs_ma200"] = (close - ma200_safe) / ma200_safe
    df["ma50_vs_ma200"]  = (ma50  - ma200_safe) / ma200_safe

    # ── Pendiente de la MA50 a 5 días ─────────────────────────────────────────
    df["ma50_slope"] = ma50.pct_change(5)

    # ── Posición en el rango anual (52 semanas) ───────────────────────────────
    high_52w = close.rolling(252, min_periods=60).max()
    low_52w  = close.rolling(252, min_periods=60).min()
    rng_52w  = (high_52w - low_52w).replace(0, np.nan)
    df["year_position"] = (close - low_52w) / rng_52w

    # ── Volatilidad realizada a 20 días (anualizada) ──────────────────────────
    returns = close.pct_change()
    df["realized_vol"] = returns.rolling(20, min_periods=10).std() * np.sqrt(252)

    nan_counts = {col: int(df[col].isna().sum()) for col in REGIME_COLUMNS}
    logger.debug("Regime features calculadas | NaN por columna: %s", nan_counts)

    return df
