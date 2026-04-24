"""
Indicadores de momentum y volatilidad: MACD, ATR, ADX y OBV.

Estos indicadores complementan al RSI y las Bandas de Bollinger aportando
información sobre la fuerza de la tendencia, la volatilidad real del precio
y el flujo de volumen acumulado:

  macd        — MACD line: diferencia entre EMA12 y EMA26 (momentum absoluto)
  macd_signal — línea de señal: EMA9 del MACD (para detectar cruces)
  macd_hist   — histograma: MACD − signal (dirección y aceleración del momentum)
  atr_pct     — ATR de 14 períodos como % del precio (volatilidad normalizada)
  adx         — ADX de 14 períodos: fuerza de la tendencia (0-100)
  di_plus     — +DI: presión compradora direccional
  di_minus    — -DI: presión vendedora direccional
  obv_slope   — cambio del OBV en 5 días / volumen medio (flujo de dinero)

Si faltan columnas High/Low (ej. en tests), ATR y ADX se rellenan con NaN
y el pipeline continúa sin interrumpirse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

MOMENTUM_COLUMNS = [
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_pct",
    "adx",
    "di_plus",
    "di_minus",
    "obv_slope",
]

_ADX_PERIOD = 14


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    """Suavizado de Wilder (alpha = 1/period), equivalente a EWM con adjust=False."""
    return series.ewm(alpha=1 / period, adjust=False).mean()


def _true_range(df: pd.DataFrame) -> pd.Series:
    """Calcula el True Range (componente del ATR): max(H-L, |H-Cp|, |L-Cp|)."""
    prev_close = df["Close"].shift(1)
    return pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"]  - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula MACD, ATR, ADX y OBV y los añade como columnas al DataFrame.

    Requiere las columnas: Close, Volume.
    Para ATR y ADX también: High, Low.
    Si High o Low no están presentes, esas features se dejan como NaN.

    Args:
        df: DataFrame con al menos Close y Volume.

    Returns:
        El mismo DataFrame con las columnas de MOMENTUM_COLUMNS añadidas.
    """
    if df is None or df.empty:
        raise ValueError("El DataFrame de entrada está vacío.")
    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")

    close  = df["Close"]
    volume = df["Volume"] if "Volume" in df.columns else pd.Series(0, index=df.index)

    # ── MACD ──────────────────────────────────────────────────────────────────
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── ATR y ADX (necesitan High y Low) ──────────────────────────────────────
    has_hl = "High" in df.columns and "Low" in df.columns

    if has_hl:
        tr  = _true_range(df)
        atr = _wilder_ema(tr, _ADX_PERIOD)
        df["atr_pct"] = atr / close.replace(0, np.nan) * 100

        up_move   = df["High"].diff()
        down_move = -df["Low"].diff()

        plus_dm  = up_move.where((up_move > down_move)  & (up_move > 0),   0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        atr14      = _wilder_ema(tr,        _ADX_PERIOD)
        plus_dm14  = _wilder_ema(plus_dm,   _ADX_PERIOD)
        minus_dm14 = _wilder_ema(minus_dm,  _ADX_PERIOD)

        df["di_plus"]  = 100 * plus_dm14  / atr14.replace(0, np.nan)
        df["di_minus"] = 100 * minus_dm14 / atr14.replace(0, np.nan)

        di_sum  = (df["di_plus"] + df["di_minus"]).replace(0, np.nan)
        dx      = 100 * (df["di_plus"] - df["di_minus"]).abs() / di_sum
        df["adx"] = _wilder_ema(dx, _ADX_PERIOD)
    else:
        logger.warning(
            "add_momentum_indicators: columnas 'High'/'Low' no encontradas — "
            "ATR y ADX se rellenarán con NaN."
        )
        for col in ("atr_pct", "adx", "di_plus", "di_minus"):
            df[col] = np.nan

    # ── OBV slope ─────────────────────────────────────────────────────────────
    # OBV acumulado. Normalizamos el cambio a 5 días por el volumen medio para
    # que sea comparable entre períodos con distinto volumen absoluto.
    direction = np.sign(close.diff()).fillna(0)
    obv       = (direction * volume).cumsum()
    vol_ma20  = volume.rolling(20).mean().replace(0, np.nan)
    df["obv_slope"] = obv.diff(5) / vol_ma20

    nan_counts = {col: int(df[col].isna().sum()) for col in MOMENTUM_COLUMNS}
    logger.debug("Momentum indicators calculados | NaN por columna: %s", nan_counts)

    return df
