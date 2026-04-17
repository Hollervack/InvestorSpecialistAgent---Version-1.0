"""
Features de fuerza relativa sectorial y de competidores.

Si GOOGL cae mientras el sector de comunicaciones (XLC) sube, indica
debilidad específica de la empresa, no del mercado. Esto es una señal
bajista adicional que el modelo de mercado general (SPX) no captura.

Features añadidas:
  xlc_ret_1d   — retorno diario de XLC (Communication Services ETF)
  googl_vs_xlc — GOOGL 1d return − XLC 1d return (alpha vs sector)
  meta_ret_1d  — retorno diario de META (competidor directo)

Lógica de señal implícita:
  googl_vs_xlc < 0  → GOOGL pierde fuerza relativa vs su sector
  meta_ret_1d > 0 y googl_ret < 0 → debilidad idiosincrática de GOOGL
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTOR_ETF   = "XLC"   # iShares U.S. Communication Services ETF
COMPETITOR   = "META"  # Competidor directo en digital ads + RRSS

SECTOR_COLUMNS = ["xlc_ret_1d", "googl_vs_xlc", "meta_ret_1d"]


def _strip_tz(series: pd.Series) -> pd.Series:
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def add_sector_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descarga XLC y META y añade features de fuerza relativa sectorial.

    Args:
        df: DataFrame con DatetimeIndex y columna 'Close' (precio de GOOGL).

    Returns:
        DataFrame con columnas de SECTOR_COLUMNS añadidas.
    """
    for col in SECTOR_COLUMNS:
        df[col] = np.nan

    if not isinstance(df.index, pd.DatetimeIndex):
        logger.warning("add_sector_features requiere DatetimeIndex — omitiendo.")
        return df

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    start = df.index.min() - pd.Timedelta(days=10)
    end   = df.index.max() + pd.Timedelta(days=1)

    try:
        import yfinance as yf

        logger.debug(
            "Descargando %s y %s (%s → %s)...",
            SECTOR_ETF, COMPETITOR,
            df.index.min().date(), df.index.max().date(),
        )

        xlc_raw  = yf.Ticker(SECTOR_ETF).history(start=start, end=end)["Close"]
        meta_raw = yf.Ticker(COMPETITOR).history(start=start, end=end)["Close"]

        xlc  = _strip_tz(xlc_raw).reindex(df.index, method="ffill")
        meta = _strip_tz(meta_raw).reindex(df.index, method="ffill")

        # XLC daily return y alpha vs sector
        xlc_ret            = xlc.pct_change(1)
        df["xlc_ret_1d"]   = xlc_ret
        df["googl_vs_xlc"] = df["Close"].pct_change(1) - xlc_ret

        # META daily return
        df["meta_ret_1d"]  = meta.pct_change(1)

        nan_count = df[SECTOR_COLUMNS].isna().any(axis=1).sum()
        logger.debug(
            "Features sectoriales añadidas | filas=%d | NaN=%d",
            len(df), nan_count,
        )

    except Exception as exc:
        logger.warning(
            "No se pudieron añadir features sectoriales: %s. "
            "El modelo continuará sin ellas.",
            exc,
        )

    return df


def get_put_call_ratio(ticker_symbol: str) -> float | None:
    """
    Obtiene el put/call ratio actual sumando volumen de las 2 próximas expiraciones.

    Un ratio > 1.0 indica que se compran más puts que calls → sesgo bajista.
    Un ratio < 0.7 indica sesgo alcista (más calls que puts).

    Returns:
        float con el ratio, o None si no hay datos disponibles.
    """
    try:
        import yfinance as yf

        ticker      = yf.Ticker(ticker_symbol)
        expirations = ticker.options
        if not expirations:
            return None

        total_put_vol  = 0
        total_call_vol = 0
        for exp in expirations[:2]:   # 2 expiraciones más próximas
            chain           = ticker.option_chain(exp)
            total_put_vol  += chain.puts["volume"].fillna(0).sum()
            total_call_vol += chain.calls["volume"].fillna(0).sum()

        if total_call_vol == 0:
            return None

        return round(total_put_vol / total_call_vol, 3)

    except Exception as exc:
        logger.debug("No se pudo obtener put/call ratio: %s", exc)
        return None
