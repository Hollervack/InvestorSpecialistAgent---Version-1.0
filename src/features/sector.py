"""
Features de fuerza relativa sectorial y de competidores.

Usamos QQQ (NASDAQ-100, desde 1999) en lugar de XLC (desde 2018) para
no perder años de datos de entrenamiento. El alpha del ticker vs QQQ
captura si la acción supera o pierde vs el mercado tecnológico amplio.

Features añadidas:
  qqq_ret_1d    — retorno diario de QQQ (NASDAQ-100 ETF)
  ticker_vs_qqq — ticker 1d return − QQQ 1d return (alpha vs NASDAQ)
  meta_ret_1d   — retorno diario de META (competidor directo)

Lógica de señal implícita:
  ticker_vs_qqq < 0  → acción pierde fuerza relativa vs NASDAQ
  meta_ret_1d > 0 y ticker_ret < 0 → debilidad idiosincrática
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTOR_ETF   = "QQQ"   # NASDAQ-100 ETF — datos desde 1999 (sustituye a XLC 2018)
COMPETITOR   = "META"  # Competidor directo en digital ads + RRSS

SECTOR_COLUMNS = ["qqq_ret_1d", "ticker_vs_qqq", "meta_ret_1d"]


def _strip_tz(series: pd.Series) -> pd.Series:
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def add_sector_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descarga QQQ y META y añade features de fuerza relativa vs NASDAQ.

    Args:
        df: DataFrame con DatetimeIndex y columna 'Close' (precio del ticker).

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

        qqq_raw  = yf.Ticker(SECTOR_ETF).history(start=start, end=end)["Close"]
        meta_raw = yf.Ticker(COMPETITOR).history(start=start, end=end)["Close"]

        qqq  = _strip_tz(qqq_raw).reindex(df.index).ffill()
        meta = _strip_tz(meta_raw).reindex(df.index).ffill()

        # QQQ daily return y alpha del ticker vs NASDAQ
        qqq_ret               = qqq.pct_change(1)
        df["qqq_ret_1d"]      = qqq_ret
        df["ticker_vs_qqq"]   = df["Close"].pct_change(1) - qqq_ret

        # META daily return
        df["meta_ret_1d"]     = meta.pct_change(1)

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
