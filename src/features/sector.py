"""
Features de fuerza relativa sectorial y de competidores.

Usamos QQQ (NASDAQ-100, desde 1999) en lugar de XLC (desde 2018) para
no perder años de datos de entrenamiento. El alpha del ticker vs QQQ
captura si la acción supera o pierde vs el mercado tecnológico amplio.

Features añadidas:
  qqq_ret_1d    — retorno diario de QQQ (NASDAQ-100 ETF)
  ticker_vs_qqq — ticker 1d return − QQQ 1d return (alpha vs NASDAQ)
  meta_ret_1d   — retorno diario del competidor directo (configurable por ticker
                  en competitors: de settings.yaml; default META)

Lógica de señal implícita:
  ticker_vs_qqq < 0                       → acción pierde fuerza relativa vs NASDAQ
  meta_ret_1d > 0 y ticker_ret < 0        → debilidad idiosincrática
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTOR_ETF = "QQQ"  # NASDAQ-100 ETF — datos desde 1999 (sustituye a XLC 2018)

SECTOR_COLUMNS = ["qqq_ret_1d", "ticker_vs_qqq", "meta_ret_1d"]


def _get_competitor(ticker: str) -> str:
    """Devuelve el ticker del competidor directo según el mapa en settings.yaml."""
    competitors = get("competitors") or {}
    return competitors.get(ticker.upper(), "META")


def _strip_tz(series: pd.Series) -> pd.Series:
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def add_sector_features(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """
    Descarga QQQ y el competidor del ticker y añade features de fuerza relativa vs NASDAQ.

    El competidor se resuelve en este orden:
      1. Argumento `ticker` explícito.
      2. `get("data", "ticker")` del config (siempre actualizado antes de llamar aquí).
      3. Fallback a META.

    Args:
        df:     DataFrame con DatetimeIndex y columna 'Close'.
        ticker: Símbolo del activo principal (opcional; se lee del config si no se pasa).

    Returns:
        DataFrame con columnas de SECTOR_COLUMNS añadidas.
    """
    resolved_ticker = (ticker or get("data", "ticker") or "GOOGL").upper()
    competitor      = _get_competitor(resolved_ticker)

    for col in SECTOR_COLUMNS:
        df[col] = np.nan

    if not isinstance(df.index, pd.DatetimeIndex):
        logger.warning("add_sector_features requiere DatetimeIndex — omitiendo.")
        return df

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    try:
        from src.data.cache_manager import get_cached_ohlcv

        start_str = df.index.min().strftime("%Y-%m-%d")
        logger.debug(
            "Cargando %s y %s (competidor de %s, rango df: %s → %s)...",
            SECTOR_ETF, competitor, resolved_ticker,
            df.index.min().date(), df.index.max().date(),
        )

        qqq_raw        = get_cached_ohlcv(SECTOR_ETF, start_date=start_str)["Close"]
        competitor_raw = get_cached_ohlcv(competitor,  start_date=start_str)["Close"]

        qqq              = _strip_tz(qqq_raw).reindex(df.index).ffill()
        competitor_close = _strip_tz(competitor_raw).reindex(df.index).ffill()

        # QQQ daily return y alpha del ticker vs NASDAQ
        qqq_ret             = qqq.pct_change(1, fill_method=None)
        df["qqq_ret_1d"]    = qqq_ret
        df["ticker_vs_qqq"] = df["Close"].pct_change(1, fill_method=None) - qqq_ret

        # Competitor daily return (columna siempre llamada meta_ret_1d por compatibilidad con modelos)
        df["meta_ret_1d"] = competitor_close.pct_change(1, fill_method=None)

        nan_count = df[SECTOR_COLUMNS].isna().any(axis=1).sum()
        logger.debug(
            "Features sectoriales añadidas | ticker=%s | competidor=%s | filas=%d | NaN=%d",
            resolved_ticker, competitor, len(df), nan_count,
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
