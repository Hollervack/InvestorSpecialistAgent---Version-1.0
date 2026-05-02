"""
Features de contexto de mercado: S&P 500, VIX, tipos de interés (TNX) y oro (GLD).

  spx_ret_1d   — retorno diario del S&P 500
  spx_ret_5d   — retorno de la última semana
  vix          — nivel del VIX (volatilidad implícita)
  vix_ret_1d   — cambio diario del VIX
  googl_vs_spx — fuerza relativa ticker vs SPX a 1 día
  tnx_yield    — rendimiento del bono a 10 años (nivel, ej. 4.5)
  tnx_ret_1d   — cambio diario del rendimiento (subida de tipos = bajada tech)
  gld_ret_1d   — retorno diario del oro (risk-off: oro sube → tech baja)
  gld_ret_5d   — retorno semanal del oro (tendencia de refugio seguro)

El TNX es una señal macro clave para tech: cuando los tipos suben, el
valor presente de los beneficios futuros (que tech tiene a largo plazo) cae,
presionando las valoraciones. GOOGL cayó ~40% en 2022 con la subida de tipos.

GLD captura el régimen risk-off: cuando el oro sube con fuerza, los inversores
huyen de renta variable y especialmente de tech de alto crecimiento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

MARKET_CONTEXT_COLUMNS = [
    "spx_ret_1d",
    "spx_ret_5d",
    "vix",
    "vix_ret_1d",
    "googl_vs_spx",
    "tnx_yield",
    "tnx_ret_1d",
    "gld_ret_1d",
    "gld_ret_5d",
]


def _strip_tz(series: pd.Series) -> pd.Series:
    """Elimina timezone del índice para poder alinear con df sin tz."""
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def add_market_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descarga SPX (^GSPC) y VIX (^VIX) y añade features de contexto al DataFrame.

    La descarga usa yfinance con el mismo rango de fechas que df, más un
    margen de 10 días para poder calcular retornos desde el primer día.
    Los datos se alinean con el índice de df mediante forward-fill, de
    forma que días festivos o sin datos en SPX/VIX no generan NaN.

    Args:
        df: DataFrame con índice DatetimeIndex y columna 'Close'.

    Returns:
        El mismo DataFrame con las columnas de MARKET_CONTEXT_COLUMNS añadidas.
    """
    if df is None or df.empty:
        raise ValueError("El DataFrame de entrada está vacío.")
    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")

    # Inicializar a NaN — si falla la descarga el pipeline no se rompe
    for col in MARKET_CONTEXT_COLUMNS:
        df[col] = np.nan

    # Necesitamos un índice de fechas para alinear SPX/VIX
    if not isinstance(df.index, pd.DatetimeIndex):
        logger.warning("add_market_context requiere DatetimeIndex — omitiendo contexto.")
        return df

    # Normalizar índice (quitar tz si la tiene)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    try:
        from src.data.cache_manager import get_cached_ohlcv

        start_str = df.index.min().strftime("%Y-%m-%d")
        logger.debug(
            "Cargando SPX, VIX y TNX (caché incremental, rango df: %s → %s)...",
            df.index.min().date(), df.index.max().date(),
        )

        spx_raw = get_cached_ohlcv("^GSPC", start_date=start_str)["Close"]
        vix_raw = get_cached_ohlcv("^VIX",  start_date=start_str)["Close"]
        tnx_raw = get_cached_ohlcv("^TNX",  start_date=start_str)["Close"]
        gld_raw = get_cached_ohlcv("GLD",   start_date=start_str)["Close"]

        spx = _strip_tz(spx_raw).reindex(df.index).ffill()
        vix = _strip_tz(vix_raw).reindex(df.index).ffill()
        tnx = _strip_tz(tnx_raw).reindex(df.index).ffill()
        gld = _strip_tz(gld_raw).reindex(df.index).ffill()

        if spx.isna().all() or vix.isna().all():
            logger.warning("SPX o VIX vacíos tras alinear con el índice — omitiendo contexto.")
            return df

        # ── S&P 500 ───────────────────────────────────────────────────────
        df["spx_ret_1d"] = spx.pct_change(1, fill_method=None)
        df["spx_ret_5d"] = spx.pct_change(5, fill_method=None)

        # ── VIX ───────────────────────────────────────────────────────────
        df["vix"]        = vix
        df["vix_ret_1d"] = vix.pct_change(1, fill_method=None)

        # ── Fuerza relativa ticker vs SPX ─────────────────────────────────
        df["googl_vs_spx"] = df["Close"].pct_change(1) - df["spx_ret_1d"]

        # ── TNX (10Y Treasury yield) ──────────────────────────────────────
        # tnx_yield: nivel del tipo (ej. 4.5). Tipos altos = headwind para tech.
        # tnx_ret_1d: cambio absoluto diario en basis points (ej. +5 bps).
        # Usamos diff() en lugar de pct_change() porque el yield es no estacionario
        # en niveles pero sí estacionario en cambios absolutos.
        df["tnx_yield"]  = tnx
        df["tnx_ret_1d"] = tnx.diff(1) * 100

        # ── GLD (oro como indicador macro risk-off) ───────────────────────
        df["gld_ret_1d"] = gld.pct_change(1, fill_method=None)
        df["gld_ret_5d"] = gld.pct_change(5, fill_method=None)

        nan_count = df[MARKET_CONTEXT_COLUMNS].isna().any(axis=1).sum()
        logger.debug(
            "Contexto de mercado añadido | filas=%d | NaN=%d",
            len(df), nan_count,
        )

    except Exception as exc:
        logger.warning(
            "No se pudo añadir contexto de mercado (SPX/VIX): %s. "
            "El modelo continuará sin estas features.",
            exc,
        )

    return df
