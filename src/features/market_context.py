"""
Features de contexto de mercado: S&P 500 y VIX.

El modelo LSTM no debería operar en aislamiento sobre GOOGL — el mercado
general explica una gran parte del movimiento de cualquier acción.
Estos indicadores dan al modelo información sobre el régimen macro actual:

  spx_ret_1d   — retorno diario del S&P 500 (¿qué hizo el mercado hoy?)
  spx_ret_5d   — retorno de la última semana (tendencia a corto plazo)
  vix          — nivel del VIX (miedo/volatilidad implícita del mercado)
  vix_ret_1d   — cambio diario del VIX (¿aumenta o disminuye el miedo?)
  googl_vs_spx — fuerza relativa GOOGL vs SPX a 1 día (outperformance)

Si la descarga de SPX/VIX falla (sin red, etc.), las columnas se rellenan
con NaN y el pipeline continúa — el dropna() posterior las eliminará
solo si quedan valores ausentes relevantes.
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

    start = df.index.min() - pd.Timedelta(days=10)
    end   = df.index.max() + pd.Timedelta(days=1)

    try:
        import yfinance as yf

        logger.debug(
            "Descargando SPX y VIX (%s → %s)...",
            df.index.min().date(), df.index.max().date(),
        )

        spx_raw = yf.Ticker("^GSPC").history(start=start, end=end)["Close"]
        vix_raw = yf.Ticker("^VIX").history(start=start, end=end)["Close"]

        spx = _strip_tz(spx_raw).reindex(df.index, method="ffill")
        vix = _strip_tz(vix_raw).reindex(df.index, method="ffill")

        if spx.isna().all() or vix.isna().all():
            logger.warning("SPX o VIX vacíos tras alinear con el índice — omitiendo contexto.")
            return df

        # ── S&P 500 ───────────────────────────────────────────────────────
        df["spx_ret_1d"] = spx.pct_change(1)
        df["spx_ret_5d"] = spx.pct_change(5)

        # ── VIX ───────────────────────────────────────────────────────────
        df["vix"]        = vix
        df["vix_ret_1d"] = vix.pct_change(1)

        # ── Fuerza relativa GOOGL vs SPX ──────────────────────────────────
        df["googl_vs_spx"] = df["Close"].pct_change(1) - df["spx_ret_1d"]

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
