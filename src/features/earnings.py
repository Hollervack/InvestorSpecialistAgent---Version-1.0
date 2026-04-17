"""
Feature de calendario de earnings: days_to_earnings.

Los 3-7 días previos a un reporte de resultados tienen comportamiento
estadísticamente diferente al resto del año — mayor volatilidad, gaps
de apertura, y movimientos post-earnings impredecibles. Dar esta
información al modelo permite que aprenda a reducir la confianza en esas
ventanas.

Fuente: yfinance earnings_dates (gratuito, sin API key).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_DAYS = 90  # cap: más de 90 días → normalizado igual que 90


def add_earnings_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Añade days_to_earnings: días hasta el próximo reporte de earnings.

    Para cada fila del DataFrame, busca la fecha de earnings más próxima
    en el futuro (incluyendo el mismo día). Valores:
      0  → hoy es día de earnings
      3  → earnings en 3 días (zona de alta volatilidad)
      90 → más de 90 días (o sin datos disponibles)

    Args:
        df: DataFrame con DatetimeIndex.

    Returns:
        DataFrame con columna 'days_to_earnings' añadida.
    """
    df["days_to_earnings"] = MAX_DAYS

    if not isinstance(df.index, pd.DatetimeIndex):
        logger.warning("add_earnings_features requiere DatetimeIndex — omitiendo.")
        return df

    ticker_symbol = get("data", "ticker")

    try:
        import yfinance as yf

        logger.debug("Descargando earnings dates para %s...", ticker_symbol)
        earn_df = yf.Ticker(ticker_symbol).earnings_dates

        if earn_df is None or earn_df.empty:
            logger.warning("Sin datos de earnings para %s", ticker_symbol)
            return df

        # Normalizar a fechas naive
        earn_idx = earn_df.index
        if hasattr(earn_idx, "tz") and earn_idx.tz is not None:
            earn_idx = earn_idx.tz_localize(None)
        earn_dates = pd.DatetimeIndex(earn_idx).normalize().sort_values()

        # Normalizar índice del df
        df_idx = df.index.normalize()
        if df_idx.tz is not None:
            df_idx = df_idx.tz_localize(None)

        days_list = []
        for dt in df_idx:
            future = earn_dates[earn_dates >= dt]
            days   = int((future[0] - dt).days) if len(future) > 0 else MAX_DAYS
            days_list.append(min(days, MAX_DAYS))

        df["days_to_earnings"] = days_list
        logger.debug(
            "days_to_earnings calculado | min=%d | media=%.1f | fechas earnings=%d",
            min(days_list), sum(days_list) / len(days_list), len(earn_dates),
        )

    except Exception as exc:
        logger.warning(
            "No se pudo añadir days_to_earnings para %s: %s. "
            "Se usará valor por defecto (%d días).",
            ticker_symbol, exc, MAX_DAYS,
        )

    return df
