"""
Cache incremental de datos OHLCV para evitar descargas completas en cada señal.

Primera ejecución: descarga el período completo (fallback_period, por defecto 2y).
Ejecuciones siguientes: descarga solo los días faltantes desde la última fecha en caché.

Formato de almacenamiento: pickle (preserva dtypes y DatetimeIndex sin dependencias extra).
Ubicación: data/cache/{TICKER}_ohlcv.pkl
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_DIR = Path("data/cache")


def _strip_tz(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def get_cached_ohlcv(ticker: str, fallback_period: str = "2y") -> pd.DataFrame:
    """
    Devuelve datos OHLCV del ticker usando caché local + actualización incremental.

    - Primera vez: descarga fallback_period completo y guarda en caché.
    - Siguientes veces: carga caché, comprueba última fecha y solo descarga días nuevos.

    Args:
        ticker: símbolo de Yahoo Finance (ej. "GOOGL", "^VIX", "QQQ").
        fallback_period: período yfinance para el cold start (ej. "2y", "5y").

    Returns:
        DataFrame con índice DatetimeIndex tz-naive y columnas OHLCV estándar.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "IDX_").replace("/", "_")
    cache_path = _CACHE_DIR / f"{safe_name}_ohlcv.pkl"

    if cache_path.exists():
        df_cached = _strip_tz(pd.read_pickle(cache_path))
        last_date = df_cached.index.max()
        today = pd.Timestamp.now().normalize()

        # Caché vigente si la última fecha es hoy o ayer (mercado aún no ha cerrado)
        if last_date.date() >= (today - pd.Timedelta(days=1)).date():
            logger.debug("Cache %s vigente (última fecha: %s)", ticker, last_date.date())
            return df_cached

        # Actualización incremental: solo días posteriores a la última fecha en caché
        start = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        logger.info("Actualizando caché %s desde %s...", ticker, start)
        try:
            df_new = _strip_tz(yf.Ticker(ticker).history(start=start))
            if not df_new.empty:
                df = pd.concat([df_cached, df_new])
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_pickle(cache_path)
                logger.info("Caché %s actualizado: +%d filas nuevas", ticker, len(df_new))
                return df
            logger.debug("Sin datos nuevos para %s — caché ya al día", ticker)
        except Exception as exc:
            logger.warning(
                "Error actualizando caché %s: %s — usando caché existente", ticker, exc
            )
        return df_cached

    # Cold start: descarga completa
    logger.info("Cold start caché %s (period=%s)...", ticker, fallback_period)
    df = _strip_tz(yf.Ticker(ticker).history(period=fallback_period))
    if df.empty:
        logger.warning("Cold start %s devolvió DataFrame vacío", ticker)
        return df
    df.to_pickle(cache_path)
    logger.info("Caché %s creado: %d filas (%s → %s)", ticker, len(df),
                df.index.min().date(), df.index.max().date())
    return df


def invalidate_cache(ticker: str) -> None:
    """Elimina el caché de un ticker para forzar descarga completa en el próximo ciclo."""
    safe_name = ticker.replace("^", "IDX_").replace("/", "_")
    cache_path = _CACHE_DIR / f"{safe_name}_ohlcv.pkl"
    if cache_path.exists():
        cache_path.unlink()
        logger.info("Caché %s eliminado", ticker)
