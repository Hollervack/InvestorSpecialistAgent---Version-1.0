"""
Cache incremental de datos OHLCV para evitar descargas completas en cada señal.

Estrategia:
  - El fichero pickle solo almacena barras COMPLETAS (días cerrados, hasta ayer).
  - La barra del día actual se descarga siempre en tiempo real y NO se persiste,
    garantizando que cada señal use el precio más reciente durante la sesión.

Primera ejecución (cold start): descarga fallback_period completo.
Ejecuciones siguientes:
  1. Actualiza el cache con los días completos pendientes (hasta ayer).
  2. Descarga la barra de hoy en tiempo real y la añade en memoria (sin guardar).

Formato de almacenamiento: pickle (preserva dtypes y DatetimeIndex sin deps extra).
Ubicación: data/cache/{TICKER}_ohlcv.pkl
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_DIR = Path("data/cache")


def _strip_tz(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def get_cached_ohlcv(
    ticker: str,
    fallback_period: str = "2y",
    start_date: str | None = None,
) -> pd.DataFrame:
    """
    Devuelve datos OHLCV del ticker con el precio más reciente disponible.

    El cache local almacena solo días completos (barras cerradas hasta ayer).
    La barra del día actual se descarga en tiempo real en cada llamada y se
    añade al DataFrame devuelto, pero no se persiste en disco.

    Args:
        ticker:          símbolo de Yahoo Finance (ej. "GOOGL", "^VIX", "QQQ").
        fallback_period: período yfinance para el cold start (ej. "2y", "5y").
        start_date:      si se indica, el caché se extiende hacia atrás hasta
                         esta fecha cuando no cubre el rango solicitado.
                         Útil para entrenar RL con datos históricos largos (2010+).

    Returns:
        DataFrame con índice DatetimeIndex tz-naive, barras históricas completas
        más la barra parcial del día actual si el mercado está abierto.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "IDX_").replace("/", "_")
    cache_path = _CACHE_DIR / f"{safe_name}_ohlcv.pkl"

    today = pd.Timestamp.now().normalize()

    if cache_path.exists():
        df_cached = _strip_tz(pd.read_pickle(cache_path))

        # Backfill: si start_date está antes del mínimo del caché, descargar hacia atrás
        if start_date is not None:
            requested = pd.Timestamp(start_date).normalize()
            if df_cached.index.min().normalize() > requested:
                end_backfill = df_cached.index.min().strftime("%Y-%m-%d")
                logger.info(
                    "Extendiendo caché %s hacia atrás: %s → %s...",
                    ticker, start_date, end_backfill,
                )
                try:
                    # Suprimir ERROR de yfinance para tickers con IPO posterior a start_date
                    _yf_log = logging.getLogger("yfinance")
                    _prev_level = _yf_log.level
                    _yf_log.setLevel(logging.CRITICAL)
                    try:
                        df_hist = _strip_tz(yf.Ticker(ticker).history(start=start_date, end=end_backfill))
                    finally:
                        _yf_log.setLevel(_prev_level)
                    if not df_hist.empty:
                        df_cached = pd.concat([df_hist, df_cached])
                        df_cached = df_cached[~df_cached.index.duplicated(keep="last")].sort_index()
                        df_cached[df_cached.index < today].to_pickle(cache_path)
                        logger.info(
                            "Caché %s extendido: +%d barras históricas (desde %s)",
                            ticker, len(df_hist), start_date,
                        )
                except Exception as exc:
                    logger.warning("No se pudo extender caché %s hacia atrás: %s", ticker, exc)

        last_date = df_cached.index.max()

        # Paso 1: actualizar el cache con días completos pendientes (hasta ayer)
        # end=today es exclusivo en yfinance → descarga hasta ayer inclusive
        if last_date.date() < (today - pd.Timedelta(days=1)).date():
            start = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            end   = today.strftime("%Y-%m-%d")
            logger.info("Actualizando caché %s desde %s hasta %s...", ticker, start, end)
            try:
                df_new = _strip_tz(yf.Ticker(ticker).history(start=start, end=end))
                if not df_new.empty:
                    df_cached = pd.concat([df_cached, df_new])
                    df_cached = df_cached[~df_cached.index.duplicated(keep="last")].sort_index()
                    df_cached.to_pickle(cache_path)
                    logger.info("Caché %s actualizado: +%d barras nuevas", ticker, len(df_new))
            except Exception as exc:
                logger.warning("Error actualizando caché %s: %s", ticker, exc)

        # Paso 2: añadir barra de hoy en tiempo real (sin persistir)
        return _append_todays_bar(ticker, df_cached, today)

    # Cold start: descarga completa
    logger.info("Cold start caché %s (period=%s)...", ticker, fallback_period)
    df_full = _strip_tz(yf.Ticker(ticker).history(period=fallback_period))
    if df_full.empty:
        logger.warning("Cold start %s devolvió DataFrame vacío", ticker)
        return df_full

    # Guardar solo días completos (excluir barra parcial de hoy)
    df_to_save = df_full[df_full.index < today]
    df_to_save.to_pickle(cache_path)
    logger.info("Caché %s creado: %d barras (%s → %s)", ticker, len(df_to_save),
                df_to_save.index.min().date(), df_to_save.index.max().date())

    return df_full  # devolver con hoy incluido aunque no se haya persistido


def _append_todays_bar(ticker: str, df_cached: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """
    Descarga la barra del día actual en tiempo real y la une al DataFrame histórico.
    Si el mercado está cerrado (fin de semana, festivo) devuelve df_cached tal cual.
    La barra de hoy NO se guarda en disco.
    """
    try:
        df_today = _strip_tz(yf.Ticker(ticker).history(period="1d"))
        if df_today.empty:
            logger.debug("Sin barra de hoy para %s (mercado cerrado o festivo)", ticker)
            return df_cached

        # Eliminar cualquier fila de hoy que pudiera haber en cache antes de añadir
        df_base = df_cached[df_cached.index < today]
        df = pd.concat([df_base, df_today])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        logger.debug("Precio en tiempo real %s: %.4f", ticker, df["Close"].iloc[-1])
        return df

    except Exception as exc:
        logger.warning("No se pudo obtener precio en tiempo real de %s: %s — usando caché", ticker, exc)
        return df_cached


def invalidate_cache(ticker: str) -> None:
    """Elimina el caché de un ticker para forzar descarga completa en el próximo ciclo."""
    safe_name = ticker.replace("^", "IDX_").replace("/", "_")
    cache_path = _CACHE_DIR / f"{safe_name}_ohlcv.pkl"
    if cache_path.exists():
        cache_path.unlink()
        logger.info("Caché %s eliminado", ticker)
