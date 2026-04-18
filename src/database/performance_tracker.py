"""
Performance tracking: evalúa si las señales pasadas acertaron o no.

Lógica de evaluación (horizonte = target_horizon días):
  - COMPRA / COMPRA_FUERTE → acierto si el precio subió ≥ target_min_pct
  - VENDE  / VENDE_FUERTE  → acierto si el precio NO subió ≥ target_min_pct
  - ESPERA                 → se omite (sin dirección definida)
"""
from __future__ import annotations

import yfinance as yf
import pandas as pd

from src.database.signal_store import get_pending_signals, update_outcome
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_pending_signals(ticker: str) -> list[dict]:
    """
    Busca señales 'live' sin evaluar cuyo horizonte ya ha pasado,
    descarga los precios reales y actualiza la BD con el outcome.

    Returns:
        Lista de dicts con las señales actualizadas.
    """
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    pending = get_pending_signals(ticker, min_age_days=target_horizon)
    if not pending:
        logger.debug("No hay señales pendientes de evaluar para %s", ticker)
        return []

    logger.info("%d señales pendientes de evaluación para %s", len(pending), ticker)

    hist = yf.Ticker(ticker.upper()).history(period="30d")
    if hist.empty:
        logger.warning("No se pudo descargar historial para evaluar señales de %s", ticker)
        return []

    evaluated = []
    for sig in pending:
        sig_ts    = pd.Timestamp(sig["timestamp"])
        target_date = (sig_ts + pd.Timedelta(days=target_horizon)).date()

        future = hist[hist.index.normalize().tz_localize(None).date >= target_date]
        if future.empty:
            logger.debug("Aún no hay precio para evaluar señal id=%d (fecha objetivo: %s)",
                         sig["id"], target_date)
            continue

        outcome_price     = float(future["Close"].iloc[0])
        outcome_return    = (outcome_price - sig["current_price"]) / sig["current_price"]
        outcome_return_pct = outcome_return * 100

        signal = sig["signal"]
        if signal in ("COMPRA", "COMPRA_FUERTE"):
            outcome_correct = 1 if outcome_return >= target_min_pct else 0
        elif signal in ("VENDE", "VENDE_FUERTE"):
            outcome_correct = 1 if outcome_return < target_min_pct else 0
        else:
            outcome_correct = None

        update_outcome(sig["id"], outcome_price, outcome_return_pct, outcome_correct)

        icon = "✓" if outcome_correct else ("✗" if outcome_correct == 0 else "—")
        logger.info(
            "  [%s] id=%d | %s | señal=%-13s | retorno=%+.2f%%",
            icon, sig["id"], sig["timestamp"][:10], signal, outcome_return_pct,
        )

        sig.update({
            "outcome_price":      outcome_price,
            "outcome_return_pct": outcome_return_pct,
            "outcome_correct":    outcome_correct,
        })
        evaluated.append(sig)

    return evaluated


def get_performance_report(ticker: str) -> dict:
    """
    Calcula las métricas de rendimiento sobre señales evaluadas.

    Returns:
        Dict con overall (hit rate, retorno medio) y desglose por señal.
    """
    import sqlite3
    from src.database.signal_store import _connect, init_db

    init_db()
    with _connect() as conn:
        overall = dict(conn.execute(
            """
            SELECT
                COUNT(*)                                             AS total,
                SUM(CASE WHEN outcome_correct = 1 THEN 1 ELSE 0 END) AS correct,
                AVG(outcome_return_pct)                              AS avg_return_pct,
                MIN(timestamp)                                       AS since
            FROM signals
            WHERE ticker = ? AND outcome_correct IS NOT NULL
            """,
            (ticker.upper(),),
        ).fetchone())

        by_signal = [dict(r) for r in conn.execute(
            """
            SELECT
                signal,
                COUNT(*)                                             AS total,
                SUM(CASE WHEN outcome_correct = 1 THEN 1 ELSE 0 END) AS correct,
                AVG(outcome_return_pct)                              AS avg_return_pct
            FROM signals
            WHERE ticker = ? AND outcome_correct IS NOT NULL
            GROUP BY signal
            ORDER BY signal
            """,
            (ticker.upper(),),
        ).fetchall()]

    hit_rate = (overall["correct"] / overall["total"] * 100) if overall["total"] else 0.0
    overall["hit_rate_pct"] = hit_rate

    return {
        "ticker":    ticker.upper(),
        "overall":   overall,
        "by_signal": by_signal,
    }
