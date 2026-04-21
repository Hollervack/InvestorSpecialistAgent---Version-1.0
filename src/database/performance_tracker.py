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

# Umbral de hit rate por debajo del cual se dispara el reentrenamiento
_RETRAIN_HIT_RATE_THRESHOLD = 0.55
# Mínimo de señales evaluadas para que el umbral sea estadísticamente fiable
_RETRAIN_MIN_SIGNALS = 15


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


def check_and_retrain(
    ticker: str,
    recent_n: int = 30,
    extra_tickers: list[str] | None = None,
    dry_run: bool = False,
) -> dict:
    """
    Comprueba el hit rate reciente y, si cae por debajo del umbral, reenttrena.

    El reentrenamiento solo se dispara si hay ≥ _RETRAIN_MIN_SIGNALS señales
    evaluadas en las últimas `recent_n` señales, y el hit rate < 55%.

    Args:
        ticker:        Símbolo del activo.
        recent_n:      Número de señales recientes a evaluar.
        extra_tickers: Tickers extra para entrenamiento multi-activo.
        dry_run:       Si True, solo loguea sin reentrenar ni notificar.

    Returns:
        Dict con {triggered, hit_rate, total, message}.
    """
    import sqlite3
    from src.database.signal_store import _connect, init_db

    init_db()
    ticker_upper = ticker.upper()

    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT outcome_correct
            FROM signals
            WHERE ticker = ? AND outcome_correct IS NOT NULL
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (ticker_upper, recent_n),
        ).fetchall()

    total   = len(rows)
    correct = sum(1 for r in rows if r[0] == 1)
    hit_rate = correct / total if total > 0 else 0.0

    logger.info(
        "check_and_retrain | ticker=%s | últimas %d señales | hit_rate=%.1f%%",
        ticker_upper, total, hit_rate * 100,
    )

    if total < _RETRAIN_MIN_SIGNALS:
        msg = (
            f"Solo {total} señales evaluadas (mínimo {_RETRAIN_MIN_SIGNALS}) "
            "— no hay suficiente evidencia para reentrenar."
        )
        logger.info(msg)
        return {"triggered": False, "hit_rate": hit_rate, "total": total, "message": msg}

    if hit_rate >= _RETRAIN_HIT_RATE_THRESHOLD:
        msg = f"Hit rate {hit_rate:.1%} ≥ {_RETRAIN_HIT_RATE_THRESHOLD:.0%} — modelo OK, no reentrenar."
        logger.info(msg)
        return {"triggered": False, "hit_rate": hit_rate, "total": total, "message": msg}

    # ── Hit rate bajo: reentrenar ─────────────────────────────────────────────
    msg = (
        f"⚠️ Hit rate reciente {hit_rate:.1%} < {_RETRAIN_HIT_RATE_THRESHOLD:.0%} "
        f"(últimas {total} señales) → reentrenando modelos de {ticker_upper}..."
    )
    logger.warning(msg)

    if dry_run:
        logger.info("dry_run=True — reentrenamiento omitido")
        return {"triggered": True, "hit_rate": hit_rate, "total": total, "message": msg}

    # Notificar via Telegram antes de iniciar (puede tardar varios minutos)
    try:
        from src.notifications.telegram_notifier import send_telegram_message
        send_telegram_message(
            f"🔄 <b>Reentrenamiento automático</b> — {ticker_upper}\n"
            f"Hit rate reciente: <b>{hit_rate:.1%}</b> (últimas {total} señales)\n"
            f"Umbral: {_RETRAIN_HIT_RATE_THRESHOLD:.0%} — iniciando reentrenamiento..."
        )
    except Exception as exc:
        logger.warning("No se pudo notificar vía Telegram antes de reentrenar: %s", exc)

    # Reentrenar
    try:
        import argparse
        from src.main import cmd_train
        train_args = argparse.Namespace(
            ticker=ticker_upper,
            extra_tickers=extra_tickers or [],
        )
        cmd_train(train_args)
        success_msg = f"✅ Reentrenamiento completado para {ticker_upper} | hit_rate previo: {hit_rate:.1%}"
        logger.info(success_msg)
        try:
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(
                f"✅ <b>Reentrenamiento completado</b> — {ticker_upper}\n"
                f"Hit rate que lo disparó: <b>{hit_rate:.1%}</b>\n"
                "Modelos actualizados. La próxima señal usará los nuevos modelos."
            )
        except Exception as exc:
            logger.warning("No se pudo notificar completado vía Telegram: %s", exc)
    except Exception as exc:
        error_msg = f"❌ Error durante reentrenamiento de {ticker_upper}: {exc}"
        logger.error(error_msg)
        try:
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(f"❌ <b>Error en reentrenamiento</b> — {ticker_upper}\n{exc}")
        except Exception:
            pass
        return {"triggered": True, "hit_rate": hit_rate, "total": total, "message": error_msg}

    return {"triggered": True, "hit_rate": hit_rate, "total": total, "message": success_msg}
