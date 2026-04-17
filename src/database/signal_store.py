"""
Persistencia de señales e historial de predicciones en SQLite.

Usa únicamente sqlite3 de la librería estándar, sin dependencias externas.
"""
import sqlite3
import os
from datetime import datetime, timedelta
from typing import Optional

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _db_path() -> str:
    path = get("database", "path")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Crea las tablas y añade columnas nuevas si no existen."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT    NOT NULL,
                ticker           TEXT    NOT NULL,
                current_price    REAL    NOT NULL,
                predicted_price  REAL,
                price_change_pct REAL,
                rsi              REAL,
                bb_upper         REAL,
                bb_lower         REAL,
                signal           TEXT    NOT NULL,
                reason           TEXT,
                source           TEXT    DEFAULT 'live'
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_signals_ticker_ts
            ON signals (ticker, timestamp)
        """)

        # Migración: añadir columnas de outcome si no existen
        existing = {row[1] for row in conn.execute("PRAGMA table_info(signals)")}
        for col, defn in [
            ("outcome_price",      "REAL"),
            ("outcome_return_pct", "REAL"),
            ("outcome_correct",    "INTEGER"),  # 1=acierto, 0=error, NULL=pendiente
            ("evaluated_at",       "TEXT"),
        ]:
            if col not in existing:
                conn.execute(f"ALTER TABLE signals ADD COLUMN {col} {defn}")
                logger.debug("Columna añadida a signals: %s", col)

    logger.debug("Base de datos inicializada en %s", _db_path())


def save_signal(
    ticker: str,
    current_price: float,
    signal: str,
    reason: str,
    predicted_price: Optional[float] = None,
    price_change_pct: Optional[float] = None,
    rsi: Optional[float] = None,
    bb_upper: Optional[float] = None,
    bb_lower: Optional[float] = None,
    source: str = "live",
) -> int:
    """
    Guarda una señal en la base de datos.
    Devuelve el id del registro insertado.
    """
    init_db()
    ts = datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO signals
                (timestamp, ticker, current_price, predicted_price,
                 price_change_pct, rsi, bb_upper, bb_lower, signal, reason, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, ticker, current_price, predicted_price,
             price_change_pct, rsi, bb_upper, bb_lower, signal, reason, source),
        )
        row_id = cursor.lastrowid

    logger.info(
        "Señal guardada [id=%d] ticker=%s signal=%s price=%.2f",
        row_id, ticker, signal, current_price,
    )
    return row_id


def update_outcome(
    signal_id: int,
    outcome_price: float,
    outcome_return_pct: float,
    outcome_correct: Optional[int],
) -> None:
    """Actualiza el resultado real de una señal pasada."""
    init_db()
    evaluated_at = datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            """
            UPDATE signals
            SET outcome_price      = ?,
                outcome_return_pct = ?,
                outcome_correct    = ?,
                evaluated_at       = ?
            WHERE id = ?
            """,
            (outcome_price, outcome_return_pct, outcome_correct, evaluated_at, signal_id),
        )
    logger.debug("Outcome actualizado [id=%d] correct=%s return=%.2f%%",
                 signal_id, outcome_correct, outcome_return_pct)


def get_pending_signals(ticker: str, min_age_days: int = 3) -> list[dict]:
    """
    Devuelve señales sin evaluar que son suficientemente antiguas
    (al menos min_age_days días) para que el horizonte haya pasado.
    """
    init_db()
    cutoff = (datetime.utcnow() - timedelta(days=min_age_days)).isoformat(timespec="seconds")
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM signals
            WHERE ticker          = ?
              AND timestamp       <= ?
              AND outcome_correct IS NULL
              AND signal          != 'ESPERA'
              AND source          = 'live'
            ORDER BY timestamp
            """,
            (ticker.upper(), cutoff),
        ).fetchall()
    return [dict(r) for r in rows]


def get_signals(
    ticker: Optional[str] = None,
    limit: int = 50,
    source: Optional[str] = None,
) -> list[dict]:
    """
    Recupera las señales más recientes.

    Args:
        ticker: Filtra por ticker (None = todos).
        limit:  Máximo de filas a devolver.
        source: Filtra por fuente ('live', 'backtest', None = todas).

    Returns:
        Lista de dicts con los campos de cada señal.
    """
    init_db()
    clauses, params = [], []
    if ticker:
        clauses.append("ticker = ?")
        params.append(ticker.upper())
    if source:
        clauses.append("source = ?")
        params.append(source)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM signals {where} ORDER BY timestamp DESC LIMIT ?",
            params,
        ).fetchall()

    return [dict(r) for r in rows]


def get_summary(ticker: str) -> dict:
    """
    Resumen estadístico de señales históricas para un ticker.

    Returns:
        Dict con totales por tipo de señal y precio medio predicho.
    """
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                signal,
                COUNT(*)              AS total,
                AVG(price_change_pct) AS avg_change_pct
            FROM signals
            WHERE ticker = ?
            GROUP BY signal
            """,
            (ticker.upper(),),
        ).fetchall()

    return {r["signal"]: {"total": r["total"], "avg_change_pct": r["avg_change_pct"]}
            for r in rows}



def save_signal(
    ticker: str,
    current_price: float,
    signal: str,
    reason: str,
    predicted_price: Optional[float] = None,
    price_change_pct: Optional[float] = None,
    rsi: Optional[float] = None,
    bb_upper: Optional[float] = None,
    bb_lower: Optional[float] = None,
    source: str = "live",
) -> int:
    """
    Guarda una señal en la base de datos.
    Devuelve el id del registro insertado.
    """
    init_db()
    ts = datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO signals
                (timestamp, ticker, current_price, predicted_price,
                 price_change_pct, rsi, bb_upper, bb_lower, signal, reason, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, ticker, current_price, predicted_price,
             price_change_pct, rsi, bb_upper, bb_lower, signal, reason, source),
        )
        row_id = cursor.lastrowid

    logger.info(
        "Señal guardada [id=%d] ticker=%s signal=%s price=%.2f",
        row_id, ticker, signal, current_price,
    )
    return row_id


def get_signals(
    ticker: Optional[str] = None,
    limit: int = 50,
    source: Optional[str] = None,
) -> list[dict]:
    """
    Recupera las señales más recientes.

    Args:
        ticker: Filtra por ticker (None = todos).
        limit:  Máximo de filas a devolver.
        source: Filtra por fuente ('live', 'backtest', None = todas).

    Returns:
        Lista de dicts con los campos de cada señal.
    """
    init_db()
    clauses, params = [], []
    if ticker:
        clauses.append("ticker = ?")
        params.append(ticker.upper())
    if source:
        clauses.append("source = ?")
        params.append(source)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM signals {where} ORDER BY timestamp DESC LIMIT ?",
            params,
        ).fetchall()

    return [dict(r) for r in rows]


def get_summary(ticker: str) -> dict:
    """
    Resumen estadístico de señales históricas para un ticker.

    Returns:
        Dict con totales por tipo de señal y precio medio predicho.
    """
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                signal,
                COUNT(*)              AS total,
                AVG(price_change_pct) AS avg_change_pct
            FROM signals
            WHERE ticker = ?
            GROUP BY signal
            """,
            (ticker.upper(),),
        ).fetchall()

    return {r["signal"]: {"total": r["total"], "avg_change_pct": r["avg_change_pct"]}
            for r in rows}
