"""
Registro de operaciones ejecutadas en Alpaca para declaración de la renta (IRPF).

Genera data/trades_log.csv con una fila por cada BUY/SELL real (no dry_run).
Las ventas incluyen el P&L realizado en el momento del cierre de posición.

Columnas necesarias para el IRPF:
  fecha_utc, ticker, operacion, cantidad_acciones, importe_usd
  precio_estimado, pnl_usd, pnl_pct (para ventas)

Nota: la conversión USD→EUR al tipo de cambio del día de cada operación
queda fuera del scope de este módulo.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)

TRADES_LOG_PATH = Path("data/trades_log.csv")

_COLUMNS = [
    "fecha_utc",
    "ticker",
    "operacion",       # BUY | SELL
    "cantidad_acciones",
    "importe_usd",     # valor total de la operación
    "precio_estimado", # precio de cierre en el momento de la señal
    "señal",           # COMPRA_FUERTE | COMPRA | VENDE | VENDE_FUERTE
    "prob_up",
    "pnl_usd",         # P&L realizado (solo ventas; vacío en compras)
    "pnl_pct",         # P&L realizado en % (solo ventas; vacío en compras)
    "order_id",
    "estado",
    "paper",           # True = Alpaca paper trading; False = cuenta real
]


def log_trade(
    ticker:        str,
    side:          str,
    qty:           float,
    notional:      float,
    current_price: float,
    signal:        str,
    prob_up:       float,
    order_id:      str,
    status:        str,
    paper:         bool,
    pnl_usd:       float | None = None,
    pnl_pct:       float | None = None,
) -> None:
    """
    Añade una fila al CSV de operaciones.

    Crea el fichero con cabecera si no existe. Se llama automáticamente desde
    AlpacaExecutor.place_order() para toda orden BUY/SELL no simulada (dry_run=False).

    Args:
        ticker:        símbolo del activo.
        side:          "BUY" o "SELL".
        qty:           número de acciones operadas.
        notional:      importe total en USD.
        current_price: precio de cierre en el momento de la señal.
        signal:        señal del ensemble que originó la orden.
        prob_up:       probabilidad de subida del ensemble [0, 1].
        order_id:      identificador de la orden en Alpaca.
        status:        estado devuelto por Alpaca.
        paper:         True si es cuenta de paper trading.
        pnl_usd:       P&L realizado en USD (solo para SELL).
        pnl_pct:       P&L realizado en % (solo para SELL).
    """
    TRADES_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not TRADES_LOG_PATH.exists()

    row = {
        "fecha_utc":         datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "ticker":            ticker,
        "operacion":         side,
        "cantidad_acciones": qty,
        "importe_usd":       round(notional, 2),
        "precio_estimado":   round(current_price, 4) if current_price else "",
        "señal":             signal,
        "prob_up":           round(prob_up, 4) if prob_up is not None else "",
        "pnl_usd":           round(pnl_usd, 2) if pnl_usd is not None else "",
        "pnl_pct":           round(pnl_pct, 2) if pnl_pct is not None else "",
        "order_id":          order_id,
        "estado":            status,
        "paper":             paper,
    }

    with TRADES_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    logger.info(
        "Operación registrada en trades_log.csv: %s %s $%.2f (order_id=%s)",
        side, ticker, notional, order_id,
    )
