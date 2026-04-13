"""
Backtesting basado en reglas técnicas (RSI + Bandas de Bollinger).

Para cada día del periodo histórico:
  1. Calcula indicadores sobre los datos hasta ese día.
  2. Genera una señal con la misma lógica que signal_generator.
  3. Compara la señal con el movimiento real del día siguiente.
  4. Registra el resultado en la base de datos (source='backtest').

Nota: El backtest de LSTM requeriría walk-forward validation (reentrenar
el modelo en cada paso), que es computacionalmente costoso. Aquí se valida
únicamente la lógica de indicadores técnicos, que es la parte determinista
y reproducible del pipeline.
"""
from __future__ import annotations

import yfinance as yf
import pandas as pd
from datetime import datetime
from typing import Optional

from src.features.indicators import calculate_all_indicators
from src.database.signal_store import save_signal
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _apply_signal_rules(
    current_price: float,
    rsi: float,
    bb_upper: float,
    bb_lower: float,
    lstm_threshold: float = 0.0,      # sin modelo LSTM en backtest
    rsi_overbought: float = None,
    rsi_oversold: float = None,
) -> tuple[str, str]:
    """Misma lógica que signal_generator, sin componente LSTM."""
    rsi_overbought = rsi_overbought or get("signals", "rsi_overbought")
    rsi_oversold   = rsi_oversold   or get("signals", "rsi_oversold")

    if current_price <= bb_lower:
        return "COMPRA", "Precio en banda inferior de Bollinger"
    if current_price >= bb_upper:
        return "VENDE", "Precio en banda superior de Bollinger"
    if rsi < rsi_oversold:
        return "COMPRA", "RSI en zona de sobreventa"
    if rsi > rsi_overbought:
        return "VENDE", "RSI en zona de sobrecompra"
    return "ESPERA", "No hay señal clara"


def run_backtest(
    ticker: str = None,
    start_date: str = None,
    end_date: str = None,
    save_to_db: bool = True,
) -> dict:
    """
    Ejecuta el backtest y devuelve un resumen con métricas.

    Args:
        ticker:     Símbolo del activo (por defecto el del config).
        start_date: Fecha de inicio del periodo (YYYY-MM-DD).
        end_date:   Fecha de fin del periodo (YYYY-MM-DD, None = hoy).
        save_to_db: Si True, guarda cada señal generada en SQLite.

    Returns:
        Dict con métricas: total_signals, hit_rate, avg_return,
        signals_breakdown, trades.
    """
    ticker     = (ticker or get("data", "ticker")).upper()
    start_date = start_date or get("backtesting", "start_date")
    end_date   = end_date   or get("backtesting", "end_date") or datetime.today().strftime("%Y-%m-%d")
    window     = get("model", "window")
    min_rows   = get("backtesting", "min_rows")

    logger.info("Iniciando backtest | ticker=%s | %s → %s", ticker, start_date, end_date)

    # Descargar datos históricos completos
    try:
        df_raw = yf.Ticker(ticker).history(start=start_date, end=end_date)
    except Exception as e:
        logger.error("Error al descargar datos para backtest: %s", e)
        raise

    if df_raw.empty:
        raise ValueError(f"No hay datos para {ticker} en el periodo {start_date} → {end_date}")

    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df = calculate_all_indicators(df_raw.copy())

    if len(df) < min_rows + 1:
        raise ValueError(
            f"Solo {len(df)} filas disponibles; se necesitan al menos {min_rows + 1}."
        )

    logger.info("Datos cargados: %d filas tras indicadores", len(df))

    trades: list[dict] = []
    signal_counts: dict[str, int] = {"COMPRA": 0, "VENDE": 0, "ESPERA": 0}
    correct_trades = 0
    total_return = 0.0

    # Iterar desde `window` hasta penúltimo día (necesitamos el día siguiente para evaluar)
    for i in range(window, len(df) - 1):
        row      = df.iloc[i]
        next_row = df.iloc[i + 1]

        current_price = float(row["Close"])
        next_price    = float(next_row["Close"])
        rsi           = float(row["RSI"])
        bb_upper      = float(row["BB_upper"])
        bb_lower      = float(row["BB_lower"])

        signal, reason = _apply_signal_rules(current_price, rsi, bb_upper, bb_lower)

        actual_change_pct = ((next_price - current_price) / current_price) * 100

        # ¿Fue correcta la señal?
        is_correct = (
            (signal == "COMPRA" and actual_change_pct > 0) or
            (signal == "VENDE"  and actual_change_pct < 0) or
            (signal == "ESPERA")  # neutral: siempre correcto
        )

        # Retorno simulado (solo para COMPRA / VENDE)
        trade_return = 0.0
        if signal == "COMPRA":
            trade_return = actual_change_pct
        elif signal == "VENDE":
            trade_return = -actual_change_pct

        signal_counts[signal] = signal_counts.get(signal, 0) + 1
        if is_correct:
            correct_trades += 1
        total_return += trade_return

        trade_record = {
            "date":           df.index[i].strftime("%Y-%m-%d"),
            "ticker":         ticker,
            "current_price":  current_price,
            "next_price":     next_price,
            "actual_change":  round(actual_change_pct, 4),
            "rsi":            round(rsi, 2),
            "bb_upper":       round(bb_upper, 2),
            "bb_lower":       round(bb_lower, 2),
            "signal":         signal,
            "reason":         reason,
            "is_correct":     is_correct,
            "trade_return":   round(trade_return, 4),
        }
        trades.append(trade_record)

        if save_to_db:
            save_signal(
                ticker=ticker,
                current_price=current_price,
                signal=signal,
                reason=reason,
                price_change_pct=actual_change_pct,
                rsi=rsi,
                bb_upper=bb_upper,
                bb_lower=bb_lower,
                source="backtest",
            )

    total_signals = len(trades)
    actionable    = signal_counts["COMPRA"] + signal_counts["VENDE"]
    hit_rate      = (correct_trades / total_signals * 100) if total_signals else 0.0
    avg_return    = (total_return / actionable) if actionable else 0.0

    summary = {
        "ticker":            ticker,
        "period":            f"{start_date} → {end_date}",
        "total_signals":     total_signals,
        "signals_breakdown": signal_counts,
        "correct_signals":   correct_trades,
        "hit_rate_pct":      round(hit_rate, 2),
        "avg_return_pct":    round(avg_return, 4),
        "total_return_pct":  round(total_return, 4),
    }

    _print_summary(summary)
    return summary


def _print_summary(s: dict) -> None:
    bd = s["signals_breakdown"]
    logger.info(
        "Backtest completado | %s | %s\n"
        "  Total señales : %d  (COMPRA=%d  VENDE=%d  ESPERA=%d)\n"
        "  Tasa de acierto : %.1f%%\n"
        "  Retorno medio por operación : %+.2f%%\n"
        "  Retorno acumulado simulado  : %+.2f%%",
        s["ticker"], s["period"],
        s["total_signals"], bd["COMPRA"], bd["VENDE"], bd["ESPERA"],
        s["hit_rate_pct"],
        s["avg_return_pct"],
        s["total_return_pct"],
    )


if __name__ == "__main__":
    run_backtest()
