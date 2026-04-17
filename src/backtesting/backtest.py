"""
Backtesting basado en indicadores técnicos (RSI + Bandas de Bollinger).

Para cada día del periodo histórico:
  1. Calcula indicadores sobre los datos hasta ese día.
  2. Genera una señal con la misma lógica que signal_generator (sin LSTM).
  3. Evalúa el resultado `target_horizon` días después (coherente con el modelo live).
  4. Registra el resultado en la base de datos (source='backtest').

Métricas calculadas:
  - Hit rate (solo señales accionables: COMPRA / VENDE)
  - Retorno medio y acumulado simulado
  - Max drawdown sobre la curva de equity simulada
  - Comparativa contra buy-and-hold del mismo periodo
"""
from __future__ import annotations

import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime
from typing import Optional

from src.features.indicators import calculate_all_indicators
from src.database.signal_store import save_signal
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACTIONABLE = {"COMPRA", "COMPRA_FUERTE", "VENDE", "VENDE_FUERTE"}
BUY_SIGNALS  = {"COMPRA", "COMPRA_FUERTE"}
SELL_SIGNALS = {"VENDE", "VENDE_FUERTE"}


def _apply_signal_rules(
    current_price: float,
    rsi: float,
    bb_upper: float,
    bb_lower: float,
    rsi_overbought: float = None,
    rsi_oversold: float = None,
) -> tuple[str, str]:
    """Misma lógica que signal_generator pero sin componente LSTM."""
    rsi_overbought = rsi_overbought or get("signals", "rsi_overbought")
    rsi_oversold   = rsi_oversold   or get("signals", "rsi_oversold")

    if current_price <= bb_lower and rsi < rsi_overbought:
        return "COMPRA", "Precio en banda inferior de Bollinger"
    if current_price >= bb_upper and rsi > rsi_oversold:
        return "VENDE", "Precio en banda superior de Bollinger"
    if rsi < rsi_oversold:
        return "COMPRA", "RSI en zona de sobreventa"
    if rsi > rsi_overbought:
        return "VENDE", "RSI en zona de sobrecompra"
    return "ESPERA", "No hay señal clara"


def _max_drawdown(returns_pct: list[float]) -> float:
    """Calcula el máximo drawdown sobre una curva de equity simulada."""
    equity = np.cumprod(1 + np.array(returns_pct) / 100)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    return float(dd.min() * 100) if len(dd) else 0.0


def _sharpe(returns_pct: list[float], periods_per_year: int = 252) -> float:
    """Sharpe ratio anualizado asumiendo tasa libre de riesgo = 0."""
    r = np.array(returns_pct)
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods_per_year))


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
        Dict con métricas: hit_rate, avg_return, max_drawdown,
        sharpe, buy_hold_return, signals_breakdown, trades.
    """
    ticker         = (ticker or get("data", "ticker")).upper()
    start_date     = start_date or get("backtesting", "start_date")
    end_date       = end_date   or get("backtesting", "end_date") or datetime.today().strftime("%Y-%m-%d")
    window         = get("model", "window")
    min_rows       = get("backtesting", "min_rows")
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    logger.info("Iniciando backtest | ticker=%s | %s → %s | horizonte=%dd",
                ticker, start_date, end_date, target_horizon)

    try:
        df_raw = yf.Ticker(ticker).history(start=start_date, end=end_date)
    except Exception as e:
        logger.error("Error al descargar datos para backtest: %s", e)
        raise

    if df_raw.empty:
        raise ValueError(f"No hay datos para {ticker} en el periodo {start_date} → {end_date}")

    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df = calculate_all_indicators(df_raw.copy())

    if len(df) < min_rows + target_horizon:
        raise ValueError(
            f"Solo {len(df)} filas disponibles; se necesitan al menos {min_rows + target_horizon}."
        )

    logger.info("Datos cargados: %d filas tras indicadores", len(df))

    trades: list[dict] = []
    signal_counts: dict[str, int] = {
        "COMPRA_FUERTE": 0, "COMPRA": 0, "ESPERA": 0, "VENDE": 0, "VENDE_FUERTE": 0
    }
    correct_trades  = 0
    trade_returns   = []

    # Iterar: dejamos target_horizon barras al final para poder evaluar
    for i in range(window, len(df) - target_horizon):
        row         = df.iloc[i]
        future_row  = df.iloc[i + target_horizon]

        current_price = float(row["Close"])
        future_price  = float(future_row["Close"])
        rsi           = float(row["RSI"])
        bb_upper      = float(row["BB_upper"])
        bb_lower      = float(row["BB_lower"])

        signal, reason = _apply_signal_rules(current_price, rsi, bb_upper, bb_lower)
        signal_counts[signal] = signal_counts.get(signal, 0) + 1

        actual_return_pct = (future_price - current_price) / current_price * 100

        # Hit: ¿subió ≥ target_min_pct en el horizonte?
        went_up = actual_return_pct >= target_min_pct * 100
        if signal in BUY_SIGNALS:
            is_correct   = went_up
            trade_return = actual_return_pct
        elif signal in SELL_SIGNALS:
            is_correct   = not went_up
            trade_return = -actual_return_pct
        else:
            is_correct   = None    # ESPERA: excluido del hit rate
            trade_return = 0.0

        if signal in ACTIONABLE:
            if is_correct:
                correct_trades += 1
            trade_returns.append(trade_return)

        trade_record = {
            "date":            df.index[i].strftime("%Y-%m-%d"),
            "ticker":          ticker,
            "current_price":   current_price,
            "future_price":    future_price,
            "actual_return":   round(actual_return_pct, 4),
            "rsi":             round(rsi, 2),
            "bb_upper":        round(bb_upper, 2),
            "bb_lower":        round(bb_lower, 2),
            "signal":          signal,
            "reason":          reason,
            "is_correct":      is_correct,
            "trade_return":    round(trade_return, 4),
        }
        trades.append(trade_record)

        if save_to_db:
            save_signal(
                ticker=ticker,
                current_price=current_price,
                signal=signal,
                reason=reason,
                price_change_pct=actual_return_pct,
                rsi=rsi,
                bb_upper=bb_upper,
                bb_lower=bb_lower,
                source="backtest",
            )

    # ── Métricas ───────────────────────────────────────────────────────────────
    actionable_n  = len(trade_returns)
    hit_rate      = (correct_trades / actionable_n * 100) if actionable_n else 0.0
    avg_return    = (sum(trade_returns) / actionable_n)   if actionable_n else 0.0
    total_return  = sum(trade_returns)
    max_dd        = _max_drawdown(trade_returns)          if trade_returns else 0.0
    sharpe        = _sharpe(trade_returns)

    # Benchmark buy-and-hold del mismo periodo
    bh_start      = float(df["Close"].iloc[window])
    bh_end        = float(df["Close"].iloc[-target_horizon - 1])
    buy_hold_ret  = (bh_end - bh_start) / bh_start * 100

    summary = {
        "ticker":             ticker,
        "period":             f"{start_date} → {end_date}",
        "total_signals":      len(trades),
        "actionable_signals": actionable_n,
        "signals_breakdown":  signal_counts,
        "correct_signals":    correct_trades,
        "hit_rate_pct":       round(hit_rate, 2),
        "avg_return_pct":     round(avg_return, 4),
        "total_return_pct":   round(total_return, 4),
        "max_drawdown_pct":   round(max_dd, 2),
        "sharpe_ratio":       round(sharpe, 3),
        "buy_hold_return_pct": round(buy_hold_ret, 2),
        "trades":             trades,
    }

    _log_summary(summary)
    return summary


def _log_summary(s: dict) -> None:
    bd = s["signals_breakdown"]
    logger.info(
        "Backtest completado | %s | %s\n"
        "  Señales accionables : %d  (CF=%d C=%d V=%d VF=%d ESPERA=%d)\n"
        "  Hit rate            : %.1f%%\n"
        "  Retorno medio       : %+.2f%%\n"
        "  Retorno acumulado   : %+.2f%%\n"
        "  Max drawdown        : %.2f%%\n"
        "  Sharpe ratio        : %.3f\n"
        "  Buy & Hold          : %+.2f%%",
        s["ticker"], s["period"],
        s["actionable_signals"],
        bd.get("COMPRA_FUERTE", 0), bd.get("COMPRA", 0),
        bd.get("VENDE", 0), bd.get("VENDE_FUERTE", 0), bd.get("ESPERA", 0),
        s["hit_rate_pct"],
        s["avg_return_pct"],
        s["total_return_pct"],
        s["max_drawdown_pct"],
        s["sharpe_ratio"],
        s["buy_hold_return_pct"],
    )


if __name__ == "__main__":
    run_backtest()
