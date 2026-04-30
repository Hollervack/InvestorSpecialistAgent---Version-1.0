"""
Simulación de paper trading con el ensemble real.

Reglas:
  - Capital inicial: configurable (default $2000).
  - En señal COMPRA/COMPRA_FUERTE: si no hay posición, comprar con todo el cash.
  - En señal VENDE/VENDE_FUERTE:   si hay posición, vender todo.
  - Comisión: 0.25% por operación (compra Y venta por separado).
  - Sin apalancamiento, sin posiciones cortas.

Métricas de salida:
  - Capital final, retorno total %, max drawdown, Sharpe ratio
  - Número de operaciones, win rate
  - Comparativa vs buy-and-hold del mismo periodo
"""
from __future__ import annotations

import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

from src.features.indicators import calculate_all_indicators
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

BUY_SIGNALS  = {"COMPRA", "COMPRA_FUERTE"}
SELL_SIGNALS = {"VENDE", "VENDE_FUERTE"}


def _load_ensemble_models(ticker: str):
    """Carga Transformer largo + XGBoost + Transformer corto + meta-learner para la simulación."""
    from src.backtesting.backtest import _load_ensemble_models as _bt_load
    from src.models.meta_learner import load_meta_learner

    model_long, xgb_model, model_short = _bt_load(ticker)
    meta = load_meta_learner(ticker)

    n = sum(x is not None for x in [model_long, xgb_model, model_short, meta])
    logger.info("Modelos cargados para simulación (%d componentes)", n)
    return model_long, xgb_model, model_short, meta


def _build_windows(df: pd.DataFrame, window: int, features: list[str], n_bars: int) -> np.ndarray:
    X_list = []
    start  = len(df) - n_bars - window
    for i in range(n_bars):
        idx   = start + window + i
        chunk = df[features].values[idx - window : idx]
        scaler = MinMaxScaler()
        X_list.append(scaler.fit_transform(chunk))
    return np.array(X_list)


def _ensemble_signal(
    prob_up: float,
    rsi: float,
    bb_upper: float,
    bb_lower: float,
    current_price: float,
) -> str:
    """Aplica las reglas de señal (5 niveles + Bollinger fallback) y devuelve la señal."""
    strong_threshold = get("signals", "strong_threshold")
    lstm_threshold   = get("signals", "lstm_threshold")
    rsi_overbought   = get("signals", "rsi_overbought")
    rsi_oversold     = get("signals", "rsi_oversold")

    prob_down = 1.0 - prob_up

    if prob_up >= strong_threshold and rsi < rsi_overbought:
        return "COMPRA_FUERTE"
    if prob_up >= lstm_threshold and rsi < rsi_overbought:
        return "COMPRA"
    if prob_down >= strong_threshold and rsi > rsi_oversold:
        return "VENDE_FUERTE"
    if prob_down >= lstm_threshold and rsi > rsi_oversold:
        return "VENDE"
    if current_price <= bb_lower:
        return "COMPRA"
    if current_price >= bb_upper:
        return "VENDE"
    return "ESPERA"


def _max_drawdown_series(equity: np.ndarray) -> float:
    """Calcula el máximo drawdown (%) sobre el array de equity acumulado."""
    peak = np.maximum.accumulate(equity)
    dd   = (equity - peak) / peak
    return float(dd.min() * 100) if len(dd) else 0.0


def _sharpe(daily_returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Calcula el Sharpe ratio anualizado sobre retornos diarios del portfolio."""
    if len(daily_returns) < 2 or daily_returns.std() == 0:
        return 0.0
    return float(daily_returns.mean() / daily_returns.std() * np.sqrt(periods_per_year))


def run_simulate(
    ticker: str = None,
    start_date: str = None,
    end_date: str = None,
    initial_capital: float = 2000.0,
    commission_rate: float = 0.0025,
) -> dict:
    """
    Simula paper trading con el ensemble y devuelve métricas de portfolio.

    Args:
        ticker:          Símbolo del activo (por defecto del config).
        start_date:      Inicio del periodo (YYYY-MM-DD).
        end_date:        Fin del periodo (YYYY-MM-DD, None = hoy).
        initial_capital: Capital inicial en USD (default 2000).
        commission_rate: Comisión por operación (default 0.0025 = 0.25%).

    Returns:
        Dict con métricas: final_capital, total_return_pct, max_drawdown_pct,
        sharpe_ratio, n_trades, win_rate_pct, buy_hold_return_pct, trade_log.
    """
    ticker         = (ticker or get("data", "ticker")).upper()
    start_date     = start_date or get("backtesting", "start_date")
    end_date       = end_date   or get("backtesting", "end_date") or datetime.today().strftime("%Y-%m-%d")
    window         = get("model", "window")
    features       = get("model", "features")
    min_rows       = get("backtesting", "min_rows")

    logger.info("Iniciando simulación | ticker=%s | $%.0f | comisión=%.2f%% | %s → %s",
                ticker, initial_capital, commission_rate * 100, start_date, end_date)

    # ── Datos ──────────────────────────────────────────────────────────────────
    try:
        df_raw = yf.Ticker(ticker).history(start=start_date, end=end_date)
    except Exception as e:
        logger.error("Error al descargar datos para simulación: %s", e)
        raise

    if df_raw.empty:
        raise ValueError(f"No hay datos para {ticker} en el periodo {start_date} → {end_date}")

    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df     = calculate_all_indicators(df_raw.copy()).dropna()

    if len(df) < min_rows:
        raise ValueError(f"Solo {len(df)} filas; se necesitan al menos {min_rows}.")

    # ── Modelos ────────────────────────────────────────────────────────────────
    try:
        model_long, xgb_model, model_short, meta = _load_ensemble_models(ticker)
    except (FileNotFoundError, Exception) as e:
        raise RuntimeError(
            f"No hay modelos entrenados para {ticker}. "
            "Ejecuta primero: python -m src.main train"
        ) from e

    # ── Agente RL (opcional — si existe mejora el meta-learner) ───────────────
    probs_rl = None
    try:
        from src.rl.rl_predictor import load_rl_agent, predict_rl_batch
        rl_agent = load_rl_agent(ticker)
        if rl_agent is not None:
            n_bars_rl = len(df) - window
            X_rl = _build_windows(df, window, features, n_bars_rl)
            probs_rl = predict_rl_batch(rl_agent, X_rl)
    except Exception as exc:
        logger.debug("Agente RL no disponible para simulación: %s", exc)

    # ── Predicciones batch ─────────────────────────────────────────────────────
    n_bars = len(df) - window
    logger.info("Preparando %d ventanas para predicción batch...", n_bars)
    X_all = _build_windows(df, window, features, n_bars)

    from src.models.ensemble import ensemble_predict_batch
    probs_up = ensemble_predict_batch(
        model_long, xgb_model, X_all,
        lstm_short=model_short,
        meta_learner=meta,
        probs_rl=probs_rl,
    )

    # ── Simulación de portfolio ────────────────────────────────────────────────
    # Fracciones por tipo de señal:
    #   COMPRA_FUERTE / VENDE_FUERTE → 100% del cash/acciones disponibles
    #   COMPRA        / VENDE        →  50% del cash/acciones disponibles
    BUY_FRACTION  = {"COMPRA_FUERTE": 1.0, "COMPRA": 0.5}
    SELL_FRACTION = {"VENDE_FUERTE":  1.0, "VENDE":  0.5}
    MIN_SPEND     = 1.0  # USD mínimo para abrir operación (evita micro-trades)

    cash           = float(initial_capital)
    shares         = 0.0
    avg_cost_basis = 0.0   # precio medio ponderado de las acciones en cartera
    trade_log: list[dict] = []
    equity_curve: list[float] = []
    equity_dates: list[str]   = []
    wins   = 0
    losses = 0

    for bar_idx in range(n_bars):
        df_i = window + bar_idx
        row  = df.iloc[df_i]

        current_price = float(row["Close"])
        rsi      = float(row["RSI"])
        bb_upper = float(row["BB_upper"])
        bb_lower = float(row["BB_lower"])
        prob_up  = float(probs_up[bar_idx])

        signal = _ensemble_signal(prob_up, rsi, bb_upper, bb_lower, current_price)

        portfolio_value = cash + shares * current_price
        equity_curve.append(portfolio_value)
        equity_dates.append(df.index[df_i].strftime("%Y-%m-%d"))

        if signal in BUY_FRACTION and cash >= MIN_SPEND:
            fraction        = BUY_FRACTION[signal]
            spend           = cash * fraction
            commission_paid = spend * commission_rate
            net_spend       = spend - commission_paid
            new_shares      = net_spend / current_price

            # Actualizar precio medio ponderado
            total_shares    = shares + new_shares
            avg_cost_basis  = (shares * avg_cost_basis + new_shares * current_price) / total_shares
            shares          = total_shares
            cash           -= spend

            trade_log.append({
                "date":       df.index[df_i].strftime("%Y-%m-%d"),
                "action":     "BUY",
                "signal":     signal,
                "fraction":   fraction,
                "price":      round(current_price, 4),
                "shares":     round(new_shares, 6),
                "commission": round(commission_paid, 4),
                "prob_up":    round(prob_up, 4),
            })
            logger.debug("BUY  %s | %.0f%% | precio=%.2f | +%.4f acc | cash=%.2f | prob=%.1f%%",
                         df.index[df_i].strftime("%Y-%m-%d"), fraction * 100,
                         current_price, new_shares, cash, prob_up * 100)

        elif signal in SELL_FRACTION and shares > 0:
            fraction       = SELL_FRACTION[signal]
            sell_shares    = shares * fraction
            gross          = sell_shares * current_price
            commission_paid = gross * commission_rate
            proceeds        = gross - commission_paid
            pnl             = (current_price - avg_cost_basis) * sell_shares - commission_paid

            cash   += proceeds
            shares -= sell_shares

            is_win = current_price > avg_cost_basis
            if is_win:
                wins += 1
            else:
                losses += 1

            trade_log.append({
                "date":       df.index[df_i].strftime("%Y-%m-%d"),
                "action":     "SELL",
                "signal":     signal,
                "fraction":   fraction,
                "price":      round(current_price, 4),
                "shares":     round(sell_shares, 6),
                "commission": round(commission_paid, 4),
                "pnl":        round(pnl, 4),
                "prob_up":    round(prob_up, 4),
            })
            logger.debug("SELL %s | %.0f%% | precio=%.2f | -%.4f acc | cash=%.2f | pnl=%.2f",
                         df.index[df_i].strftime("%Y-%m-%d"), fraction * 100,
                         current_price, sell_shares, cash, pnl)

    # Liquidar posición abierta al precio del último bar
    last_price = float(df["Close"].iloc[-1])
    if shares > 0:
        gross           = shares * last_price
        commission_paid = gross * commission_rate
        proceeds        = gross - commission_paid
        pnl             = (last_price - avg_cost_basis) * shares - commission_paid
        cash           += proceeds
        is_win          = last_price > avg_cost_basis
        if is_win:
            wins += 1
        else:
            losses += 1
        trade_log.append({
            "date":       df.index[-1].strftime("%Y-%m-%d"),
            "action":     "SELL (close)",
            "signal":     "EOD",
            "fraction":   1.0,
            "price":      round(last_price, 4),
            "shares":     round(shares, 6),
            "commission": round(commission_paid, 4),
            "pnl":        round(pnl, 4),
            "prob_up":    None,
        })
        shares = 0.0

    final_capital = cash
    equity_arr    = np.array(equity_curve, dtype=float)

    # Retornos diarios del portfolio para Sharpe
    daily_returns = np.diff(equity_arr) / equity_arr[:-1] if len(equity_arr) > 1 else np.array([])

    total_return_pct = (final_capital - initial_capital) / initial_capital * 100
    max_dd           = _max_drawdown_series(equity_arr)
    sharpe           = _sharpe(daily_returns)

    n_trades   = wins + losses
    win_rate   = (wins / n_trades * 100) if n_trades else 0.0

    bh_start     = float(df["Close"].iloc[window])
    bh_end       = float(df["Close"].iloc[-1])
    buy_hold_ret = (bh_end - bh_start) / bh_start * 100
    buy_hold_cap = initial_capital * (1 + buy_hold_ret / 100)

    summary = {
        "ticker":              ticker,
        "period":              f"{start_date} → {end_date}",
        "initial_capital":     round(initial_capital, 2),
        "final_capital":       round(final_capital, 2),
        "total_return_pct":    round(total_return_pct, 2),
        "max_drawdown_pct":    round(max_dd, 2),
        "sharpe_ratio":        round(sharpe, 3),
        "n_trades":            n_trades,
        "win_rate_pct":        round(win_rate, 1),
        "wins":                wins,
        "losses":              losses,
        "buy_hold_return_pct": round(buy_hold_ret, 2),
        "buy_hold_capital":    round(buy_hold_cap, 2),
        "commission_rate_pct": round(commission_rate * 100, 2),
        "trade_log":           trade_log,
        "equity_curve":        equity_curve,
        "equity_dates":        equity_dates,
    }

    _log_summary(summary)
    return summary


def _log_summary(s: dict) -> None:
    logger.info(
        "Simulación completada | %s | %s\n"
        "  Capital inicial   : $%.2f\n"
        "  Capital final     : $%.2f\n"
        "  Retorno total     : %+.2f%%\n"
        "  Max drawdown      : %.2f%%\n"
        "  Sharpe ratio      : %.3f\n"
        "  Operaciones       : %d  (wins=%d  losses=%d  win_rate=%.1f%%)\n"
        "  Buy & Hold        : %+.2f%% ($%.2f)",
        s["ticker"], s["period"],
        s["initial_capital"],
        s["final_capital"],
        s["total_return_pct"],
        s["max_drawdown_pct"],
        s["sharpe_ratio"],
        s["n_trades"], s["wins"], s["losses"], s["win_rate_pct"],
        s["buy_hold_return_pct"], s["buy_hold_capital"],
    )
