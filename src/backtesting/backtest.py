"""
Backtesting usando el ensemble real (LSTM-largo + XGBoost + LSTM-corto opcional).

Para cada día del periodo histórico (desde la barra `window`):
  1. Extrae ventana de `window` días y la escala con MinMaxScaler (igual que live).
  2. Llama a ensemble_predict_batch para obtener prob_up.
  3. Aplica la misma lógica de señal de 5 niveles que signal_generator.py.
  4. Evalúa el resultado `target_horizon` días después.
  5. Registra en la base de datos (source='backtest').

Si los modelos no están disponibles, cae en RSI+Bollinger con aviso.

Métricas calculadas:
  - Hit rate (solo señales accionables: COMPRA / VENDE)
  - Retorno medio y acumulado simulado
  - Max drawdown sobre la curva de equity simulada
  - Sharpe ratio anualizado
  - Comparativa contra buy-and-hold del mismo periodo
"""
from __future__ import annotations

import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from typing import Optional

from src.features.indicators import calculate_all_indicators
from src.database.signal_store import save_signal
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACTIONABLE = {"COMPRA", "COMPRA_FUERTE", "VENDE", "VENDE_FUERTE"}
BUY_SIGNALS  = {"COMPRA", "COMPRA_FUERTE"}
SELL_SIGNALS = {"VENDE", "VENDE_FUERTE"}


def _load_ensemble_models(ticker: str):
    """Carga ensemble Transformer-largo, XGBoost y (opcional) ensemble Transformer-corto."""
    from src.models.transformer_model import (
        get_latest_transformer_ensemble,
        get_latest_short_transformer_ensemble,
    )
    from src.models.xgboost_model import load_xgboost

    model_long  = get_latest_transformer_ensemble(ticker)
    xgb_model   = load_xgboost(ticker)
    model_short = get_latest_short_transformer_ensemble(ticker)

    n_long  = len(model_long.wrappers)
    n_short = len(model_short.wrappers) if model_short else 0
    logger.info(
        "Modelos cargados para backtest | long_seeds=%d | xgb=1 | short_seeds=%d",
        n_long, n_short,
    )
    return model_long, xgb_model, model_short


def _build_windows(df: pd.DataFrame, window: int, features: list[str], n_bars: int) -> np.ndarray:
    """
    Construye el array (n_bars, window, n_features) escalando cada ventana
    con su propio MinMaxScaler, igual que prepare_latest_window en live.
    """
    X_list = []
    start  = len(df) - n_bars - window
    for i in range(n_bars):
        idx   = start + window + i
        chunk = df[features].values[idx - window : idx]  # (window, n_features)
        scaler = MinMaxScaler()
        X_list.append(scaler.fit_transform(chunk))
    return np.array(X_list)  # (n_bars, window, n_features)


def _ensemble_signal(
    prob_up: float,
    rsi: float,
    bb_upper: float,
    bb_lower: float,
    current_price: float,
    uncertainty: float = None,
) -> tuple[str, str]:
    """
    Lógica de señal de 5 niveles idéntica a signal_generator.py.

    Si `uncertainty` (std entre semillas del ensemble) supera el umbral configurado,
    emite ESPERA independientemente de la probabilidad — el ensemble discrepa demasiado
    como para confiar en la señal.
    """
    strong_threshold    = get("signals", "strong_threshold")
    lstm_threshold      = get("signals", "lstm_threshold")
    rsi_overbought      = get("signals", "rsi_overbought")
    rsi_oversold        = get("signals", "rsi_oversold")
    unc_threshold       = get("signals", "uncertainty_threshold") or 0.12

    # Puerta de incertidumbre epistémica
    if uncertainty is not None and uncertainty > unc_threshold:
        return "ESPERA", f"Ensemble discrepa (σ={uncertainty:.2f} > {unc_threshold})"

    prob_down = 1.0 - prob_up

    if prob_up >= strong_threshold and rsi < rsi_overbought:
        return "COMPRA_FUERTE", f"Alta convicción alcista ({prob_up:.0%})"
    if prob_up >= lstm_threshold and rsi < rsi_overbought:
        return "COMPRA", f"Prob. de subida {prob_up:.0%}"
    if prob_down >= strong_threshold and rsi > rsi_oversold:
        return "VENDE_FUERTE", f"Alta convicción bajista ({prob_down:.0%})"
    if prob_down >= lstm_threshold and rsi > rsi_oversold:
        return "VENDE", f"Prob. de bajada {prob_down:.0%}"
    if current_price <= bb_lower:
        return "COMPRA", "Fallback: precio en banda inferior de Bollinger"
    if current_price >= bb_upper:
        return "VENDE", "Fallback: precio en banda superior de Bollinger"
    return "ESPERA", "Convicción insuficiente"


def _apply_signal_rules(
    current_price: float,
    rsi: float,
    bb_upper: float,
    bb_lower: float,
    rsi_overbought: float = None,
    rsi_oversold: float = None,
) -> tuple[str, str]:
    """Fallback RSI+Bollinger (usado cuando no hay modelos disponibles)."""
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
    """Calcula el máximo drawdown (%) de una lista de retornos porcentuales por operación."""
    equity = np.cumprod(1 + np.array(returns_pct) / 100)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    return float(dd.min() * 100) if len(dd) else 0.0


def _sharpe(returns_pct: list[float], periods_per_year: int = 252) -> float:
    """Calcula el Sharpe ratio anualizado sobre retornos porcentuales por operación."""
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
    Ejecuta el backtest con el ensemble real y devuelve un resumen de métricas.

    Usa los modelos entrenados (Transformer-largo + XGBoost + Transformer-corto opcional + RL).
    Si no hay modelos disponibles, cae en RSI+Bollinger con aviso.

    NOTA: los modelos fueron entrenados sobre parte de este histórico → look-ahead
    bias parcial. Para validación sin sesgo usar `walkforward`.
    """
    ticker         = (ticker or get("data", "ticker")).upper()
    start_date     = start_date or get("backtesting", "start_date")
    end_date       = end_date   or get("backtesting", "end_date") or datetime.today().strftime("%Y-%m-%d")
    window         = get("model", "window")
    features       = get("model", "features")
    min_rows       = get("backtesting", "min_rows")
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    logger.info("Iniciando backtest ensemble | ticker=%s | %s → %s | horizonte=%dd",
                ticker, start_date, end_date, target_horizon)

    # ── Datos históricos ───────────────────────────────────────────────────────
    try:
        df_raw = yf.Ticker(ticker).history(start=start_date, end=end_date)
    except Exception as e:
        logger.error("Error al descargar datos para backtest: %s", e)
        raise

    if df_raw.empty:
        raise ValueError(f"No hay datos para {ticker} en el periodo {start_date} → {end_date}")

    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df     = calculate_all_indicators(df_raw.copy()).dropna()

    if len(df) < min_rows + target_horizon:
        raise ValueError(
            f"Solo {len(df)} filas disponibles; se necesitan al menos {min_rows + target_horizon}."
        )

    logger.info("Datos cargados: %d filas tras indicadores", len(df))

    # ── Cargar modelos ensemble ────────────────────────────────────────────────
    use_ensemble = True
    lstm_long = xgb_model = lstm_short = None
    try:
        lstm_long, xgb_model, lstm_short = _load_ensemble_models(ticker)
    except (FileNotFoundError, Exception) as e:
        logger.warning("Modelos no disponibles (%s) — usando RSI+Bollinger como fallback", e)
        use_ensemble = False

    # ── Preparar ventanas para predicción batch ────────────────────────────────
    n_bars = len(df) - window - target_horizon
    uncertainty_arr = None
    if use_ensemble:
        logger.info("Preparando %d ventanas para predicción batch...", n_bars)
        X_all = _build_windows(df, window, features, n_bars)

        # ── Fase F: cargar agente RL antes del ensemble (meta-learner necesita prob_rl)
        _rl_probs = None
        try:
            from src.rl.rl_predictor import load_rl_agent, predict_rl_batch
            _rl_agent = load_rl_agent(ticker)
            if _rl_agent is not None:
                _rl_probs = predict_rl_batch(_rl_agent, X_all)
                logger.info(
                    "Agente RL (PPO) listo | pos_media=%.3f | pos_std=%.3f",
                    float(_rl_probs.mean()), float(_rl_probs.std()),
                )
        except Exception as rl_exc:
            logger.debug("Agente RL no disponible en backtest (omitido): %s", rl_exc)

        from src.models.ensemble import ensemble_predict_batch
        probs_up = ensemble_predict_batch(
            lstm_long, xgb_model, X_all,
            lstm_short=lstm_short,
            probs_rl=_rl_probs,
        )
        logger.info("Predicciones ensemble generadas (%d barras)", len(probs_up))

        # Incertidumbre epistémica del Transformer largo (std entre semillas)
        if hasattr(lstm_long, "predict_with_uncertainty"):
            _, uncertainty_arr = lstm_long.predict_with_uncertainty(X_all)
            logger.info(
                "Incertidumbre Transformer | media=%.3f | max=%.3f | pct>0.12=%.1f%%",
                float(uncertainty_arr.mean()),
                float(uncertainty_arr.max()),
                float((uncertainty_arr > 0.12).mean() * 100),
            )

    # ── Loop de backtest ───────────────────────────────────────────────────────
    trades: list[dict] = []
    signal_counts: dict[str, int] = {
        "COMPRA_FUERTE": 0, "COMPRA": 0, "ESPERA": 0, "VENDE": 0, "VENDE_FUERTE": 0
    }
    correct_trades = 0
    trade_returns  = []

    # El primer bar evaluable es `window`; el último es `len(df) - target_horizon - 1`
    for bar_idx in range(n_bars):
        df_i   = window + bar_idx
        row    = df.iloc[df_i]
        future = df.iloc[df_i + target_horizon]

        current_price     = float(row["Close"])
        future_price      = float(future["Close"])
        rsi               = float(row["RSI"])
        bb_upper          = float(row["BB_upper"])
        bb_lower          = float(row["BB_lower"])
        actual_return_pct = (future_price - current_price) / current_price * 100

        if use_ensemble:
            prob_up = float(probs_up[bar_idx])
            unc     = float(uncertainty_arr[bar_idx]) if uncertainty_arr is not None else None
            signal, reason = _ensemble_signal(prob_up, rsi, bb_upper, bb_lower, current_price, uncertainty=unc)
        else:
            prob_up = None
            signal, reason = _apply_signal_rules(current_price, rsi, bb_upper, bb_lower)

        signal_counts[signal] = signal_counts.get(signal, 0) + 1
        went_up = actual_return_pct >= target_min_pct * 100

        if signal in BUY_SIGNALS:
            is_correct   = went_up
            trade_return = actual_return_pct
        elif signal in SELL_SIGNALS:
            is_correct   = not went_up
            trade_return = -actual_return_pct
        else:
            is_correct   = None
            trade_return = 0.0

        if signal in ACTIONABLE:
            if is_correct:
                correct_trades += 1
            trade_returns.append(trade_return)

        trade_record = {
            "date":          df.index[df_i].strftime("%Y-%m-%d"),
            "ticker":        ticker,
            "current_price": current_price,
            "future_price":  future_price,
            "actual_return": round(actual_return_pct, 4),
            "prob_up":       round(prob_up, 4) if prob_up is not None else None,
            "rsi":           round(rsi, 2),
            "bb_upper":      round(bb_upper, 2),
            "bb_lower":      round(bb_lower, 2),
            "signal":        signal,
            "reason":        reason,
            "is_correct":    is_correct,
            "trade_return":  round(trade_return, 4),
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
    actionable_n = len(trade_returns)
    hit_rate     = (correct_trades / actionable_n * 100) if actionable_n else 0.0
    avg_return   = (sum(trade_returns) / actionable_n)   if actionable_n else 0.0
    total_return = sum(trade_returns)
    max_dd       = _max_drawdown(trade_returns) if trade_returns else 0.0
    sharpe       = _sharpe(trade_returns)

    bh_start     = float(df["Close"].iloc[window])
    bh_end       = float(df["Close"].iloc[-target_horizon - 1])
    buy_hold_ret = (bh_end - bh_start) / bh_start * 100

    summary = {
        "ticker":              ticker,
        "period":              f"{start_date} → {end_date}",
        "mode":                "ensemble" if use_ensemble else "rsi_bollinger",
        "total_signals":       len(trades),
        "actionable_signals":  actionable_n,
        "signals_breakdown":   signal_counts,
        "correct_signals":     correct_trades,
        "hit_rate_pct":        round(hit_rate, 2),
        "avg_return_pct":      round(avg_return, 4),
        "total_return_pct":    round(total_return, 4),
        "max_drawdown_pct":    round(max_dd, 2),
        "sharpe_ratio":        round(sharpe, 3),
        "buy_hold_return_pct": round(buy_hold_ret, 2),
        "trades":              trades,
    }

    _log_summary(summary)
    return summary


def _log_summary(s: dict) -> None:
    """Vuelca en el log el resumen completo del backtest (hit rate, retornos, Sharpe)."""
    bd = s["signals_breakdown"]
    logger.info(
        "Backtest completado | %s | %s | modo=%s\n"
        "  Señales accionables : %d  (CF=%d C=%d V=%d VF=%d ESPERA=%d)\n"
        "  Hit rate            : %.1f%%\n"
        "  Retorno medio       : %+.2f%%\n"
        "  Retorno acumulado   : %+.2f%%\n"
        "  Max drawdown        : %.2f%%\n"
        "  Sharpe ratio        : %.3f\n"
        "  Buy & Hold          : %+.2f%%",
        s["ticker"], s["period"], s["mode"],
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
