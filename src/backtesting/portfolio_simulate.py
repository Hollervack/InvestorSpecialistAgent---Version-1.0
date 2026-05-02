"""
Simulación de portfolio con capital real para el agente G1/G2.

Equivalente a `simulate --ticker X` pero para el agente multi-activo:
  - Rebalanceo diario según los pesos del agente
  - Capital en USD con tracking real
  - Comisiones aplicadas al turnover (rotación de pesos)
  - Log de rebalanceos significativos
  - Comparativa vs equal-weight Buy & Hold
"""
from __future__ import annotations

import numpy as np
import torch
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

from src.rl.portfolio_environment import project_weights
from src.rl.portfolio_trainer import (
    _get_portfolio_config,
    _get_device,
    _load_aligned_data,
    _precompute_individual_signals,
    _sharpe,
    _sortino,
    _max_drawdown,
    load_portfolio_agent,
)
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_portfolio_simulate(
    start_date:      str | None = None,
    end_date:        str | None = None,
    initial_capital: float = 2000.0,
    commission_rate: float = 0.0025,
    verbose:         bool = True,
) -> dict:
    """
    Simula el agente de portfolio con capital real.

    Cada día el agente decide los pesos → se calcula el coste de rotar de los
    pesos anteriores a los nuevos (turnover × capital × comisión) → se aplica
    el retorno del día siguiente sobre la cartera resultante.

    Args:
        start_date:      Inicio del periodo (YYYY-MM-DD). Default: backtesting.start_date.
        end_date:        Fin del periodo (YYYY-MM-DD). Default: hoy.
        initial_capital: Capital inicial en USD (default 10 000).
        commission_rate: Comisión por rotación (default 0.25%).
        verbose:         Imprimir tabla de resultados.

    Returns:
        Dict con métricas y rebalance_log.
    """
    cfg           = _get_portfolio_config()
    features_list = get("model", "features")
    tickers       = cfg["tickers"]
    device        = _get_device()

    start_date = start_date or get("backtesting", "start_date") or "2024-01-01"
    end_date   = end_date   or datetime.today().strftime("%Y-%m-%d")

    logger.info(
        "Iniciando simulación portfolio | $%.0f | comisión=%.2f%% | %s → %s",
        initial_capital, commission_rate * 100, start_date, end_date,
    )

    # 1. Cargar agente
    agent = load_portfolio_agent()
    if agent is None:
        raise RuntimeError(
            "No hay modelo Portfolio RL. Ejecuta primero:\n"
            "  python -m src.main train-portfolio-rl"
        )

    # 2. Datos del periodo de evaluación
    print(f"[Portfolio-Simulate] Cargando datos {start_date} → {end_date}...")
    prices, features, dates = _load_aligned_data(
        tickers, features_list, start_date, "2099-01-01"
    )

    # 3. Señales individuales pre-computadas (estado del agente)
    window = cfg["window"]
    print(f"[Portfolio-Simulate] Pre-computando señales individuales ({len(dates)} fechas)...")
    signals = _precompute_individual_signals(
        tickers, features, features_list, window
    )

    n_features       = features.shape[2]
    n_features_total = n_features + 1   # +1 por prob_up individual
    n_dates          = len(dates)
    n_tickers        = len(tickers)

    # 4. Simulación día a día
    capital          = float(initial_capital)
    weights          = np.ones(n_tickers, dtype=np.float32) / n_tickers   # equal-weight inicial
    equity_curve:    list[float] = []
    weight_history:  list[np.ndarray] = []
    commission_total = 0.0
    rebalance_log:   list[dict] = []

    agent.policy.eval()
    with torch.no_grad():
        for t in range(window, n_dates - 1):
            # Construir estado: (n_tickers, window, n_features_total)
            chunk = features[t - window:t]
            state = np.zeros((n_tickers, window, n_features_total), dtype=np.float32)
            for i in range(n_tickers):
                sc = MinMaxScaler()
                try:
                    state[i, :, :n_features] = sc.fit_transform(chunk[:, i, :])
                except Exception:
                    state[i, :, :n_features] = chunk[:, i, :]
                state[i, :, n_features] = signals[t, i]

            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            new_weights, _ = agent.policy(state_t)
            new_weights     = new_weights.squeeze(0).cpu().numpy()

            if np.any(np.isnan(new_weights)):
                new_weights = np.ones(n_tickers, dtype=np.float32) / n_tickers

            new_weights = project_weights(new_weights, cfg["max_single_weight"], n_tickers)

            # Coste de rotación: turnover × capital × comisión
            turnover         = float(np.abs(new_weights - weights).sum())
            commission       = turnover * capital * commission_rate
            commission_total += commission
            capital          -= commission

            # Retorno del día siguiente con los nuevos pesos
            price_now  = prices[t, :]
            price_next = prices[t + 1, :]
            day_rets   = (price_next - price_now) / (price_now + 1e-10)
            port_ret   = float(np.dot(new_weights, day_rets))

            capital = max(capital * (1.0 + port_ret), 0.0)

            equity_curve.append(capital)
            weight_history.append(new_weights.copy())

            # Registrar rebalanceos con turnover > 5%
            if turnover > 0.05:
                top3 = sorted(
                    zip(tickers, new_weights.tolist()), key=lambda x: -x[1]
                )[:3]
                rebalance_log.append({
                    "date":            dates[t].strftime("%Y-%m-%d"),
                    "turnover":        round(turnover, 3),
                    "commission":      round(commission, 2),
                    "top3":            {tk: round(w, 3) for tk, w in top3},
                    "portfolio_value": round(capital, 2),
                })

            weights = new_weights

    # 5. Métricas
    eq         = np.array(equity_curve, dtype=float)
    daily_rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])

    # Equal-weight B&H de referencia
    bh_rets = (
        (prices[window + 1:, :] - prices[window:-1, :])
        / (prices[window:-1, :] + 1e-10)
    ).mean(axis=1)
    bh_eq = initial_capital * np.cumprod(1.0 + bh_rets)

    avg_w = np.array(weight_history).mean(axis=0) if weight_history else np.ones(n_tickers) / n_tickers

    result = {
        "tickers":          tickers,
        "period":           f"{start_date} → {end_date}",
        "n_days":           len(equity_curve),
        "initial_capital":  round(initial_capital, 2),
        "final_capital":    round(float(eq[-1]), 2),
        "total_return_pct": round((eq[-1] - initial_capital) / initial_capital * 100, 2),
        "bh_return_pct":    round((bh_eq[-1] - initial_capital) / initial_capital * 100, 2),
        "bh_capital":       round(float(bh_eq[-1]), 2),
        "sharpe":           round(_sharpe(daily_rets), 3),
        "sortino":          round(_sortino(daily_rets), 3),
        "max_drawdown_pct": round(_max_drawdown(daily_rets), 2),
        "commission_total": round(commission_total, 2),
        "n_rebalances":     len(rebalance_log),
        "avg_weights":      {t: round(float(w), 3) for t, w in zip(tickers, avg_w)},
        "rebalance_log":    rebalance_log,
        "equity_curve":     equity_curve,
    }

    if verbose:
        _print_summary(result)

    return result


def _print_summary(s: dict) -> None:
    w     = 66
    delta = s["final_capital"] - s["initial_capital"]
    sign  = "+" if delta >= 0 else ""

    print(f"\n{'='*w}")
    print(f"  SIMULATE PORTFOLIO G1  |  {s['period']}")
    print(f"{'='*w}")
    print(f"  Días simulados    : {s['n_days']}")
    print(f"  Capital inicial   : ${s['initial_capital']:>10,.2f}")
    print(f"  Capital final     : ${s['final_capital']:>10,.2f}  ({sign}{delta:+.2f})")
    print(f"  Retorno total     : {s['total_return_pct']:+.2f}%")
    print(f"  Equal-weight B&H  : {s['bh_return_pct']:+.2f}%  (${s['bh_capital']:,.2f})")
    print(f"  Sharpe ratio      : {s['sharpe']:.3f}")
    print(f"  Sortino ratio     : {s['sortino']:.3f}")
    print(f"  Max drawdown      : {s['max_drawdown_pct']:.2f}%")
    print(f"  Comisiones totales: ${s['commission_total']:,.2f}")
    print(f"  Rebalanceos sig.  : {s['n_rebalances']} (turnover > 5%)")

    print(f"\n  Asignación media:")
    for ticker, w_val in s["avg_weights"].items():
        bar = "█" * int(w_val * 40)
        print(f"    {ticker:<6} {w_val:5.1%}  {bar}")

    if s["rebalance_log"]:
        print(f"\n  {'Fecha':>12}  {'Turnover':>8}  {'Comisión':>9}  {'Top-3':>26}  {'Cartera':>10}")
        print(f"  {'-'*12}  {'-'*8}  {'-'*9}  {'-'*26}  {'-'*10}")
        shown = s["rebalance_log"][:25]
        for r in shown:
            top3_str = "  ".join(f"{t}:{wv:.0%}" for t, wv in r["top3"].items())
            print(
                f"  {r['date']:>12}  {r['turnover']:>8.1%}  "
                f"${r['commission']:>8.2f}  {top3_str:<26}  ${r['portfolio_value']:>9,.0f}"
            )
        if len(s["rebalance_log"]) > 25:
            print(f"  ... y {len(s['rebalance_log']) - 25} rebalanceos más")

    print(f"{'='*w}\n")
