"""
Portfolio signal generator — genera los pesos de cartera del día con el agente G1.

Flujo:
  1. Para cada ticker del portfolio, descarga los últimos window+10 días de datos
  2. Calcula los indicadores (mismo pipeline que training)
  3. Construye el estado (n_tickers, window, n_features) con per-window scaling
  4. Ejecuta la política del Portfolio RL → vector de pesos
  5. Devuelve dict {ticker: peso} + cash

Los pesos representan la fracción del portfolio que asignar a cada activo.
Un peso de 0.0 significa sin posición (o cerrar posición existente).
"""
from __future__ import annotations

import numpy as np
import torch

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def generate_portfolio_weights(verbose: bool = True) -> dict[str, float]:
    """
    Genera los pesos de cartera del día usando el agente Portfolio RL.

    Returns:
        dict con claves = tickers + "CASH" y valores = fracciones (0-1, suma=1)
        Devuelve pesos iguales si no hay modelo entrenado.
    """
    from src.rl.portfolio_trainer import load_portfolio_agent, _get_portfolio_config
    from src.features.indicators import calculate_all_indicators
    from src.utils import config as cfg_module
    from sklearn.preprocessing import MinMaxScaler
    import yfinance as yf

    cfg           = _get_portfolio_config()
    tickers       = cfg["tickers"]
    window        = cfg["window"]
    features_list = get("model", "features")

    # Cargar agente
    agent = load_portfolio_agent()
    if agent is None:
        logger.warning(
            "No hay modelo Portfolio RL entrenado. "
            "Devolviendo pesos iguales. "
            "Entrena con: python -m src.main train-portfolio-rl"
        )
        n = len(tickers)
        equal = round(1.0 / (n + 1), 4)
        return {t: equal for t in tickers} | {"CASH": equal}

    # Construir estado (n_tickers, window, n_features + 1 si hay señales)
    n_tickers       = len(tickers)
    n_features      = len(features_list)
    n_features_total = n_features + 1  # +1 para prob_up del modelo individual
    state = np.zeros((n_tickers, window, n_features_total), dtype=np.float32)

    days_needed = window + 60  # margen para indicadores rolling

    for i, ticker in enumerate(tickers):
        try:
            cfg_module.load_config()["data"]["ticker"] = ticker

            df_raw = yf.Ticker(ticker).history(period=f"{days_needed}d")
            df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
            df     = calculate_all_indicators(df_raw.copy()).dropna()

            if len(df) < window:
                logger.warning(
                    "Datos insuficientes para %s (%d barras, necesita %d) — usando ceros",
                    ticker, len(df), window,
                )
                continue

            feat_chunk = df[features_list].values[-window:].astype(np.float32)
            scaler     = MinMaxScaler()
            state[i, :, :n_features] = scaler.fit_transform(feat_chunk)

            # Añadir prob_up del modelo individual como feature extra
            try:
                from src.agent.signal_generator import generate_signal
                _, prob_up, _ = generate_signal()
                state[i, :, n_features] = float(prob_up)
            except Exception:
                state[i, :, n_features] = 0.5  # neutral si falla

        except Exception as exc:
            logger.warning("Error procesando %s para portfolio signal: %s", ticker, exc)
            state[i, :, n_features] = 0.5

    # Ejecutar política
    agent.policy.eval()
    with torch.no_grad():
        state_t      = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
        weights_t, _ = agent.policy(state_t)
        weights_np  = weights_t.squeeze(0).cpu().numpy()

    # Aplicar el mismo cap que durante el entrenamiento
    from src.rl.portfolio_environment import project_weights
    weights_np = project_weights(weights_np, cfg["max_single_weight"], n_tickers)

    # Construir resultado (sin cash — siempre 100% invertido)
    result: dict[str, float] = {}
    for j, ticker in enumerate(tickers):
        result[ticker] = round(float(weights_np[j]), 4)

    if verbose:
        total = sum(result.values())
        print(f"\n{'='*55}")
        print(f"  PORTFOLIO SIGNAL  |  {len(tickers)} tickers")
        print(f"{'='*55}")
        for ticker, w in sorted(result.items(), key=lambda x: -x[1]):
            bar = "█" * int(w * 40)
            print(f"  {ticker:<6}  {w:6.1%}  {bar}")
        print(f"{'─'*55}")
        print(f"  Total:  {total:.1%}")
        print(f"{'='*55}\n")

    _send_telegram(result)
    return result


def _send_telegram(weights: dict[str, float]) -> None:
    """Envía los pesos de cartera del día por Telegram."""
    try:
        from src.notifications.telegram_notifier import send_telegram_message
        from datetime import date

        sorted_items = sorted(weights.items(), key=lambda x: -x[1])
        lines = []
        for ticker, w in sorted_items:
            if w >= 0.005:  # omitir pesos < 0.5%
                bar = "█" * max(1, int(w * 20))
                lines.append(f"  <code>{ticker:<6} {w:5.1%}  {bar}</code>")

        msg = (
            f"📊 <b>PORTFOLIO G1 — {date.today()}</b>\n\n"
            + "\n".join(lines)
        )
        send_telegram_message(msg)
    except Exception as exc:
        logger.warning("No se pudo enviar portfolio signal a Telegram: %s", exc)
