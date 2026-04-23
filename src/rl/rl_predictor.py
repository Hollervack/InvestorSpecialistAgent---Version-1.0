"""
Interfaz de inferencia para el agente RL entrenado.

predict_rl(agent, X) → float [0, 1]
  Media determinista de la distribución Beta del actor.
  Interpreta la posición como confianza alcista (prob_up equivalente):
    ≥ 0.70 → COMPRA_FUERTE  (alta convicción larga)
    ≥ 0.60 → COMPRA
    0.40–0.60 → ESPERA
    ≤ 0.40 → VENDE
    ≤ 0.30 → VENDE_FUERTE

predict_rl_batch(agent, X) → np.ndarray [0, 1]
  Versión vectorizada para backtest y entrenamiento del meta-learner.

El agente se carga automáticamente con load_rl_agent(ticker) que busca el
modelo más reciente en src/models/{TICKER}_rl_*.pt.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch

from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = "src/models"


# ── Descubrimiento de modelos ──────────────────────────────────────────────────

def get_latest_rl_path(ticker: str) -> str | None:
    """Devuelve la ruta del checkpoint RL más reciente para el ticker, o None."""
    pattern    = os.path.join(MODELS_DIR, f"{ticker.upper()}_rl_*.pt")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


# ── Carga del agente ───────────────────────────────────────────────────────────

def load_rl_agent(ticker: str):
    """
    Carga el agente PPO más reciente para el ticker.

    Returns:
        PPOAgent listo para inferencia, o None si no hay modelo entrenado.
    """
    from src.rl.policy import LSTMActorCritic
    from src.rl.agent import PPOAgent

    path = get_latest_rl_path(ticker)
    if path is None:
        logger.debug("No se encontró agente RL para %s — omitiendo componente RL", ticker)
        return None

    device = _get_device()
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        policy = LSTMActorCritic(
            n_features=ckpt["n_features"],
            hidden_size=ckpt["hidden_size"],
            n_layers=ckpt["n_layers"],
        )
        agent = PPOAgent(policy=policy, device=device)
        agent.load(path)
        logger.info("Agente RL cargado desde %s", path)
        return agent
    except Exception as exc:
        logger.warning("Error cargando agente RL (%s): %s", path, exc)
        return None


# ── Inferencia ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_rl(agent, X: np.ndarray) -> float:
    """
    Inferencia determinista del agente RL para una sola ventana.

    Args:
        agent: PPOAgent cargado.
        X:     (1, window, n_features) ventana escalada per-window.

    Returns:
        float [0, 1] — posición/bullishness del agente RL.
    """
    x_t = torch.FloatTensor(X).to(agent.device)   # (1, window, n_features)
    action, _ = agent.policy(x_t)
    return float(action.cpu().item())


@torch.no_grad()
def predict_rl_batch(agent, X: np.ndarray) -> np.ndarray:
    """
    Inferencia determinista en batch — usada en backtest y meta-learner.

    Args:
        agent: PPOAgent cargado.
        X:     (n, window, n_features) ventanas escaladas per-window.

    Returns:
        (n,) array de posiciones [0, 1].
    """
    x_t = torch.FloatTensor(X).to(agent.device)   # (n, window, n_features)
    action, _ = agent.policy(x_t)
    return action.cpu().numpy().flatten()


# ── Dispositivo ────────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
