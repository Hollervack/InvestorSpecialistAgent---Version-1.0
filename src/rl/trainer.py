"""
RLTrainer — entrena el agente PPO sobre datos históricos de mercado.

Pipeline:
  1. Descarga datos históricos desde train_start hasta train_end
  2. Calcula los 34 indicadores (idéntico al pipeline supervisado)
  3. Crea TradingEnv con episodios de 252 días (1 año de mercado)
  4. Training loop: recolecta trayectoria → PPO update
  5. Data augmentation: alterna episodios con y sin ruido gaussiano (σ=0.005)
     — genera diversidad de regímenes sin modificar los precios reales
  6. Guarda el modelo con mejor recompensa de episodio
  7. Evaluación en conjunto de test (2022+) para comparar con el backtest supervisado

Separación train/test:
  - Train: train_start → train_end (por defecto 2010-2021)
  - Test:  2022-01-01 → hoy (mismo periodo que backtest.py — sin data leakage)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from src.rl.environment import TradingEnv
from src.rl.policy import LSTMActorCritic
from src.rl.agent import PPOAgent
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Utilidades de dispositivo ──────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Config RL con defaults ─────────────────────────────────────────────────────

def get_rl_config() -> dict:
    """Lee la sección [rl] del settings.yaml con valores por defecto robustos."""
    defaults = {
        "n_epochs":              200,
        "episode_len":           252,
        "hidden_size":           128,
        "lstm_layers":           2,
        "clip_eps":              0.2,
        "value_coef":            0.5,
        "entropy_coef":          0.01,
        "learning_rate":         3e-4,
        "gamma":                 0.99,
        "lam":                   0.95,
        "transaction_cost":      0.0025,
        "train_start":           "2010-01-01",
        "train_end":             "2021-12-31",
        "augmentation_noise":    0.005,
        "ppo_epochs":            4,
        "weight":                0.20,
        "batch_size":            64,
        "reward_mode":           "sortino",
        "sortino_lambda":        2.0,
        "concentration_lambda":  0.008,
        "holding_lambda":        0.0002,
        "max_holding_days":      20,
    }
    try:
        cfg = get("rl") or {}
        if isinstance(cfg, dict):
            defaults.update({k: v for k, v in cfg.items() if v is not None})
    except Exception:
        pass
    return defaults


# ── Entrenamiento principal ────────────────────────────────────────────────────

def train_rl_agent(
    ticker:   str,
    n_epochs: int | None = None,
    verbose:  bool = True,
) -> tuple[PPOAgent, str]:
    """
    Entrena el agente PPO en datos históricos y guarda el mejor checkpoint.

    Args:
        ticker:   Símbolo del activo (ej. 'GOOGL').
        n_epochs: Épocas de entrenamiento. Si None, usa el config.
        verbose:  Mostrar progreso cada 20 épocas.

    Returns:
        (agent, saved_path)
    """
    import yfinance as yf
    from src.features.indicators import calculate_all_indicators
    from src.utils import config as cfg_module

    # Actualizar config ticker para que indicadores (sector, sentiment, earnings)
    # usen el activo correcto en vez del default GOOGL
    cfg_module.load_config()["data"]["ticker"] = ticker

    features_list = get("model", "features")
    window        = get("model", "window")
    horizon       = get("model", "target_horizon")
    cfg           = get_rl_config()

    n_epochs  = n_epochs or cfg["n_epochs"]
    device    = _get_device()

    logger.info("Dispositivo RL: %s", device)
    print(f"\n{'='*60}")
    print(f"  FASE F — Deep Reinforcement Learning (PPO)")
    print(f"  Ticker: {ticker}  |  Dispositivo: {device}")
    print(f"  Arquitectura: LSTM({cfg['hidden_size']}×{cfg['lstm_layers']}) + Beta Actor-Critic")
    print(f"  Periodo train: {cfg['train_start']} → {cfg['train_end']}")
    print(f"{'='*60}\n")

    # 1. Descargar y procesar datos de entrenamiento
    print(f"[RL] Descargando datos de entrenamiento ({cfg['train_start']} → {cfg['train_end']})...")
    df_raw = yf.Ticker(ticker).history(start=cfg["train_start"], end=cfg["train_end"])
    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df     = calculate_all_indicators(df_raw.copy()).dropna()

    prices     = df["Close"].values.astype(np.float64)
    feat_mat   = df[features_list].values.astype(np.float32)
    n_features = feat_mat.shape[1]

    print(f"[RL] Datos entrenamiento: {len(df)} barras | {n_features} features | window={window}")

    min_required = window + cfg["episode_len"] + horizon + 1
    if len(df) < min_required:
        raise ValueError(
            f"Datos insuficientes: {len(df)} barras (mínimo {min_required}). "
            f"Prueba con train_start más antiguo."
        )

    # 2. Entorno de entrenamiento
    env = TradingEnv(
        prices=prices,
        features=feat_mat,
        window=window,
        horizon=horizon,
        transaction_cost=cfg["transaction_cost"],
        episode_len=cfg["episode_len"],
        reward_mode=cfg["reward_mode"],
        sortino_lambda=cfg["sortino_lambda"],
        concentration_lambda=cfg["concentration_lambda"],
        holding_lambda=cfg["holding_lambda"],
        max_holding_days=cfg["max_holding_days"],
    )

    # 3. Política y agente PPO
    policy = LSTMActorCritic(
        n_features=n_features,
        hidden_size=cfg["hidden_size"],
        n_layers=cfg["lstm_layers"],
    )
    agent = PPOAgent(
        policy=policy,
        device=device,
        clip_eps=cfg["clip_eps"],
        value_coef=cfg["value_coef"],
        entropy_coef=cfg["entropy_coef"],
        lr=cfg["learning_rate"],
        gamma=cfg["gamma"],
        lam=cfg["lam"],
    )

    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[RL] Parámetros entrenables: {n_params:,}")
    print(f"[RL] Épocas: {n_epochs} | episodio: {cfg['episode_len']} pasos | PPO_epochs: {cfg['ppo_epochs']}")
    print(f"[RL] GAE-λ={cfg['lam']} | γ={cfg['gamma']} | clip_ε={cfg['clip_eps']}")
    print(f"[RL] Reward mode: {cfg['reward_mode']}" +
          (f" | sortino_λ={cfg['sortino_lambda']}" if cfg['reward_mode'] == 'sortino' else ""))
    print(f"[RL] Augmentation noise: σ={cfg['augmentation_noise']}\n")

    # 4. Training loop
    best_reward    = -np.inf
    best_path      = None
    episode_rewards = []

    for epoch in range(1, n_epochs + 1):
        # Augmentación: alterna episodios limpios y con ruido para diversidad de regímenes
        if cfg["augmentation_noise"] > 0 and epoch % 2 == 0:
            noisy = feat_mat + np.random.normal(
                0, cfg["augmentation_noise"], feat_mat.shape
            ).astype(np.float32)
            env.features = np.clip(noisy, 0.0, None)  # evitar precios negativos
        else:
            env.features = feat_mat

        trajectory      = agent.collect_trajectory(env)
        episode_reward  = float(trajectory["rewards"].sum())
        episode_rewards.append(episode_reward)

        losses = agent.update(trajectory, n_epochs=cfg["ppo_epochs"], batch_size=cfg["batch_size"])

        if verbose and epoch % 20 == 0:
            avg_r   = float(np.mean(episode_rewards[-20:]))
            avg_pos = float(trajectory["actions"].mean())
            std_pos = float(trajectory["actions"].std())
            print(
                f"  Epoch {epoch:4d}/{n_epochs}  "
                f"reward={episode_reward:+.5f}  avg20={avg_r:+.5f}  "
                f"pos={avg_pos:.3f}±{std_pos:.3f}  "
                f"L_pol={losses['policy']:+.4f}  H={losses['entropy']:.4f}"
            )

        # Guarda mejor modelo (criterio: recompensa media de los últimos 10 episodios)
        recent_avg = float(np.mean(episode_rewards[-10:]))
        if recent_avg > best_reward:
            best_reward = recent_avg
            # Borra el anterior para no acumular checkpoints
            if best_path and os.path.exists(best_path):
                os.remove(best_path)
            best_path = agent.save(ticker)

    # Asegurar que hay al menos un modelo guardado
    if best_path is None:
        best_path = agent.save(ticker)

    print(f"\n[RL] Entrenamiento completado.")
    print(f"[RL] Mejor recompensa media (últimas 10 épocas): {best_reward:+.5f}")

    # ── Protección de campeón ─────────────────────────────────────────────────
    # Evalúa el nuevo agente y lo compara con el campeón anterior.
    # Si el nuevo es peor, elimina el nuevo y restaura el campeón.
    champion_path = _get_previous_champion(ticker, exclude_path=best_path)
    if champion_path is not None:
        # Verificar compatibilidad de features antes de cargar el campeón.
        # Si el número de features cambió (ej. se añadieron GLD macro), el checkpoint
        # antiguo es incompatible y se descarta en lugar de lanzar RuntimeError.
        import torch as _torch
        _champ_ckpt = _torch.load(champion_path, map_location=agent.device, weights_only=True)
        if _champ_ckpt.get("n_features") != n_features:
            print(
                f"[RL] Campeón anterior ignorado: arquitectura incompatible "
                f"({_champ_ckpt.get('n_features')} features vs {n_features} actuales). "
                "Nuevo modelo establecido como campeón."
            )
            champion_path = None

    if champion_path is not None:
        print(f"[RL] Comparando con campeón anterior: {os.path.basename(champion_path)}")
        new_metrics  = evaluate_rl_agent(agent,                  ticker, verbose=False)
        champ_agent  = _load_agent_from_path(champion_path, device=agent.device)
        champ_metrics = evaluate_rl_agent(champ_agent, ticker, verbose=False)

        new_sortino   = new_metrics.get("sortino",  0.0)
        champ_sortino = champ_metrics.get("sortino", 0.0)

        print(f"[RL] Nuevo   — Sortino={new_sortino:.3f}  Hit={new_metrics.get('hit_rate',0):.1%}")
        print(f"[RL] Campeón — Sortino={champ_sortino:.3f}  Hit={champ_metrics.get('hit_rate',0):.1%}")

        if new_sortino >= champ_sortino:
            print(f"[RL] Nuevo modelo es MEJOR — campeón actualizado.")
        else:
            print(f"[RL] Nuevo modelo es PEOR — manteniendo campeón anterior.")
            if os.path.exists(best_path):
                os.remove(best_path)
            best_path = champion_path
            # Recargar el campeón en el agente
            agent.load(champion_path)
    else:
        print(f"[RL] Sin campeón previo — nuevo modelo establecido como campeón.")

    print(f"[RL] Modelo activo: {best_path}\n")
    return agent, best_path


def _get_previous_champion(ticker: str, exclude_path: str) -> str | None:
    """Devuelve el checkpoint RL más reciente excluyendo el recién entrenado."""
    import glob
    from src.rl.agent import MODELS_DIR
    pattern    = os.path.join(MODELS_DIR, f"{ticker.upper()}_rl_*.pt")
    candidates = sorted(glob.glob(pattern))
    candidates = [p for p in candidates if p != exclude_path]
    return candidates[-1] if candidates else None


def _load_agent_from_path(path: str, device) -> "PPOAgent":
    """Carga un PPOAgent desde un checkpoint."""
    import torch
    from src.rl.policy import LSTMActorCritic
    from src.rl.agent import PPOAgent
    ckpt   = torch.load(path, map_location=device, weights_only=True)
    policy = LSTMActorCritic(
        n_features=ckpt["n_features"],
        hidden_size=ckpt["hidden_size"],
        n_layers=ckpt["n_layers"],
    )
    agent = PPOAgent(policy=policy, device=device)
    agent.load(path)
    return agent


# ── Evaluación sobre datos de test ────────────────────────────────────────────

def evaluate_rl_agent(
    agent:   PPOAgent,
    ticker:  str,
    verbose: bool = True,
) -> dict:
    """
    Evalúa el agente entrenado en el mismo periodo que el backtest supervisado (2022+).
    Devuelve métricas comparables: hit_rate, total_return, Sharpe, Sortino, max_drawdown.
    """
    import yfinance as yf
    from src.features.indicators import calculate_all_indicators
    from src.utils import config as cfg_module
    from sklearn.preprocessing import MinMaxScaler

    cfg_module.load_config()["data"]["ticker"] = ticker

    cfg           = get_rl_config()
    features_list = get("model", "features")
    window        = get("model", "window")
    horizon       = get("model", "target_horizon")
    strong_thr    = get("signals", "strong_threshold")
    lstm_thr      = get("signals", "lstm_threshold")
    test_start    = get("backtesting", "start_date") or "2022-01-01"

    print(f"[RL] Evaluando en periodo test: {test_start} → hoy...")
    df_raw = yf.Ticker(ticker).history(start=test_start)
    df_raw = df_raw[["Open", "High", "Low", "Close", "Volume"]]
    df     = calculate_all_indicators(df_raw.copy()).dropna()

    if len(df) < window + horizon + 10:
        logger.warning("Datos de test insuficientes para evaluación RL")
        return {}

    prices   = df["Close"].values.astype(np.float64)
    feat_mat = df[features_list].values.astype(np.float32)
    n_bars   = len(df) - window - horizon

    positions = []
    returns   = []
    signals   = []

    agent.policy.eval()
    with torch.no_grad():
        for i in range(n_bars):
            chunk = feat_mat[i : i + window]
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(chunk).astype(np.float32)
            x_t = torch.FloatTensor(scaled).unsqueeze(0).to(agent.device)

            action, _ = agent.policy(x_t)
            pos = float(action.cpu().item())

            t     = i + window
            t_fut = min(t + horizon, len(prices) - 1)
            ret   = (prices[t_fut] - prices[t]) / prices[t] * 100

            # Mapear posición a señal (misma lógica de umbrales)
            if pos >= strong_thr:
                sig = "COMPRA_FUERTE"
            elif pos >= lstm_thr:
                sig = "COMPRA"
            elif pos <= (1 - strong_thr):
                sig = "VENDE_FUERTE"
            elif pos <= (1 - lstm_thr):
                sig = "VENDE"
            else:
                sig = "ESPERA"

            positions.append(pos)
            returns.append(ret)
            signals.append(sig)

    # Métricas
    actionable_mask = [s in {"COMPRA", "COMPRA_FUERTE", "VENDE", "VENDE_FUERTE"} for s in signals]
    trade_rets = []
    correct    = 0

    for i, (sig, ret) in enumerate(zip(signals, returns)):
        if sig in {"COMPRA", "COMPRA_FUERTE"}:
            is_ok = ret >= get("model", "target_min_pct") * 100
            trade_rets.append(ret)
            correct += int(is_ok)
        elif sig in {"VENDE", "VENDE_FUERTE"}:
            is_ok = ret < get("model", "target_min_pct") * 100
            trade_rets.append(-ret)
            correct += int(is_ok)

    n_act     = len(trade_rets)
    hit_rate  = correct / n_act if n_act else 0.0
    total_ret = sum(trade_rets)
    sharpe    = _sharpe(trade_rets)
    sortino   = _sortino(trade_rets)
    max_dd    = _max_drawdown(trade_rets)

    from collections import Counter
    sig_counts = Counter(signals)

    result = {
        "ticker":          ticker,
        "n_bars":          n_bars,
        "actionable":      n_act,
        "hit_rate":        round(hit_rate, 4),
        "total_return":    round(total_ret, 2),
        "sharpe":          round(sharpe, 3),
        "sortino":         round(sortino, 3),
        "max_drawdown":    round(max_dd, 2),
        "avg_position":    round(float(np.mean(positions)), 3),
        "signal_counts":   dict(sig_counts),
    }

    if verbose:
        w = 60
        print(f"\n{'='*w}")
        print(f"  EVALUACIÓN RL  {ticker}  |  {test_start} → hoy")
        print(f"{'='*w}")
        print(f"  Barras evaluadas   : {n_bars}")
        print(f"  Accionables        : {n_act}")
        print(f"  Hit rate           : {hit_rate:.1%}")
        print(f"  Retorno acumulado  : {total_ret:+.2f}%")
        print(f"  Sharpe ratio       : {sharpe:.3f}")
        print(f"  Sortino ratio      : {sortino:.3f}")
        print(f"  Max drawdown       : {max_dd:.2f}%")
        print(f"  Posición media     : {float(np.mean(positions)):.3f}")
        print(f"  Señales            : CF={sig_counts.get('COMPRA_FUERTE',0)} "
              f"C={sig_counts.get('COMPRA',0)} "
              f"E={sig_counts.get('ESPERA',0)} "
              f"V={sig_counts.get('VENDE',0)} "
              f"VF={sig_counts.get('VENDE_FUERTE',0)}")
        print(f"{'='*w}\n")

    return result


# ── Métricas ───────────────────────────────────────────────────────────────────

def _sharpe(rets: list, periods: int = 252) -> float:
    r = np.array(rets)
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods))


def _sortino(rets: list, periods: int = 252) -> float:
    r = np.array(rets)
    if len(r) < 2:
        return 0.0
    downside = r[r < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float(r.mean() * np.sqrt(periods)) if r.mean() > 0 else 0.0
    return float(r.mean() / downside.std() * np.sqrt(periods))


def _max_drawdown(rets: list) -> float:
    if not rets:
        return 0.0
    equity = np.cumprod(1 + np.array(rets) / 100)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    return float(dd.min() * 100)
