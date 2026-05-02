"""
G2 — Continual Learning para el agente de portfolio.

El agente G1 ya entrenado se actualiza diariamente con datos recientes
usando EWC (Elastic Weight Consolidation) para no olvidar lo aprendido.

Flujo de uso:
  1. Una vez tras G1 training:
       python -m src.main portfolio-init-ewc

  2. Diariamente (en el scheduler o manual):
       python -m src.main portfolio-update

Prerequisito para portfolio-update:
  Los CSVs procesados deben estar actualizados. Si no lo están:
       python -m src.main train --ticker TICKER  (para cada ticker)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import torch

from src.rl.ewc import EWC
from src.rl.portfolio_environment import PortfolioTradingEnv
from src.rl.portfolio_trainer import (
    MODELS_DIR,
    PortfolioAgent,
    _get_device,
    _get_portfolio_config,
    _load_aligned_data,
    _precompute_individual_signals,
    load_portfolio_agent,
)
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

EWC_PATH = os.path.join(MODELS_DIR, "PORTFOLIO_ewc_latest.pt")


# ── Init EWC ──────────────────────────────────────────────────────────────────

def init_ewc(fisher_samples: int | None = None) -> None:
    """
    Computa la Fisher Information Matrix sobre los datos de training G1
    y guarda el estado EWC en disco.

    Ejecutar una sola vez tras completar train-portfolio-rl.
    Tarda varios minutos (equivale a n_samples forward + backward passes).
    """
    cfg          = _get_portfolio_config()
    cl_cfg       = get("continual_learning") or {}
    ewc_lambda   = float(cl_cfg.get("ewc_lambda", 500.0))
    n_samples    = int(fisher_samples or cl_cfg.get("fisher_samples", 100))
    features_list = get("model", "features")
    device       = _get_device()

    print(f"\n{'='*62}")
    print(f"  G2 — Init EWC (Fisher Information Matrix)")
    print(f"  λ={ewc_lambda}  |  muestras={n_samples}  |  dispositivo={device}")
    print(f"{'='*62}\n")

    # 1. Cargar el agente G1 entrenado
    agent = load_portfolio_agent()
    if agent is None:
        raise RuntimeError(
            "No hay modelo Portfolio RL. Ejecuta primero:\n"
            "  python -m src.main train-portfolio-rl"
        )
    print("[G2-EWC] Agente G1 cargado.")

    # 2. Cargar datos de training G1 para estimar la Fisher sobre la misma distribución
    print(
        f"[G2-EWC] Cargando datos de training "
        f"({cfg['train_start']} → {cfg['train_end']})..."
    )
    prices, features, dates = _load_aligned_data(
        cfg["tickers"], features_list, cfg["train_start"], cfg["train_end"]
    )

    # 3. Pre-computar señales individuales (necesarias para el estado del entorno)
    print(f"[G2-EWC] Pre-computando señales individuales ({len(dates)} fechas)...")
    signals = _precompute_individual_signals(
        cfg["tickers"], features, features_list, cfg["window"]
    )

    # 4. Crear entorno con los datos de training
    episode_len = min(cfg["episode_len"], len(dates) - cfg["window"] - 2)
    env = PortfolioTradingEnv(
        prices=prices,
        features=features,
        tickers=cfg["tickers"],
        window=cfg["window"],
        episode_len=episode_len,
        transaction_cost=cfg["transaction_cost"],
        max_single_weight=cfg["max_single_weight"],
        reward_mode=cfg["reward_mode"],
        sortino_lambda=cfg["sortino_lambda"],
        signals=signals,
    )

    # 5. Computar Fisher
    print(f"[G2-EWC] Computando Fisher ({n_samples} muestras)...")
    ewc = EWC(agent.policy, device, ewc_lambda=ewc_lambda)
    ewc.compute_fisher(agent.policy, env, n_samples=n_samples)

    total_norm = sum(float(f.norm()) for f in ewc.fisher.values())
    n_params   = sum(p.numel() for p in ewc.fisher.values())
    print(f"[G2-EWC] Fisher norm total : {total_norm:.4f}")
    print(f"[G2-EWC] Parámetros cubiertos: {n_params:,}")

    # 6. Guardar estado EWC
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(ewc.state_dict(), EWC_PATH)
    print(f"[G2-EWC] Estado EWC guardado: {EWC_PATH}")
    print(
        f"\n  Listo para actualizaciones diarias.\n"
        f"  Ejecuta: python -m src.main portfolio-update\n"
    )


# ── PPO + EWC update ──────────────────────────────────────────────────────────

def _ppo_update_with_ewc(
    agent:      PortfolioAgent,
    trajectory: dict,
    ewc:        EWC,
    n_epochs:   int,
    batch_size: int,
) -> dict:
    """
    PPO update idéntico al de PortfolioAgent.update() pero con la
    penalización EWC sumada al loss para proteger el conocimiento G1.
    """
    states  = torch.FloatTensor(trajectory["states"]).to(agent.device)
    actions = torch.FloatTensor(trajectory["actions"]).to(agent.device)
    old_lps = torch.FloatTensor(trajectory["log_probs"]).to(agent.device)

    advantages, returns = agent.compute_gae(
        trajectory["rewards"], trajectory["values"], trajectory["dones"]
    )
    advantages = torch.FloatTensor(advantages).to(agent.device)
    returns    = torch.FloatTensor(returns).to(agent.device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    T      = len(states)
    losses: dict[str, list] = {"policy": [], "value": [], "entropy": [], "ewc": []}

    agent.policy.train()
    for _ in range(n_epochs):
        perm = torch.randperm(T)
        for start in range(0, T, batch_size):
            mb = perm[start:start + batch_size]
            if len(mb) < 2:
                continue

            log_probs_new, vals_new, entropy = agent.policy.evaluate_actions(
                states[mb], actions[mb]
            )
            if (torch.isnan(log_probs_new).any()
                    or torch.isnan(vals_new).any()
                    or torch.isnan(entropy).any()):
                continue

            ratio = torch.exp(
                (log_probs_new - old_lps[mb]).clamp(-10.0, 10.0)
            )
            surr1 = ratio * advantages[mb]
            surr2 = torch.clamp(
                ratio, 1 - agent.clip_eps, 1 + agent.clip_eps
            ) * advantages[mb]

            policy_loss  = -torch.min(surr1, surr2).mean()
            value_loss   = ((vals_new - returns[mb]) ** 2).mean()
            entropy_loss = -entropy.mean()
            ewc_penalty  = ewc.penalty(agent.policy)

            loss = (
                policy_loss
                + agent.value_coef   * value_loss
                + agent.entropy_coef * entropy_loss
                + ewc_penalty
            )
            if torch.isnan(loss):
                continue

            agent.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.policy.parameters(), agent.max_grad_norm
            )
            agent.optimizer.step()

            losses["policy"].append(policy_loss.item())
            losses["value"].append(value_loss.item())
            losses["entropy"].append(-entropy_loss.item())
            losses["ewc"].append(ewc_penalty.item())

    agent.policy.eval()
    return {k: float(np.mean(v)) if v else 0.0 for k, v in losses.items()}


# ── Daily update ───────────────────────────────────────────────────────────────

def daily_update(verbose: bool = True) -> dict:
    """
    Actualiza el agente portfolio con los datos más recientes usando EWC.

    1. Carga el último checkpoint G1 y el estado EWC
    2. Carga los últimos `update_window` días de trading desde los CSVs procesados
    3. Pre-computa señales individuales para esa ventana
    4. Corre PPO + EWC durante `n_ppo_epochs` épocas
    5. Guarda el checkpoint actualizado

    Prerequisito: los CSVs deben estar al día.
    Si no lo están, actualiza con: python -m src.main train --ticker TICKER
    """
    cfg           = _get_portfolio_config()
    cl_cfg        = get("continual_learning") or {}
    device        = _get_device()
    features_list = get("model", "features")
    tickers       = cfg["tickers"]

    update_window = int(cl_cfg.get("update_window", 60))
    n_ppo_epochs  = int(cl_cfg.get("n_ppo_epochs", 5))
    batch_size    = int(cl_cfg.get("batch_size", 16))

    print(f"\n{'='*62}")
    print(f"  G2 — Actualización continual (EWC)")
    print(f"  Ventana: {update_window}d  |  PPO epochs: {n_ppo_epochs}  |  batch: {batch_size}")
    print(f"  Dispositivo: {device}")
    print(f"{'='*62}\n")

    # 1. Cargar agente y estado EWC
    agent = load_portfolio_agent()
    if agent is None:
        raise RuntimeError(
            "No hay modelo Portfolio RL. Ejecuta primero:\n"
            "  python -m src.main train-portfolio-rl"
        )

    if not os.path.exists(EWC_PATH):
        raise RuntimeError(
            "No hay estado EWC. Ejecuta primero:\n"
            "  python -m src.main portfolio-init-ewc"
        )
    ewc_state = torch.load(EWC_PATH, map_location=device, weights_only=True)
    ewc       = EWC.from_state_dict(ewc_state, agent.policy, device)
    print(f"[G2] EWC cargado — λ={ewc.ewc_lambda}")

    # 2. Calcular ventana de datos recientes
    # _load_aligned_data requiere ≥300 fechas comunes internamente.
    # Cargamos ≥450 días calendario (≈315 trading days) para pasar esa validación,
    # y luego recortamos al periodo reciente antes de crear el entorno.
    end_date      = datetime.today().strftime("%Y-%m-%d")
    load_calendar = max(450, int(update_window * 1.5))
    start_date    = (datetime.today() - timedelta(days=load_calendar)).strftime("%Y-%m-%d")

    print(f"[G2] Cargando datos: {start_date} → {end_date} (recortando a {update_window}d recientes)")
    prices, features, dates = _load_aligned_data(
        tickers, features_list, start_date, end_date
    )

    # Recortar al periodo reciente: ventana LSTM + update_window + buffer
    keep     = cfg["window"] + update_window + 10
    prices   = prices[-keep:]
    features = features[-keep:]
    dates    = dates[-keep:]

    min_required = cfg["window"] + 20
    if len(dates) < min_required:
        raise ValueError(
            f"Solo {len(dates)} fechas en la ventana reciente "
            f"(mínimo {min_required}). "
            f"Actualiza los CSVs con: python -m src.main train --ticker TICKER"
        )

    # 3. Pre-computar señales individuales para la ventana reciente
    print(f"[G2] Pre-computando señales individuales ({len(dates)} fechas)...")
    signals = _precompute_individual_signals(
        tickers, features, features_list, cfg["window"]
    )

    # 4. Crear entorno con la ventana reciente
    # Capear a update_window para entrenar solo en datos recientes, no en toda la historia cargada
    episode_len = min(update_window, len(dates) - cfg["window"] - 2)
    env = PortfolioTradingEnv(
        prices=prices,
        features=features,
        tickers=tickers,
        window=cfg["window"],
        episode_len=episode_len,
        transaction_cost=cfg["transaction_cost"],
        max_single_weight=cfg["max_single_weight"],
        reward_mode=cfg["reward_mode"],
        sortino_lambda=cfg["sortino_lambda"],
        signals=signals,
    )

    # 5. Recolectar trayectoria con la política actual
    print(f"[G2] Recolectando trayectoria ({episode_len} pasos)...")
    trajectory     = agent.collect_trajectory(env)
    episode_reward = float(trajectory["rewards"].sum())
    print(f"[G2] Recompensa episodio reciente: {episode_reward:+.5f}")

    # 6. PPO + EWC update
    print(f"[G2] Aplicando PPO+EWC ({n_ppo_epochs} épocas)...")
    losses = _ppo_update_with_ewc(agent, trajectory, ewc, n_ppo_epochs, batch_size)
    print(
        f"[G2] Losses — "
        f"policy={losses['policy']:+.4f}  "
        f"value={losses['value']:.4f}  "
        f"entropy={losses['entropy']:.4f}  "
        f"ewc={losses['ewc']:.4f}"
    )

    # 7. Guardar checkpoint actualizado
    saved_path = agent.save()
    print(f"[G2] Checkpoint actualizado: {saved_path}")

    result = {
        "date":           end_date,
        "episode_reward": round(episode_reward, 5),
        "n_dates":        len(dates),
        "losses":         losses,
        "saved_path":     saved_path,
    }

    if verbose:
        print(f"\n[G2] Actualización completada.\n")

    return result
