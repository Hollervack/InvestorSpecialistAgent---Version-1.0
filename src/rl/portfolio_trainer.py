"""
PortfolioTrainer — entrena el agente PPO multi-activo (Fase G1).

Pipeline:
  1. Carga los CSVs procesados de todos los tickers y los alinea por fecha
  2. Crea PortfolioTradingEnv con el periodo 2010-2021
  3. Training loop PPO: recolecta trayectoria → update
  4. Data augmentation: alterna episodios limpios y con ruido gaussiano
  5. Guarda el modelo con mejor recompensa media (últimas 10 épocas)
  6. Evaluación en 2022+ con métricas de portfolio: Sharpe, retorno, drawdown

Separación train/test:
  - Train: portfolio_rl.train_start → portfolio_rl.train_end  (2010-2021)
  - Test:  backtesting.start_date → hoy                       (2022+)
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from src.rl.portfolio_environment import PortfolioTradingEnv, project_weights
from src.rl.portfolio_policy import PortfolioActorCritic
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Pre-cómputo de señales individuales ───────────────────────────────────────

def _precompute_individual_signals(
    tickers:       list[str],
    features:      np.ndarray,   # (n_dates, n_tickers, n_features)
    features_list: list[str],
    window:        int,
) -> np.ndarray:
    """
    Ejecuta el ensemble de cada ticker sobre todo el periodo alineado y devuelve
    (n_dates, n_tickers) con prob_up ∈ [0,1]. Las primeras `window` filas = 0.5.

    Usa los modelos individuales ya entrenados (Transformer + XGBoost + meta-learner).
    Si un ticker no tiene modelos, se usa 0.5 (neutral).
    """
    from src.utils import config as cfg_module
    from src.backtesting.backtest import _load_ensemble_models, _build_windows
    from src.models.ensemble import ensemble_predict_batch
    from src.models.meta_learner import load_meta_learner
    from src.rl.rl_predictor import load_rl_agent, predict_rl_batch

    n_dates    = features.shape[0]
    n_tickers  = len(tickers)
    signals    = np.full((n_dates, n_tickers), 0.5, dtype=np.float32)

    for i, ticker in enumerate(tickers):
        logger.info("[G1 signals] Pre-computando señales individuales para %s...", ticker)
        try:
            cfg_module.load_config()["data"]["ticker"] = ticker

            # Cargar ensemble del ticker
            model_long, xgb_model, model_short = _load_ensemble_models(ticker)
            meta = load_meta_learner(ticker)
            rl_agent = load_rl_agent(ticker)

            # Construir todas las ventanas posibles desde index window hasta n_dates
            n_bars   = n_dates - window
            ticker_features = features[:, i, :]   # (n_dates, n_features)

            # Construir (n_bars, window, n_features) manualmente
            X_list = []
            from sklearn.preprocessing import MinMaxScaler
            for t in range(window, n_dates):
                chunk = ticker_features[t - window:t]
                sc = MinMaxScaler()
                try:
                    X_list.append(sc.fit_transform(chunk).astype(np.float32))
                except Exception:
                    X_list.append(chunk.astype(np.float32))
            X_batch = np.array(X_list)  # (n_bars, window, n_features)

            # Señales RL opcionales
            probs_rl = None
            if rl_agent is not None:
                try:
                    probs_rl = predict_rl_batch(rl_agent, X_batch)
                except Exception:
                    pass

            # Predicción ensemble
            probs = ensemble_predict_batch(
                model_long, xgb_model, X_batch,
                lstm_short=model_short,
                meta_learner=meta,
                probs_rl=probs_rl,
            )

            signals[window:, i] = probs.astype(np.float32)
            logger.info("[G1 signals] %s: %d señales pre-computadas", ticker, n_bars)

        except Exception as exc:
            logger.warning(
                "[G1 signals] %s sin modelos — usando 0.5 neutral: %s", ticker, exc
            )

    return signals

MODELS_DIR = "src/models"
PORTFOLIO_PREFIX = "PORTFOLIO_rl"


# ── Utilidades ─────────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_portfolio_config() -> dict:
    defaults = {
        "tickers":           ["GOOGL","AAPL","MSFT","AMZN","AVGO","NVDA","JPM","LLY","XOM"],
        "window":            40,
        "hidden_size":       256,
        "lstm_layers":       2,
        "episode_len":       252,
        "n_epochs":          500,
        "learning_rate":     3e-4,
        "clip_eps":          0.2,
        "value_coef":        0.5,
        "entropy_coef":      0.02,
        "ppo_epochs":        4,
        "batch_size":        32,
        "gamma":             0.99,
        "lam":               0.95,
        "transaction_cost":  0.0025,
        "max_single_weight":    0.40,
        "soft_max_weight":      0.25,
        "concentration_lambda": 0.02,
        "train_start":          "2010-01-01",
        "train_end":            "2021-12-31",
        "augmentation_noise":   0.003,
        "reward_mode":          "relative",
        "sortino_lambda":       2.0,
    }
    try:
        cfg = get("portfolio_rl") or {}
        if isinstance(cfg, dict):
            defaults.update({k: v for k, v in cfg.items() if v is not None})
    except Exception:
        pass
    return defaults


# ── Carga y alineación de datos ────────────────────────────────────────────────

def _load_aligned_data(
    tickers:     list[str],
    features_list: list[str],
    start_date:  str,
    end_date:    str,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Carga los CSVs procesados de todos los tickers, filtra al periodo indicado
    y los alinea en las fechas comunes.

    Returns:
        prices:   (n_dates, n_tickers)     — precios de cierre
        features: (n_dates, n_tickers, n_features) — features modelo
        dates:    DatetimeIndex común
    """
    dfs_close    = {}
    dfs_features = {}

    for ticker in tickers:
        csv_path = f"data/processed/{ticker.upper()}_processed.csv"
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CSV procesado no encontrado: {csv_path}\n"
                f"Ejecuta primero: python -m src.main train --ticker {ticker}"
            )
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        mask = (df.index >= start_date) & (df.index <= end_date)
        df   = df[mask]

        missing = [f for f in features_list if f not in df.columns]
        if missing:
            raise ValueError(f"{ticker}: features no encontradas en CSV: {missing}")

        dfs_close[ticker]    = df["Close"]
        dfs_features[ticker] = df[features_list]

    # Intersección de fechas comunes
    common = dfs_close[tickers[0]].index
    for t in tickers[1:]:
        common = common.intersection(dfs_close[t].index)
    common = common.sort_values()

    if len(common) < 300:
        raise ValueError(
            f"Sólo {len(common)} fechas comunes en {start_date}→{end_date}. "
            f"Revisa que todos los CSVs estén entrenados y actualizados."
        )

    n_dates    = len(common)
    n_tickers  = len(tickers)
    n_features = len(features_list)

    prices   = np.zeros((n_dates, n_tickers), dtype=np.float64)
    features = np.zeros((n_dates, n_tickers, n_features), dtype=np.float32)

    for i, ticker in enumerate(tickers):
        close  = dfs_close[ticker].reindex(common).ffill().values
        feats  = dfs_features[ticker].reindex(common).ffill().values
        prices[:, i]      = close
        features[:, i, :] = feats.astype(np.float32)

    logger.info(
        "Datos alineados | tickers=%d | fechas=%d | features=%d | %s → %s",
        n_tickers, n_dates, n_features,
        common.min().date(), common.max().date(),
    )
    return prices, features, common


# ── Entrenamiento ──────────────────────────────────────────────────────────────

def train_portfolio_agent(
    n_epochs: int | None = None,
    verbose:  bool = True,
) -> tuple["PortfolioAgent", str]:
    """
    Entrena el agente PPO de portfolio y guarda el mejor checkpoint.

    Returns:
        (agent, saved_path)
    """
    cfg           = _get_portfolio_config()
    features_list = get("model", "features")
    tickers       = cfg["tickers"]
    n_epochs      = n_epochs or cfg["n_epochs"]
    device        = _get_device()

    logger.info("Dispositivo Portfolio RL: %s", device)
    print(f"\n{'='*62}")
    print(f"  FASE G1 — Portfolio RL (PPO multi-activo)")
    print(f"  Tickers: {', '.join(tickers)}")
    print(f"  Dispositivo: {device}  |  Épocas: {n_epochs}")
    print(f"  Arquitectura: SharedLSTM({cfg['hidden_size']}×{cfg['lstm_layers']}) + CrossTicker")
    print(f"  Periodo train: {cfg['train_start']} → {cfg['train_end']}")
    print(f"{'='*62}\n")

    # 1. Cargar y alinear datos
    print(f"[G1] Cargando CSVs procesados de {len(tickers)} tickers...")
    prices, features, dates = _load_aligned_data(
        tickers, features_list, cfg["train_start"], cfg["train_end"]
    )
    min_required = cfg["window"] + cfg["episode_len"] + 2
    if len(dates) < min_required:
        raise ValueError(
            f"Fechas insuficientes: {len(dates)} (mínimo {min_required})"
        )
    print(f"[G1] Datos: {len(dates)} fechas | {len(tickers)} tickers | {features.shape[2]} features")

    # 2. Pre-computar señales individuales (prob_up de cada ensemble)
    print(f"[G1] Pre-computando señales individuales ({len(tickers)} tickers × {len(dates)} fechas)...")
    signals = _precompute_individual_signals(
        tickers, features, features_list, cfg["window"]
    )
    print(f"[G1] Señales listas — shape={signals.shape}, mean={signals.mean():.3f}")

    # 3. Entorno
    env = PortfolioTradingEnv(
        prices=prices,
        features=features,
        tickers=tickers,
        window=cfg["window"],
        episode_len=cfg["episode_len"],
        transaction_cost=cfg["transaction_cost"],
        max_single_weight=cfg["max_single_weight"],
        reward_mode=cfg["reward_mode"],
        sortino_lambda=cfg["sortino_lambda"],
        concentration_lambda=cfg["concentration_lambda"],
        soft_max_weight=cfg["soft_max_weight"],
        signals=signals,
    )

    # 4. Política y agente (n_features_total incluye la señal individual extra)
    n_features = env.n_features_total
    policy = PortfolioActorCritic(
        n_tickers=len(tickers),
        n_features=n_features,
        hidden_size=cfg["hidden_size"],
        n_layers=cfg["lstm_layers"],
    ).to(device)

    agent = PortfolioAgent(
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
    print(f"[G1] Parámetros entrenables: {n_params:,}")
    print(f"[G1] Episodio: {cfg['episode_len']} pasos | batch: {cfg['batch_size']} | PPO epochs: {cfg['ppo_epochs']}")
    print(f"[G1] max_single_weight={cfg['max_single_weight']} | tc={cfg['transaction_cost']} | reward={cfg['reward_mode']}\n")

    feat_mat = features.copy()

    # 4. Training loop
    best_reward     = -np.inf
    best_path       = None
    episode_rewards = []

    for epoch in range(1, n_epochs + 1):
        # Augmentación: alterna episodios limpios y con ruido
        if cfg["augmentation_noise"] > 0 and epoch % 2 == 0:
            noisy = feat_mat + np.random.normal(
                0, cfg["augmentation_noise"], feat_mat.shape
            ).astype(np.float32)
            env.features = np.clip(noisy, 0.0, None)
        else:
            env.features = feat_mat

        trajectory     = agent.collect_trajectory(env)
        episode_reward = float(trajectory["rewards"].sum())
        episode_rewards.append(episode_reward)

        losses = agent.update(
            trajectory,
            n_epochs=cfg["ppo_epochs"],
            batch_size=cfg["batch_size"],
        )

        if verbose and epoch % 20 == 0:
            avg_r  = float(np.mean(episode_rewards[-20:]))
            # Pesos medios del episodio
            w_mean = trajectory["actions"].mean(axis=0)
            top3   = sorted(zip(tickers, w_mean.tolist()), key=lambda x: -x[1])[:3]
            top3_str = " | ".join(f"{t}:{w:.2f}" for t, w in top3)
            print(
                f"  Epoch {epoch:4d}/{n_epochs}  "
                f"reward={episode_reward:+.5f}  avg20={avg_r:+.5f}  "
                f"top3=[{top3_str}]  "
                f"L_pol={losses['policy']:+.4f}  H={losses['entropy']:.4f}"
            )

        # Guardar mejor modelo
        recent_avg = float(np.mean(episode_rewards[-10:]))
        if recent_avg > best_reward:
            best_reward = recent_avg
            if best_path and os.path.exists(best_path):
                os.remove(best_path)
            best_path = agent.save()

    if best_path is None:
        best_path = agent.save()

    print(f"\n[G1] Entrenamiento completado.")
    print(f"[G1] Mejor recompensa media (últimas 10): {best_reward:+.5f}")
    print(f"[G1] Modelo guardado: {best_path}\n")
    return agent, best_path


# ── Evaluación ─────────────────────────────────────────────────────────────────

def evaluate_portfolio_agent(
    agent:   "PortfolioAgent",
    verbose: bool = True,
) -> dict:
    """
    Evalúa el agente en el periodo test (2022+).
    Métricas: retorno portfolio, Sharpe, Sortino, max drawdown, vs equal-weight B&H.
    """
    cfg           = _get_portfolio_config()
    features_list = get("model", "features")
    tickers       = cfg["tickers"]
    test_start    = get("backtesting", "start_date") or "2022-01-01"

    print(f"[G1] Evaluando en periodo test: {test_start} → hoy...")
    prices, features, dates = _load_aligned_data(
        tickers, features_list, test_start, "2099-01-01"
    )

    # Pre-computar señales individuales para el periodo test
    window     = cfg["window"]
    n_features = features.shape[2]
    signals_test = _precompute_individual_signals(
        tickers, features, features_list, window
    )
    n_features_total = n_features + 1  # +1 por la señal individual

    n_dates    = len(dates)
    n_tickers  = len(tickers)

    portfolio_rets = []
    weight_history = []

    agent.policy.eval()
    weights = np.ones(n_tickers, dtype=np.float32) / n_tickers

    with torch.no_grad():
        for t in range(window, n_dates - 1):
            chunk = features[t - window:t]
            from sklearn.preprocessing import MinMaxScaler
            state = np.zeros((n_tickers, window, n_features_total), dtype=np.float32)
            for i in range(n_tickers):
                sc = MinMaxScaler()
                try:
                    state[i, :, :n_features] = sc.fit_transform(chunk[:, i, :])
                except Exception:
                    state[i, :, :n_features] = chunk[:, i, :]
                state[i, :, n_features] = signals_test[t, i]  # señal individual

            state_t = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            new_weights, _ = agent.policy(state_t)
            new_weights = new_weights.squeeze(0).cpu().numpy()

            # Protección NaN
            if np.any(np.isnan(new_weights)):
                new_weights = np.ones(n_tickers, dtype=np.float32) / n_tickers

            # Aplicar las mismas constraints que durante training
            from src.rl.portfolio_environment import project_weights
            new_weights = project_weights(new_weights, cfg["max_single_weight"], n_tickers)

            price_now  = prices[t, :]
            price_next = prices[t + 1, :]
            log_rets   = np.log(price_next / (price_now + 1e-10))

            tc_cost  = cfg["transaction_cost"] * np.abs(new_weights - weights).sum()
            port_ret = float(np.dot(new_weights, log_rets)) - tc_cost

            if not np.isnan(port_ret):
                portfolio_rets.append(port_ret)
                weight_history.append(new_weights.copy())
            weights = new_weights

    r  = np.array(portfolio_rets)
    eq = np.cumprod(1.0 + r)

    # Equal-weight B&H
    bh_rets = np.log(prices[window + 1:, :] / prices[window:-1, :]).mean(axis=1)
    bh_eq   = np.cumprod(1.0 + bh_rets)

    total_ret    = float((eq[-1] - 1.0) * 100)
    bh_ret       = float((bh_eq[-1] - 1.0) * 100)
    sharpe       = _sharpe(r)
    sortino      = _sortino(r)
    max_dd       = _max_drawdown(r)
    avg_w        = np.array(weight_history).mean(axis=0)

    result = {
        "tickers":       tickers,
        "n_days":        len(r),
        "total_return":  round(total_ret, 2),
        "bh_return":     round(bh_ret, 2),
        "sharpe":        round(sharpe, 3),
        "sortino":       round(sortino, 3),
        "max_drawdown":  round(max_dd, 2),
        "avg_weights":   {t: round(float(w), 3) for t, w in zip(tickers, avg_w)},
    }

    if verbose:
        w = 64
        print(f"\n{'='*w}")
        print(f"  EVALUACIÓN PORTFOLIO G1  |  {test_start} → hoy")
        print(f"{'='*w}")
        print(f"  Días evaluados    : {len(r)}")
        print(f"  Retorno portfolio : {total_ret:+.2f}%")
        print(f"  Equal-weight B&H  : {bh_ret:+.2f}%")
        print(f"  Sharpe ratio      : {sharpe:.3f}")
        print(f"  Sortino ratio     : {sortino:.3f}")
        print(f"  Max drawdown      : {max_dd:.2f}%")
        print(f"\n  Asignación media:")
        for ticker, w_val in zip(tickers, avg_w):
            bar = "█" * int(w_val * 40)
            print(f"    {ticker:<6} {w_val:5.1%}  {bar}")
        print(f"{'='*w}\n")

    return result


def get_latest_portfolio_path() -> str | None:
    """Devuelve el path del modelo de portfolio más reciente."""
    pattern    = os.path.join(MODELS_DIR, f"{PORTFOLIO_PREFIX}_*.pt")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def load_portfolio_agent() -> "PortfolioAgent | None":
    """Carga el agente de portfolio más reciente desde disco."""
    path = get_latest_portfolio_path()
    if path is None:
        return None
    device = _get_device()
    ckpt   = torch.load(path, map_location=device, weights_only=True)
    policy = PortfolioActorCritic(
        n_tickers=ckpt["n_tickers"],
        n_features=ckpt["n_features"],
        hidden_size=ckpt["hidden_size"],
        n_layers=ckpt["n_layers"],
    )
    agent = PortfolioAgent(policy=policy, device=device)
    agent.load(path)
    logger.info("Portfolio RL cargado desde %s", path)
    return agent


# ── Agente PPO Portfolio ───────────────────────────────────────────────────────

class PortfolioAgent:
    """PPO para portfolio multi-activo con política Dirichlet."""

    def __init__(
        self,
        policy:        PortfolioActorCritic,
        device:        torch.device,
        clip_eps:      float = 0.2,
        value_coef:    float = 0.5,
        entropy_coef:  float = 0.02,
        lr:            float = 3e-4,
        gamma:         float = 0.99,
        lam:           float = 0.95,
        max_grad_norm: float = 0.3,
    ):
        self.policy        = policy.to(device)
        self.device        = device
        self.clip_eps      = clip_eps
        self.value_coef    = value_coef
        self.entropy_coef  = entropy_coef
        self.gamma         = gamma
        self.lam           = lam
        self.max_grad_norm = max_grad_norm
        self.optimizer     = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def collect_trajectory(self, env: PortfolioTradingEnv) -> dict:
        states, actions, rewards, values, log_probs, dones = [], [], [], [], [], []

        state = env.reset()
        done  = False

        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            dist    = self.policy.get_distribution(state_t)
            action  = dist.sample().squeeze(0)         # (n_tickers,)
            value   = self.policy.get_value(state_t)

            # Normalizar al simplex
            action_np = action.cpu().numpy().astype(np.float32)
            action_np = np.clip(action_np, 1e-6, 1.0)
            action_np = action_np / action_np.sum()

            # Aplicar constraints [min_w, max_w] ANTES de calcular log_prob
            # para garantizar consistencia PPO: old_lp y new_lp usan la misma acción
            action_constrained = env._clip_and_renorm(action_np)
            action_t = torch.FloatTensor(action_constrained).unsqueeze(0).to(self.device)
            log_p    = dist.log_prob(action_t).squeeze(0)

            next_state, reward, done, _ = env.step(action_constrained)

            states.append(state)
            actions.append(action_constrained)
            rewards.append(reward)
            values.append(float(value.cpu()))
            log_probs.append(float(log_p.cpu()))
            dones.append(done)

            state = next_state

        return {
            "states":    np.array(states,    dtype=np.float32),
            "actions":   np.array(actions,   dtype=np.float32),
            "rewards":   np.array(rewards,   dtype=np.float32),
            "values":    np.array(values,    dtype=np.float32),
            "log_probs": np.array(log_probs, dtype=np.float32),
            "dones":     np.array(dones,     dtype=bool),
        }

    def compute_gae(self, rewards, values, dones):
        T          = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae   = 0.0
        for t in reversed(range(T)):
            next_val = values[t + 1] if t + 1 < T else 0.0
            mask     = 0.0 if dones[t] else 1.0
            delta    = rewards[t] + self.gamma * next_val * mask - values[t]
            last_gae = delta + self.gamma * self.lam * mask * last_gae
            advantages[t] = last_gae
        return advantages, advantages + values

    def update(self, trajectory: dict, n_epochs: int = 4, batch_size: int = 32) -> dict:
        states    = torch.FloatTensor(trajectory["states"]).to(self.device)
        actions   = torch.FloatTensor(trajectory["actions"]).to(self.device)
        old_lps   = torch.FloatTensor(trajectory["log_probs"]).to(self.device)

        advantages, returns = self.compute_gae(
            trajectory["rewards"], trajectory["values"], trajectory["dones"]
        )
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns    = torch.FloatTensor(returns).to(self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T      = len(states)
        losses = {"policy": [], "value": [], "entropy": []}

        for _ in range(n_epochs):
            perm = torch.randperm(T)
            for start in range(0, T, batch_size):
                mb = perm[start:start + batch_size]
                if len(mb) < 2:
                    continue

                log_probs_new, vals_new, entropy = self.policy.evaluate_actions(
                    states[mb], actions[mb]
                )

                # Guardia NaN: si algún valor es inválido saltar este mini-batch
                if (torch.isnan(log_probs_new).any() or torch.isnan(vals_new).any()
                        or torch.isnan(entropy).any()):
                    continue

                ratio = torch.exp(
                    (log_probs_new - old_lps[mb]).clamp(-10.0, 10.0)  # clamp ratio explícito
                )
                surr1 = ratio * advantages[mb]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[mb]

                policy_loss  = -torch.min(surr1, surr2).mean()
                value_loss   = ((vals_new - returns[mb]) ** 2).mean()
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.value_coef   * value_loss
                    + self.entropy_coef * entropy_loss
                )

                if torch.isnan(loss):
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                losses["policy"].append(policy_loss.item())
                losses["value"].append(value_loss.item())
                losses["entropy"].append(-entropy_loss.item())

        return {k: float(np.mean(v)) for k, v in losses.items()}

    def save(self) -> str:
        ts   = datetime.now().strftime("%Y%m%d_%H%M")
        path = os.path.join(MODELS_DIR, f"{PORTFOLIO_PREFIX}_{ts}.pt")
        os.makedirs(MODELS_DIR, exist_ok=True)
        torch.save(
            {
                "state_dict":  self.policy.state_dict(),
                "n_tickers":   self.policy.n_tickers,
                "n_features":  self.policy.n_features,
                "hidden_size": self.policy.hidden_size,
                "n_layers":    self.policy.n_layers,
            },
            path,
        )
        return path

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["state_dict"])
        self.policy.eval()


# ── Métricas ───────────────────────────────────────────────────────────────────

def _sharpe(rets: np.ndarray, periods: int = 252) -> float:
    if len(rets) < 2 or rets.std() == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(periods))


def _sortino(rets: np.ndarray, periods: int = 252) -> float:
    if len(rets) < 2:
        return 0.0
    downside = rets[rets < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float(rets.mean() * np.sqrt(periods)) if rets.mean() > 0 else 0.0
    return float(rets.mean() / downside.std() * np.sqrt(periods))


def _max_drawdown(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    equity = np.cumprod(1.0 + rets)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    return float(dd.min() * 100)
