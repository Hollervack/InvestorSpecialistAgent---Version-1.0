"""
PPOAgent — Proximal Policy Optimization con GAE-λ para trading.

Algoritmo (Schulman et al. 2017):
  1. Recolectar trayectoria (un episodio completo)
  2. Calcular ventajas con GAE-λ
  3. Optimizar el objetivo clippeado L^CLIP por `ppo_epochs` pasadas
  4. Guardar checkpoint del mejor episodio

Detalles de implementación para trading:
  - Beta distribution → posición siempre en (0, 1) sin clipping
  - GAE-λ suaviza la estimación de ventajas (reduce varianza sin sesgo excesivo)
  - Gradient clipping (max_norm=0.5) estabiliza el LSTM en series financieras
  - Adam con eps=1e-5 (recomendado para PPO con redes recurrentes)
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim

from src.rl.policy import LSTMActorCritic
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = "src/models"


class PPOAgent:
    """Agente PPO con política LSTM Actor-Critic y distribución Beta."""

    def __init__(
        self,
        policy:        LSTMActorCritic,
        device:        torch.device,
        clip_eps:      float = 0.2,
        value_coef:    float = 0.5,
        entropy_coef:  float = 0.01,
        lr:            float = 3e-4,
        gamma:         float = 0.99,
        lam:           float = 0.95,
        max_grad_norm: float = 0.5,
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

    # ── Recolección de trayectoria ─────────────────────────────────────────────

    @torch.no_grad()
    def collect_trajectory(self, env) -> dict:
        """
        Ejecuta un episodio completo y devuelve los datos de trayectoria.

        Returns:
            dict con states, actions, rewards, values, log_probs, dones (arrays numpy)
        """
        states, actions, rewards, values, log_probs, dones = [], [], [], [], [], []

        state = env.reset()
        done  = False

        while not done:
            # (1, window, n_features) → dispositivo
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            dist    = self.policy.get_distribution(state_t)
            action  = dist.sample().squeeze(0)
            log_p   = dist.log_prob(action).squeeze(0)
            value   = self.policy.get_value(state_t)

            action_np = float(action.cpu().clamp(1e-6, 1 - 1e-6))
            next_state, reward, done, _ = env.step(action_np)

            states.append(state)
            actions.append(action_np)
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

    # ── GAE ────────────────────────────────────────────────────────────────────

    def compute_gae(
        self,
        rewards:    np.ndarray,
        values:     np.ndarray,
        dones:      np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generalized Advantage Estimation (GAE-λ).

        Δ_t = r_t + γ·V(s_{t+1})·(1-done) - V(s_t)
        A_t = Σ_{l=0}^{T-t} (γλ)^l · Δ_{t+l}
        """
        T          = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae   = 0.0

        for t in reversed(range(T)):
            next_val = values[t + 1] if t + 1 < T else 0.0
            mask     = 0.0 if dones[t] else 1.0
            delta    = rewards[t] + self.gamma * next_val * mask - values[t]
            last_gae = delta + self.gamma * self.lam * mask * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    # ── Actualización PPO ──────────────────────────────────────────────────────

    def update(
        self,
        trajectory: dict,
        n_epochs:   int = 4,
        batch_size: int = 64,
    ) -> dict:
        """
        Objetivo clippeado de PPO con mini-batches.

        L = E[min(r·A, clip(r, 1-ε, 1+ε)·A)] - c_v·L_V + c_e·H
        """
        states    = torch.FloatTensor(trajectory["states"]).to(self.device)
        actions   = torch.FloatTensor(trajectory["actions"]).to(self.device)
        old_lps   = torch.FloatTensor(trajectory["log_probs"]).to(self.device)

        advantages, returns = self.compute_gae(
            trajectory["rewards"],
            trajectory["values"],
            trajectory["dones"],
        )
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns    = torch.FloatTensor(returns).to(self.device)

        # Normalizar ventajas: media=0, std=1 (reduce varianza del gradiente)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T = len(states)
        losses = {"policy": [], "value": [], "entropy": []}

        for _ in range(n_epochs):
            perm = torch.randperm(T)
            for start in range(0, T, batch_size):
                mb = perm[start : start + batch_size]
                if len(mb) < 2:
                    continue

                log_probs_new, vals_new, entropy = self.policy.evaluate_actions(
                    states[mb], actions[mb]
                )

                ratio = torch.exp(log_probs_new - old_lps[mb])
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

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                losses["policy"].append(policy_loss.item())
                losses["value"].append(value_loss.item())
                losses["entropy"].append(-entropy_loss.item())

        return {k: float(np.mean(v)) for k, v in losses.items()}

    # ── Persistencia ───────────────────────────────────────────────────────────

    def save(self, ticker: str) -> str:
        ts   = datetime.now().strftime("%Y%m%d_%H%M")
        path = os.path.join(MODELS_DIR, f"{ticker.upper()}_rl_{ts}.pt")
        os.makedirs(MODELS_DIR, exist_ok=True)
        torch.save(
            {
                "state_dict":  self.policy.state_dict(),
                "n_features":  self.policy.lstm.input_size,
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
