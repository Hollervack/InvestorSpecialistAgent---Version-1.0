"""
Portfolio Actor-Critic para PPO multi-activo — Fase G1.

Arquitectura:
  Entrada:   (batch, n_tickers, window, n_features)
  LSTM compartido (mismo peso para todos los tickers):
             (batch * n_tickers, window, n_features) → (batch * n_tickers, hidden)
  Cross-ticker: (batch, n_tickers * hidden) → (batch, n_tickers * hidden)
             aprende correlaciones inter-activo (cuándo rotar)
  Actor:     → Dirichlet(α₁..αₙ₊₁) sobre n_tickers + cash
  Crítico:   → V(s)

Por qué Dirichlet para portfolio:
  - Espacio de acción = simplex ∑wᵢ = 1, wᵢ ≥ 0 — exactamente lo que modela
  - α > 1 garantiza distribución unimodal (concentración, no dispersión)
  - Modo = (αᵢ-1)/(∑α-n) — determinista en inferencia sin exploración
  - Entropía H[Dir] promueve diversificación durante entrenamiento

DirichletMPS: sampling vía stick-breaking con BetaMPS (Kumaraswamy),
log_prob y entropy vía lgamma/digamma — todo MPS compatible.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rl.policy import BetaMPS


# ── Distribución Dirichlet compatible con MPS ──────────────────────────────────

class DirichletMPS:
    """
    Dirichlet(α) implementada sin aten::_sample_dirichlet.

    Sampling:  stick-breaking iterativo con BetaMPS (Kumaraswamy)
    log_prob:  fórmula exacta con lgamma (MPS OK)
    entropy:   fórmula exacta con lgamma + digamma (MPS OK)
    """

    def __init__(self, concentration: torch.Tensor):
        # concentration: (batch, n) — todos los valores > 0
        self.concentration = concentration

    def sample(self) -> torch.Tensor:
        alpha = self.concentration
        batch, n = alpha.shape
        samples   = torch.zeros_like(alpha)
        remaining = torch.ones(batch, device=alpha.device, dtype=alpha.dtype)

        for k in range(n - 1):
            alpha_k    = alpha[:, k]
            alpha_rest = alpha[:, k + 1:].sum(dim=1)
            v_k = BetaMPS(alpha_k, alpha_rest).sample().clamp(1e-6, 1.0 - 1e-6)
            samples[:, k] = remaining * v_k
            remaining     = remaining * (1.0 - v_k)

        samples[:, n - 1] = remaining.clamp(1e-8)
        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x     = x.clamp(1e-6, 1.0 - 1e-6)
        alpha = self.concentration
        log_norm = (
            torch.lgamma(alpha.sum(dim=-1))
            - torch.lgamma(alpha).sum(dim=-1)
        )
        log_x = ((alpha - 1.0) * torch.log(x)).sum(dim=-1)
        return log_norm + log_x

    def entropy(self) -> torch.Tensor:
        alpha     = self.concentration
        alpha_sum = alpha.sum(dim=-1)
        k         = alpha.shape[-1]
        return (
            torch.lgamma(alpha).sum(dim=-1)
            - torch.lgamma(alpha_sum)
            + (alpha_sum - k) * torch.digamma(alpha_sum)
            - ((alpha - 1.0) * torch.digamma(alpha)).sum(dim=-1)
        )


# ── Política ────────────────────────────────────────────────────────────────────

class PortfolioActorCritic(nn.Module):
    """
    LSTM compartido por ticker + capa cross-ticker + cabezas actor/crítico.

    El LSTM usa los mismos pesos para todos los tickers (weight sharing):
    aprende a codificar cualquier activo de la misma manera.
    La capa cross-ticker aprende las correlaciones entre activos.
    """

    def __init__(
        self,
        n_tickers:   int,
        n_features:  int,
        hidden_size: int = 256,
        n_layers:    int = 2,
    ):
        super().__init__()
        self.n_tickers   = n_tickers
        self.n_features  = n_features
        self.hidden_size = hidden_size
        self.n_layers    = n_layers

        cross_dim = n_tickers * hidden_size

        # ── LSTM compartido (weight sharing por ticker) ────────────────────────
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.1 if n_layers > 1 else 0.0,
        )

        # ── Cross-ticker: aprende correlaciones ───────────────────────────────
        self.cross = nn.Sequential(
            nn.Linear(cross_dim, cross_dim),
            nn.LayerNorm(cross_dim),
            nn.ReLU(),
        )

        # ── Actor: concentraciones Dirichlet (n_tickers, sin cash) ───────────
        # El agente decide CÓMO asignar entre tickers, no SI invertir.
        # Market timing lo manejan los modelos individuales.
        self.actor = nn.Sequential(
            nn.Linear(cross_dim, 128),
            nn.Tanh(),
            nn.Linear(128, n_tickers),
        )

        # ── Crítico: V(s) ──────────────────────────────────────────────────────
        self.critic = nn.Sequential(
            nn.Linear(cross_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "lstm" in name and "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "lstm" in name and "bias" in name:
                nn.init.zeros_(p)
            elif "weight" in name and p.dim() >= 2:
                nn.init.orthogonal_(p, gain=0.01)
            elif "bias" in name:
                nn.init.zeros_(p)

    # ── Codificador ────────────────────────────────────────────────────────────

    def _encode(self, state: torch.Tensor) -> torch.Tensor:
        """
        state: (batch, n_tickers, window, n_features)
        Returns: (batch, n_tickers * hidden_size) tras cross-ticker
        """
        batch = state.shape[0]
        # (batch * n_tickers, window, n_features)
        x = state.view(batch * self.n_tickers, state.shape[2], state.shape[3])
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]  # (batch * n_tickers, hidden_size)
        h = h.view(batch, self.n_tickers * self.hidden_size)
        return self.cross(h)

    # ── Distribución ───────────────────────────────────────────────────────────

    def get_distribution(self, state: torch.Tensor) -> DirichletMPS:
        h         = self._encode(state)
        alpha_raw = self.actor(h)
        alpha     = F.softplus(alpha_raw) + 1.0  # α > 1 → distribución unimodal
        return DirichletMPS(alpha)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(state)).squeeze(-1)

    # ── Inferencia determinista ────────────────────────────────────────────────

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inferencia sin exploración: devuelve (weights, value).

        Modo de Dirichlet = (αᵢ - 1) / (∑α - n), válido cuando ∀αᵢ > 1.
        Si algún αᵢ ≤ 1, fallback a softmax(α).
        """
        h         = self._encode(state)
        alpha_raw = self.actor(h)
        alpha     = F.softplus(alpha_raw) + 1.0
        n         = alpha.shape[-1]

        # Modo del Dirichlet
        mode = (alpha - 1.0) / (alpha.sum(dim=-1, keepdim=True) - n)
        mode = torch.clamp(mode, 0.0, 1.0)
        # Renormalizar por si hay errores numéricos
        mode = mode / mode.sum(dim=-1, keepdim=True).clamp(1e-8)

        value = self.critic(h).squeeze(-1)
        return mode, value

    # ── PPO update ─────────────────────────────────────────────────────────────

    def evaluate_actions(
        self,
        state:   torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        state:   (batch, n_tickers, window, n_features)
        actions: (batch, n_tickers) — pesos tomados (sin cash)
        Returns: log_probs (batch,), values (batch,), entropy (batch,)
        """
        h         = self._encode(state)
        alpha_raw = self.actor(h)
        alpha     = F.softplus(alpha_raw) + 1.0
        dist      = DirichletMPS(alpha)

        actions_c = actions.clamp(1e-6, 1.0 - 1e-6)
        # renormalizar para que sumen exactamente 1 (evitar errores numéricos)
        actions_c = actions_c / actions_c.sum(dim=-1, keepdim=True)

        log_probs = dist.log_prob(actions_c)
        entropy   = dist.entropy()
        value     = self.critic(h).squeeze(-1)

        return log_probs, value, entropy
