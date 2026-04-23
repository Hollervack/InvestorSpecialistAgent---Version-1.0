"""
LSTM Actor-Critic para PPO — Fase F.

Arquitectura:
  Entrada:   (batch, window, n_features)  — ventana escalada per-window
  LSTM:      n_layers capas, hidden_size unidades → último estado oculto (batch, hidden_size)
  Actor:     Linear → Tanh → Linear(2) → softplus+1 → Beta(α, β)
  Crítico:   Linear → Tanh → Linear(1) → V(s)

Por qué Beta distribution para el actor:
  - Espacio de acción (0, 1) completamente acotado sin necesidad de clipping
  - La media α/(α+β) es el tamaño de posición determinista para inferencia
  - La entropía H[Beta] fomenta la exploración sin salirse del dominio válido
  - Más natural que Gaussian + sigmoid para sizing de cartera

Por qué orthogonal init:
  - Reduce el gradiente explosivo en LSTMs profundas
  - PPO converge más estable con init ortogonal (Andrychowicz et al. 2021)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BetaMPS:
    """
    Distribución Beta compatible con MPS (Apple Silicon).

    El problema: torch.Beta.rsample() llama internamente a _sample_dirichlet,
    que NO está implementado en MPS. Solución sin fallback CPU:
      - Sampling:  Kumaraswamy (CDF inversa analítica con torch.rand)
      - log_prob:  fórmula exacta de Beta con lgamma (sí funciona en MPS)
      - entropy:   fórmula exacta de Beta con lgamma + digamma (sí en MPS)

    Kumaraswamy(a,b) ≈ Beta(a,b) para α,β > 1 (misma forma unimodal),
    lo que garantizan nuestros parámetros con softplus+1.
    """

    def __init__(self, alpha: torch.Tensor, beta: torch.Tensor):
        self.alpha = alpha
        self.beta  = beta

    def sample(self) -> torch.Tensor:
        u = torch.rand_like(self.alpha).clamp(1e-6, 1.0 - 1e-6)
        # Inverse CDF de Kumaraswamy: x = (1 - (1-u)^{1/β})^{1/α}
        return (1.0 - (1.0 - u).pow(1.0 / self.beta)).pow(1.0 / self.alpha)

    def rsample(self, sample_shape=torch.Size()) -> torch.Tensor:
        return self.sample()

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(1e-6, 1.0 - 1e-6)
        return (
            torch.lgamma(self.alpha + self.beta)
            - torch.lgamma(self.alpha)
            - torch.lgamma(self.beta)
            + (self.alpha - 1.0) * torch.log(x)
            + (self.beta  - 1.0) * torch.log(1.0 - x)
        )

    def entropy(self) -> torch.Tensor:
        return (
            torch.lgamma(self.alpha)
            + torch.lgamma(self.beta)
            - torch.lgamma(self.alpha + self.beta)
            - (self.alpha - 1.0) * torch.digamma(self.alpha)
            - (self.beta  - 1.0) * torch.digamma(self.beta)
            + (self.alpha + self.beta - 2.0) * torch.digamma(self.alpha + self.beta)
        )


class LSTMActorCritic(nn.Module):
    """LSTM Actor-Critic compartido para PPO con distribución Beta."""

    def __init__(
        self,
        n_features:  int,
        hidden_size: int = 128,
        n_layers:    int = 2,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers    = n_layers

        # ── Backbone LSTM compartido ───────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # ── Actor: parámetros de distribución Beta ─────────────────────────
        # Salida: [log_alpha_raw, log_beta_raw] → softplus+1 → (α, β) > 1
        # Añadir 1 garantiza que la distribución sea unimodal (no en forma de U)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

        # ── Crítico: estimación de V(s) ────────────────────────────────────
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    # ── Init ───────────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "lstm" in name and "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "lstm" in name and "bias" in name:
                nn.init.zeros_(p)
            elif "weight" in name:
                nn.init.orthogonal_(p, gain=0.01)
            elif "bias" in name:
                nn.init.zeros_(p)

    # ── Codificador ────────────────────────────────────────────────────────────

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, window, n_features) → (batch, hidden_size)"""
        out, _ = self.lstm(x)
        return out[:, -1, :]  # último estado oculto

    # ── Distribución Beta ──────────────────────────────────────────────────────

    def _get_beta_params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw   = self.actor(h)                              # (batch, 2)
        alpha = nn.functional.softplus(raw[:, 0]) + 1.0   # α > 1
        beta  = nn.functional.softplus(raw[:, 1]) + 1.0   # β > 1
        return alpha, beta

    def get_distribution(self, x: torch.Tensor) -> Beta:
        """Devuelve la distribución Beta del actor para el estado x."""
        h = self._encode(x)
        alpha, beta = self._get_beta_params(h)
        return BetaMPS(alpha, beta)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve la estimación de valor V(s) para el estado x."""
        h = self._encode(x)
        return self.critic(h).squeeze(-1)

    # ── API principal ──────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inferencia determinista: devuelve (action_mean, value).

        action_mean = α / (α + β) — media de Beta, usada en producción sin exploración.
        """
        h = self._encode(x)
        alpha, beta = self._get_beta_params(h)
        action = alpha / (alpha + beta)           # media de Beta ∈ (0, 1)
        value  = self.critic(h).squeeze(-1)
        return action, value

    def evaluate_actions(
        self, x: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evalúa acciones tomadas — usado en el paso de actualización PPO.

        Returns:
            log_probs: (batch,)
            values:    (batch,)
            entropy:   (batch,)
        """
        h = self._encode(x)
        alpha, beta = self._get_beta_params(h)
        dist = BetaMPS(alpha, beta)

        # Clamping numérico para evitar log(0) en los extremos
        actions_clamped = actions.clamp(1e-6, 1.0 - 1e-6)
        log_probs = dist.log_prob(actions_clamped)
        entropy   = dist.entropy()
        value     = self.critic(h).squeeze(-1)

        return log_probs, value, entropy
