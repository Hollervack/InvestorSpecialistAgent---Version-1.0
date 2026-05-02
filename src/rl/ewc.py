"""
Elastic Weight Consolidation (EWC) — Fase G2.

Previene olvido catastrófico al actualizar el agente G1 con datos recientes.
Penaliza los cambios en los parámetros que fueron críticos durante el training G1.

L_total = L_PPO + (λ/2) * Σᵢ Fᵢ * (θᵢ − θ*ᵢ)²

  Fᵢ   = diagonal de la Fisher Information Matrix para el parámetro i
  θ*ᵢ  = pesos ancla del training G1 (fijos, nunca se actualizan)
  λ    = fuerza de regularización (ewc_lambda en config)

Referencia: Kirkpatrick et al. 2017 — "Overcoming catastrophic forgetting in
neural networks", PNAS. https://doi.org/10.1073/pnas.1611835114
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EWC:
    """
    Regularizador EWC para PortfolioActorCritic.

    Uso:
      1. ewc = EWC(policy, device, ewc_lambda)
      2. ewc.compute_fisher(policy, env, n_samples)   # una vez tras G1 training
      3. loss += ewc.penalty(policy)                  # en cada update diario
    """

    def __init__(
        self,
        policy:     nn.Module,
        device:     torch.device,
        ewc_lambda: float = 500.0,
    ) -> None:
        self.ewc_lambda = ewc_lambda
        self.device     = device

        # θ* — pesos ancla del training original; nunca se modifican
        self.anchors: dict[str, torch.Tensor] = {
            n: p.data.detach().clone()
            for n, p in policy.named_parameters()
            if p.requires_grad
        }
        self.fisher: dict[str, torch.Tensor] = {}

    # ── Estimación de la Fisher ────────────────────────────────────────────────

    def compute_fisher(
        self,
        policy:    nn.Module,
        env,
        n_samples: int = 100,
    ) -> None:
        """
        Estima la diagonal de la FIM mediante la aproximación empírica:

            Fᵢ ≈ E[(∂ log π(a|s) / ∂θᵢ)²]

        Se muestrea reseteando el entorno n_samples veces y propagando
        el gradiente de log π hacia atrás para acumular el cuadrado del gradiente.
        """
        policy.train()

        fisher_acc: dict[str, torch.Tensor] = {
            n: torch.zeros_like(p)
            for n, p in policy.named_parameters()
            if p.requires_grad
        }

        for _ in range(n_samples):
            state   = env.reset()
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            dist     = policy.get_distribution(state_t)
            action   = dist.sample()
            log_prob = dist.log_prob(action)

            policy.zero_grad()
            log_prob.sum().backward()

            for n, p in policy.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher_acc[n] += p.grad.data.pow(2)

        self.fisher = {
            n: (v / n_samples).detach().clone()
            for n, v in fisher_acc.items()
        }
        policy.zero_grad()
        policy.eval()

    # ── Penalización EWC ──────────────────────────────────────────────────────

    def penalty(self, policy: nn.Module) -> torch.Tensor:
        """
        Calcula la penalización EWC: (λ/2) * Σᵢ Fᵢ * (θᵢ − θ*ᵢ)²

        Retorna escalar 0.0 si Fisher no ha sido computada aún.
        """
        if not self.fisher:
            return torch.tensor(0.0, device=self.device)

        loss = torch.tensor(0.0, device=self.device)
        for n, p in policy.named_parameters():
            if p.requires_grad and n in self.fisher:
                anchor = self.anchors[n].to(self.device)
                fisher = self.fisher[n].to(self.device)
                loss   = loss + (fisher * (p - anchor).pow(2)).sum()

        return (self.ewc_lambda / 2.0) * loss

    # ── Serialización ─────────────────────────────────────────────────────────

    def state_dict(self) -> dict:
        """Serializa el estado EWC (lambda, anchors, Fisher) para guardar en disco."""
        return {
            "ewc_lambda": self.ewc_lambda,
            "anchors":    {n: t.cpu() for n, t in self.anchors.items()},
            "fisher":     {n: t.cpu() for n, t in self.fisher.items()},
        }

    @classmethod
    def from_state_dict(
        cls,
        state:  dict,
        policy: nn.Module,
        device: torch.device,
    ) -> "EWC":
        """Reconstruye un objeto EWC desde un checkpoint guardado."""
        obj            = cls(policy, device, ewc_lambda=state["ewc_lambda"])
        obj.anchors    = {n: t.to(device) for n, t in state["anchors"].items()}
        obj.fisher     = {n: t.to(device) for n, t in state["fisher"].items()}
        return obj
