"""
TradingEnv — entorno de trading compatible con el pipeline de inferencia existente.

State:  (window, n_features) — ventana escalada per-window con MinMaxScaler
        Idéntico al formato que reciben Transformer y XGBoost en producción.

Action: float [0, 1] — fracción de cartera a mantener en largo
        0 = todo en cash (equivale a VENDE_FUERTE)
        1 = 100% invertido (equivale a COMPRA_FUERTE)

Reward (modo 'sortino'):
  reward = position * log_ret
           - sortino_lambda * position * max(0, -log_ret)²
           - tc * |Δposition|

  El término Sortino penaliza el downside al cuadrado: pérdidas cuestan el doble
  que ganancias equivalentes → el agente aprende a ser más conservador en incertidumbre.

Reward (modo 'simple', default anterior):
  reward = position * log_ret - tc * |Δposition|
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class TradingEnv:
    """
    Entorno secuencial de trading para el agente PPO.

    Cada episodio es una ventana deslizante de `episode_len` días consecutivos
    sobre datos históricos. El estado en cada paso es la ventana de los últimos
    `window` días normalizada per-window, idéntica a lo que ve el Transformer
    en producción (sin data leakage).
    """

    def __init__(
        self,
        prices: np.ndarray,
        features: np.ndarray,
        window: int = 40,
        horizon: int = 3,
        transaction_cost: float = 0.0025,
        episode_len: int = 252,
        reward_mode: str = "simple",
        sortino_lambda: float = 2.0,
    ):
        """
        Args:
            prices:           (T,) precios de cierre.
            features:         (T, n_features) matrix de features sin escalar.
            window:           Días de contexto por estado.
            horizon:          Días hasta la recompensa (target_horizon del config).
            transaction_cost: Coste por cambio unitario de posición.
            episode_len:      Pasos por episodio (≈1 año = 252 días de mercado).
            reward_mode:      'simple' o 'sortino'.
            sortino_lambda:   Multiplicador de la penalización downside en modo sortino.
        """
        self.prices           = prices.astype(np.float64)
        self.features         = features.astype(np.float32)
        self.window           = window
        self.horizon          = horizon
        self.tc               = transaction_cost
        self.episode_len      = episode_len
        self.reward_mode      = reward_mode
        self.sortino_lambda   = sortino_lambda
        self.n_features       = features.shape[1]

        # Rango válido de arranque: necesitamos `window` días antes + `horizon` al final
        self.max_start = max(0, len(prices) - window - episode_len - horizon)

        self._pos         = 0.0
        self._step_idx    = 0
        self._ep_start    = 0

    # ── API pública ────────────────────────────────────────────────────────────

    def reset(self, start_idx: int | None = None) -> np.ndarray:
        """Reinicia el entorno. Devuelve el primer estado."""
        if start_idx is None:
            start_idx = np.random.randint(0, max(1, self.max_start + 1))
        self._ep_start = start_idx
        self._step_idx = 0
        self._pos      = 0.0
        return self._get_state()

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict]:
        """
        Ejecuta un paso del entorno.

        Args:
            action: posición target [0, 1].

        Returns:
            (next_state, reward, done, info)
        """
        action = float(np.clip(action, 0.0, 1.0))

        t     = self._ep_start + self._step_idx + self.window
        t_fut = min(t + self.horizon, len(self.prices) - 1)

        log_ret = (
            np.log(self.prices[t_fut] / self.prices[t])
            if self.prices[t] > 0
            else 0.0
        )

        delta_pos = abs(action - self._pos)

        if self.reward_mode == "sortino":
            # Penalización downside al cuadrado: pérdidas cuestan sortino_lambda × más
            downside_penalty = self.sortino_lambda * action * max(0.0, -log_ret) ** 2
            reward = action * log_ret - downside_penalty - self.tc * delta_pos
        else:
            reward = action * log_ret - self.tc * delta_pos

        self._pos       = action
        self._step_idx += 1
        done = self._step_idx >= self.episode_len

        next_state = (
            self._get_state()
            if not done
            else np.zeros((self.window, self.n_features), dtype=np.float32)
        )
        info = {
            "log_return": log_ret,
            "position":   action,
            "price":      self.prices[t],
        }
        return next_state, reward, done, info

    # ── Internos ───────────────────────────────────────────────────────────────

    def _get_state(self) -> np.ndarray:
        """Devuelve ventana actual escalada per-window. Forma: (window, n_features)."""
        t     = self._ep_start + self._step_idx
        chunk = self.features[t : t + self.window]          # (window, n_features)
        scaler = MinMaxScaler()
        return scaler.fit_transform(chunk).astype(np.float32)

    @property
    def n_steps(self) -> int:
        return self.episode_len
