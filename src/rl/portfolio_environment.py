"""
PortfolioTradingEnv — entorno multi-activo para el agente PPO de portfolio.

Estado:  (n_tickers, window, n_features) — ventana de cada ticker escalada
         independientemente con MinMaxScaler per-window.

Acción:  vector (n_tickers,) ∈ simplex — pesos de asignación entre tickers.
         Suma = 1. Sin cash — el agente siempre está 100% invertido.
         El market timing lo manejan los modelos individuales de cada ticker.

Reward (relative):
  reward = portfolio_ret - equal_weight_ret - tc
  Fuerza al agente a SUPERAR el equal-weight, no solo a no perder.

Reward (simple):
  reward = portfolio_ret - tc

El entorno recibe arrays pre-alineados (mismas fechas) para todos los tickers.
La alineación la hace el trainer antes de instanciar el entorno.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def project_weights(weights: np.ndarray, max_w: float, n: int) -> np.ndarray:
    """
    Proyecta pesos al simplex con cota superior max_w por ticker.

    Algoritmo correcto para redistribuir el exceso cuando un ticker domina:
      1. Normalizar al simplex
      2. Clipar los que superan max_w
      3. Redistribuir el exceso entre los que no están capeados.
         Si todos los no-capeados tienen peso 0, distribuir igualmente.
      4. Repetir hasta convergencia.

    Ejemplo: XOM=100% → XOM=40%, restantes=60%/8 = 7.5% cada uno.
    """
    w = np.array(weights, dtype=np.float64)
    w = np.clip(w, 0.0, 1.0)

    for _ in range(50):
        total = w.sum()
        if total < 1e-10:
            return np.ones(n, dtype=np.float32) / n
        w /= total

        over     = w > max_w + 1e-9
        if not over.any():
            break

        excess   = (w[over] - max_w).sum()
        w[over]  = max_w

        under    = ~over
        under_sum = w[under].sum()
        if under_sum < 1e-10:
            # Todos los no-capeados son 0 → distribuir igualmente
            w[under] = excess / under.sum()
        else:
            w[under] += excess * w[under] / under_sum

    w = np.maximum(w, 0.0)
    return (w / w.sum()).astype(np.float32)


class PortfolioTradingEnv:
    """Entorno de trading multi-activo para el agente PPO de portfolio."""

    def __init__(
        self,
        prices:               np.ndarray,
        features:             np.ndarray,
        tickers:              list[str],
        window:               int               = 40,
        episode_len:          int               = 252,
        transaction_cost:     float             = 0.0025,
        max_single_weight:    float             = 0.40,
        reward_mode:          str               = "relative",
        sortino_lambda:       float             = 2.0,
        concentration_lambda: float             = 0.02,
        soft_max_weight:      float             = 0.25,
        signals:              np.ndarray | None = None,
    ):
        """
        Args:
            prices:               (n_dates, n_tickers) — precios de cierre alineados
            features:             (n_dates, n_tickers, n_features) — features alineadas
            tickers:              lista de símbolos en el mismo orden que los arrays
            signals:              (n_dates, n_tickers) — prob_up de cada modelo individual.
                                  Si se proporciona, se añade como feature extra al estado.
            concentration_lambda: penaliza pesos individuales > soft_max_weight
                                  → evita concentrar todo en un solo ticker (tipo XOM=80%)
            soft_max_weight:      umbral suave por ticker antes de activar la penalización
                                  (por debajo: sin penalización; por encima: penalización cuadrática)
        """
        self.prices     = prices.astype(np.float64)
        self.features   = features.astype(np.float32)
        self.tickers    = tickers
        self.n_tickers  = len(tickers)
        self.n_dates    = prices.shape[0]
        self.n_features = features.shape[2]

        # Señales individuales: (n_dates, n_tickers) en [0,1]
        # Se añaden como columna extra al estado tras el escalado MinMax
        self.signals          = signals
        self.n_features_total = self.n_features + (1 if signals is not None else 0)

        self.window               = window
        self.episode_len          = episode_len
        self.tc                   = transaction_cost
        self.max_w                = max_single_weight
        self.reward_mode          = reward_mode
        self.sortino_lambda       = sortino_lambda
        self.concentration_lambda = concentration_lambda
        self.soft_max_weight      = soft_max_weight

        self.t       = None
        self.t_end   = None
        self.weights = None  # pesos actuales (n_tickers,)

    # ── API pública ────────────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        max_start = self.n_dates - self.episode_len - 1
        self.t     = np.random.randint(self.window, max_start)
        self.t_end = self.t + self.episode_len
        self.weights = np.ones(self.n_tickers, dtype=np.float32) / self.n_tickers
        return self._get_state()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """
        action: (n_tickers,) — pesos propuestos, deben sumar 1.
        """
        new_weights = self._clip_and_renorm(action)

        # Retornos log de cada ticker en este paso
        price_now  = self.prices[self.t,     :]
        price_next = self.prices[self.t + 1, :]
        log_rets   = np.log(price_next / (price_now + 1e-10))

        portfolio_ret = float(np.dot(new_weights, log_rets))
        tc_cost       = float(self.tc * np.abs(new_weights - self.weights).sum())
        net_ret       = portfolio_ret - tc_cost

        if self.reward_mode == "relative":
            eq_ret = float(np.mean(log_rets))
            reward = net_ret - eq_ret
        elif self.reward_mode == "sortino":
            downside = min(net_ret, 0.0)
            reward   = net_ret - self.sortino_lambda * downside ** 2
        else:
            reward = net_ret

        # ── Concentration penalty — evita concentrar todo en un solo ticker
        # Penaliza cuadráticamente cada peso que supere soft_max_weight.
        # Ejemplo: XOM=80%, soft_max=25% → penalty = λ × (0.55)² × 1 ticker
        if self.concentration_lambda > 0.0:
            for w_i in new_weights:
                excess = max(0.0, float(w_i) - self.soft_max_weight)
                reward -= self.concentration_lambda * excess ** 2

        self.weights = new_weights.copy()
        self.t      += 1
        done         = self.t >= self.t_end

        next_state = self._get_state() if not done else np.zeros(
            (self.n_tickers, self.window, self.n_features_total), dtype=np.float32
        )
        return next_state, reward, done, {
            "portfolio_ret": net_ret,
            "weights":       new_weights,
        }

    # ── Internos ───────────────────────────────────────────────────────────────

    def _get_state(self) -> np.ndarray:
        """
        Devuelve (n_tickers, window, n_features_total) escalado per-window.
        Si hay señales individuales, se añaden como columna extra (sin escalar,
        ya están en [0,1]) tras el MinMaxScaler de las features de mercado.
        """
        chunk = self.features[self.t - self.window : self.t]
        state = np.zeros(
            (self.n_tickers, self.window, self.n_features_total), dtype=np.float32
        )
        for i in range(self.n_tickers):
            ticker_chunk = chunk[:, i, :]
            scaler = MinMaxScaler()
            try:
                scaled = scaler.fit_transform(ticker_chunk).astype(np.float32)
            except Exception:
                scaled = ticker_chunk
            state[i, :, :self.n_features] = scaled

            # Columna extra: prob_up del modelo individual (mismo valor en toda la ventana)
            if self.signals is not None:
                state[i, :, self.n_features] = self.signals[self.t, i]
        return state

    def _clip_and_renorm(self, weights: np.ndarray) -> np.ndarray:
        return project_weights(weights, self.max_w, self.n_tickers)
