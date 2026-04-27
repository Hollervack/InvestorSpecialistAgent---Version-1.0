"""
PortfolioTradingEnv — entorno multi-activo para el agente PPO de portfolio.

Estado:  (n_tickers, window, n_features) — ventana de cada ticker escalada
         independientemente con MinMaxScaler per-window, igual que los modelos
         individuales de Fase F.

Acción:  vector (n_tickers + 1,) ∈ simplex — pesos de asignación por ticker
         más una fracción de cash. Suma = 1.

Reward (sortino):
  r_t = sum_i(w_i * log_ret_i) - tc * sum_i(|Δw_i|)
  reward = r_t - λ * min(r_t, 0)²

Reward (simple):
  reward = r_t

El entorno recibe arrays pre-alineados (mismas fechas) para todos los tickers.
La alineación la hace el trainer antes de instanciar el entorno.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class PortfolioTradingEnv:
    """Entorno de trading multi-activo para el agente PPO de portfolio."""

    def __init__(
        self,
        prices:            np.ndarray,
        features:          np.ndarray,
        tickers:           list[str],
        window:            int   = 40,
        episode_len:       int   = 252,
        transaction_cost:  float = 0.0025,
        max_single_weight: float = 0.40,
        max_cash_weight:   float = 0.25,
        reward_mode:       str   = "sortino",
        sortino_lambda:    float = 2.0,
    ):
        """
        Args:
            prices:   (n_dates, n_tickers) — precios de cierre alineados
            features: (n_dates, n_tickers, n_features) — features alineadas
            tickers:  lista de símbolos en el mismo orden que los arrays
        """
        self.prices     = prices.astype(np.float64)
        self.features   = features.astype(np.float32)
        self.tickers    = tickers
        self.n_tickers  = len(tickers)
        self.n_dates    = prices.shape[0]
        self.n_features = features.shape[2]

        self.window           = window
        self.episode_len      = episode_len
        self.tc               = transaction_cost
        self.max_w            = max_single_weight
        self.max_cash         = max_cash_weight
        self.reward_mode      = reward_mode
        self.sortino_lambda   = sortino_lambda

        self.t       = None
        self.t_end   = None
        self.weights = None  # pesos actuales (n_tickers + 1,)

    # ── API pública ────────────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        max_start = self.n_dates - self.episode_len - 1
        self.t     = np.random.randint(self.window, max_start)
        self.t_end = self.t + self.episode_len
        # Inicializar con pesos iguales (incluyendo cash)
        n = self.n_tickers + 1
        self.weights = np.ones(n, dtype=np.float32) / n
        return self._get_state()

    def step(self, action: np.ndarray) -> tuple[np.ndarray | None, float, bool, dict]:
        """
        action: (n_tickers + 1,) — pesos propuestos por el agente, deben sumar 1.
        """
        new_weights = self._clip_and_renorm(action)

        # Retornos log de cada ticker en este paso
        price_now  = self.prices[self.t,     :]
        price_next = self.prices[self.t + 1, :]
        log_rets   = np.log(price_next / (price_now + 1e-10))

        ticker_weights = new_weights[:self.n_tickers]
        portfolio_ret  = float(np.dot(ticker_weights, log_rets))
        tc_cost        = float(self.tc * np.abs(new_weights - self.weights).sum())
        net_ret        = portfolio_ret - tc_cost

        if self.reward_mode == "relative":
            # Exceso sobre equal-weight (9 tickers, sin cash).
            # Equal-weight baseline: media simple de los retornos.
            # Cash implícitamente penalizado (contribuye 0 al portfolio
            # pero la baseline usa el retorno completo de los tickers).
            eq_ret = float(np.mean(log_rets))
            reward = net_ret - eq_ret
        elif self.reward_mode == "sortino":
            downside = min(net_ret, 0.0)
            reward   = net_ret - self.sortino_lambda * downside ** 2
        else:
            reward = net_ret

        self.weights = new_weights.copy()
        self.t      += 1
        done         = self.t >= self.t_end

        next_state = self._get_state() if not done else np.zeros(
            (self.n_tickers, self.window, self.n_features), dtype=np.float32
        )
        return next_state, reward, done, {
            "portfolio_ret": net_ret,
            "weights":       new_weights,
        }

    # ── Internos ───────────────────────────────────────────────────────────────

    def _get_state(self) -> np.ndarray:
        """Devuelve (n_tickers, window, n_features) escalado per-window por ticker."""
        chunk = self.features[self.t - self.window : self.t]  # (window, n_tickers, n_features)
        state = np.zeros((self.n_tickers, self.window, self.n_features), dtype=np.float32)
        for i in range(self.n_tickers):
            ticker_chunk = chunk[:, i, :]  # (window, n_features)
            scaler = MinMaxScaler()
            try:
                state[i] = scaler.fit_transform(ticker_chunk).astype(np.float32)
            except Exception:
                state[i] = ticker_chunk  # fallback sin escalar
        return state

    def _clip_and_renorm(self, weights: np.ndarray) -> np.ndarray:
        """
        Clipa pesos y renormaliza para que sumen 1.

        Cash se clipa por separado a max_cash_weight ANTES de la renormalización
        general, evitando que la renorm preserve una posición de 100% cash cuando
        todos los tickers están a 0.
        """
        w = weights.copy().astype(np.float64)

        # 1. Aplicar tope de cash (último elemento) explícitamente
        w[self.n_tickers] = min(w[self.n_tickers], self.max_cash)

        # 2. Clipar tickers individuales
        w[:self.n_tickers] = np.clip(w[:self.n_tickers], 0.0, self.max_w)

        # 3. Asegurar inversión mínima: si los tickers suman menos que 1-max_cash,
        #    distribuir el mínimo de inversión proporcionalmente entre ellos
        min_invest = 1.0 - self.max_cash
        ticker_sum = w[:self.n_tickers].sum()
        if ticker_sum < min_invest:
            if ticker_sum < 1e-8:
                w[:self.n_tickers] = min_invest / self.n_tickers
            else:
                w[:self.n_tickers] *= (min_invest / ticker_sum)

        # 4. Renormalizar para que sume exactamente 1
        total = w.sum()
        if total < 1e-8:
            w = np.ones_like(w) / len(w)
        else:
            w /= total

        return w.astype(np.float32)
