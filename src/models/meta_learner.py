"""
Meta-learner de stacking: LogisticRegression que aprende cuándo confiar
en Transformer-largo vs XGBoost vs Transformer-corto según el régimen
de mercado actual.

Reemplaza los pesos fijos [0.30, 0.55, 0.15] con una función aprendida:

  meta_features (8) = [prob_long, prob_xgb, prob_short,
                        vix, rsi, price_vs_ma200, ma50_vs_ma200, realized_vol]

  meta_features (9) = [prob_long, prob_xgb, prob_short,
                        vix, rsi, price_vs_ma200, ma50_vs_ma200, realized_vol,
                        prob_rl]   ← Fase F: agente PPO (opcional)

  prob_up = LogisticRegression(meta_features)

Compatibilidad: si el modelo guardado tiene n_features_in_=8 y se pasa
`probs_rl`, el parámetro RL se ignora automáticamente (backward compatible).
Solo los modelos reentrenados después de train-rl usarán 9 features.

Persistencia: src/models/{TICKER}_meta_{YYYYMMDD_HHMM}.pkl
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = "src/models"

# Índices de features de régimen en el vector de features (orden del config)
# Close=0, Volume=1, RSI=2, ..., vix=16, ..., price_vs_ma200=25, ma50_vs_ma200=26,
# ..., realized_vol=29
_REGIME_IDX = {
    "rsi":            2,
    "vix":            16,
    "price_vs_ma200": 25,
    "ma50_vs_ma200":  26,
    "realized_vol":   29,
}


# ── Versionado ────────────────────────────────────────────────────────────────

def _meta_filename(ticker: str) -> str:
    """Genera la ruta de destino para un nuevo meta-learner con timestamp."""
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return os.path.join(MODELS_DIR, f"{ticker.upper()}_meta_{ts}.pkl")


def get_latest_meta_path(ticker: str) -> str | None:
    """Devuelve la ruta del meta-learner más reciente, o None si no existe."""
    pattern    = os.path.join(MODELS_DIR, f"{ticker.upper()}_meta_*.pkl")
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


# ── Construcción de meta-features ────────────────────────────────────────────

def build_meta_features(
    probs_long:  np.ndarray,
    probs_xgb:   np.ndarray,
    X_lstm:      np.ndarray,
    probs_short: np.ndarray | None = None,
    probs_rl:    np.ndarray | None = None,
) -> np.ndarray:
    """
    Construye la matriz de meta-features para el LogisticRegression.

    Args:
        probs_long:  (n,) probabilidades del Transformer-largo.
        probs_xgb:   (n,) probabilidades de XGBoost.
        X_lstm:      (n, window, n_features) ventanas normalizadas.
        probs_short: (n,) probabilidades del Transformer-corto (opcional).
        probs_rl:    (n,) posiciones del agente PPO (opcional, Fase F).

    Returns:
        (n, 8) sin RL  o  (n, 9) con RL
        [prob_long, prob_xgb, prob_short, rsi, vix, price_vs_ma200,
         ma50_vs_ma200, realized_vol, (prob_rl)]
    """
    last_day = X_lstm[:, -1, :]  # (n, n_features) — estado del mercado hoy

    n_features = last_day.shape[1]
    def _col(idx: int) -> np.ndarray:
        if idx < n_features:
            return last_day[:, idx]
        logger.warning("Índice de feature %d fuera de rango (%d features)", idx, n_features)
        return np.zeros(len(last_day))

    p_short = probs_short if probs_short is not None else np.zeros(len(probs_long))

    columns = [
        probs_long,
        probs_xgb,
        p_short,
        _col(_REGIME_IDX["rsi"]),
        _col(_REGIME_IDX["vix"]),
        _col(_REGIME_IDX["price_vs_ma200"]),
        _col(_REGIME_IDX["ma50_vs_ma200"]),
        _col(_REGIME_IDX["realized_vol"]),
    ]

    if probs_rl is not None:
        columns.append(probs_rl)
        logger.debug("Meta-features: 9 columnas (incluye prob_rl del agente PPO)")

    return np.column_stack(columns)


# ── Entrenamiento ─────────────────────────────────────────────────────────────

def train_meta_learner(
    probs_long:  np.ndarray,
    probs_xgb:   np.ndarray,
    X_lstm:      np.ndarray,
    y:           np.ndarray,
    ticker:      str,
    probs_short: np.ndarray | None = None,
    probs_rl:    np.ndarray | None = None,
) -> tuple:
    """
    Entrena el meta-learner de stacking sobre las predicciones del conjunto de test.

    El meta-learner aprende cuándo el régimen de mercado favorece más al
    Transformer (patrones temporales) vs XGBoost (interacciones tabulares)
    y, si está disponible, al agente PPO (Fase F).

    Args:
        probs_long/xgb/short: predicciones de cada modelo base sobre el test set.
        X_lstm:                ventanas del test set (n, window, n_features).
        y:                     etiquetas reales del test set.
        ticker:                símbolo del activo.
        probs_rl:              (n,) posiciones del agente PPO (opcional, Fase F).

    Returns:
        (meta_model, scaler, saved_path)
    """
    ticker = ticker.upper()

    X_meta = build_meta_features(probs_long, probs_xgb, X_lstm, probs_short, probs_rl)

    # Escalar meta-features (necesario para LR — las probs ya están en [0,1]
    # pero las features de régimen tienen escalas distintas)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_meta)

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )
    model.fit(X_scaled, y)

    preds    = model.predict(X_scaled)
    accuracy = float((preds == y).mean())
    logger.info(
        "Meta-learner entrenado | ticker=%s | samples=%d | accuracy=%.2f%%",
        ticker, len(y), accuracy * 100,
    )

    # Log de coeficientes para interpretabilidad
    feature_names = ["prob_long", "prob_xgb", "prob_short",
                     "rsi", "vix", "price_vs_ma200", "ma50_vs_ma200", "realized_vol"]
    if probs_rl is not None:
        feature_names.append("prob_rl")
    coefs = model.coef_[0]
    for name, coef in zip(feature_names, coefs):
        logger.info("  %-20s  coef=%+.4f", name, coef)

    save_path = _meta_filename(ticker)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, save_path)
    logger.info("Meta-learner guardado en %s", save_path)

    return model, scaler, save_path


# ── Inferencia ────────────────────────────────────────────────────────────────

def load_meta_learner(ticker: str) -> tuple | None:
    """
    Carga el meta-learner más reciente.

    Returns:
        (model, scaler) o None si no existe ningún meta-learner guardado.
    """
    path = get_latest_meta_path(ticker)
    if path is None:
        logger.debug("No se encontró meta-learner para %s — usando pesos fijos", ticker)
        return None
    logger.info("Cargando meta-learner desde %s", path)
    data = joblib.load(path)
    return data["model"], data["scaler"]


def meta_predict(
    model,
    scaler,
    probs_long:  np.ndarray,
    probs_xgb:   np.ndarray,
    X_lstm:      np.ndarray,
    probs_short: np.ndarray | None = None,
    probs_rl:    np.ndarray | None = None,
) -> np.ndarray:
    """
    Genera predicciones del meta-learner (probas de clase 1).

    Backward compatible: si el modelo guardado tiene n_features_in_=8
    y se pasa probs_rl, el parámetro RL se ignora automáticamente.

    Returns:
        (n,) probabilidades combinadas aprendidas.
    """
    n_model_features = getattr(model, "n_features_in_", 8)
    use_rl = probs_rl is not None and n_model_features >= 9

    X_meta   = build_meta_features(
        probs_long, probs_xgb, X_lstm, probs_short,
        probs_rl=probs_rl if use_rl else None,
    )
    X_scaled = scaler.transform(X_meta)
    return model.predict_proba(X_scaled)[:, 1]
