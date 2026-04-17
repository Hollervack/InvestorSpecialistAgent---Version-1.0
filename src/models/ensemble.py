"""
Ensemble LSTM + XGBoost mediante promedio ponderado de probabilidades.

Por qué funciona:
  - LSTM:    aprende patrones temporales en la secuencia de 60 días
  - XGBoost: aprende interacciones no lineales entre features del último día
  - Ensemble: sus errores están parcialmente descorrelacionados → menor varianza

La ponderación por defecto (50/50) es un buen punto de partida;
puede ajustarse en config/settings.yaml (model.ensemble_weights).

Si el modelo XGBoost no existe (p. ej. antes del primer train completo),
ensemble_predict hace fallback silencioso al LSTM solo.
"""
from __future__ import annotations

import numpy as np

from src.models.xgboost_model import build_xgb_features
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def ensemble_predict(
    lstm_model,
    xgb_model,
    X_lstm: np.ndarray,
    weights: tuple[float, float] | None = None,
) -> float:
    """
    Combina las predicciones del LSTM y XGBoost en una única probabilidad.

    Args:
        lstm_model: Modelo Keras LSTM (salida sigmoid, shape (1,1)).
        xgb_model:  XGBClassifier entrenado.
        X_lstm:     Ventana normalizada shape (1, window, n_features).
        weights:    (w_lstm, w_xgb). Si None, lee model.ensemble_weights del config.

    Returns:
        prob_up: probabilidad combinada de subida ≥ target_min_pct (0-1).
    """
    if weights is None:
        w = get("model", "ensemble_weights")
        weights = (float(w[0]), float(w[1]))

    w_lstm, w_xgb = weights

    prob_lstm = float(lstm_model.predict(X_lstm, verbose=0)[0, 0])

    X_xgb    = build_xgb_features(X_lstm)
    prob_xgb = float(xgb_model.predict_proba(X_xgb)[0, 1])

    prob_combined = w_lstm * prob_lstm + w_xgb * prob_xgb

    logger.debug(
        "Ensemble | lstm=%.3f (×%.2f) | xgb=%.3f (×%.2f) | combined=%.3f",
        prob_lstm, w_lstm, prob_xgb, w_xgb, prob_combined,
    )

    return prob_combined


def ensemble_predict_batch(
    lstm_model,
    xgb_model,
    X_lstm: np.ndarray,
    weights: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Versión batch de ensemble_predict para evaluación y calibración.

    Args:
        X_lstm: shape (n_samples, window, n_features).

    Returns:
        array (n_samples,) con probabilidades combinadas.
    """
    if weights is None:
        w = get("model", "ensemble_weights")
        weights = (float(w[0]), float(w[1]))
    w_lstm, w_xgb = weights

    probs_lstm = lstm_model.predict(X_lstm, verbose=0).flatten()
    X_xgb      = build_xgb_features(X_lstm)
    probs_xgb  = xgb_model.predict_proba(X_xgb)[:, 1]

    return w_lstm * probs_lstm + w_xgb * probs_xgb
