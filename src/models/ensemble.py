"""
Ensemble Transformer-largo + XGBoost + Transformer-corto (opcional) mediante promedio ponderado.

Modelos:
  Transformer-largo  — patrones temporales de medio plazo (ventana principal)
  XGBoost            — interacciones no lineales entre features del último día
  Transformer-corto  — señales de momentum a corto plazo (opcional, ventana 20d)

Ambos Transformers se pasan como TransformerWrapper (mismo API que Keras):
  .predict(X, verbose=0) → np.ndarray (n, 1)
  .input_shape            → (None, seq_len, n_features)

La ponderación por defecto se lee de config model.ensemble_weights:
  [w_long, w_xgb, w_short]  (3 valores si el Transformer corto está disponible)
  [w_long, w_xgb]            (2 valores, se normalizan si el corto no existe)
"""
from __future__ import annotations

import numpy as np

from src.models.xgboost_model import build_xgb_features
from src.utils.config import get
from src.utils.logger import get_logger

# Import lazy para evitar dependencia circular en el módulo
def _meta_predict_fn():
    from src.models.meta_learner import meta_predict
    return meta_predict

logger = get_logger(__name__)


_ACC_THRESHOLD = 0.505  # Transformer debe superar este accuracy para contribuir al ensemble


def _transformer_weight(model, base_weight: float) -> float:
    """Devuelve 0.0 si el modelo no supera el umbral de accuracy; base_weight si sí."""
    if model is None:
        return 0.0
    val_acc = getattr(model, "val_acc", None)
    if val_acc is None:
        # Compatibilidad con modelos viejos sin val_acc guardado
        first = getattr(model, "wrappers", None)
        if first:
            val_acc = getattr(first[0], "val_acc", 0.5)
        else:
            val_acc = getattr(model, "_config", {}).get("val_acc", 0.5)
    if val_acc < _ACC_THRESHOLD:
        logger.info(
            "Transformer con val_acc=%.1f%% < %.1f%% → peso en ensemble = 0",
            val_acc * 100, _ACC_THRESHOLD * 100,
        )
        return 0.0
    return base_weight


def _resolve_weights(weights, has_short: bool, lstm_long=None, lstm_short=None):
    """Devuelve (w_long, w_xgb, w_short) normalizados a suma 1.

    Si algún Transformer tiene val_acc < _ACC_THRESHOLD, su peso se fija a 0
    y el resto se renormaliza. Esto evita que un Transformer anti-informativo
    degrade las predicciones de XGBoost.
    """
    if weights is not None:
        w = list(weights)
    else:
        w = [float(x) for x in get("model", "ensemble_weights")]

    if has_short and len(w) >= 3:
        w_long_base, w_xgb, w_short_base = w[0], w[1], w[2]
    else:
        w_long_base, w_xgb = w[0], w[1]
        w_short_base = 0.0

    w_long  = _transformer_weight(lstm_long,  w_long_base)
    w_short = _transformer_weight(lstm_short, w_short_base)

    total = w_long + w_xgb + w_short
    if total == 0:
        total = 1.0  # fallback de seguridad
    return w_long / total, w_xgb / total, w_short / total


def ensemble_predict(
    lstm_long,
    xgb_model,
    X_lstm: np.ndarray,
    lstm_short=None,
    weights=None,
    meta_learner=None,
    probs_rl: np.ndarray | None = None,
) -> float:
    """
    Combina LSTM-largo, XGBoost y (opcionalmente) LSTM-corto en una probabilidad.

    Args:
        lstm_long:    Modelo Transformer de ventana larga.
        xgb_model:    XGBClassifier entrenado.
        X_lstm:       Ventana normalizada shape (1, window_long, n_features).
        lstm_short:   Modelo Transformer de ventana corta. Opcional.
        weights:      Secuencia (w_long, w_xgb, w_short). Si None, lee del config.
        meta_learner: Tupla (model, scaler) del meta-learner. Si se pasa,
                      reemplaza la combinación por pesos fijos.

    Returns:
        prob_up: probabilidad combinada de subida ≥ target_min_pct (0-1).
    """
    # Predicciones individuales de cada modelo base
    w_long, w_xgb, w_short = _resolve_weights(
        weights, lstm_short is not None, lstm_long=lstm_long, lstm_short=lstm_short
    )

    prob_long = float(lstm_long.predict(X_lstm, verbose=0)[0, 0]) if w_long > 0 else 0.0

    X_xgb    = build_xgb_features(X_lstm)
    prob_xgb = float(xgb_model.predict_proba(X_xgb)[0, 1])

    prob_short_val = 0.0
    if lstm_short is not None and w_short > 0:
        short_window   = lstm_short.input_shape[1]
        X_short        = X_lstm[:, -short_window:, :]
        prob_short_val = float(lstm_short.predict(X_short, verbose=0)[0, 0])

    # ── Meta-learner (stacking) ─────────────────────────────────────────────
    if meta_learner is not None:
        ml_model, ml_scaler = meta_learner
        p_short_arr = np.array([prob_short_val])
        p_rl_arr    = probs_rl if probs_rl is not None else None
        prob_combined = float(_meta_predict_fn()(
            ml_model, ml_scaler,
            np.array([prob_long]),
            np.array([prob_xgb]),
            X_lstm,
            probs_short=p_short_arr,
            probs_rl=p_rl_arr,
        )[0])
        logger.debug(
            "Meta-learner | long=%.3f | xgb=%.3f | short=%.3f | combined=%.3f",
            prob_long, prob_xgb, prob_short_val, prob_combined,
        )
        return prob_combined

    # ── Fallback: promedio ponderado (pesos fijos) ──────────────────────────
    prob_combined = w_long * prob_long + w_xgb * prob_xgb
    if lstm_short is not None and w_short > 0:
        prob_combined += w_short * prob_short_val
        logger.debug(
            "Ensemble 3-modelo | long=%.3f (×%.2f) | xgb=%.3f (×%.2f) | short=%.3f (×%.2f) | combined=%.3f",
            prob_long, w_long, prob_xgb, w_xgb, prob_short_val, w_short, prob_combined,
        )
    else:
        logger.debug(
            "Ensemble 2-modelo | long=%.3f (×%.2f) | xgb=%.3f (×%.2f) | combined=%.3f",
            prob_long, w_long, prob_xgb, w_xgb, prob_combined,
        )

    # Blend RL cuando no hay meta-learner (peso fijo desde config)
    if probs_rl is not None:
        try:
            from src.rl.trainer import get_rl_config
            rl_w = get_rl_config().get("weight", 0.20)
        except Exception:
            rl_w = 0.20
        prob_rl_val   = float(probs_rl[0]) if hasattr(probs_rl, "__len__") else float(probs_rl)
        prob_combined = (1.0 - rl_w) * prob_combined + rl_w * prob_rl_val
        logger.debug("RL blend | prob_rl=%.3f | peso=%.2f | final=%.3f", prob_rl_val, rl_w, prob_combined)

    return prob_combined


def ensemble_predict_batch(
    lstm_long,
    xgb_model,
    X_lstm: np.ndarray,
    lstm_short=None,
    weights=None,
    meta_learner=None,
    probs_rl: np.ndarray | None = None,
) -> np.ndarray:
    """
    Versión batch de ensemble_predict para calibración, backtest y walk-forward.

    Args:
        X_lstm:       shape (n_samples, window_long, n_features).
        meta_learner: Tupla (model, scaler). Si se pasa, usa stacking en lugar
                      de pesos fijos.

    Returns:
        array (n_samples,) con probabilidades combinadas.
    """
    w_long, w_xgb, w_short = _resolve_weights(
        weights, lstm_short is not None, lstm_long=lstm_long, lstm_short=lstm_short
    )

    probs_long = lstm_long.predict(X_lstm, verbose=0).flatten() if w_long > 0 else np.zeros(len(X_lstm))
    X_xgb      = build_xgb_features(X_lstm)
    probs_xgb  = xgb_model.predict_proba(X_xgb)[:, 1]

    probs_short = None
    if lstm_short is not None and w_short > 0:
        short_window = lstm_short.input_shape[1]
        X_short      = X_lstm[:, -short_window:, :]
        probs_short  = lstm_short.predict(X_short, verbose=0).flatten()

    # ── Meta-learner (stacking) ─────────────────────────────────────────────
    if meta_learner is not None:
        ml_model, ml_scaler = meta_learner
        return _meta_predict_fn()(
            ml_model, ml_scaler,
            probs_long, probs_xgb, X_lstm,
            probs_short=probs_short,
            probs_rl=probs_rl,
        )

    # ── Fallback: promedio ponderado (pesos fijos) ──────────────────────────
    combined = w_long * probs_long + w_xgb * probs_xgb
    if probs_short is not None:
        combined += w_short * probs_short

    # Blend RL cuando no hay meta-learner (peso fijo desde config)
    if probs_rl is not None:
        try:
            from src.rl.trainer import get_rl_config
            rl_w = get_rl_config().get("weight", 0.20)
        except Exception:
            rl_w = 0.20
        combined = (1.0 - rl_w) * combined + rl_w * probs_rl

    return combined
