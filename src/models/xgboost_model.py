"""
Modelo XGBoost de clasificación binaria.

Complementa al LSTM aprovechando su fortaleza en features tabulares:
mientras el LSTM aprende patrones temporales en secuencias de 60 días,
XGBoost aprende interacciones no lineales entre las 37 features del
último día (el estado más reciente del mercado).

Persistencia: {TICKER}_xgb_{YYYYMMDD_HHMM}.pkl  (joblib)
Versioning:   get_latest_xgboost_path() devuelve el más reciente.
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import joblib
import numpy as np
from xgboost import XGBClassifier

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = "src/models"


# ── Versionado ────────────────────────────────────────────────────────────────

def _xgb_filename(ticker: str) -> str:
    """Genera la ruta de destino para un nuevo modelo XGBoost con timestamp."""
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return os.path.join(MODELS_DIR, f"{ticker.upper()}_xgb_{ts}.pkl")


def get_latest_xgboost_path(ticker: str) -> str:
    """Devuelve la ruta del modelo XGBoost más reciente para el ticker."""
    pattern    = os.path.join(MODELS_DIR, f"{ticker.upper()}_xgb_*.pkl")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No se encontró ningún modelo XGBoost para '{ticker}' en {MODELS_DIR}. "
            "Ejecuta primero: python -m src.main train --ticker {ticker}"
        )
    return candidates[-1]


# ── Features ──────────────────────────────────────────────────────────────────

def build_xgb_features(X_lstm: np.ndarray) -> np.ndarray:
    """
    Extrae features tabulares para XGBoost a partir de secuencias LSTM.

    Usa la última fila de cada ventana (el día más reciente), que ya contiene
    todas las features normalizadas del estado actual del mercado.

    Shape: (n_samples, window, n_features) → (n_samples, n_features)
    """
    return X_lstm[:, -1, :]


# ── Entrenamiento ─────────────────────────────────────────────────────────────

def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    ticker:  str = None,
) -> tuple:
    """
    Entrena un XGBClassifier y lo guarda con timestamp.

    Args:
        X_train / X_test: arrays LSTM 3D (samples, window, features).
        y_train / y_test: etiquetas binarias (0/1).
        ticker:           símbolo del activo.

    Returns:
        (model, saved_path)
    """
    ticker = (ticker or get("data", "ticker")).upper()

    X_tr = build_xgb_features(X_train)
    X_te = build_xgb_features(X_test)

    # Usa parámetros de Optuna si están en config, si no los valores por defecto
    xgb_cfg = get("model", "xgboost") or {}
    model = XGBClassifier(
        n_estimators=     xgb_cfg.get("n_estimators",     500),
        max_depth=        xgb_cfg.get("max_depth",         4),
        learning_rate=    xgb_cfg.get("learning_rate",    0.05),
        subsample=        xgb_cfg.get("subsample",         0.8),
        colsample_bytree= xgb_cfg.get("colsample_bytree",  0.8),
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="logloss",
        early_stopping_rounds=30,
        tree_method="hist",  # más rápido en CPU/Apple Silicon (antes: 'exact')
        random_state=42,
        n_jobs=1,       # evita conflicto de threads OpenMP con PyTorch/TF Metal en Apple Silicon
    )

    logger.info(
        "Entrenando XGBoost | ticker=%s | train=%d | test=%d | features=%d",
        ticker, len(X_tr), len(X_te), X_tr.shape[1],
    )

    model.fit(
        X_tr, y_train,
        eval_set=[(X_te, y_test)],
        verbose=False,
    )

    preds    = model.predict(X_te)
    accuracy = float((preds == y_test).mean())
    logger.info(
        "XGBoost entrenado | accuracy_test=%.2f%% | best_iteration=%d",
        accuracy * 100, model.best_iteration,
    )

    save_path = _xgb_filename(ticker)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, save_path)
    logger.info("Modelo XGBoost guardado en %s", save_path)

    return model, save_path


# ── Inferencia ────────────────────────────────────────────────────────────────

def load_xgboost(ticker: str):
    """Carga el modelo XGBoost más reciente para el ticker dado."""
    path = get_latest_xgboost_path(ticker)
    logger.info("Cargando XGBoost desde %s", path)
    return joblib.load(path)
