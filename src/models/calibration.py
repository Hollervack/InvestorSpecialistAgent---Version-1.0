"""
Calibración de probabilidades mediante Platt Scaling (regresión logística 1D).

El ensemble LSTM+XGBoost puede estar mal calibrado: si dice "70% de subida",
no implica que acierte el 70% de las veces. Platt Scaling ajusta la probabilidad
bruta con una regresión logística entrenada sobre el conjunto de test.

Referencia: Platt, J. (1999). "Probabilistic Outputs for Support Vector Machines"
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.utils.logger import get_logger

MODELS_DIR = "src/models"
logger = get_logger(__name__)


def fit_calibrator(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    ticker: str,
) -> tuple:
    """
    Ajusta un Platt Scaler sobre las probabilidades brutas del ensemble.

    Args:
        raw_probs: array (n,) con las probabilidades sin calibrar.
        y_true:    array (n,) de etiquetas reales (0/1).
        ticker:    símbolo del activo.

    Returns:
        (calibrator, path, brier_raw, brier_cal)
    """
    ticker = ticker.upper()
    X = raw_probs.reshape(-1, 1)

    calibrator = LogisticRegression()
    calibrator.fit(X, y_true)

    ts   = datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(MODELS_DIR, f"{ticker}_calibrator_{ts}.pkl")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(calibrator, path)

    brier_raw = brier_score_loss(y_true, raw_probs)
    cal_probs = calibrator.predict_proba(X)[:, 1]
    brier_cal = brier_score_loss(y_true, cal_probs)

    logger.info(
        "Calibrador entrenado | Brier: bruto=%.4f → calibrado=%.4f | guardado en %s",
        brier_raw, brier_cal, path,
    )

    return calibrator, path, brier_raw, brier_cal


def get_latest_calibrator_path(ticker: str) -> str:
    """Devuelve la ruta del calibrador Platt Scaling más reciente; lanza FileNotFoundError si no existe."""
    ticker    = ticker.upper()
    pattern   = os.path.join(MODELS_DIR, f"{ticker}_calibrator_*.pkl")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No se encontró calibrador para '{ticker}'. "
            "Ejecuta primero: python -m src.main train --ticker {ticker}"
        )
    return candidates[-1]


def load_calibrator(ticker: str):
    """Carga y devuelve el calibrador Platt Scaling más reciente para el ticker."""
    path = get_latest_calibrator_path(ticker)
    logger.info("Cargando calibrador desde %s", path)
    return joblib.load(path)


def calibrate_prob(prob: float, ticker: str) -> float:
    """Aplica el calibrador más reciente a una probabilidad bruta."""
    calibrator = load_calibrator(ticker)
    return float(calibrator.predict_proba([[prob]])[0, 1])
