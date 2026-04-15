"""
Análisis de importancia de features mediante SHAP (SHapley Additive exPlanations).

Usa TreeExplainer sobre el modelo XGBoost, que calcula valores de Shapley
exactos en tiempo polinómico. Esto responde a la pregunta:

  "¿Cuánto contribuye cada feature a la predicción de cada muestra?"

A diferencia de la importancia basada en ganancia (feature_importances_),
SHAP tiene propiedades matemáticas garantizadas (consistencia, localidad)
y permite ver tanto la importancia global como el efecto dirección por
muestra (beeswarm plot).

Salidas:
  - Tabla impresa con ranking de las top-N features
  - PNG con SHAP beeswarm plot guardado en data/processed/
  - Dict con el DataFrame de importancia (para uso programático)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")   # backend sin pantalla — necesario en CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.models.lstm_model import prepare_data
from src.models.xgboost_model import build_xgb_features, load_xgboost
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_shap_analysis(
    filepath: str = None,
    ticker: str = None,
    max_display: int = 20,
) -> dict:
    """
    Calcula los valores SHAP del modelo XGBoost sobre el conjunto de test.

    Args:
        filepath:    Ruta al CSV procesado. Si None, lee del config.
        ticker:      Símbolo del activo. Si None, lee del config.
        max_display: Número máximo de features en el plot.

    Returns:
        Dict con:
          - ticker
          - n_samples: muestras analizadas
          - feature_importance: DataFrame con rank, feature, importance, pct
          - plot_path: ruta del PNG guardado
    """
    ticker   = (ticker   or get("data", "ticker")).upper()
    filepath = filepath  or get("data", "processed_path")

    # ── 1. Datos de test ──────────────────────────────────────────────────────
    logger.info("Cargando datos para SHAP desde %s", filepath)
    _, X_test, _, y_test, _, features = prepare_data(filepath)
    X_xgb = build_xgb_features(X_test)

    logger.info("Muestras de test: %d | features: %d", len(X_xgb), X_xgb.shape[1])

    # ── 2. Cargar modelo XGBoost ──────────────────────────────────────────────
    xgb_model = load_xgboost(ticker)

    # ── 3. SHAP values (TreeExplainer = valores exactos para árboles) ─────────
    logger.info("Calculando valores SHAP...")
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_xgb)   # shape: (n_samples, n_features)

    # ── 4. Importancia global: media de |SHAP| por feature ───────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    total    = mean_abs.sum() or 1.0

    fi = (
        pd.DataFrame({"feature": features, "importance": mean_abs})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fi["rank"] = range(1, len(fi) + 1)
    fi["pct"]  = fi["importance"] / total * 100

    # ── 5. SHAP beeswarm plot ─────────────────────────────────────────────────
    os.makedirs("data/processed", exist_ok=True)
    plot_path = f"data/processed/{ticker}_shap_summary.png"

    plt.figure(figsize=(10, max(6, max_display * 0.35)))
    shap.summary_plot(
        shap_values,
        X_xgb,
        feature_names=features,
        max_display=max_display,
        show=False,
    )
    plt.title(f"{ticker} — SHAP Feature Importance (XGBoost, n={len(X_xgb)})")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info("SHAP analysis completado | plot guardado en %s", plot_path)

    return {
        "ticker":             ticker,
        "n_samples":          len(X_xgb),
        "feature_importance": fi,
        "plot_path":          plot_path,
    }
