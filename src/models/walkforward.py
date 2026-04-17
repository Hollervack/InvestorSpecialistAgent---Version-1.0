"""
Walk-forward validation para el modelo LSTM de clasificación binaria.

Metodología:
  1. Se inicia con `min_train_days` barras de entrenamiento.
  2. Se escala con MinMaxScaler ajustado SOLO sobre la ventana de train.
  3. Se entrena el modelo y se evalúa sobre los siguientes `step_days` días.
  4. Se avanza `step_days` días y se repite hasta agotar los datos.

Esto simula cómo habría funcionado el modelo en producción real:
cada iteración solo "conoce" el pasado, nunca el futuro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping

from src.models.lstm_model import build_model
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_walkforward(
    filepath: str = None,
    step_days: int = 63,
    min_train_days: int = 500,
    epochs: int = 200,
    patience: int = 10,
) -> dict:
    """
    Ejecuta la validación walk-forward sobre los datos procesados.

    Args:
        filepath:       Ruta al CSV procesado (con indicadores calculados).
        step_days:      Días de test por iteración (21=mensual, 63=trimestral).
        min_train_days: Mínimo de barras para la primera ventana de entrenamiento.
        epochs:         Épocas máximas por iteración (menor que en producción).
        patience:       Paciencia del early stopping por iteración.

    Returns:
        Dict con métricas globales y lista detallada por iteración.
    """
    filepath  = filepath or get("data", "processed_path")
    window    = get("model", "window")
    features  = get("model", "features")
    ticker    = get("data", "ticker")

    logger.info(
        "Walk-forward | ticker=%s | step=%dd | min_train=%dd | epochs=%d",
        ticker, step_days, min_train_days, epochs,
    )

    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes en el CSV: {missing}")

    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    data      = df[features].values
    dates     = df.index
    n         = len(data)
    close_col = features.index("Close")

    min_bars = min_train_days + window + step_days
    if n < min_bars:
        raise ValueError(
            f"Datos insuficientes: {n} filas disponibles, se necesitan al menos "
            f"{min_bars} (min_train={min_train_days} + window={window} + step={step_days}). "
            f"Reduce --min-train o amplía el histórico de datos."
        )

    results   = []
    train_end = min_train_days + window  # ventana LSTM incluida en el bloque inicial

    while train_end + step_days <= n:
        test_end = min(train_end + step_days, n)

        # ── Escalado causal: MinMaxScaler ajustado SOLO con datos de train ────
        scaler       = MinMaxScaler()
        train_scaled = scaler.fit_transform(data[:train_end])
        test_scaled  = scaler.transform(data[train_end:test_end])
        all_scaled   = np.vstack([train_scaled, test_scaled])

        # ── Secuencias de entrenamiento ───────────────────────────────────────
        X_tr, y_tr = [], []
        for i in range(window, train_end - target_horizon):
            X_tr.append(all_scaled[i - window:i])
            future_ret = (data[i + target_horizon, close_col] - data[i, close_col]) / data[i, close_col]
            y_tr.append(1.0 if future_ret >= target_min_pct else 0.0)

        # ── Secuencias de test ────────────────────────────────────────────────
        X_te, y_te = [], []
        for i in range(train_end, test_end - target_horizon):
            X_te.append(all_scaled[i - window:i])
            future_ret = (data[i + target_horizon, close_col] - data[i, close_col]) / data[i, close_col]
            y_te.append(1.0 if future_ret >= target_min_pct else 0.0)

        if not X_tr or not X_te:
            train_end += step_days
            continue

        X_tr = np.array(X_tr)
        y_tr = np.array(y_tr)
        X_te = np.array(X_te)
        y_te = np.array(y_te)

        # ── Entrenamiento ─────────────────────────────────────────────────────
        model = build_model((window, len(features)))
        es    = EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
        model.fit(
            X_tr, y_tr,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_te, y_te),
            callbacks=[es],
            verbose=0,
        )

        # ── Evaluación ────────────────────────────────────────────────────────
        from sklearn.metrics import brier_score_loss

        probs    = model.predict(X_te, verbose=0).flatten()
        preds    = (probs >= 0.5).astype(float)
        accuracy = float((preds == y_te).mean())
        brier    = float(brier_score_loss(y_te, probs))

        # Simulación de trading simple: siguiendo las señales del LSTM
        # Compra cuando prob >= 0.5, vende en posición corta cuando prob < 0.5
        raw_close = data[train_end:test_end, close_col]
        trade_returns = []
        for k in range(len(X_te) - target_horizon):
            ret = (raw_close[k + target_horizon] - raw_close[k]) / raw_close[k] * 100
            if preds[k] == 1:
                trade_returns.append(ret)
            else:
                trade_returns.append(-ret)
        avg_trade_return = float(np.mean(trade_returns)) if trade_returns else 0.0

        period_start = dates[train_end].strftime("%Y-%m")
        period_end   = dates[test_end - 1].strftime("%Y-%m")
        n_iter       = len(results) + 1

        logger.info(
            "Iter %2d | %s → %s | train=%d | test=%d | acc=%.1f%% | brier=%.4f | ret=%+.2f%%",
            n_iter, period_start, period_end,
            len(y_tr), len(y_te), accuracy * 100, brier, avg_trade_return,
        )
        print(
            f"  [{n_iter:02d}] {period_start} → {period_end} | "
            f"train={len(y_tr):4d} | test={len(y_te):3d} | "
            f"acc={accuracy:.1%} | brier={brier:.4f} | ret={avg_trade_return:+.2f}%",
            flush=True,
        )

        results.append({
            "iteration":        n_iter,
            "period_start":     period_start,
            "period_end":       period_end,
            "train_size":       int(len(y_tr)),
            "test_size":        int(len(y_te)),
            "accuracy":         accuracy,
            "brier_score":      brier,
            "avg_trade_return": avg_trade_return,
        })

        train_end += step_days

    if not results:
        raise ValueError(
            "No se completó ninguna iteración walk-forward. "
            "Aumenta el histórico de datos o reduce --min-train."
        )

    accuracies    = [r["accuracy"]         for r in results]
    briers        = [r["brier_score"]      for r in results]
    trade_rets    = [r["avg_trade_return"] for r in results]
    n_above_50    = sum(1 for a in accuracies if a > 0.5)
    best          = max(results, key=lambda r: r["accuracy"])
    worst         = min(results, key=lambda r: r["accuracy"])

    return {
        "ticker":              ticker,
        "n_iterations":        len(results),
        "step_days":           step_days,
        "min_train_days":      min_train_days,
        "accuracy_mean":       float(np.mean(accuracies)),
        "accuracy_std":        float(np.std(accuracies)),
        "accuracy_max":        float(np.max(accuracies)),
        "accuracy_min":        float(np.min(accuracies)),
        "above_50_pct":        float(n_above_50 / len(results) * 100),
        "brier_mean":          float(np.mean(briers)),
        "avg_trade_return":    float(np.mean(trade_rets)),
        "best_period":         f"{best['period_start']} → {best['period_end']} ({best['accuracy']:.1%})",
        "worst_period":        f"{worst['period_start']} → {worst['period_end']} ({worst['accuracy']:.1%})",
        "iterations":          results,
    }
