"""
Búsqueda bayesiana de hiperparámetros con Optuna.

Optimiza simultáneamente:
  - LSTM: window, lstm_units (2 capas), dense_units, dropout, learning_rate
  - XGBoost: n_estimators, max_depth, learning_rate, subsample, colsample_bytree

Cada trial entrena el ensemble completo y devuelve la val_accuracy del LSTM
como métrica de optimización (maximizar).

Al terminar, los mejores hiperparámetros se escriben directamente en
config/settings.yaml para que el siguiente `train` los use.

Uso:
  python -m src.main tune --ticker GOOGL --trials 50
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import optuna
import yaml
from sklearn.preprocessing import MinMaxScaler

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CONFIG_PATH = "config/settings.yaml"


def _load_data(filepath: str, window: int):
    """Carga el CSV procesado y devuelve arrays train/test ya escalados."""
    import pandas as pd

    features       = get("model", "features")
    train_split    = get("model", "train_split")
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    df        = pd.read_csv(filepath, index_col="Date", parse_dates=True)
    missing   = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")

    data      = df[features].values
    scaler    = MinMaxScaler()
    scaled    = scaler.fit_transform(data)
    close_col = features.index("Close")

    X, y = [], []
    for i in range(window, len(scaled) - target_horizon):
        X.append(scaled[i - window:i])
        ret = (data[i + target_horizon, close_col] - data[i, close_col]) / data[i, close_col]
        y.append(1.0 if ret >= target_min_pct else 0.0)

    X = np.array(X)
    y = np.array(y)
    split = int(len(X) * train_split)
    return X[:split], X[split:], y[:split], y[split:]


def _trial_lstm(trial: optuna.Trial, X_train, X_test, y_train, y_test) -> float:
    """Entrena el LSTM con los hiperparámetros del trial y devuelve val_accuracy."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.optimizers import Adam

    window      = X_train.shape[1]
    n_features  = X_train.shape[2]

    units_1     = trial.suggest_categorical("lstm_units_1", [64, 128, 192, 256])
    units_2     = trial.suggest_categorical("lstm_units_2", [32, 64, 96, 128])
    dense_units = trial.suggest_categorical("dense_units",  [16, 32, 64])
    dropout     = trial.suggest_float("dropout",       0.1,  0.4, step=0.05)
    lr          = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)

    model = Sequential([
        LSTM(units_1, return_sequences=True, input_shape=(window, n_features)),
        Dropout(dropout),
        LSTM(units_2, return_sequences=False),
        Dropout(dropout),
        Dense(dense_units, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=150,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[es],
        verbose=0,
    )

    best_acc = max(history.history["val_accuracy"])
    return float(best_acc)


def _trial_xgboost(trial: optuna.Trial, X_train, X_test, y_train, y_test) -> float:
    """Entrena XGBoost con los hiperparámetros del trial y devuelve accuracy."""
    from xgboost import XGBClassifier
    from src.models.xgboost_model import build_xgb_features

    n_estimators     = trial.suggest_int("xgb_n_estimators",  100, 800, step=50)
    max_depth        = trial.suggest_int("xgb_max_depth",      3,   7)
    lr               = trial.suggest_float("xgb_lr",          0.01, 0.3, log=True)
    subsample        = trial.suggest_float("xgb_subsample",   0.6,  1.0, step=0.1)
    colsample_bytree = trial.suggest_float("xgb_colsample",   0.6,  1.0, step=0.1)

    X_tr = build_xgb_features(X_train)
    X_te = build_xgb_features(X_test)

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        use_label_encoder=False,
        eval_metric="logloss",
        early_stopping_rounds=20,
        verbosity=0,
    )
    model.fit(X_tr, y_train, eval_set=[(X_te, y_test)], verbose=False)
    preds   = model.predict(X_te)
    acc     = float((preds == y_test).mean())
    return acc


def run_optuna(
    filepath: str = None,
    ticker: str = None,
    n_trials: int = 30,
    mode: str = "lstm",       # "lstm", "xgboost" o "both"
) -> dict:
    """
    Ejecuta la búsqueda bayesiana y devuelve los mejores hiperparámetros.

    Args:
        filepath: Ruta al CSV procesado.
        ticker:   Símbolo del activo.
        n_trials: Número de trials por modelo.
        mode:     Qué optimizar: "lstm", "xgboost" o "both".

    Returns:
        Dict con best_params y best_value por modelo.
    """
    ticker   = (ticker   or get("data", "ticker")).upper()
    filepath = filepath  or get("data", "processed_path")

    logger.info(
        "Iniciando Optuna | ticker=%s | trials=%d | modo=%s",
        ticker, n_trials, mode,
    )

    # Usamos la ventana actual del config como punto de partida
    default_window = get("model", "window")

    results = {}

    # ── LSTM ──────────────────────────────────────────────────────────────────
    if mode in ("lstm", "both"):
        print(f"\nOptimizando LSTM ({n_trials} trials)...\n")

        def lstm_objective(trial: optuna.Trial) -> float:
            window = trial.suggest_categorical("window", [40, 50, 60, 70, 80, 90])
            try:
                X_tr, X_te, y_tr, y_te = _load_data(filepath, window)
                return _trial_lstm(trial, X_tr, X_te, y_tr, y_te)
            except Exception as e:
                logger.warning("Trial LSTM fallido: %s", e)
                raise optuna.exceptions.TrialPruned()

        study_lstm = optuna.create_study(direction="maximize")
        study_lstm.optimize(lstm_objective, n_trials=n_trials, show_progress_bar=True)

        best_lstm = study_lstm.best_params
        results["lstm"] = {
            "best_params": best_lstm,
            "best_value":  study_lstm.best_value,
        }

        print(f"\n  Mejor val_accuracy LSTM : {study_lstm.best_value:.2%}")
        print(f"  Parámetros: {best_lstm}\n")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    if mode in ("xgboost", "both"):
        print(f"\nOptimizando XGBoost ({n_trials} trials)...\n")

        window_for_xgb = (
            results["lstm"]["best_params"].get("window", default_window)
            if "lstm" in results else default_window
        )

        try:
            X_tr, X_te, y_tr, y_te = _load_data(filepath, window_for_xgb)
        except Exception as e:
            logger.error("No se pudo cargar datos para XGBoost: %s", e)
            return results

        def xgb_objective(trial: optuna.Trial) -> float:
            return _trial_xgboost(trial, X_tr, X_te, y_tr, y_te)

        study_xgb = optuna.create_study(direction="maximize")
        study_xgb.optimize(xgb_objective, n_trials=n_trials, show_progress_bar=True)

        best_xgb = study_xgb.best_params
        results["xgboost"] = {
            "best_params": best_xgb,
            "best_value":  study_xgb.best_value,
        }

        print(f"\n  Mejor accuracy XGBoost : {study_xgb.best_value:.2%}")
        print(f"  Parámetros: {best_xgb}\n")

    # ── Guardar en settings.yaml ───────────────────────────────────────────────
    _update_config(results)

    return results


def _update_config(results: dict) -> None:
    """Escribe los mejores hiperparámetros en config/settings.yaml."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    updated = []

    if "lstm" in results:
        p = results["lstm"]["best_params"]
        if "window" in p:
            cfg["model"]["window"] = p["window"]
            updated.append(f"window={p['window']}")
        if "lstm_units_1" in p and "lstm_units_2" in p:
            cfg["model"]["lstm_units"] = [p["lstm_units_1"], p["lstm_units_2"]]
            updated.append(f"lstm_units=[{p['lstm_units_1']},{p['lstm_units_2']}]")
        if "dense_units" in p:
            cfg["model"]["dense_units"] = p["dense_units"]
            updated.append(f"dense_units={p['dense_units']}")
        if "dropout" in p:
            cfg["model"]["dropout"] = round(p["dropout"], 3)
            updated.append(f"dropout={p['dropout']:.3f}")

    if "xgboost" in results:
        p = results["xgboost"]["best_params"]
        xgb_cfg = {
            "n_estimators":     p.get("xgb_n_estimators", 500),
            "max_depth":        p.get("xgb_max_depth", 4),
            "learning_rate":    round(p.get("xgb_lr", 0.05), 5),
            "subsample":        p.get("xgb_subsample", 0.8),
            "colsample_bytree": p.get("xgb_colsample", 0.8),
        }
        cfg["model"]["xgboost"] = xgb_cfg
        updated.append(f"xgb_params={xgb_cfg}")

    with open(CONFIG_PATH, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info("Config actualizado con mejores hiperparámetros: %s", ", ".join(updated))
    print(f"\nConfig actualizado: {', '.join(updated)}")
