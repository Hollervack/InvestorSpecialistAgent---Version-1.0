import glob
import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Directorio donde se guardan los modelos entrenados
MODELS_DIR = "src/models"


# ── Versionado de modelos ──────────────────────────────────────────────────────

def _model_filename(ticker: str) -> str:
    """Genera el nombre de fichero con timestamp para un nuevo modelo."""
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return os.path.join(MODELS_DIR, f"{ticker.upper()}_lstm_{ts}.keras")


def get_latest_model_path(ticker: str) -> str:
    """
    Devuelve la ruta del modelo más reciente para el ticker dado.
    Los ficheros se nombran con timestamp (YYYYMMDD_HHMM), por lo que el
    orden lexicográfico coincide con el cronológico.

    Raises:
        FileNotFoundError: si no existe ningún modelo entrenado para ese ticker.
    """
    pattern = os.path.join(MODELS_DIR, f"{ticker.upper()}_lstm_*.keras")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No se encontró ningún modelo para '{ticker}' en {MODELS_DIR}. "
            "Ejecuta el entrenamiento primero."
        )
    latest = candidates[-1]
    logger.debug("Modelo más reciente para %s: %s", ticker, latest)
    return latest


def list_model_versions(ticker: str) -> list[str]:
    """Devuelve la lista de todas las versiones guardadas para un ticker."""
    pattern = os.path.join(MODELS_DIR, f"{ticker.upper()}_lstm_*.keras")
    return sorted(glob.glob(pattern))


# ── Pipeline de datos ──────────────────────────────────────────────────────────

def prepare_data(filepath: str = None, window: int = None):
    """
    Prepara los datos para el LSTM.

    Target: ¿subirá el precio ≥ target_min_pct% en target_horizon días?
    Usar un horizonte de 3 días y un mínimo del 1 % filtra gran parte del
    ruido aleatorio del mercado intradía y day-to-day.
    """
    filepath       = filepath or get("data", "processed_path")
    window         = window   or get("model", "window")
    features       = get("model", "features")
    train_split    = get("model", "train_split")
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    logger.info("Cargando datos desde %s", filepath)
    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes en el CSV: {missing}")

    data = df[features].values
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    close_col = features.index("Close")

    X, y = [], []
    # Dejamos target_horizon barras al final sin etiqueta (futuro desconocido)
    for i in range(window, len(data_scaled) - target_horizon):
        X.append(data_scaled[i - window:i])
        future_ret = (data[i + target_horizon, close_col] - data[i, close_col]) / data[i, close_col]
        y.append(1.0 if future_ret >= target_min_pct else 0.0)

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * train_split)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    pct_up = 100 * y.mean()
    logger.info(
        "Datos preparados | features=%d | ventana=%d | horizonte=%dd | min_pct=%.0f%% "
        "| train=%s | test=%s | etiquetas-subida=%.1f%%",
        len(features), window, target_horizon, target_min_pct * 100,
        X_train.shape, X_test.shape, pct_up,
    )
    return X_train, X_test, y_train, y_test, scaler, features


def build_model(input_shape: tuple) -> Sequential:
    """Construye la arquitectura del modelo LSTM."""
    lstm_units = get("model", "lstm_units")
    dense_units = get("model", "dense_units")
    dropout = get("model", "dropout")

    model = Sequential([
        LSTM(lstm_units[0], return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(lstm_units[1], return_sequences=False),
        Dropout(dropout),
        Dense(dense_units, activation="relu"),
        Dense(1, activation="sigmoid"),  # probabilidad de subida (0-1)
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    logger.info("Modelo LSTM construido | input_shape=%s | task=clasificación binaria", input_shape)
    return model


def train_model(model, X_train, y_train, X_test, y_test,
                ticker: str = None, epochs: int = None):
    """
    Entrena el modelo LSTM con early stopping y lo guarda con timestamp.

    El fichero se guarda como:
        src/models/{TICKER}_lstm_{YYYYMMDD_HHMM}.keras

    Devuelve (history, saved_path).
    """
    ticker = (ticker or get("data", "ticker")).upper()
    epochs = epochs or get("model", "epochs")
    batch_size = get("model", "batch_size")
    patience = get("model", "early_stopping_patience")
    save_path = _model_filename(ticker)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    logger.info("Iniciando entrenamiento | ticker=%s | epochs=%d | batch_size=%d",
                ticker, epochs, batch_size)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1,
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(save_path)
    logger.info("Modelo guardado en %s", save_path)
    return history, save_path


def evaluate_model(model, X_test, y_test, scaler=None,
                   ticker: str = None, n_features: int = None):
    """
    Evalúa el modelo de clasificación binaria sobre el conjunto de test.
    Muestra accuracy, precisión direccional y guarda una gráfica.
    """
    import matplotlib.pyplot as plt

    ticker = (ticker or get("data", "ticker")).upper()
    probs = model.predict(X_test, verbose=0).flatten()
    preds = (probs >= 0.5).astype(float)
    accuracy = float((preds == y_test).mean())

    logger.info(
        "Evaluación | ticker=%s | accuracy=%.2f%% | muestras=%d",
        ticker, accuracy * 100, len(y_test),
    )

    plt.figure(figsize=(14, 5))
    plt.plot(y_test, label="Dirección real (1=sube, 0=baja)", alpha=0.6, color="blue")
    plt.plot(probs, label="Prob. subida (LSTM)", color="red", linestyle="--", alpha=0.8)
    plt.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    plt.title(f"{ticker} - Clasificación direccional | accuracy={accuracy:.1%}")
    plt.legend()
    plt.grid(True)

    output_path = f"data/processed/{ticker}_lstm_predictions.png"
    plt.savefig(output_path)
    plt.close()
    logger.info("Gráfica guardada en %s", output_path)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, features = prepare_data()
    model = build_model((X_train.shape[1], X_train.shape[2]))
    history, path = train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test, scaler)
