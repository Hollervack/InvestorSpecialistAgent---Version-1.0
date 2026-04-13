import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def prepare_data(filepath: str = None, window: int = None):
    """
    Prepara los datos para el LSTM.
    window = cuántos días anteriores usa para predecir el siguiente.
    """
    filepath = filepath or get("model", "model_path").replace(
        "src/models/googl_lstm.keras", get("data", "processed_path")
    )
    filepath = filepath if filepath != get("model", "model_path") else get("data", "processed_path")
    window = window or get("model", "window")
    features = get("model", "features")
    train_split = get("model", "train_split")

    logger.info("Cargando datos desde %s", filepath)
    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes en el CSV: {missing}")

    data = df[features].values
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(window, len(data_scaled)):
        X.append(data_scaled[i - window:i])
        y.append(data_scaled[i, 0])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * train_split)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    logger.info(
        "Datos preparados | features=%s | train=%s | test=%s",
        features, X_train.shape, X_test.shape,
    )
    return X_train, X_test, y_train, y_test, scaler, features


def build_model(input_shape: tuple) -> Sequential:
    """
    Construye la arquitectura del modelo LSTM.
    """
    lstm_units = get("model", "lstm_units")
    dense_units = get("model", "dense_units")
    dropout = get("model", "dropout")

    model = Sequential([
        LSTM(lstm_units[0], return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(lstm_units[1], return_sequences=False),
        Dropout(dropout),
        Dense(dense_units, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    logger.info("Modelo LSTM construido | input_shape=%s", input_shape)
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs: int = None):
    """
    Entrena el modelo LSTM con early stopping.
    """
    epochs = epochs or get("model", "epochs")
    batch_size = get("model", "batch_size")
    patience = get("model", "early_stopping_patience")
    model_path = get("model", "model_path")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    logger.info("Iniciando entrenamiento | epochs=%d | batch_size=%d", epochs, batch_size)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1,
    )

    model.save(model_path)
    logger.info("Modelo guardado en %s", model_path)
    return history


def evaluate_model(model, X_test, y_test, scaler, n_features: int = None):
    """
    Evalúa el modelo y guarda una gráfica de predicciones vs realidad.
    """
    import matplotlib.pyplot as plt

    n_features = n_features or len(get("model", "features"))
    predictions = model.predict(X_test)

    pred_full = np.zeros((len(predictions), n_features))
    pred_full[:, 0] = predictions[:, 0]
    predictions_real = scaler.inverse_transform(pred_full)[:, 0]

    real_full = np.zeros((len(y_test), n_features))
    real_full[:, 0] = y_test
    real_prices = scaler.inverse_transform(real_full)[:, 0]

    plt.figure(figsize=(14, 6))
    plt.plot(real_prices, label="Precio real", color="blue")
    plt.plot(predictions_real, label="Predicción LSTM", color="red", linestyle="--")
    plt.title(f"{get('data', 'ticker')} - Precio Real vs Predicción LSTM")
    plt.legend()
    plt.grid(True)

    output_path = "data/processed/lstm_predictions.png"
    plt.savefig(output_path)
    plt.show()
    logger.info("Evaluación completada. Gráfica guardada en %s", output_path)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, features = prepare_data()
    model = build_model((X_train.shape[1], X_train.shape[2]))
    history = train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test, scaler)
