import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def prepare_data(filepath="data/processed/googl_processed.csv", window=60):
    """
    Prepara los datos para el LSTM
    window = cuántos días anteriores usa para predecir el siguiente
    """
    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)

    # Ahora usamos más features
    features = ["Close", "RSI", "BB_upper", "BB_lower", "MA20", "Volume"]
    data = df[features].values

    # Normalizamos entre 0 y 1
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    # Creamos ventanas de tiempo
    X, y = [], []
    for i in range(window, len(data_scaled)):
        X.append(data_scaled[i-window:i])
        y.append(data_scaled[i, 0])  # solo predice el precio de cierre

    X = np.array(X)
    y = np.array(y)

    # Split 80% entrenamiento / 20% test
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"✅ Datos preparados!")
    print(f"   Features: {features}")
    print(f"   Train: {X_train.shape}")
    print(f"   Test:  {X_test.shape}")

    return X_train, X_test, y_train, y_test, scaler, features


def build_model(input_shape):
    """
    Construye la arquitectura del modelo LSTM
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),  # evita sobreajuste
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)  # predice 1 valor: el precio de mañana
    ])

    model.compile(optimizer="adam", loss="mse")
    print("✅ Modelo construido!")
    model.summary()
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs=1000):
    """
    Entrena el modelo LSTM
    """
    early_stop = EarlyStopping(
        monitor="val_loss",  # vigila el error en datos nuevos
        patience=20,          # para si no mejora en 20 épocas seguidas
        restore_best_weights=True  # guarda el mejor momento
    )

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1
    )

    model.save("src/models/googl_lstm.keras")
    print("✅ Modelo entrenado y guardado!")
    return history


def evaluate_model(model, X_test, y_test, scaler, n_features=6):
    """
    Evalúa el modelo y visualiza predicciones vs realidad
    """
    import matplotlib.pyplot as plt
    import numpy as np

    predictions = model.predict(X_test)

    # Desnormalizamos correctamente con 6 features
    pred_full = np.zeros((len(predictions), n_features))
    pred_full[:, 0] = predictions[:, 0]
    predictions_real = scaler.inverse_transform(pred_full)[:, 0]

    real_full = np.zeros((len(y_test), n_features))
    real_full[:, 0] = y_test
    real_prices = scaler.inverse_transform(real_full)[:, 0]

    # Gráfica
    plt.figure(figsize=(14, 6))
    plt.plot(real_prices, label="Precio real", color="blue")
    plt.plot(predictions_real, label="Predicción LSTM",
             color="red", linestyle="--")
    plt.title("GOOGL - Precio Real vs Predicción LSTM")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/processed/lstm_predictions.png")
    plt.show()
    print("✅ Evaluación completada!")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, features = prepare_data()
    model = build_model((X_train.shape[1], X_train.shape[2]))
    history = train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test, scaler)
