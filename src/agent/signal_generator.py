from src.features.indicators import calculate_all_indicators
from src.notifications.telegram_notifier import send_telegram_message
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import yfinance as yf


def get_fresh_data(window=60):
    """
    Descarga datos frescos de GOOGL y calcula indicadores
    """
    print("📡 Descargando datos frescos de GOOGL...")
    ticker = yf.Ticker("GOOGL")
    df = ticker.history(period="6mo")  # últimos 6 meses
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = calculate_all_indicators(df)
    df = df.dropna()
    print(f"✅ {len(df)} días de datos descargados")
    return df


def prepare_latest_window(df, window=60):
    """
    Prepara la última ventana de 60 días para predecir mañana
    """
    features = ["Close", "RSI", "BB_upper", "BB_lower", "MA20", "Volume"]
    data = df[features].values[-window:]  # últimos 60 días

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X = np.array([data_scaled])  # shape: (1, 60, 6)
    return X, scaler


def generate_signal():
    """
    Genera la señal de inversión para mañana
    """
    # 1. Datos frescos
    df = get_fresh_data()

    # 2. Preparar ventana
    X, scaler = prepare_latest_window(df)

    # 3. Cargar modelo
    print("🧠 Cargando modelo LSTM...")
    model = load_model("src/models/googl_lstm.keras")

    # 4. Predecir
    prediction_scaled = model.predict(X, verbose=0)

    # Desnormalizar
    pred_full = np.zeros((1, 6))
    pred_full[:, 0] = prediction_scaled[:, 0]
    predicted_price = scaler.inverse_transform(pred_full)[0, 0]

    # Precio actual
    current_price = df["Close"].iloc[-1]
    rsi = df["RSI"].iloc[-1]
    bb_upper = df["BB_upper"].iloc[-1]
    bb_lower = df["BB_lower"].iloc[-1]

    # 5. Generar señal combinada (LSTM + RSI + Bollinger)
    price_change = ((predicted_price - current_price) / current_price) * 100

    print("\n" + "="*50)
    print("📊 INFORME GOOGL - SEÑAL DEL DÍA")
    print("="*50)
    print(f"💰 Precio actual:     ${current_price:.2f}")
    print(f"🔮 Precio predicho:   ${predicted_price:.2f}")
    print(f"📈 Cambio esperado:   {price_change:+.2f}%")
    print(f"📊 RSI actual:        {rsi:.1f}")
    print(f"📉 Banda inferior:    ${bb_lower:.2f}")
    print(f"📈 Banda superior:    ${bb_upper:.2f}")
    print("-"*50)

    # Lógica de señal
    if price_change > 1.5 and rsi < 70:
        signal = "🟢 COMPRA"
        reason = "LSTM predice subida y RSI no sobrecomprado"
    elif price_change < -1.5 and rsi > 30:
        signal = "🔴 VENDE"
        reason = "LSTM predice bajada y RSI no sobrevendido"
    elif current_price <= bb_lower:
        signal = "🟢 COMPRA"
        reason = "Precio en banda inferior de Bollinger"
    elif current_price >= bb_upper:
        signal = "🔴 VENDE"
        reason = "Precio en banda superior de Bollinger"
    else:
        signal = "🟡 ESPERA"
        reason = "No hay señal clara"

    print(f"🎯 SEÑAL:  {signal}")
    print(f"📝 Razón:  {reason}")
    print("="*50)

    message = (
        f"<b>📊 GOOGL - Señal del día</b>\n\n"
        f"💰 Precio actual:   <b>${current_price:.2f}</b>\n"
        f"🔮 Precio predicho: <b>${predicted_price:.2f}</b>\n"
        f"📈 Cambio esperado: <b>{price_change:+.2f}%</b>\n"
        f"📊 RSI:             <b>{rsi:.1f}</b>\n\n"
        f"🎯 Señal: <b>{signal}</b>\n"
        f"📝 {reason}"
    )
    send_telegram_message(message)

    return signal, predicted_price, current_price


if __name__ == "__main__":
    generate_signal()
