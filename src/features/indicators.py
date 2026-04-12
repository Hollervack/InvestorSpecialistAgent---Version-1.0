import pandas as pd
import numpy as np


def calculate_rsi(df, period=14):
    """
    Calcula el RSI (Relative Strength Index)
    """
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    return df


def calculate_bollinger_bands(df, period=20):
    """
    Calcula las Bandas de Bollinger
    """
    df["MA20"] = df["Close"].rolling(window=period).mean()
    df["BB_upper"] = df["MA20"] + 2 * df["Close"].rolling(window=period).std()
    df["BB_lower"] = df["MA20"] - 2 * df["Close"].rolling(window=period).std()

    return df


def calculate_all_indicators(df):
    """
    Aplica todos los indicadores al dataframe
    """
    df = calculate_rsi(df)
    df = calculate_bollinger_bands(df)
    df = df.dropna()  # Elimina filas vacías
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/raw/googl_raw.csv",
                     index_col="Date",
                     parse_dates=True)
    df = calculate_all_indicators(df)
    df.to_csv("data/processed/googl_processed.csv")
    print("✅ Indicadores calculados!")
    print(df.tail())
