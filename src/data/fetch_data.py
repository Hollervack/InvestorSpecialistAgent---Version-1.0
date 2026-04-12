import yfinance as yf
import pandas as pd


def download_googl_data(start="2018-01-01", end=None):
    """
    Descarga datos históricos de GOOGL desde Yahoo Finance
    """
    print("Descargando datos de GOOGL...")

    ticker = yf.Ticker("GOOGL")
    df = ticker.history(start=start, end=end)

    # Limpieza básica
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index)

    # Guardar en data/raw
    df.to_csv("data/raw/googl_raw.csv")
    print(f"✅ Datos descargados: {len(df)} filas")
    print(df.tail())

    return df


if __name__ == "__main__":
    df = download_googl_data()
