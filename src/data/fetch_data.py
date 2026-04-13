import yfinance as yf
import pandas as pd

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def download_googl_data(start: str = None, end: str = None) -> pd.DataFrame:
    """
    Descarga datos históricos del ticker configurado desde Yahoo Finance.
    """
    ticker_symbol = get("data", "ticker")
    start = start or get("data", "start_date")
    raw_path = get("data", "raw_path")

    logger.info("Descargando datos de %s desde %s...", ticker_symbol, start)

    try:
        ticker = yf.Ticker(ticker_symbol)
        df = ticker.history(start=start, end=end)
    except Exception as e:
        logger.error("Error al conectar con Yahoo Finance: %s", e)
        raise

    if df.empty:
        raise ValueError(
            f"No se obtuvieron datos para {ticker_symbol} "
            f"(start={start}, end={end}). Revisa la conexión o el ticker."
        )

    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index)

    try:
        df.to_csv(raw_path)
        logger.info("Datos guardados en %s (%d filas)", raw_path, len(df))
    except OSError as e:
        logger.warning("No se pudo guardar el CSV en %s: %s", raw_path, e)

    return df


if __name__ == "__main__":
    df = download_googl_data()
    print(df.tail())
