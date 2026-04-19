import pandas as pd
import numpy as np

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_rsi(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """
    Calcula el RSI (Relative Strength Index).
    """
    period = period or get("indicators", "rsi_period")

    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")
    if len(df) < period + 1:
        raise ValueError(
            f"Se necesitan al menos {period + 1} filas para calcular el RSI "
            f"(period={period}), pero el DataFrame tiene {len(df)}."
        )

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    logger.debug("RSI calculado con periodo=%d", period)
    return df


def calculate_bollinger_bands(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """
    Calcula las Bandas de Bollinger.
    """
    period = period or get("indicators", "bollinger_period")
    std_multiplier = get("indicators", "bollinger_std")

    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")
    if len(df) < period:
        raise ValueError(
            f"Se necesitan al menos {period} filas para las Bandas de Bollinger "
            f"(period={period}), pero el DataFrame tiene {len(df)}."
        )

    rolling = df["Close"].rolling(window=period)
    df["MA20"] = rolling.mean()
    df["BB_upper"] = df["MA20"] + std_multiplier * rolling.std()
    df["BB_lower"] = df["MA20"] - std_multiplier * rolling.std()

    logger.debug("Bandas de Bollinger calculadas con periodo=%d", period)
    return df


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica todos los indicadores técnicos al DataFrame:
      - RSI
      - Bandas de Bollinger (MA20, BB_upper, BB_lower)
      - Elliott Wave features (ZigZag, Fibonacci, posición de onda)
      - Contexto de mercado (SPX, VIX, fuerza relativa)

    Elimina las filas con NaN al final (generadas por los períodos iniciales
    de los indicadores rolling y por las primeras barras del ZigZag).
    """
    if df is None or df.empty:
        raise ValueError("El DataFrame de entrada está vacío o es None.")

    from src.features.elliott_waves import calculate_elliott_features
    from src.features.market_context import add_market_context
    from src.features.momentum import add_momentum_indicators
    from src.features.regime import add_regime_features
    from src.features.earnings import add_earnings_features
    from src.features.sector import add_sector_features

    from src.features.sentiment import add_sentiment_features

    df = calculate_rsi(df)
    df = calculate_bollinger_bands(df)
    df = calculate_elliott_features(df)
    df = add_market_context(df)
    df = add_momentum_indicators(df)
    df = add_regime_features(df)
    df = add_earnings_features(df)
    df = add_sector_features(df)
    df = add_sentiment_features(df)

    before = len(df)
    df = df.dropna()
    dropped = before - len(df)
    if dropped:
        logger.debug("Eliminadas %d filas con NaN tras calcular indicadores", dropped)

    logger.info("Indicadores calculados. Filas resultantes: %d", len(df))
    return df


if __name__ == "__main__":
    df = pd.read_csv(
        get("data", "raw_path"), index_col="Date", parse_dates=True
    )
    df = calculate_all_indicators(df)
    df.to_csv(get("data", "processed_path"))
    print(df.tail())
