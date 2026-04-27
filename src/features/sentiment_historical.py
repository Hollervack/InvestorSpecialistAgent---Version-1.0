"""
Fase C — Sentiment histórico real a partir de datasets de noticias financieras.

Flujo:
  1. Usuario descarga dataset Kaggle (ej. Reuters/Bloomberg headlines 2010-2023).
  2. `populate_historical_cache(csv_path, tickers)` lee el CSV, puntúa cada
     titular con VADER (o FinBERT si está disponible), agrega por día y ticker,
     y escribe los scores en sentiment_cache.db.
  3. `build_sentiment_history` (en sentiment.py) ya consulta el caché para
     TODAS las fechas, así que a partir de ahora devolverá scores reales
     para el histórico en vez de 0.0.

Datasets compatibles (formato CSV):
  - Columna de fecha  : cualquier nombre, configurable (ej. "date", "Date")
  - Columna de texto  : cualquier nombre, configurable (ej. "title", "headline")
  - Columna de ticker : opcional. Si no existe, se filtra por nombre de empresa.

Scorer por defecto: VADER compound score (nltk) → [-1, 1].
Scorer alternativo: FinBERT si `use_finbert=True` (más lento pero más preciso).
"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

TICKER_TO_ALIASES: dict[str, list[str]] = {
    "GOOGL": ["google", "alphabet", "googl", "goog"],
    "AAPL":  ["apple", "aapl", "iphone"],
    "MSFT":  ["microsoft", "msft", "azure"],
    "NVDA":  ["nvidia", "nvda", "jensen huang"],
    "META":  ["meta", "facebook", "fb", "meta platforms"],
    "AMZN":  ["amazon", "amzn", "aws"],
    "AVGO":  ["broadcom", "avgo", "hock tan"],
    "TSLA":  ["tesla", "tsla"],
    "JPM":   ["jpmorgan", "jp morgan", "jamie dimon", "jpm", "chase"],
    "XOM":   ["exxon", "exxonmobil", "xom", "exxon mobil"],
    "LLY":   ["eli lilly", "lilly", "lly", "ozempic", "tirzepatide", "mounjaro"],
    "GLD":   ["gold", "gold etf", "bullion", "precious metals"],
}

# Tickers alternativos que algunos datasets usan para el mismo activo
TICKER_VARIANTS: dict[str, list[str]] = {
    "GOOGL": ["GOOG", "GOOGL"],
    "META":  ["FB", "META"],
    "BRK.B": ["BRK-B", "BRKB"],
}

# Fecha mínima razonable — filtra artefactos de Unix epoch y fechas corruptas
MIN_VALID_DATE = "2000-01-01"

_vader_analyzer = None


# ── Scorers ────────────────────────────────────────────────────────────────────

def _load_vader():
    global _vader_analyzer
    if _vader_analyzer is not None:
        return _vader_analyzer
    try:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            _vader_analyzer = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            _vader_analyzer = SentimentIntensityAnalyzer()
        logger.info("VADER cargado.")
    except ImportError:
        logger.warning("nltk no instalado — instala con: pip install nltk")
        _vader_analyzer = None
    return _vader_analyzer


def _score_vader(text: str) -> Optional[float]:
    analyzer = _load_vader()
    if analyzer is None or not text or not text.strip():
        return None
    return float(analyzer.polarity_scores(str(text))["compound"])


def _score_finbert_batch(texts: list[str]) -> list[float]:
    """Score FinBERT en batch; fallback a VADER si no está disponible."""
    try:
        from transformers import pipeline as hf_pipeline
        import os
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            truncation=True,
            max_length=512,
            device=-1,
            batch_size=32,
        )
        scores: list[float] = []
        for result in pipe(texts):
            label = result["label"].lower()
            prob  = float(result["score"])
            if label == "positive":
                scores.append(prob)
            elif label == "negative":
                scores.append(-prob)
            else:
                scores.append(0.0)
        return scores
    except Exception as exc:
        logger.warning("FinBERT falló (%s) — usando VADER como fallback.", exc)
        return [_score_vader(t) or 0.0 for t in texts]


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_news_dataset(
    csv_path: str,
    date_col: str,
    text_col: str,
    ticker_col: Optional[str] = None,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """
    Carga el CSV de noticias y normaliza las columnas.
    Devuelve DataFrame con columnas: date (datetime), text (str), ticker (str|None).
    """
    logger.info("Cargando dataset de noticias: %s", csv_path)
    try:
        df = pd.read_csv(csv_path, encoding=encoding, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)

    if date_col not in df.columns:
        raise ValueError(f"Columna de fecha '{date_col}' no encontrada. Columnas disponibles: {list(df.columns)}")
    if text_col not in df.columns:
        raise ValueError(f"Columna de texto '{text_col}' no encontrada. Columnas disponibles: {list(df.columns)}")

    df = df.rename(columns={date_col: "date", text_col: "text"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=False)
    df = df.dropna(subset=["date", "text"])
    df["text"] = df["text"].astype(str)
    df["date"] = df["date"].dt.normalize()
    # Filtrar fechas corruptas (artefactos epoch, fechas futuras lejanas)
    df = df[df["date"] >= MIN_VALID_DATE]

    if ticker_col and ticker_col in df.columns:
        df = df.rename(columns={ticker_col: "ticker_raw"})
        df["ticker_raw"] = df["ticker_raw"].astype(str).str.upper()
    else:
        df["ticker_raw"] = None

    logger.info("Dataset cargado: %d filas, rango %s — %s",
                len(df), df["date"].min().date(), df["date"].max().date())
    return df[["date", "text", "ticker_raw"]]


def _filter_for_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Filtra el dataset para el ticker dado:
    - Si hay columna ticker_raw: filtra por ticker + variantes conocidas (ej. GOOG/GOOGL).
    - Si no hay ticker_raw o da 0 resultados: filtra por aliases en el texto.
    Los dos conjuntos se unen con drop_duplicates.
    """
    ticker = ticker.upper()
    aliases = TICKER_TO_ALIASES.get(ticker, [ticker.lower()])
    variants = TICKER_VARIANTS.get(ticker, [ticker])

    frames = []

    if df["ticker_raw"].notna().any():
        mask = df["ticker_raw"].isin(variants)
        result = df[mask]
        if not result.empty:
            frames.append(result)

    # Búsqueda por alias en texto (captura artículos sin columna ticker o con ticker raro)
    pattern = r"\b(?:" + "|".join(re.escape(a) for a in aliases) + r")\b"
    mask = df["text"].str.contains(pattern, case=False, na=False, regex=True)
    text_matches = df[mask]
    if not text_matches.empty:
        frames.append(text_matches)

    if not frames:
        return df.iloc[0:0]  # DataFrame vacío con mismo schema

    combined = pd.concat(frames).drop_duplicates()
    return combined


# ── Scoring + agregación diaria ────────────────────────────────────────────────

def _aggregate_daily_scores(
    df_ticker: pd.DataFrame,
    use_finbert: bool = False,
    batch_size: int = 256,
) -> pd.Series:
    """
    Puntúa los titulares y agrega la media por día.
    Devuelve Serie con índice de fecha (date) y valores [-1, 1].
    """
    texts = df_ticker["text"].tolist()
    dates = df_ticker["date"].tolist()

    if use_finbert:
        logger.info("Puntuando %d titulares con FinBERT (batch=%d)…", len(texts), batch_size)
        all_scores: list[float] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            all_scores.extend(_score_finbert_batch(batch))
            if (i // batch_size) % 10 == 0:
                logger.info("  FinBERT progreso: %d/%d", min(i + batch_size, len(texts)), len(texts))
    else:
        logger.info("Puntuando %d titulares con VADER…", len(texts))
        all_scores = [_score_vader(t) or 0.0 for t in texts]

    df_scored = pd.DataFrame({"date": dates, "score": all_scores})
    daily = (
        df_scored.groupby("date")["score"]
        .mean()
        .clip(-1.0, 1.0)
    )
    return daily


# ── Cache SQLite (reutiliza la misma DB que sentiment.py) ─────────────────────

def _db_path() -> str:
    return get("database", "path").replace("signals.db", "sentiment_cache.db")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_cache (
            ticker TEXT,
            date   TEXT,
            source TEXT,
            score  REAL,
            PRIMARY KEY (ticker, date, source)
        )
    """)
    conn.commit()
    return conn


# ── API pública ────────────────────────────────────────────────────────────────

def populate_historical_cache(
    csv_path: str,
    tickers: list[str],
    date_col: str = "date",
    text_col: str = "title",
    ticker_col: Optional[str] = None,
    use_finbert: bool = False,
    overwrite: bool = False,
) -> dict[str, int]:
    """
    Procesa el dataset y rellena sentiment_cache.db con scores históricos.

    Devuelve dict {ticker: n_dias_insertados}.
    """
    df_full = load_news_dataset(csv_path, date_col, text_col, ticker_col)
    conn    = _get_conn()
    results: dict[str, int] = {}

    for ticker in tickers:
        ticker = ticker.upper()
        logger.info("Procesando sentiment histórico para %s…", ticker)

        df_t = _filter_for_ticker(df_full, ticker)
        if df_t.empty:
            logger.warning("No se encontraron noticias para %s en el dataset.", ticker)
            results[ticker] = 0
            continue

        logger.info("  %d titulares encontrados para %s.", len(df_t), ticker)
        daily_scores = _aggregate_daily_scores(df_t, use_finbert=use_finbert)

        n_inserted = 0
        for date, score in daily_scores.items():
            date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
            if not overwrite:
                existing = conn.execute(
                    "SELECT 1 FROM sentiment_cache WHERE ticker=? AND date=? AND source=?",
                    (ticker, date_str, "composite"),
                ).fetchone()
                if existing:
                    continue
            conn.execute(
                "INSERT OR REPLACE INTO sentiment_cache VALUES (?,?,?,?)",
                (ticker, date_str, "composite", float(score)),
            )
            n_inserted += 1

        conn.commit()
        results[ticker] = n_inserted
        logger.info("  %s: %d días insertados en caché.", ticker, n_inserted)

    conn.close()
    return results


def get_cache_coverage(ticker: str) -> dict:
    """Devuelve estadísticas de cobertura del caché para un ticker."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT date, score FROM sentiment_cache WHERE ticker=? AND source=? ORDER BY date",
        (ticker, "composite"),
    ).fetchall()
    conn.close()
    if not rows:
        return {"ticker": ticker, "n_days": 0, "date_min": None, "date_max": None, "mean_score": None}
    dates  = [r[0] for r in rows]
    scores = [r[1] for r in rows]
    return {
        "ticker":     ticker,
        "n_days":     len(rows),
        "date_min":   dates[0],
        "date_max":   dates[-1],
        "mean_score": float(np.mean(scores)),
    }
