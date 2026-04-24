"""
Fase 4 — Pipeline de sentimiento: FinBERT + noticias (yfinance) + Reddit + StockTwits.

Score compuesto diario en [-1, 1] por ticker:
  news_score       — FinBERT sobre titulares de yfinance
  reddit_score     — FinBERT sobre posts de r/investing + r/stocks
  stocktwits_score — ratio bullish/bearish de la API pública de StockTwits

NOTAS DE DISEÑO:
  - FinBERT corre forzosamente en CPU (device=-1) para evitar conflicto con
    TensorFlow Metal en Apple Silicon (ambos compiten por la GPU → segfault).
  - Las APIs de noticias/Reddit/StockTwits devuelven datos actuales, no
    históricos por fecha. Por eso build_sentiment_history hace UN solo fetch
    por ticker y aplica ese score a todas las fechas recientes sin caché.
  - Para datos históricos (> history_cutoff_days días atrás) → 0.0 (neutral).
  - Fallback léxico si transformers no está instalado.
"""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import requests

# Evita que HuggingFace tokenizers cree procesos paralelos que dejan semáforos
# colgados al coexistir con PyTorch + TF Metal en el mismo proceso (Apple Silicon).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HEADERS = {
    "User-Agent": "InvestorSpecialistAgent/1.0 (open-source research project)"
}
_STOCKTWITS_URL = "https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
_REDDIT_URL     = "https://www.reddit.com/r/{sub}/search.json"

TICKER_TO_COMPANY = {
    "GOOGL": "Google Alphabet",
    "AAPL":  "Apple",
    "MSFT":  "Microsoft",
    "NVDA":  "NVIDIA",
}

_POSITIVE_WORDS = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "strong",
    "bullish", "buy", "growth", "profit", "gains", "outperform", "upgrade",
    "record", "positive", "upbeat", "optimistic", "soar", "soars",
}
_NEGATIVE_WORDS = {
    "miss", "misses", "drop", "drops", "fall", "falls", "weak", "bearish",
    "sell", "loss", "losses", "underperform", "downgrade", "warning",
    "negative", "pessimistic", "plunge", "plunges", "cut", "cuts",
}

_finbert_pipe = None


# ── FinBERT / fallback ─────────────────────────────────────────────────────────

def _load_finbert():
    """Carga el pipeline FinBERT (ProsusAI/finbert) en CPU, o None si transformers no está instalado."""
    global _finbert_pipe
    if _finbert_pipe is not None:
        return _finbert_pipe
    try:
        from transformers import pipeline as hf_pipeline
        logger.info("Cargando FinBERT (ProsusAI/finbert)…")
        # device=-1 fuerza CPU: evita conflicto TF Metal + PyTorch MPS en Apple Silicon
        _finbert_pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            truncation=True,
            max_length=512,
            device=-1,
        )
        logger.info("FinBERT cargado (CPU).")
    except ImportError:
        logger.warning(
            "transformers no instalado — usando scorer léxico como fallback. "
            "Instala con: pip install transformers"
        )
        _finbert_pipe = None
    return _finbert_pipe


def _lexical_score(text: str) -> float:
    """Score léxico financiero simple en [-1, 1]."""
    words = set(text.lower().split())
    pos   = len(words & _POSITIVE_WORDS)
    neg   = len(words & _NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def _score_texts(texts: list[str]) -> float:
    """Score medio [-1, 1] para una lista de textos con FinBERT (o fallback)."""
    if not texts:
        return 0.0

    pipe   = _load_finbert()
    scores: list[float] = []

    for text in texts[:25]:
        if not text or not text.strip():
            continue
        text = text[:512]
        if pipe is not None:
            try:
                result = pipe(text)[0]
                label  = result["label"].lower()
                prob   = float(result["score"])
                if label == "positive":
                    scores.append(prob)
                elif label == "negative":
                    scores.append(-prob)
                else:
                    scores.append(0.0)
            except Exception as exc:
                logger.debug("FinBERT error: %s", exc)
                scores.append(_lexical_score(text))
        else:
            scores.append(_lexical_score(text))

    return float(np.mean(scores)) if scores else 0.0


# ── Cache SQLite ───────────────────────────────────────────────────────────────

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


def _cache_get(conn: sqlite3.Connection, ticker: str, date: str, source: str) -> Optional[float]:
    row = conn.execute(
        "SELECT score FROM sentiment_cache WHERE ticker=? AND date=? AND source=?",
        (ticker, date, source),
    ).fetchone()
    return row[0] if row else None


def _cache_set(conn: sqlite3.Connection, ticker: str, date: str, source: str, score: float) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO sentiment_cache VALUES (?,?,?,?)",
        (ticker, date, source, score),
    )
    conn.commit()


# ── Fetchers ───────────────────────────────────────────────────────────────────

def _fetch_yfinance_news(ticker: str) -> list[str]:
    try:
        import yfinance as yf
        news   = yf.Ticker(ticker).news or []
        titles: list[str] = []
        for n in news[:30]:
            t = (
                n.get("content", {}).get("title")
                or n.get("title")
                or ""
            )
            if t:
                titles.append(t)
        return titles
    except Exception as exc:
        logger.debug("yfinance news error para %s: %s", ticker, exc)
        return []


def _fetch_stocktwits_score(ticker: str) -> float:
    """Ratio bullish/bearish normalizado a [-1, 1]. 0 si no hay datos."""
    try:
        r = requests.get(
            _STOCKTWITS_URL.format(ticker=ticker),
            headers=_HEADERS,
            timeout=10,
        )
        if r.status_code != 200:
            return 0.0
        messages = r.json().get("messages", [])
        bullish  = sum(
            1 for m in messages
            if (m.get("entities") or {}).get("sentiment", {}) is not None
            and (m.get("entities") or {}).get("sentiment", {}).get("basic") == "Bullish"
        )
        bearish = sum(
            1 for m in messages
            if (m.get("entities") or {}).get("sentiment", {}) is not None
            and (m.get("entities") or {}).get("sentiment", {}).get("basic") == "Bearish"
        )
        total = bullish + bearish
        if total == 0:
            return 0.0
        return (bullish / total - 0.5) * 2.0
    except Exception as exc:
        logger.debug("StockTwits error para %s: %s", ticker, exc)
        return 0.0


def _fetch_reddit_texts(ticker: str) -> list[str]:
    """Títulos de posts de r/investing y r/stocks (API pública, sin auth)."""
    company = TICKER_TO_COMPANY.get(ticker, ticker)
    texts: list[str] = []
    for sub in ("investing", "stocks"):
        try:
            r = requests.get(
                _REDDIT_URL.format(sub=sub),
                params={"q": f"{ticker} OR {company}", "sort": "new", "t": "week", "limit": 25},
                headers=_HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                continue
            for post in r.json().get("data", {}).get("children", []):
                title = post.get("data", {}).get("title", "")
                if title:
                    texts.append(title)
            time.sleep(0.5)
        except Exception as exc:
            logger.debug("Reddit r/%s error para %s: %s", sub, ticker, exc)
    return texts


# ── Score compuesto ────────────────────────────────────────────────────────────

def _fetch_current_composite(ticker: str) -> float:
    """
    Fetch fresco: yfinance + Reddit + StockTwits → score compuesto [-1, 1].
    Las APIs devuelven datos actuales (no históricos por fecha), así que este
    valor representa el sentimiento de hoy y se aplica a las fechas recientes.
    """
    news_texts       = _fetch_yfinance_news(ticker)
    news_score       = _score_texts(news_texts)
    reddit_texts     = _fetch_reddit_texts(ticker)
    reddit_score     = _score_texts(reddit_texts)
    stocktwits_score = _fetch_stocktwits_score(ticker)

    w_news       = float(_sentiment_cfg("news_weight",       0.50))
    w_reddit     = float(_sentiment_cfg("reddit_weight",     0.30))
    w_stocktwits = float(_sentiment_cfg("stocktwits_weight", 0.20))

    raw_scores: list[float] = []
    raw_weights: list[float] = []

    if news_texts:
        raw_scores.append(news_score)
        raw_weights.append(w_news)
    if reddit_texts:
        raw_scores.append(reddit_score)
        raw_weights.append(w_reddit)
    raw_scores.append(stocktwits_score)
    raw_weights.append(w_stocktwits)

    total_w   = sum(raw_weights)
    composite = sum(s * w for s, w in zip(raw_scores, raw_weights)) / total_w
    composite = float(np.clip(composite, -1.0, 1.0))

    logger.info(
        "Sentimiento %s: %.3f  (news=%.3f n=%d | reddit=%.3f n=%d | stocktwits=%.3f)",
        ticker, composite,
        news_score, len(news_texts),
        reddit_score, len(reddit_texts),
        stocktwits_score,
    )
    return composite


# ── API principal ──────────────────────────────────────────────────────────────

def _sentiment_cfg(key: str, default):
    try:
        return get("sentiment", key)
    except Exception:
        return default


def get_daily_sentiment(ticker: str, date: str | None = None) -> float:
    """
    Score de sentimiento compuesto [-1, 1] para ticker en date (YYYY-MM-DD).

    - Fecha en caché              → valor cacheado.
    - Fecha > history_cutoff_days → 0.0 (neutral histórico).
    - Fecha reciente sin caché    → fetch fresco + cachea.
    """
    if date is None:
        date = datetime.today().strftime("%Y-%m-%d")

    cutoff_days = int(_sentiment_cfg("history_cutoff_days", 30))
    cutoff = (datetime.today() - timedelta(days=cutoff_days)).strftime("%Y-%m-%d")
    conn   = _get_conn()

    cached = _cache_get(conn, ticker, date, "composite")
    if cached is not None:
        conn.close()
        return cached

    if date < cutoff:
        conn.close()
        return 0.0

    conn.close()
    score = _fetch_current_composite(ticker)
    conn  = _get_conn()
    _cache_set(conn, ticker, date, "composite", score)
    conn.close()
    return score


def build_sentiment_history(ticker: str, dates: pd.DatetimeIndex) -> pd.Series:
    """
    Serie de sentimiento para un rango de fechas de entrenamiento.

    Prioridad por fecha:
      1. Caché (tanto histórico cargado con build-sentiment como reciente).
      2. Fetch en vivo para fechas recientes (dentro de history_cutoff_days) sin caché.
      3. 0.0 neutral para fechas históricas sin datos en caché.

    Después de ejecutar `python -m src.main build-sentiment`, el caché tendrá
    scores reales para el histórico y este paso 3 dejará de ser necesario.
    """
    conn        = _get_conn()
    cutoff_days = int(_sentiment_cfg("history_cutoff_days", 30))
    cutoff      = (datetime.today() - timedelta(days=cutoff_days)).strftime("%Y-%m-%d")
    today       = datetime.today().strftime("%Y-%m-%d")
    scores: dict = {}
    recent_uncached: list = []

    for date in dates:
        date_str = date.strftime("%Y-%m-%d")
        if date_str > today:
            scores[date] = 0.0
            continue

        # Consultar caché para TODAS las fechas (incluyendo histórico)
        cached = _cache_get(conn, ticker, date_str, "composite")
        if cached is not None:
            scores[date] = cached
        elif date_str < cutoff:
            # Histórico sin datos en caché → neutral (mejorable con build-sentiment)
            scores[date] = 0.0
        else:
            # Reciente sin caché → programar fetch en vivo
            recent_uncached.append(date)

    conn.close()

    if recent_uncached:
        current_score = _fetch_current_composite(ticker)
        conn = _get_conn()
        for date in recent_uncached:
            date_str = date.strftime("%Y-%m-%d")
            _cache_set(conn, ticker, date_str, "composite", current_score)
            scores[date] = current_score
        conn.close()
        logger.info(
            "Sentimiento %s aplicado a %d fechas recientes (sin caché previo).",
            ticker, len(recent_uncached),
        )

    cached_historical = sum(1 for d, s in scores.items() if s != 0.0)
    logger.info(
        "Sentimiento %s: %d/%d fechas con score real (resto → 0.0 neutral).",
        ticker, cached_historical, len(dates),
    )
    return pd.Series(scores, name="sentiment_score")


def add_sentiment_features(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Añade columna `sentiment_score` [-1, 1] al DataFrame de features."""
    ticker = (ticker or get("data", "ticker")).upper()

    try:
        enabled = get("sentiment", "enabled")
    except Exception:
        enabled = True

    if not enabled:
        df["sentiment_score"] = 0.0
        return df

    logger.info("Calculando sentimiento para %s (%d fechas)…", ticker, len(df))
    series = build_sentiment_history(ticker, df.index)
    df["sentiment_score"] = series.reindex(df.index).fillna(0.0).values
    return df
