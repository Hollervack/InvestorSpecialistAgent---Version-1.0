"""
Descarga automática de datasets de noticias financieras históricas.

Fuentes:
  1. HuggingFace — ashraq/financial-news-articles (~306k artículos Reuters,
     sin cuenta requerida). Columnas: Date, Article.
  2. Kaggle (opcional) — miguelaenlle/massive-stock-news-analysis-eb-investor-sentiment
     (~2.7M titulares con ticker). Requiere ~/.kaggle/kaggle.json.

Ambos se normalizan a {date, title, ticker} y se fusionan en un CSV unificado
que sirve de entrada directa para `build-sentiment`.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Rutas de salida por defecto
DEFAULT_OUTPUT_DIR  = Path("data")
DEFAULT_MERGED_CSV  = DEFAULT_OUTPUT_DIR / "sentiment_news_merged.csv"

# Datasets HuggingFace verificados (orden: más datos+ticker primero)
HF_CANDIDATES = [
    {
        # 1.8M filas, 2019-2020, columna stock con ticker directo
        "repo":       "ashraq/financial-news",
        "date_col":   "date",
        "text_col":   "headline",
        "ticker_col": "stock",
        "split":      "train",
    },
    {
        # 447k filas Bloomberg, 2006-2013, sin ticker pero buen histórico
        "repo":       "danidanou/Bloomberg_Financial_News",
        "date_col":   "Date",
        "text_col":   "Headline",
        "ticker_col": None,
        "split":      "train",
    },
    {
        # 105k filas Reuters, 2006-2013, sin ticker
        "repo":       "danidanou/Reuters_Financial_News",
        "date_col":   "Date",
        "text_col":   "Headline",
        "ticker_col": None,
        "split":      "train",
    },
    {
        # 4.5k filas S&P500 con ticker symbol, más pequeño
        "repo":       "KrossKinetic/SP500-Financial-News-Articles-Time-Series",
        "date_col":   "Publishdate",
        "text_col":   "Title",
        "ticker_col": "symbol",
        "split":      "train",
    },
]

# Dataset Kaggle
KAGGLE_DATASET   = "miguelaenlle/massive-stock-news-analysis-eb-investor-sentiment"
KAGGLE_FILENAME  = "raw_analyst_ratings.csv"   # archivo principal del ZIP
KAGGLE_DATE_COL  = "date"
KAGGLE_TEXT_COL  = "headline"
KAGGLE_TICKER_COL = "stock"


# ── HuggingFace ────────────────────────────────────────────────────────────────

def _download_huggingface(output_dir: Path) -> Optional[pd.DataFrame]:
    """
    Prueba los datasets de HF_CANDIDATES en orden hasta encontrar uno con fecha.
    No requiere cuenta ni token para la mayoría.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("Librería 'datasets' no instalada. Instala con: pip install datasets")
        return None

    for candidate in HF_CANDIDATES:
        repo       = candidate["repo"]
        date_col   = candidate["date_col"]
        text_col   = candidate["text_col"]
        ticker_col = candidate["ticker_col"]
        split      = candidate["split"]

        logger.info("Probando dataset HuggingFace: %s …", repo)
        try:
            ds = load_dataset(repo, split=split, trust_remote_code=False)
            df = ds.to_pandas()
        except Exception as exc:
            logger.warning("  %s no disponible: %s", repo, exc)
            continue

        col_lower = {c.lower(): c for c in df.columns}
        logger.info("  Columnas: %s", list(df.columns))

        # Localizar columnas (case-insensitive)
        date_col_raw   = col_lower.get(date_col.lower())
        text_col_raw   = col_lower.get(text_col.lower())
        ticker_col_raw = col_lower.get(ticker_col.lower()) if ticker_col else None

        if date_col_raw is None or text_col_raw is None:
            logger.warning(
                "  %s: columnas esperadas ('%s', '%s') no encontradas — probando siguiente.",
                repo, date_col, text_col,
            )
            continue

        logger.info(
            "  Usando: fecha='%s'  texto='%s'%s",
            date_col_raw, text_col_raw,
            f"  ticker='{ticker_col_raw}'" if ticker_col_raw else "",
        )

        rename_map = {date_col_raw: "date", text_col_raw: "title"}
        if ticker_col_raw:
            rename_map[ticker_col_raw] = "ticker"

        df = df.rename(columns=rename_map)
        keep = ["date", "title"] + (["ticker"] if ticker_col_raw else [])
        df = df[keep].copy()

        df["date"]  = pd.to_datetime(df["date"], errors="coerce", utc=False)
        df          = df.dropna(subset=["date", "title"])

        if df.empty:
            logger.warning("  %s: 0 filas con fecha válida — probando siguiente.", repo)
            continue

        df["date"]  = df["date"].dt.normalize().dt.strftime("%Y-%m-%d")
        df["title"] = df["title"].astype(str)
        if "ticker" not in df.columns:
            df["ticker"] = None
        else:
            df["ticker"] = df["ticker"].astype(str).str.upper()

        out_path = output_dir / "hf_financial_news.csv"
        df[["date", "title", "ticker"]].to_csv(out_path, index=False)
        logger.info(
            "HuggingFace (%s): %d artículos  %s → %s  → %s",
            repo, len(df), df["date"].min(), df["date"].max(), out_path,
        )
        return df[["date", "title", "ticker"]]

    logger.error(
        "Ningún dataset de HuggingFace disponible con columna de fecha. "
        "Configura Kaggle para obtener datos históricos."
    )
    return None


# ── Kaggle ─────────────────────────────────────────────────────────────────────

def _kaggle_token_exists() -> bool:
    return os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json"))


def _download_kaggle(output_dir: Path) -> Optional[pd.DataFrame]:
    """
    Descarga el dataset de Kaggle usando la API oficial.
    Requiere ~/.kaggle/kaggle.json (token gratuito).
    """
    if not _kaggle_token_exists():
        logger.info(
            "~/.kaggle/kaggle.json no encontrado — omitiendo Kaggle.\n"
            "  Para habilitarlo:\n"
            "    1. Crea cuenta gratuita en kaggle.com\n"
            "    2. Account → Settings → API → Create New Token\n"
            "    3. Mueve el archivo descargado a ~/.kaggle/kaggle.json\n"
            "    4. chmod 600 ~/.kaggle/kaggle.json\n"
            "    5. pip install kaggle"
        )
        return None

    try:
        import kaggle  # noqa: F401
    except ImportError:
        logger.warning("Paquete 'kaggle' no instalado. Instala con: pip install kaggle")
        return None

    zip_path = output_dir / "kaggle_stock_news.zip"
    logger.info("Descargando %s desde Kaggle…", KAGGLE_DATASET)
    try:
        import subprocess
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
             "-p", str(output_dir), "--quiet"],
            capture_output=True, text=True, check=True,
        )
        if result.returncode != 0:
            logger.error("Kaggle error: %s", result.stderr)
            return None
    except Exception as exc:
        logger.error("Error ejecutando kaggle CLI: %s", exc)
        return None

    # Buscar el ZIP descargado
    zip_files = list(output_dir.glob("*.zip"))
    if not zip_files:
        logger.error("No se encontró ZIP descargado de Kaggle en %s", output_dir)
        return None
    zip_path = max(zip_files, key=lambda p: p.stat().st_mtime)

    extract_dir = output_dir / "kaggle_extracted"
    extract_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
        logger.info("Kaggle ZIP extraído en %s: %s", extract_dir, zf.namelist())

    # Buscar el CSV principal
    csv_candidates = list(extract_dir.rglob("*.csv"))
    if not csv_candidates:
        logger.error("No se encontraron CSV en el ZIP de Kaggle.")
        return None

    # Preferir el archivo con más filas
    target = None
    for candidate in csv_candidates:
        if KAGGLE_FILENAME in candidate.name:
            target = candidate
            break
    if target is None:
        target = max(csv_candidates, key=lambda p: p.stat().st_size)

    logger.info("Cargando CSV de Kaggle: %s", target)
    try:
        df = pd.read_csv(target, low_memory=False)
    except Exception as exc:
        logger.error("Error leyendo CSV de Kaggle: %s", exc)
        return None

    # Normalizar columnas
    col_lower = {c.lower(): c for c in df.columns}
    date_col   = col_lower.get(KAGGLE_DATE_COL, col_lower.get("date", None))
    text_col   = col_lower.get(KAGGLE_TEXT_COL, col_lower.get("headline", col_lower.get("title", None)))
    ticker_col = col_lower.get(KAGGLE_TICKER_COL, col_lower.get("ticker", col_lower.get("stock", None)))

    if date_col is None or text_col is None:
        logger.error(
            "No se encontraron columnas de fecha/texto. Columnas disponibles: %s",
            list(df.columns),
        )
        return None

    df = df.rename(columns={date_col: "date", text_col: "title"})
    if ticker_col:
        df = df.rename(columns={ticker_col: "ticker"})
        df["ticker"] = df["ticker"].astype(str).str.upper()
    else:
        df["ticker"] = None

    df["date"]  = pd.to_datetime(df["date"], errors="coerce", utc=False)
    df          = df.dropna(subset=["date", "title"])
    df["date"]  = df["date"].dt.normalize().dt.strftime("%Y-%m-%d")
    df["title"] = df["title"].astype(str)

    out_path = output_dir / "kaggle_stock_news_clean.csv"
    df[["date", "title", "ticker"]].to_csv(out_path, index=False)
    logger.info("Kaggle: %d titulares guardados en %s", len(df), out_path)
    return df[["date", "title", "ticker"]]


# ── Fusión ─────────────────────────────────────────────────────────────────────

def download_and_merge(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    merged_path: Path = DEFAULT_MERGED_CSV,
    skip_hf: bool = False,
    skip_kaggle: bool = False,
) -> Path:
    """
    Descarga HuggingFace y/o Kaggle, fusiona en un CSV unificado y lo guarda.
    Devuelve la ruta del CSV fusionado.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    if not skip_hf:
        df_hf = _download_huggingface(output_dir)
        if df_hf is not None:
            df_hf["source"] = "huggingface"
            frames.append(df_hf)

    if not skip_kaggle:
        df_kg = _download_kaggle(output_dir)
        if df_kg is not None:
            df_kg["source"] = "kaggle"
            frames.append(df_kg)

    if not frames:
        raise RuntimeError(
            "No se pudo descargar ningún dataset. "
            "Comprueba conexión a internet y/o configura ~/.kaggle/kaggle.json."
        )

    df_merged = pd.concat(frames, ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["date", "title"])
    df_merged = df_merged.sort_values("date")
    df_merged.to_csv(merged_path, index=False)

    logger.info(
        "Dataset fusionado: %d titulares (%s — %s) → %s",
        len(df_merged),
        df_merged["date"].min(),
        df_merged["date"].max(),
        merged_path,
    )
    return merged_path
