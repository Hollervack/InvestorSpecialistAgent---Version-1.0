"""
Elliott Wave analysis y Fibonacci feature engineering.

Componentes:
  1. ZigZag        — identifica pivotes significativos filtrando el ruido
  2. Fibonacci      — niveles de retroceso y extensión desde los últimos swings
  3. Wave position  — estima en qué fase del ciclo Elliott nos encontramos
  4. Features LSTM  — columnas numéricas listas para el modelo

Teoría de ondas de Elliott (resumen práctico):
  Impulso  (5 ondas): 1↑ 2↓ 3↑ 4↓ 5↑   (invertido en tendencia bajista)
  Corrección (3 ondas): A↓ B↑ C↓

  Reglas básicas:
    - Onda 2 nunca retrocede más del 100 % de Onda 1
    - Onda 3 NUNCA es la más corta de las impulsivas (1, 3, 5)
    - Onda 4 no entra en el territorio de precio de Onda 1
    - Las relaciones de longitud entre ondas siguen ratios de Fibonacci
      (0.618, 1.0, 1.272, 1.618, 2.618)

Features generadas por calculate_elliott_features():
  zz_trend          — dirección del ZigZag actual (+1 alcista / -1 bajista)
  zz_swing_pct      — progreso del swing en curso respecto al swing previo (0-1)
  fib_dist_236      — distancia normalizada al nivel 23.6 %
  fib_dist_382      — distancia normalizada al nivel 38.2 %
  fib_dist_500      — distancia normalizada al nivel 50.0 %
  fib_dist_618      — distancia normalizada al nivel 61.8 % (ratio áureo)
  fib_dist_786      — distancia normalizada al nivel 78.6 %
  fib_nearest       — ratio del nivel Fibonacci más cercano al precio
  wave_num          — número de onda estimado (1–8, normalizado 0–1)
  wave_maturity     — madurez de la onda actual (0 = inicio, 1 = fin esperado)
  wave3_candidate   — 1.0 si la onda actual tiene proporciones de Onda 3
  correction_depth  — profundidad del retroceso actual como ratio (0–1)
  impulse_strength  — fortaleza relativa del impulso actual (0–1)
"""
from __future__ import annotations

import bisect
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Constantes Fibonacci ───────────────────────────────────────────────────────

FIB_RETRACEMENT: list[float] = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
FIB_EXTENSION:   list[float] = [1.272, 1.618, 2.618]
FIB_ALL:         list[float] = FIB_RETRACEMENT + FIB_EXTENSION

# Columnas que añade este módulo
ELLIOTT_COLUMNS = [
    "zz_trend",
    "zz_swing_pct",
    "fib_dist_236",
    "fib_dist_382",
    "fib_dist_500",
    "fib_dist_618",
    "fib_dist_786",
    "fib_nearest",
    "wave_num",
    "wave_maturity",
    "wave3_candidate",
    "correction_depth",
    "impulse_strength",
]


# ── Pivot NamedTuple ───────────────────────────────────────────────────────────

class Pivot(NamedTuple):
    idx:   int    # posición en el array original
    price: float  # precio del pivote
    kind:  str    # 'H' = máximo local, 'L' = mínimo local


# ── ZigZag ────────────────────────────────────────────────────────────────────

def find_pivots(prices: np.ndarray, threshold: float = 0.05) -> list[Pivot]:
    """
    Detecta los pivotes significativos del precio mediante el algoritmo ZigZag.

    Un pivote HIGH se registra cuando, tras alcanzar un máximo local,
    el precio retrocede más de `threshold` (fracción). Análogamente para LOW.

    Args:
        prices:    Array 1D de precios de cierre.
        threshold: Movimiento mínimo relativo para validar un cambio de swing.
                   Ej. 0.05 = 5 %.

    Returns:
        Lista de Pivot ordenados cronológicamente. Siempre empieza en L o H
        dependiendo del primer movimiento significativo.
    """
    if len(prices) < 3:
        return []

    pivots: list[Pivot] = []
    direction     = 1 if prices[1] >= prices[0] else -1
    extreme_idx   = 0
    extreme_price = float(prices[0])

    for i in range(1, len(prices)):
        p = float(prices[i])

        if direction == 1:               # rastreando máximo
            if p >= extreme_price:
                extreme_price = p
                extreme_idx   = i
            elif extreme_price > 0 and (extreme_price - p) / extreme_price >= threshold:
                pivots.append(Pivot(extreme_idx, extreme_price, "H"))
                direction     = -1
                extreme_price = p
                extreme_idx   = i
        else:                            # rastreando mínimo
            if p <= extreme_price:
                extreme_price = p
                extreme_idx   = i
            elif extreme_price > 0 and (p - extreme_price) / extreme_price >= threshold:
                pivots.append(Pivot(extreme_idx, extreme_price, "L"))
                direction     = 1
                extreme_price = p
                extreme_idx   = i

    # Pivote final pendiente de confirmar
    kind = "H" if direction == 1 else "L"
    if not pivots or pivots[-1].idx != extreme_idx:
        pivots.append(Pivot(extreme_idx, extreme_price, kind))

    return pivots


def zigzag_series(prices: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """
    Construye la línea ZigZag como serie temporal (un valor por barra),
    interpolando linealmente entre pivotes confirmados.

    Los valores entre el último pivote confirmado y el bar actual reflejan
    el extremo provisional en curso (sin confirmar todavía).
    """
    n      = len(prices)
    zz     = np.full(n, np.nan)
    pivots = find_pivots(prices, threshold)

    if not pivots:
        return zz

    # Marcar pivotes confirmados e interpolar entre ellos
    for a, b in zip(pivots[:-1], pivots[1:]):
        idxs = np.arange(a.idx, b.idx + 1)
        zz[a.idx: b.idx + 1] = np.linspace(a.price, b.price, len(idxs))

    # Último pivote: extender hasta el final del array
    last = pivots[-1]
    zz[last.idx:] = last.price

    return zz


# ── Fibonacci ─────────────────────────────────────────────────────────────────

def fibonacci_levels(swing_high: float, swing_low: float) -> dict[float, float]:
    """
    Calcula todos los niveles de retroceso y extensión de Fibonacci
    para un swing definido por su máximo y mínimo.

    Returns:
        Dict {ratio: precio_del_nivel}
    """
    diff   = swing_high - swing_low
    levels = {}
    for r in FIB_RETRACEMENT:
        levels[r] = swing_high - r * diff          # retrocesos desde el high
    for r in FIB_EXTENSION:
        levels[r] = swing_low - (r - 1.0) * diff   # extensiones por debajo del low
    return levels


def fibonacci_distances(price: float,
                         swing_high: float,
                         swing_low: float) -> dict[str, float]:
    """
    Calcula la distancia normalizada del precio actual a cada nivel Fibonacci.

    La normalización es por el tamaño del swing (swing_high - swing_low),
    haciendo las distancias comparables entre distintos activos y períodos.

    Returns:
        Dict con claves 'fib_dist_{ratio*1000:.0f}' y su distancia (≥ 0).
        También incluye 'fib_nearest' con el ratio del nivel más cercano.
    """
    diff = swing_high - swing_low
    if diff <= 0:
        return {f"fib_dist_{int(r*1000)}": 0.0 for r in FIB_ALL} | {"fib_nearest": 0.5}

    levels  = fibonacci_levels(swing_high, swing_low)
    dists   = {r: abs(price - lvl) / diff for r, lvl in levels.items()}
    nearest = min(dists, key=dists.get)

    result: dict[str, float] = {}
    for r in FIB_RETRACEMENT[1:-1]:   # 0.236, 0.382, 0.5, 0.618, 0.786
        key = f"fib_dist_{int(r * 1000)}"
        result[key] = float(np.clip(dists[r], 0, 5))

    result["fib_nearest"] = float(nearest)
    return result


# ── Wave position ─────────────────────────────────────────────────────────────

def _swing_magnitudes(pivots: list[Pivot]) -> list[float]:
    """Magnitud relativa de cada swing entre pivotes consecutivos."""
    mags = []
    for a, b in zip(pivots[:-1], pivots[1:]):
        if a.price > 0:
            mags.append(abs(b.price - a.price) / a.price)
    return mags


def _dominant_trend(pivots: list[Pivot]) -> int:
    """
    Determina la tendencia dominante observando Higher Highs/Lows (alcista)
    o Lower Highs/Lows (bajista) entre los últimos pivotes.

    Returns:
        +1 alcista, -1 bajista, 0 lateral
    """
    highs = [p.price for p in pivots if p.kind == "H"]
    lows  = [p.price for p in pivots if p.kind == "L"]

    if len(highs) < 2 or len(lows) < 2:
        return 0

    hh = highs[-1] > highs[-2]   # Higher High
    hl = lows[-1]  > lows[-2]    # Higher Low
    lh = highs[-1] < highs[-2]   # Lower High
    ll = lows[-1]  < lows[-2]    # Lower Low

    if hh and hl:
        return 1
    if lh and ll:
        return -1
    return 0


def estimate_wave_position(pivots: list[Pivot],
                            current_price: float) -> dict[str, float]:
    """
    Estima la posición en el ciclo de ondas de Elliott basándose en los
    últimos N pivotes del ZigZag.

    Metodología:
      - Se usan hasta los 9 últimos pivotes (cubre 5+3 ondas = ciclo completo).
      - La tendencia dominante se extrae de Higher Highs/Lows.
      - El número de onda se estima contando swings desde el inicio de la
        secuencia visible, mapeado al ciclo 1-8.
      - La madurez mide cuánto progresó el precio en el swing actual
        respecto al swing promedio histórico de ese activo.
      - La detección de Onda 3 usa el ratio entre el swing actual y el
        primero: típicamente 1.3x–2.0x (Fibonacci 1.618x ideal).
      - La profundidad de corrección mide el retroceso desde el último
        extremo respecto al swing completo previo.

    Returns:
        Dict con las features de posición de onda (todas en rango 0–1 o ±1).
    """
    default = {
        "wave_num":          0.5,
        "wave_direction":    0.0,
        "wave_maturity":     0.5,
        "wave3_candidate":   0.0,
        "correction_depth":  0.5,
        "impulse_strength":  0.0,
    }

    if len(pivots) < 3:
        return default

    recent = pivots[-9:]
    mags   = _swing_magnitudes(recent)
    trend  = _dominant_trend(recent)

    # ── Número de onda (1-8) normalizado a 0-1 ──────────────────────────────
    n_swings = len(recent) - 1
    wave_raw = (n_swings % 8) + 1          # 1..8
    wave_norm = (wave_raw - 1) / 7.0       # 0..1

    # Dirección de la onda actual
    if trend != 0:
        # Onda impar en alcista = impulso alcista, par = correctiva
        wave_dir = trend * (1.0 if wave_raw % 2 == 1 else -1.0)
    else:
        wave_dir = 0.0

    # ── Madurez de la onda actual ──────────────────────────────────────────
    last_pivot = recent[-1]
    swing_now  = abs(current_price - last_pivot.price)
    if mags:
        avg_swing = np.mean(mags) * abs(last_pivot.price)
        maturity  = float(np.clip(swing_now / max(avg_swing, 1e-8), 0, 1))
    else:
        maturity = 0.5

    # ── Candidato a Onda 3 (el swing más poderoso, ratio 1.618) ───────────
    wave3 = 0.0
    if len(mags) >= 2:
        ratio = mags[-1] / max(mags[0], 1e-8)
        wave3 = 1.0 if 1.3 <= ratio <= 2.5 else 0.0
        impulse_strength = float(np.clip(ratio / 2.618, 0, 1))
    else:
        impulse_strength = 0.0

    # ── Profundidad de corrección ──────────────────────────────────────────
    correction = 0.0
    if len(recent) >= 2:
        prev  = recent[-2].price
        last  = recent[-1].price
        full  = abs(last - prev)
        ret   = abs(current_price - last)
        correction = float(np.clip(ret / max(full, 1e-8), 0, 1))

    return {
        "wave_num":         wave_norm,
        "wave_direction":   wave_dir,
        "wave_maturity":    maturity,
        "wave3_candidate":  wave3,
        "correction_depth": correction,
        "impulse_strength": impulse_strength,
    }


# ── Feature engineering principal ─────────────────────────────────────────────

def calculate_elliott_features(df: pd.DataFrame,
                                 zigzag_threshold: float = None) -> pd.DataFrame:
    """
    Calcula todas las features de Elliott Wave y Fibonacci y las añade al
    DataFrame como nuevas columnas (ver ELLIOTT_COLUMNS).

    El cálculo es causal: para cada barra i solo se usan los datos de
    0..i, sin filtración de información futura (no look-ahead bias).

    Args:
        df:                DataFrame con al menos la columna 'Close'.
        zigzag_threshold:  Umbral de swing mínimo. Si None, se lee del config.

    Returns:
        DataFrame con las columnas de ELLIOTT_COLUMNS añadidas.
    """
    if df is None or df.empty:
        raise ValueError("El DataFrame de entrada está vacío o es None.")
    if "Close" not in df.columns:
        raise ValueError("El DataFrame debe contener la columna 'Close'.")

    threshold = zigzag_threshold
    if threshold is None:
        threshold = get("indicators", "zigzag_threshold")

    prices = df["Close"].values.astype(float)

    # Calcular todos los pivotes sobre la serie completa
    all_pivots = find_pivots(prices, threshold)

    # Índices de pivotes para búsqueda binaria
    pivot_indices = [p.idx for p in all_pivots]

    # Inicializar columnas de resultado
    n = len(df)
    cols: dict[str, np.ndarray] = {c: np.full(n, np.nan) for c in ELLIOTT_COLUMNS}

    for i in range(n):
        price = prices[i]

        # Pivotes disponibles hasta la barra i (causal)
        pos = bisect.bisect_right(pivot_indices, i)
        available = all_pivots[:pos]

        if len(available) < 2:
            continue

        last_pivot = available[-1]
        prev_pivot = available[-2]

        # ── ZigZag trend y swing progress ───────────────────────────────
        if last_pivot.kind == "H":
            cols["zz_trend"][i] = 1.0 if prev_pivot.kind == "L" else -1.0
        else:
            cols["zz_trend"][i] = -1.0 if prev_pivot.kind == "H" else 1.0

        swing_size = abs(last_pivot.price - prev_pivot.price)
        current_move = abs(price - last_pivot.price)
        cols["zz_swing_pct"][i] = float(
            np.clip(current_move / max(swing_size, 1e-8), 0, 2)
        )

        # ── Fibonacci (swing entre los dos últimos pivotes) ──────────────
        high = max(last_pivot.price, prev_pivot.price)
        low  = min(last_pivot.price, prev_pivot.price)

        fib = fibonacci_distances(price, high, low)
        cols["fib_dist_236"][i] = fib.get("fib_dist_236", np.nan)
        cols["fib_dist_382"][i] = fib.get("fib_dist_382", np.nan)
        cols["fib_dist_500"][i] = fib.get("fib_dist_500", np.nan)
        cols["fib_dist_618"][i] = fib.get("fib_dist_618", np.nan)
        cols["fib_dist_786"][i] = fib.get("fib_dist_786", np.nan)
        cols["fib_nearest"][i]  = fib.get("fib_nearest",  np.nan)

        # ── Wave position ────────────────────────────────────────────────
        wp = estimate_wave_position(available, price)
        cols["wave_num"][i]         = wp["wave_num"]
        cols["wave_maturity"][i]    = wp["wave_maturity"]
        cols["wave3_candidate"][i]  = wp["wave3_candidate"]
        cols["correction_depth"][i] = wp["correction_depth"]
        cols["impulse_strength"][i] = wp["impulse_strength"]

    for col, arr in cols.items():
        df[col] = arr

    # Contar NaN generados (primeras barras antes del primer swing)
    nan_count = int(np.isnan(cols["fib_dist_618"]).sum())
    logger.debug(
        "Elliott features calculadas | threshold=%.2f | NaN iniciales=%d",
        threshold, nan_count,
    )
    return df
