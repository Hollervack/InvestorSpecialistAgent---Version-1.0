# InvestorSpecialistAgent

Sistema de análisis de inversión automatizado que combina un Transformer PyTorch con XGBoost, un meta-learner de stacking, 34 indicadores técnicos + sentimiento FinBERT, y alertas por Telegram.

---

## Tabla de contenidos

1. [Descripción general](#descripción-general)
2. [Arquitectura](#arquitectura)
3. [Instalación](#instalación)
4. [Configuración](#configuración)
5. [Comandos CLI](#comandos-cli)
6. [Pipeline de datos](#pipeline-de-datos)
7. [Features del modelo](#features-del-modelo)
8. [Modelos](#modelos)
9. [Señales](#señales)
10. [Backtesting y validación](#backtesting-y-validación)
11. [Seguimiento de rendimiento](#seguimiento-de-rendimiento)
12. [Notificaciones Telegram](#notificaciones-telegram)
13. [Estructura del proyecto](#estructura-del-proyecto)
14. [Dependencias](#dependencias)

---

## Descripción general

InvestorSpecialistAgent analiza datos de mercado en tiempo real para generar señales de inversión diarias (COMPRA / VENDE / ESPERA) con 5 niveles de convicción. El sistema:

- Descarga datos históricos OHLCV de Yahoo Finance
- Calcula 34 features técnicas (RSI, Bollinger, Elliott Waves, VIX, QQQ, earnings, sentiment)
- Entrena un ensemble Transformer-largo + XGBoost + Transformer-corto con meta-learner de stacking
- Genera probabilidades de subida/bajada en un horizonte de 3 días
- Aplica umbral de incertidumbre epistémica (std ensemble > 0.12 → ESPERA)
- Valida históricamente con backtest y walk-forward
- Se reentena automáticamente si el hit rate reciente cae por debajo del 55%
- Envía alertas formateadas por Telegram

**Resultados backtest 2022-2026 (Fase E, meta-learner):**
hit_rate=64.1% | return=+551% | Sharpe=5.42 | max_dd=-22.5% | vs Buy&Hold +221%

---

## Arquitectura

```
                     ┌──────────────────────────────────────────┐
                     │               ENSEMBLE                    │
  Datos históricos   │                                           │
  (2 años OHLCV)  →  │  Transformer-largo  (window=40, 34 feat) │
       +           →  │  Transformer-corto  (window=20, 34 feat) │ → [prob_long, prob_xgb, prob_short]
  34 indicadores  →  │  XGBoost            (último día)          │
  + sentimiento   →  │                                           │
                     └──────────────────────────────────────────┘
                                          │
                          ┌───────────────▼───────────────┐
                          │       META-LEARNER             │
                          │  LogisticRegression stacking   │
                          │  (rsi, vix, ma200, vol...)     │──→ prob_final ∈ [0,1]
                          └───────────────┬───────────────┘
                                          │
                          ┌───────────────▼───────────────┐
                          │       LÓGICA DE SEÑAL          │
                          │  umbral + RSI + Bollinger      │
                          │  std > 0.12 → ESPERA           │
                          └───────────────┬───────────────┘
                                          │
                          ┌───────────────▼───────────────┐
                          │   SQLite + Telegram alert      │
                          └───────────────────────────────┘
```

**Transformer** (PyTorch, MPS/CPU) aprende patrones temporales con atención multi-cabeza.  
**XGBoost** aprende interacciones no lineales sobre las features del día más reciente.  
**Meta-learner** (stacking) aprende cuándo confiar en cada modelo según el régimen de mercado (VIX, RSI, MA200, volatilidad). Reemplaza pesos fijos — fallback a [0.30, 0.55, 0.15] si no existe modelo entrenado.  
**Gating automático**: un Transformer se excluye del ensemble si su val_acc < 50.5%.

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/hollervack/investorspecialistagent.git
cd InvestorSpecialistAgent

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Instalar PyTorch (VPS CPU / macOS MPS)
# CPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# macOS con Apple Silicon (MPS):
pip install torch

# 4. Instalar el resto de dependencias
pip install -r requirements.txt

# 5. Configurar variables de entorno
cp .env.example .env
# Editar .env con tus credenciales de Telegram
```

### Variables de entorno (.env)

```env
TELEGRAM_BOT_TOKEN=<token de tu bot>
TELEGRAM_CHAT_ID=<tu chat id>
```

---

## Configuración

Todos los parámetros del sistema viven en `config/settings.yaml`.

```yaml
data:
  ticker: GOOGL
  start_date: "2018-01-01"
  period_live: "2y"
  raw_path: data/raw/{ticker}_raw.csv
  processed_path: data/processed/{ticker}_processed.csv

model:
  window: 40                    # Lookback Transformer-largo
  window_short: 20              # Lookback Transformer-corto
  train_split: 0.8
  target_horizon: 3             # Días a futuro para el target
  target_min_pct: 0.01
  # Transformer
  d_model: 32
  n_heads: 4
  n_layers: 2
  d_ff: 64
  learning_rate: 0.0005
  n_ensemble_seeds: 1
  # XGBoost
  n_estimators: 450
  max_depth: 3
  xgb_learning_rate: 0.08589
  subsample: 0.7
  colsample_bytree: 0.6

signals:
  lstm_threshold: 0.60          # Prob ≥ 0.60 → COMPRA / ≤ 0.40 → VENDE
  strong_threshold: 0.70        # Prob ≥ 0.70 → COMPRA_FUERTE / ≤ 0.30 → VENDE_FUERTE
  uncertainty_threshold: 0.12   # std ensemble > 0.12 → ESPERA
  rsi_overbought: 70
  rsi_oversold: 30

scheduler:
  run_time: "15:00"
  timezone: "Europe/Madrid"
  retrain_weekday: 0            # 0=lunes, hora 16:00

database:
  path: data/signals.db
```

---

## Comandos CLI

Todos los comandos se ejecutan con `python -m src.main <comando> [opciones]`.

### `train` — Entrenar el modelo

```bash
python -m src.main train --ticker GOOGL --extra-tickers AAPL MSFT NVDA
```

Descarga datos, calcula 34 indicadores, entrena Transformer-largo + XGBoost + Transformer-corto + meta-learner y guarda los modelos con timestamp.

**Salida:**
- `src/models/GOOGL_transformer_{ts}.pt` (largo y corto)
- `src/models/GOOGL_xgb_{ts}.pkl`
- `src/models/GOOGL_meta_learner_{ts}.pkl`
- Log con accuracy de test, val_acc de Transformers y best_iteration de XGBoost

---

### `signal` — Generar la señal del día

```bash
python -m src.main signal --ticker GOOGL
```

Descarga datos frescos, carga los modelos más recientes, genera la predicción del ensemble vía meta-learner y envía el resultado por Telegram. Antes evalúa señales pendientes del historial.

---

### `simulate` — Paper trading

```bash
python -m src.main simulate --ticker GOOGL --start 2024-01-01
```

Simula paper trading sobre datos históricos siguiendo las señales del ensemble completo (con meta-learner). Útil para validar el sistema antes de operar con dinero real.

---

### `tune` — Optimización de hiperparámetros (Optuna)

```bash
python -m src.main tune --ticker GOOGL --trials 50 --mode both
```

Búsqueda bayesiana con Optuna. Optimiza simultáneamente Transformer y XGBoost. Al terminar escribe los mejores parámetros en `config/settings.yaml`.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--trials` | Trials por modelo | 30 |
| `--mode` | `lstm`, `xgboost` o `both` | `both` |

---

### `backtest` — Validación histórica

```bash
python -m src.main backtest --ticker GOOGL --start 2022-01-01 --end 2026-01-01
```

Simula el sistema completo (ensemble + meta-learner) sobre datos históricos. Calcula:

- Tasa de acierto (señales accionables, excluye ESPERA)
- Retorno medio por operación y retorno acumulado
- Sharpe ratio y máximo drawdown
- Benchmark buy-and-hold del período

| Opción | Descripción |
|--------|-------------|
| `--start` | Fecha inicio (YYYY-MM-DD) |
| `--end` | Fecha fin (YYYY-MM-DD, default: hoy) |
| `--no-db` | No guardar en base de datos |

---

### `walkforward` — Validación walk-forward

```bash
python -m src.main walkforward --ticker GOOGL --step quarterly --min-train 500
```

Entrena y evalúa el ensemble de forma secuencial sin data leakage. Cada iteración entrena solo con datos pasados y mide sobre datos futuros.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--step` | `monthly` (21d), `quarterly` (63d), `weekly` (5d) o nº días | `quarterly` |
| `--min-train` | Barras mínimas de entrenamiento inicial | 500 |

---

### `build-sentiment` — Construir caché de sentimiento

```bash
python -m src.main build-sentiment --ticker GOOGL
```

Descarga y procesa titulares históricos con FinBERT (HuggingFace). Guarda las puntuaciones de sentimiento en SQLite para usarlas como feature en entrenamiento e inferencia.

---

### `shap` — Importancia de features

```bash
python -m src.main shap --ticker GOOGL --top 20
```

Calcula valores SHAP exactos (TreeExplainer) sobre el modelo XGBoost. Muestra la tabla de importancia y guarda un beeswarm plot en `data/`.

---

### `performance` — Rendimiento de señales en producción

```bash
python -m src.main performance --ticker GOOGL
```

Evalúa señales cuyo horizonte ya venció, descarga el precio real y actualiza `outcome_correct` en la base de datos. Muestra la tasa de acierto global y por tipo de señal.

---

### `history` — Historial de señales

```bash
python -m src.main history --ticker GOOGL --limit 20
```

Muestra las últimas N señales almacenadas en la base de datos.

---

### `schedule` — Ejecución automática diaria

```bash
python -m src.main schedule --ticker GOOGL
```

Ejecuta la señal diariamente a la hora configurada en `scheduler.run_time`. Incluye job semanal de reentrenamiento automático (lunes 16:00) si el hit rate reciente cae por debajo del 55%. Funciona como daemon (Ctrl+C para detener).

---

## Pipeline de datos

```
yfinance.history(period="2y")
        │
        ▼
[Open, High, Low, Close, Volume]
        │
        ▼
calculate_all_indicators()
        ├── RSI (14)
        ├── Bollinger Bands (20, 2σ) + MA20
        ├── Elliott Waves: ZigZag + Fibonacci
        ├── Contexto de mercado: SPX, VIX, QQQ
        ├── Momentum: MACD, ATR, ADX, DI+/−
        ├── Régimen: MA50, MA200, volatilidad realizada
        ├── Earnings: días al próximo reporte
        └── Sentimiento: FinBERT score (caché SQLite)
        │
        ▼
per-window MinMaxScaler → ventanas deslizantes (40 / 20 días)
        │
        ▼
X: (n_samples, window, 34)   y: binario (subida ≥ 1% en 3 días)
        │
        ├──→ Transformer-largo training  (window=40)
        ├──→ Transformer-corto training  (window=20)
        ├──→ XGBoost training (última fila de cada ventana)
        └──→ Meta-learner training (test set, stacking)
```

El escalado es **por ventana** (per-window MinMaxScaler), idéntico entre training e inferencia. El procesado se guarda en `data/processed/{TICKER}_processed.csv`.

---

## Features del modelo

El modelo utiliza **34 features** organizadas en 9 grupos:

| Grupo | Features |
|-------|----------|
| **Precio y volumen** | Close, Volume |
| **Indicadores clásicos** | RSI, BB_upper, BB_lower, MA20 |
| **Elliott Wave — ZigZag** | zz_trend, zz_swing_pct |
| **Elliott Wave — Fibonacci** | fib_dist_382, fib_dist_500, fib_dist_618, fib_nearest |
| **Elliott Wave — Posición** | wave_maturity, correction_depth, impulse_strength |
| **Contexto de mercado** | spx_ret_5d, vix, vix_ret_1d, googl_vs_spx, qqq_ret_1d |
| **Momentum y volatilidad** | macd, macd_signal, atr_pct, adx, di_plus, di_minus |
| **Régimen de mercado** | price_vs_ma200, ma50_vs_ma200, ma50_slope, year_position, realized_vol |
| **Earnings** | days_to_earnings |
| **Sector** | googl_vs_qqq, meta_ret_1d |
| **Sentimiento** | finbert_score |

QQQ (desde 1999) reemplaza a XLC (desde 2018) para mayor historia. TNX excluido por ser no estacionario.

---

## Modelos

### Transformer (PyTorch)

Dos instancias: largo (window=40) y corto (window=20).

```
Input (batch, window, 34)
  → Linear projection → d_model=32
  → Positional Encoding
  → TransformerEncoder (n_layers=2, n_heads=4, d_ff=64)
  → Last token → Dense(1, sigmoid)   ← prob_up ∈ [0, 1]
```

- Optimizador: Adam (lr=0.0005)
- Loss: binary_crossentropy
- Early stopping: patience=20 sobre val_loss
- Gating: excluido del ensemble si val_acc < 50.5%
- Persistencia: `src/models/{TICKER}_transformer_{ts}.pt` + `_config.json`
- Dispositivo: MPS (Apple Silicon), CUDA (GPU) o CPU

### XGBoost

Clasificador binario sobre las features del **último día** de la ventana:

```
Input (batch, 34)
  → XGBClassifier
      n_estimators=450, max_depth=3, learning_rate=0.08589
      subsample=0.7, colsample_bytree=0.6
      tree_method='hist'
  → prob_up ∈ [0, 1]
```

- Persistencia: `src/models/{TICKER}_xgb_{ts}.pkl` (joblib)

### Meta-learner

LogisticRegression de stacking entrenada sobre el test set:

```
Meta-features: [prob_long, prob_xgb, prob_short, rsi, vix, price_vs_ma200, ma50_vs_ma200, realized_vol]
  → LogisticRegression (C=1.0)
  → prob_final ∈ [0, 1]
```

Aprende cuándo confiar en cada modelo según el régimen de mercado. Fallback a pesos fijos [0.30, 0.55, 0.15] si no existe.

- Persistencia: `src/models/{TICKER}_meta_learner_{ts}.pkl`

---

## Señales

| Señal | Condición |
|-------|-----------|
| 🟢🟢 COMPRA_FUERTE | prob_final ≥ 0.70 y RSI < 70 |
| 🟢 COMPRA | prob_final ≥ 0.60 y RSI < 70 |
| 🟡 ESPERA | prob_final entre 0.40–0.60, o std ensemble > 0.12 |
| 🔴 VENDE | prob_down ≥ 0.60 y RSI > 30 |
| 🔴🔴 VENDE_FUERTE | prob_down ≥ 0.70 y RSI > 30 |

Fallbacks por Bollinger: precio en banda inferior → COMPRA; banda superior → VENDE.

### Ejemplo de alerta Telegram

```
📊 GOOGL — Señal del día

💰 Precio actual:           $175.40
📈 Prob. +1% en 3d:        72%
📊 RSI:                     58.3
📉 Confianza: [███████░░░]
😊 Sentimiento:              +0.61 (positivo)
⚖️  Put/Call ratio: 0.91 — mercado neutral
📅 Earnings en: 8d

🎯 Señal: 🟢🟢 COMPRA_FUERTE
📝 Alta convicción alcista (72%) — RSI no sobrecomprado
```

---

## Backtesting y validación

### Backtest histórico

Simula el sistema completo sobre datos pasados siguiendo las señales del ensemble + meta-learner.

Métricas reportadas:
- **Hit rate**: % de señales accionables correctas
- **Retorno medio** por operación y **retorno acumulado**
- **Sharpe ratio** (anualizado, rf=0)
- **Máximo drawdown**
- **Benchmark** buy-and-hold del período

### Walk-forward validation

Valida el ensemble en condiciones realistas (sin data leakage):

```
|─── train (500 días) ───|── test (63d) ──|
                          |─── train ───────────|── test ──|
                                                 |─── train ──────────────|── test ──|
```

Cada iteración reporta accuracy, Brier score y retorno simulado.

---

## Seguimiento de rendimiento

Las señales en producción se evalúan automáticamente pasado el `target_horizon` (3 días):

1. `cmd_signal` guarda cada señal en SQLite con `outcome_correct = NULL`
2. En la siguiente ejecución, `evaluate_pending_signals()` descarga el precio real
3. Calcula si la señal fue correcta y actualiza `outcome_correct ∈ {0, 1}`
4. `cmd_performance` agrega los resultados por tipo de señal
5. Si hit_rate reciente < 55% en las últimas 30 señales → reentrenamiento automático + notificación Telegram

**Criterio de acierto:**
- COMPRA / COMPRA_FUERTE: correcto si retorno ≥ +1% en 3 días
- VENDE / VENDE_FUERTE: correcto si retorno < +1% en 3 días
- ESPERA: no evaluado

---

## Notificaciones Telegram

1. Habla con [@BotFather](https://t.me/BotFather) en Telegram
2. Ejecuta `/newbot` y sigue las instrucciones
3. Copia el token y añádelo a `.env` como `TELEGRAM_BOT_TOKEN`
4. Inicia una conversación con tu bot
5. Obtén tu `chat_id` con: `https://api.telegram.org/bot<TOKEN>/getUpdates`
6. Añádelo a `.env` como `TELEGRAM_CHAT_ID`

---

## Estructura del proyecto

```
InvestorSpecialistAgent/
├── config/
│   └── settings.yaml                  # Configuración centralizada
├── data/
│   ├── raw/                           # CSV con datos OHLCV descargados
│   ├── processed/                     # CSV con los 34 indicadores calculados
│   └── signals.db                     # SQLite: señales, sentimiento y performance
├── logs/
│   └── agent.log
├── src/
│   ├── main.py                        # CLI — punto de entrada
│   ├── agent/
│   │   └── signal_generator.py        # Generación de señal en tiempo real
│   ├── analysis/
│   │   └── shap_analysis.py           # Importancia de features (SHAP)
│   ├── backtesting/
│   │   ├── backtest.py                # Simulación histórica
│   │   └── simulate.py                # Paper trading
│   ├── dashboard/
│   │   └── app.py                     # Dashboard Streamlit (opcional)
│   ├── data/
│   │   └── fetch_data.py              # Descarga de datos (yfinance)
│   ├── database/
│   │   ├── signal_store.py            # Persistencia en SQLite
│   │   └── performance_tracker.py     # Evaluación y reentrenamiento automático
│   ├── features/
│   │   ├── indicators.py              # Agregador de todos los indicadores
│   │   ├── earnings.py                # Calendario de earnings
│   │   ├── elliott_waves.py           # ZigZag + Fibonacci
│   │   ├── market_context.py          # SPX, VIX, QQQ
│   │   ├── momentum.py                # MACD, ATR, ADX
│   │   ├── regime.py                  # MA50, MA200, bull/bear
│   │   ├── sector.py                  # QQQ, META, put/call ratio
│   │   ├── sentiment.py               # Feature de sentimiento (caché SQLite)
│   │   ├── sentiment_downloader.py    # Descarga de titulares
│   │   └── sentiment_historical.py    # Procesado histórico con FinBERT
│   ├── models/
│   │   ├── transformer_model.py       # Transformer PyTorch (largo y corto)
│   │   ├── xgboost_model.py           # Modelo XGBoost
│   │   ├── meta_learner.py            # Meta-learner de stacking
│   │   ├── ensemble.py                # Fusión + gating + incertidumbre
│   │   ├── walkforward.py             # Validación walk-forward
│   │   ├── calibration.py             # Platt Scaling (opcional)
│   │   └── optuna_tuner.py            # Búsqueda bayesiana de hiperparámetros
│   ├── notifications/
│   │   └── telegram_notifier.py       # Envío de alertas a Telegram
│   └── utils/
│       ├── config.py                  # Carga y acceso a settings.yaml
│       └── logger.py                  # Logger con salida a consola y fichero
├── tests/                             # Suite de tests (pytest)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Dependencias

```
torch==2.11.0           # Transformer PyTorch (MPS/CUDA/CPU)
xgboost==2.1.4          # Modelo XGBoost
optuna==4.2.1           # Optimización bayesiana de hiperparámetros
shap==0.46.0            # Importancia de features
scikit-learn==1.8.0     # MinMaxScaler, LogisticRegression, métricas
scipy==1.17.1
pandas==2.2.3
numpy==1.26.4
yfinance==1.2.1         # Datos de mercado (OHLCV, earnings, opciones)
transformers==5.5.4     # FinBERT (sentimiento de noticias)
tokenizers==0.22.2
safetensors==0.7.0
huggingface-hub==1.11.0
nltk==3.9.4             # Sentimiento histórico
datasets==4.8.4
joblib==1.4.2           # Serialización de modelos
PyYAML==6.0.2
python-dotenv==1.0.1
requests==2.33.1        # API de Telegram
schedule==1.2.2         # Scheduler de ejecución diaria
streamlit==1.45.0       # Dashboard web (opcional)
matplotlib==3.10.8      # Gráficos SHAP
pytest==8.3.5
```

---

## Licencia

MIT
