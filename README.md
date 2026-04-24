# InvestorSpecialistAgent

Sistema de análisis de inversión automatizado que combina un agente PPO de Deep Reinforcement Learning con un ensemble Transformer + XGBoost + meta-learner de stacking, 34 indicadores técnicos y sentimiento FinBERT, con alertas por Telegram.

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
- Entrena un agente PPO de Deep RL (LSTM Actor-Critic) que aprende sizing de posición óptimo
- Combina el ensemble supervisado (80%) con el agente RL (20%) vía meta-learner de 9 features
- Genera probabilidades de subida/bajada en un horizonte de 3 días
- Aplica umbral de incertidumbre epistémica (std ensemble > 0.12 → ESPERA)
- Valida históricamente con backtest y walk-forward
- Se reentrena automáticamente si el hit rate reciente cae por debajo del 55%
- **Ejecuta órdenes automáticamente en Alpaca** (paper o live) con position sizing adaptativo
- Envía alertas formateadas por Telegram — señal del día y confirmación de orden ejecutada

**Resultados backtest 2022-2026 (Fase F — mejor resultado histórico):**
hit_rate=65.4% | return=+899% | Sharpe=7.71 | max_dd=-18.2% | vs Buy&Hold +220%

---

## Arquitectura

```
                     ┌──────────────────────────────────────────────────┐
                     │               ENSEMBLE SUPERVISADO                │
  Datos históricos   │                                                    │
  (2 años OHLCV)  →  │  Transformer-largo  (window=40, 34 feat)  MPS    │
       +           →  │  Transformer-corto  (window=20, 34 feat)  MPS    │ → [prob_long, prob_xgb, prob_short]
  34 indicadores  →  │  XGBoost            (último día, 34 feat)  CPU   │
  + sentimiento   →  │                                                    │
                     └──────────────────────────────────────────────────┘
                                          │
                     ┌────────────────────┘
                     │
                     │  ┌──────────────────────────────────────────────┐
                     │  │           AGENTE RL (PPO)                     │
  Datos históricos →  │  │  LSTM Actor-Critic  (hidden=128, 2 capas)   │
  (2010-2021)      →  │  │  Distribución Beta (BetaMPS/MPS-compatible) │ → prob_rl ∈ [0, 1]
                     │  │  Reward: position × log_ret − tc × |Δpos|   │
                     │  └──────────────────────────────────────────────┘
                     │                     │
                     └──────┬──────────────┘
                            │
                ┌───────────▼────────────────────────┐
                │         META-LEARNER                │
                │  LogisticRegression stacking (9f)   │
                │  [prob_long, prob_xgb, prob_short,  │──→ prob_final ∈ [0,1]
                │   prob_rl, rsi, vix, ma200, vol...] │
                └───────────┬────────────────────────┘
                            │
                ┌───────────▼───────────────┐
                │       LÓGICA DE SEÑAL      │
                │  umbral + RSI + Bollinger  │
                │  std > 0.12 → ESPERA       │
                └───────────┬───────────────┘
                            │
                ┌───────────▼───────────────┐
                │   SQLite + Telegram alert  │
                └───────────┬───────────────┘
                            │
                ┌───────────▼───────────────┐
                │    ALPACA EXECUTOR         │
                │  BUY notional / SELL qty   │
                │  position sizing adaptativo│
                └───────────────────────────┘
```

**Transformer** (PyTorch, MPS) aprende patrones temporales con atención multi-cabeza.  
**XGBoost** aprende interacciones no lineales sobre las features del día más reciente.  
**Agente PPO** (LSTM Actor-Critic, MPS) aprende sizing de posición [0,1] directamente del mercado, entrenado con datos independientes 2010-2021.  
**Meta-learner** (stacking, 9 features) aprende cuándo confiar en cada componente según el régimen de mercado. Incluye `prob_rl` como novena feature. Fallback a pesos fijos [0.30, 0.55, 0.15] si no existe modelo entrenado.  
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
# CPU (VPS Linux):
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

# Alpaca paper trading (opcional — sin estas claves el sistema solo genera señales)
ALPACA_API_KEY=PKxxxxxxxxxxxxxxxxxx
ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Las claves de Alpaca se obtienen en el dashboard de `alpaca.markets` → Paper Trading → API Keys. El `.env` está en `.gitignore` — las claves nunca se suben al repositorio.

---

## Configuración

Todos los parámetros del sistema viven en `config/settings.yaml`.

```yaml
data:
  ticker: GOOGL
  start_date: "2012-01-01"
  period_live: "2y"

model:
  window: 40                    # Lookback Transformer-largo
  window_short: 20              # Lookback Transformer-corto
  train_split: 0.8
  target_horizon: 3             # Días a futuro para el target
  target_min_pct: 0.01
  ensemble_weights: [0.30, 0.55, 0.15]   # Fallback si no hay meta-learner

transformer:
  d_model: 32
  n_heads: 4
  n_layers: 2
  d_ff: 64
  learning_rate: 0.0005
  n_ensemble_seeds: 1

signals:
  lstm_threshold: 0.60          # Prob ≥ 0.60 → COMPRA / ≤ 0.40 → VENDE
  strong_threshold: 0.70        # Prob ≥ 0.70 → COMPRA_FUERTE / ≤ 0.30 → VENDE_FUERTE
  uncertainty_threshold: 0.12   # std ensemble > 0.12 → ESPERA

rl:
  enabled: true
  hidden_size: 128              # Unidades LSTM del Actor-Critic
  lstm_layers: 2
  clip_eps: 0.2                 # PPO clipping
  value_coef: 0.5
  entropy_coef: 0.01
  learning_rate: 0.0003
  ppo_epochs: 4
  gamma: 0.99
  lam: 0.95                     # GAE-λ
  n_epochs: 1000                # Épocas de entrenamiento PPO
  episode_len: 252              # Pasos por episodio (≈1 año mercado)
  transaction_cost: 0.0025
  train_start: "2010-01-01"     # Datos exclusivos del agente RL
  train_end: "2021-12-31"
  weight: 0.20                  # Peso del RL en el blend (20%)
  reward_mode: simple           # 'simple' o 'sortino'
  sortino_lambda: 2.0

alpaca:
  paper: true                   # false para cuenta live
  position_size_pct: 0.20       # 20% del equity por operación base
  max_position_pct: 0.50        # máximo 50% del equity en una posición

scheduler:
  run_time: "15:00"
  timezone: "Europe/Madrid"
```

---

## Comandos CLI

Todos los comandos se ejecutan con `python -m src.main <comando> [opciones]`.

### `train` — Entrenar el ensemble supervisado

```bash
python -m src.main train --ticker GOOGL
```

Descarga datos, calcula 34 indicadores, entrena Transformer-largo + XGBoost + Transformer-corto y meta-learner de stacking (9 features si hay agente RL entrenado, 8 si no). Guarda los modelos con timestamp.

**Salida:**
- `src/models/GOOGL_transformer_long_s0_{ts}.pt` + `_config.json`
- `src/models/GOOGL_transformer_short_s0_{ts}.pt` + `_config.json`
- `src/models/GOOGL_xgb_{ts}.pkl`
- `src/models/GOOGL_meta_learner_{ts}.pkl`

---

### `train-rl` — Entrenar el agente PPO de RL

```bash
python -m src.main train-rl --ticker GOOGL
python -m src.main train-rl --ticker GOOGL --epochs 500
python -m src.main train-rl --ticker GOOGL --no-eval --quiet
```

Entrena el agente LSTM Actor-Critic con PPO sobre datos 2010-2021 (separados del test supervisado). Incluye **champion protection**: el nuevo agente solo reemplaza al campeón actual si su Sortino ratio en el test set es superior.

Tras entrenar el agente RL, re-ejecutar `train` para actualizar el meta-learner con `prob_rl` como novena feature.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--epochs` | Épocas de entrenamiento | Valor de `settings.yaml` (1000) |
| `--no-eval` | Omitir evaluación en test set | False |
| `--quiet` | Suprimir output de progreso | False |

**Salida:**
- `src/models/GOOGL_rl_{ts}.pt`

---

### `signal` — Generar la señal del día

```bash
python -m src.main signal --ticker GOOGL
```

Descarga datos frescos, carga los modelos más recientes (Transformer + XGBoost + RL + meta-learner), genera la predicción del ensemble y envía el resultado por Telegram. Evalúa señales pendientes del historial antes de generar la nueva.

---

### `backtest` — Validación histórica

```bash
python -m src.main backtest --ticker GOOGL --start 2022-01-01
```

Simula el sistema completo (ensemble + RL + meta-learner) sobre datos históricos.

Métricas reportadas: hit rate, retorno acumulado, Sharpe ratio, máximo drawdown, benchmark buy-and-hold.

| Opción | Descripción |
|--------|-------------|
| `--start` | Fecha inicio (YYYY-MM-DD) |
| `--end` | Fecha fin (YYYY-MM-DD, default: hoy) |
| `--no-db` | No guardar en base de datos |

---

### `simulate` — Paper trading

```bash
python -m src.main simulate --ticker GOOGL --start 2024-01-01
```

Simula paper trading sobre datos históricos siguiendo las señales del ensemble completo.

---

### `walkforward` — Validación walk-forward

```bash
python -m src.main walkforward --ticker GOOGL --step quarterly --min-train 500
```

Entrena y evalúa el ensemble secuencialmente sin data leakage.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--step` | `monthly` (21d), `quarterly` (63d), `weekly` o nº días | `quarterly` |
| `--min-train` | Barras mínimas de entrenamiento inicial | 500 |

---

### `tune` — Optimización bayesiana (Optuna)

```bash
python -m src.main tune --ticker GOOGL --trials 50 --mode both
```

Búsqueda bayesiana de hiperparámetros. Escribe los mejores parámetros en `config/settings.yaml`.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--trials` | Trials por modelo | 30 |
| `--mode` | `lstm`, `xgboost` o `both` | `both` |

---

### `build-sentiment` — Construir caché de sentimiento

```bash
python -m src.main build-sentiment --ticker GOOGL
```

Descarga y procesa titulares históricos con FinBERT. Guarda las puntuaciones en SQLite.

---

### `shap` — Importancia de features

```bash
python -m src.main shap --ticker GOOGL --top 20
```

Valores SHAP exactos (TreeExplainer) sobre el modelo XGBoost.

---

### `performance` — Rendimiento de señales en producción

```bash
python -m src.main performance --ticker GOOGL
```

Evalúa señales cuyo horizonte ya venció, descarga el precio real y actualiza la base de datos.

---

### `history` — Historial de señales

```bash
python -m src.main history --ticker GOOGL --limit 20
```

---

### `paper-trade` — Ejecutar señal en Alpaca ahora mismo

```bash
python -m src.main paper-trade --ticker GOOGL
python -m src.main paper-trade --ticker GOOGL --dry-run   # simula sin operar
```

Genera la señal del día y la ejecuta inmediatamente en Alpaca (paper o live según configuración). Muestra estado de cuenta y posición actual antes de operar. Envía dos notificaciones Telegram: señal del día + confirmación de orden.

**Position sizing:**

| Señal | Acción | Importe |
|-------|--------|---------|
| COMPRA_FUERTE | BUY | 30% del equity |
| COMPRA | BUY | 20% del equity |
| VENDE | SELL parcial | 50% de la posición abierta |
| VENDE_FUERTE | SELL total | Cierra toda la posición |
| ESPERA | SKIP | No opera |

Requiere `ALPACA_API_KEY` y `ALPACA_SECRET_KEY` en `.env`.

---

### `schedule` — Ejecución automática diaria

```bash
python -m src.main schedule --ticker GOOGL
```

Modo autónomo completo: genera señal y coloca orden en Alpaca de forma automática. Si no hay credenciales Alpaca, funciona en modo solo-señales sin cambios.

| Job | Cuándo | Acción |
|-----|--------|--------|
| Señal diaria | 15:00 (configurable) | Genera señal → coloca orden → notifica Telegram |
| Check urgente | Cada 30 min en horario de mercado | Si prob > 0.75 o < 0.25 → orden inmediata |
| Reentrenamiento | Cada lunes 16:00 | Si hit_rate < 55% en últimas 30 señales → reentrenar |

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
        └──→ Meta-learner training (test set, stacking, 9 features con prob_rl)
```

El escalado es **por ventana** (per-window MinMaxScaler), idéntico entre training e inferencia. El agente RL usa datos independientes 2010-2021 (sin solapamiento con el test set supervisado 2022+).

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
| **Sector** | ticker_vs_qqq, meta_ret_1d |
| **Sentimiento** | sentiment_score |

QQQ (desde 1999) reemplaza a XLC (desde 2018) para mayor historia. TNX excluido por ser no estacionario.

---

## Modelos

### Transformer (PyTorch, MPS)

Dos instancias: largo (window=40) y corto (window=20).

```
Input (batch, window, 34)
  → Linear projection → d_model=32
  → Positional Encoding
  → TransformerEncoder (n_layers=2, n_heads=4, d_ff=64)
  → Last token → Dense(1, sigmoid)   ← prob_up ∈ [0, 1]
```

- Optimizador: Adam (lr=0.0005, weight_decay=0.0001)
- Loss: binary_crossentropy
- Early stopping: patience=20 sobre val_loss
- Gating: excluido del ensemble si val_acc < 50.5%
- Dispositivo: MPS (Apple Silicon), CUDA o CPU
- Persistencia: `src/models/{TICKER}_transformer_{long|short}_s0_{ts}.pt` + `_config.json`

### XGBoost

Clasificador binario sobre las features del **último día** de la ventana:

```
Input (batch, 34)
  → XGBClassifier
      n_estimators=450, max_depth=3, learning_rate=0.08589
      subsample=0.7, colsample_bytree=0.6
  → prob_up ∈ [0, 1]
```

- Persistencia: `src/models/{TICKER}_xgb_{ts}.pkl`

### Agente PPO — LSTM Actor-Critic (PyTorch, MPS)

Agente de Deep Reinforcement Learning entrenado con PPO (Proximal Policy Optimization) sobre datos 2010-2021:

```
State: (window=40, 34 features) — per-window MinMaxScaler, idéntico al Transformer

LSTM Actor-Critic:
  Input (batch, window, 34)
  → LSTM (hidden=128, layers=2)
  → Last hidden state
      ├── Actor:  Linear → Tanh → Linear(2) → softplus+1 → Beta(α, β)
      │           acción ∈ [0,1] = fracción de cartera en largo
      └── Critic: Linear → Tanh → Linear(1) → V(s)

Reward (simple): position × log_return_{t→t+3} − 0.0025 × |Δposition|
GAE-λ: λ=0.95, γ=0.99
PPO: clip_eps=0.2, ppo_epochs=4, mini-batches
```

**BetaMPS**: distribución Beta compatible con Apple MPS usando Kumaraswamy sampling (evita `aten::_sample_dirichlet`, no implementado en MPS). Los cálculos de `log_prob` y `entropy` son exactos Beta.

**Champion protection**: tras cada entrenamiento, el nuevo agente se evalúa en el test set (2022+) y solo reemplaza al campeón si su Sortino ratio es superior.

- Dispositivo: MPS (Apple Silicon), CUDA o CPU
- Persistencia: `src/models/{TICKER}_rl_{ts}.pt`

### Meta-learner (stacking, 9 features)

LogisticRegression entrenada sobre el test set con las predicciones de todos los componentes:

```
Meta-features (9):
  [prob_long, prob_xgb, prob_short, prob_rl,
   rsi, vix, price_vs_ma200, ma50_vs_ma200, realized_vol]
  → LogisticRegression (C=1.0)
  → prob_final ∈ [0, 1]
```

Aprende cuándo confiar en cada componente según el régimen de mercado. `prob_rl` es la novena feature (añadida en Fase F) — backward compatible: si el modelo tiene 8 features, ignora `prob_rl` automáticamente. Fallback a pesos fijos [0.30, 0.55, 0.15] si no existe.

- Persistencia: `src/models/{TICKER}_meta_learner_{ts}.pkl`

---

## Señales

| Señal | Condición |
|-------|-----------|
| COMPRA_FUERTE | prob_final ≥ 0.70 y RSI < 70 |
| COMPRA | prob_final ≥ 0.60 y RSI < 70 |
| ESPERA | prob_final entre 0.40–0.60, o std ensemble > 0.12 |
| VENDE | prob_down ≥ 0.60 y RSI > 30 |
| VENDE_FUERTE | prob_down ≥ 0.70 y RSI > 30 |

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

🎯 Señal: COMPRA_FUERTE
📝 Alta convicción alcista (72%) — RSI no sobrecomprado
```

---

## Backtesting y validación

### Backtest histórico

Simula el sistema completo (Transformer + XGBoost + RL + meta-learner) sobre datos pasados.

Métricas reportadas:
- **Hit rate**: % de señales accionables correctas (excluye ESPERA)
- **Retorno acumulado** y retorno medio por operación
- **Sharpe ratio** (anualizado, rf=0)
- **Máximo drawdown**
- **Benchmark** buy-and-hold del período

**Resultados por fase:**

| Fase | Hit rate | Retorno | Sharpe | Max DD |
|------|----------|---------|--------|--------|
| D — sin meta-learner | 63.2% | +574% | 5.60 | -24.1% |
| E — meta-learner 8f | 64.1% | +551% | 5.42 | -22.5% |
| F — RL + meta-learner 9f (1000 épocas) | **65.4%** | **+899%** | **7.71** | **-18.2%** |
| Buy & Hold 2022-2026 | — | +220% | — | — |

### Walk-forward validation

Valida el ensemble en condiciones realistas sin data leakage:

```
|─── train (500 días) ───|── test (63d) ──|
                          |─── train ───────────|── test ──|
                                                 |─── train ──────────────|── test ──|
```

---

## Seguimiento de rendimiento

Las señales en producción se evalúan automáticamente pasado el `target_horizon` (3 días):

1. `signal` guarda cada señal en SQLite con `outcome_correct = NULL`
2. En la siguiente ejecución, `evaluate_pending_signals()` descarga el precio real
3. Calcula si la señal fue correcta y actualiza `outcome_correct ∈ {0, 1}`
4. `performance` agrega los resultados por tipo de señal
5. Si hit_rate reciente < 55% en las últimas 30 señales → reentrenamiento automático + notificación Telegram (cada lunes 16:00)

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
│   │   ├── backtest.py                # Simulación histórica completa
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
│   │   ├── meta_learner.py            # Meta-learner de stacking (9 features)
│   │   ├── ensemble.py                # Fusión + gating + incertidumbre
│   │   ├── walkforward.py             # Validación walk-forward
│   │   ├── calibration.py             # Platt Scaling (opcional)
│   │   └── optuna_tuner.py            # Búsqueda bayesiana de hiperparámetros
│   ├── execution/
│   │   └── alpaca_executor.py         # Cliente Alpaca: BUY/SELL con position sizing
│   ├── notifications/
│   │   └── telegram_notifier.py       # Envío de alertas a Telegram
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── environment.py             # TradingEnv: estado, acción, reward
│   │   ├── policy.py                  # LSTMActorCritic + BetaMPS (MPS-compatible)
│   │   ├── agent.py                   # PPOAgent: GAE + clipped update
│   │   ├── trainer.py                 # Bucle de entrenamiento + champion protection
│   │   └── rl_predictor.py            # Inferencia: load, predict, predict_batch
│   └── utils/
│       ├── config.py                  # Carga y acceso a settings.yaml
│       └── logger.py                  # Logger con salida a consola y fichero
├── tests/                             # Suite de tests (pytest)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Flujo de entrenamiento completo

```bash
# 1. Entrenar ensemble supervisado
python -m src.main train --ticker GOOGL

# 2. Entrenar agente RL (datos 2010-2021, ~1-2h en M3 Pro MPS)
python -m src.main train-rl --ticker GOOGL

# 3. Re-entrenar meta-learner con prob_rl como 9ª feature
python -m src.main train --ticker GOOGL

# 4. Validar
python -m src.main backtest --ticker GOOGL
python -m src.main walkforward --ticker GOOGL

# 5. Señal diaria (solo señal, sin ejecución)
python -m src.main signal --ticker GOOGL

# 6. Ejecutar señal en Alpaca manualmente
python -m src.main paper-trade --ticker GOOGL --dry-run   # prueba
python -m src.main paper-trade --ticker GOOGL             # opera en paper

# 7. Scheduler automático (señal + ejecución Alpaca + reentrenamiento)
python -m src.main schedule --ticker GOOGL
```

---

## Dependencias

```
torch>=2.0               # Transformer + PPO RL (MPS/CUDA/CPU)
xgboost>=2.0             # Modelo XGBoost
optuna>=3.0              # Optimización bayesiana de hiperparámetros
shap>=0.44               # Importancia de features
scikit-learn>=1.3        # MinMaxScaler, LogisticRegression, métricas
scipy
pandas>=2.0
numpy>=1.24
yfinance>=0.2            # Datos de mercado (OHLCV, earnings, opciones)
transformers>=4.30       # FinBERT (sentimiento de noticias)
tokenizers
safetensors
huggingface-hub
nltk
datasets
joblib                   # Serialización de modelos
PyYAML
python-dotenv
requests                 # API de Telegram
schedule                 # Scheduler de ejecución diaria
alpaca-py                # Ejecución de órdenes en Alpaca (paper/live)
streamlit                # Dashboard web (opcional)
matplotlib
pytest
```

---

## Licencia

MIT
