# InvestorSpecialistAgent

Sistema de análisis de inversión automatizado que combina un modelo LSTM con XGBoost, 37 indicadores técnicos y alertas por Telegram. Sin dependencia de APIs de IA de terceros.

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
- Calcula 37 features técnicas (RSI, Bollinger, Elliott Waves, VIX, earnings, sector)
- Entrena un ensemble LSTM + XGBoost
- Genera probabilidades de subida/bajada en un horizonte de 3 días
- Valida las señales históricamente con backtest y walk-forward
- Envía alertas formateadas por Telegram
- Evalúa automáticamente la precisión de cada señal pasado el horizonte

---

## Arquitectura

```
                          ┌─────────────────────────────┐
                          │         ENSEMBLE             │
  Datos históricos        │                              │
  (2 años OHLCV)   ──→   │  LSTM  (60 días, 37 feat.)  │
        +          ──→   │    ×0.5                       │──→  prob_up ∈ [0,1]
  37 indicadores   ──→   │  XGBoost (último día)         │
                          │    ×0.5                       │
                          └─────────────────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │       LÓGICA DE SEÑAL      │
                          │  RSI + Bollinger + umbral  │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │   SQLite + Telegram alert  │
                          └───────────────────────────┘
```

**LSTM** aprende patrones temporales en secuencias de 60 días.  
**XGBoost** aprende interacciones no lineales entre las features del día más reciente.  
La fusión ponderada reduce la varianza de las predicciones al combinar errores parcialmente incorrelados.

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/hollervack/investorspecialistagent.git
cd InvestorSpecialistAgent

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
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

Todos los parámetros del sistema viven en `config/settings.yaml`. No es necesario tocar el código para cambiar el ticker, los umbrales o los hiperparámetros.

```yaml
data:
  ticker: GOOGL              # Activo a analizar
  start_date: "2018-01-01"
  period_live: "2y"          # Ventana de descarga para señales en vivo
  raw_path: data/raw/{ticker}_raw.csv
  processed_path: data/processed/{ticker}_processed.csv

model:
  window: 60                 # Días de lookback del LSTM
  train_split: 0.8           # 80% train / 20% test
  target_horizon: 3          # Días a futuro para el target
  target_min_pct: 0.01       # Movimiento mínimo para etiquetar como subida (1%)
  lstm_units: [128, 64]      # Unidades por capa LSTM
  dense_units: 32
  dropout: 0.2
  batch_size: 32
  epochs: 1000
  early_stopping_patience: 20
  ensemble_weights: [0.5, 0.5]  # Pesos LSTM / XGBoost

signals:
  lstm_threshold: 0.60       # Prob ≥ 0.60 → COMPRA / ≤ 0.40 → VENDE
  strong_threshold: 0.70     # Prob ≥ 0.70 → COMPRA FUERTE / ≤ 0.30 → VENDE FUERTE
  rsi_overbought: 70
  rsi_oversold: 30

scheduler:
  run_time: "15:00"          # Hora de ejecución diaria
  timezone: "Europe/Madrid"

database:
  path: data/signals.db
```

El comando `tune` sobreescribe automáticamente los hiperparámetros del modelo con los valores óptimos encontrados por Optuna.

---

## Comandos CLI

Todos los comandos se ejecutan con `python -m src.main <comando> [opciones]`.

### `train` — Entrenar el modelo

```bash
python -m src.main train --ticker GOOGL
```

Descarga los datos, calcula los 37 indicadores, entrena LSTM + XGBoost y guarda los modelos con timestamp.

**Salida:**
- `src/models/GOOGL_lstm_YYYYMMDD_HHMM.keras`
- `src/models/GOOGL_xgb_YYYYMMDD_HHMM.pkl`
- Log con accuracy de test y best_iteration de XGBoost

---

### `signal` — Generar la señal del día

```bash
python -m src.main signal --ticker GOOGL
```

Descarga datos frescos, carga los modelos más recientes, genera la predicción del ensemble y envía el resultado por Telegram. Antes de generar la señal evalúa cualquier señal pendiente del historial.

---

### `tune` — Optimización de hiperparámetros (Optuna)

```bash
python -m src.main tune --ticker GOOGL --trials 50 --mode both
```

Búsqueda bayesiana con Optuna. Optimiza simultáneamente LSTM y XGBoost. Al terminar escribe los mejores parámetros en `config/settings.yaml`.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--trials` | Trials por modelo | 30 |
| `--mode` | `lstm`, `xgboost` o `both` | `both` |

Espacio de búsqueda LSTM: `window` ∈ {40,50,60,70,80,90}, `lstm_units_1` ∈ {64,128,192,256}, `lstm_units_2` ∈ {32,64,96,128}, `dense_units` ∈ {16,32,64}, `dropout` ∈ [0.1, 0.4], `learning_rate` ∈ [1e-4, 1e-2].

Tras el tune, reentrenar con `train` para aplicar los nuevos parámetros.

---

### `backtest` — Validación histórica

```bash
python -m src.main backtest --ticker GOOGL --start 2023-01-01 --end 2024-01-01
```

Simula el sistema sobre datos históricos. Usa RSI + Bollinger como reglas de señal (no requiere modelo entrenado). Calcula:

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

Entrena y evalúa el LSTM de forma secuencial para simular el rendimiento real en producción. Cada iteración entrena solo con datos pasados y mide sobre datos futuros (sin data leakage).

Por iteración reporta: accuracy, Brier score y retorno medio simulado.

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--step` | `monthly` (21d), `quarterly` (63d), `weekly` (5d) o número de días | `quarterly` |
| `--min-train` | Barras mínimas de entrenamiento inicial | 500 |

---

### `shap` — Importancia de features

```bash
python -m src.main shap --ticker GOOGL --top 20
```

Calcula los valores SHAP exactos (TreeExplainer) sobre el modelo XGBoost del test set. Muestra la tabla de importancia y guarda un beeswarm plot.

Útil para decidir qué features añadir o eliminar antes de reentrenar.

---

### `performance` — Rendimiento de señales en producción

```bash
python -m src.main performance --ticker GOOGL
```

Evalúa las señales del historial cuyo horizonte ya ha vencido, descarga el precio real y actualiza la base de datos con el resultado. Muestra la tasa de acierto global y por tipo de señal.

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

Ejecuta la señal diariamente a la hora configurada en `scheduler.run_time`. Funciona como daemon (bucle infinito, polling cada 30s). Detener con `Ctrl+C`.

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
        ├── Contexto de mercado: SPX, VIX
        ├── Momentum: MACD, ATR, ADX, DI+/−
        ├── Régimen: MA50, MA200, volatilidad realizada
        ├── Earnings: días al próximo reporte
        └── Sector: XLC, META, put/call ratio
        │
        ▼
MinMaxScaler → ventanas deslizantes (60 días)
        │
        ▼
X: (n_samples, 60, 37)    y: binario (subida ≥ 1% en 3 días)
        │
        ├──→ LSTM training
        └──→ XGBoost training (última fila de cada ventana)
```

El procesado se guarda en `data/processed/{TICKER}_processed.csv` para evitar recalcular en cada ejecución.

---

## Features del modelo

El modelo utiliza **33 features** organizadas en 8 grupos:

| Grupo | Features |
|-------|----------|
| **Precio y volumen** | Close, Volume |
| **Indicadores clásicos** | RSI, BB_upper, BB_lower, MA20 |
| **Elliott Wave — ZigZag** | zz_trend, zz_swing_pct |
| **Elliott Wave — Fibonacci** | fib_dist_382, fib_dist_500, fib_dist_618, fib_nearest |
| **Elliott Wave — Posición** | wave_maturity, correction_depth, impulse_strength |
| **Contexto de mercado** | spx_ret_5d, vix, vix_ret_1d, googl_vs_spx |
| **Momentum y volatilidad** | macd, macd_signal, atr_pct, adx, di_plus, di_minus |
| **Régimen de mercado** | price_vs_ma200, ma50_vs_ma200, ma50_slope, year_position, realized_vol |
| **Earnings** | days_to_earnings |
| **Sector** | googl_vs_xlc, meta_ret_1d |

Las features se seleccionaron iterativamente con análisis SHAP: se eliminaron las que tenían `|SHAP| medio < 0.001` o que eran redundantes con otras ya presentes.

---

## Modelos

### LSTM

Arquitectura Sequential de Keras:

```
Input (batch, 60, 33)
  → LSTM(128, return_sequences=True)
  → Dropout(0.2)
  → LSTM(64, return_sequences=False)
  → Dropout(0.2)
  → Dense(32, relu)
  → Dense(1, sigmoid)          ← prob_up ∈ [0, 1]
```

- Optimizador: Adam
- Loss: binary_crossentropy
- Early stopping: patience=20 sobre val_loss
- Persistencia: `src/models/{TICKER}_lstm_{YYYYMMDD_HHMM}.keras`

### XGBoost

Clasificador binario sobre las features del **último día** de la ventana de 60:

```
Input (batch, 33)   ← build_xgb_features() extrae X[:, -1, :]
  → XGBClassifier
      n_estimators=500, max_depth=4, learning_rate=0.05
      subsample=0.8, colsample_bytree=0.8
      early_stopping_rounds=30
  → prob_up ∈ [0, 1]
```

- Persistencia: `src/models/{TICKER}_xgb_{YYYYMMDD_HHMM}.pkl` (joblib)

Los parámetros de ambos modelos se sobreescriben automáticamente con los valores óptimos de Optuna.

### Ensemble

```python
prob_final = w_lstm × prob_lstm + w_xgb × prob_xgb
# w_lstm = w_xgb = 0.5  (configurable en ensemble_weights)
```

Los pesos son ajustables en `config/settings.yaml` sin reentrenar.

---

## Señales

El sistema genera 5 niveles de señal combinando la probabilidad del ensemble con RSI y Bandas de Bollinger:

| Señal | Condición |
|-------|-----------|
| 🟢🟢 COMPRA_FUERTE | prob_up ≥ 0.70 y RSI < 70 |
| 🟢 COMPRA | prob_up ≥ 0.60 y RSI < 70 |
| 🟡 ESPERA | prob_up entre 0.40 y 0.60 |
| 🔴 VENDE | prob_down ≥ 0.60 y RSI > 30 |
| 🔴🔴 VENDE_FUERTE | prob_down ≥ 0.70 y RSI > 30 |

Fallbacks por Bollinger: si el precio toca la banda inferior → COMPRA; banda superior → VENDE.

### Ejemplo de alerta Telegram

```
📊 GOOGL — Señal del día

💰 Precio actual:           $175.40
📈 Prob. +1% en 3d:        72%
📊 RSI:                     58.3
📉 Confianza: [███████░░░]
⚖️ Put/Call ratio: 0.91 — mercado de opciones neutral
📅 Earnings en: 8d

🎯 Señal: 🟢🟢 COMPRA_FUERTE
📝 Alta convicción alcista (72%) — RSI no sobrecomprado
```

---

## Backtesting y validación

### Backtest histórico

Simula las reglas de señal sobre datos pasados sin usar el modelo LSTM (para medir la efectividad de los indicadores técnicos puros).

Métricas reportadas:
- **Hit rate**: % de señales accionables correctas
- **Retorno medio** por operación
- **Retorno acumulado** vs buy-and-hold
- **Sharpe ratio** (anualizado, rf=0)
- **Máximo drawdown**

### Walk-forward validation

Valida el LSTM en condiciones realistas (sin data leakage):

```
|─── train (500 días) ───|── test (63d) ──|
                          |─── train ───────────|── test ──|
                                                 |─── train ──────────────|── test ──|
```

Cada iteración reporta accuracy, Brier score y retorno simulado siguiendo las señales LSTM.

---

## Seguimiento de rendimiento

Las señales en producción se evalúan automáticamente pasado el `target_horizon` (3 días por defecto):

1. `cmd_signal` guarda cada señal en SQLite con `outcome_correct = NULL`
2. En la siguiente ejecución, `evaluate_pending_signals()` descarga el precio real
3. Calcula si la señal fue correcta y actualiza `outcome_correct ∈ {0, 1}`
4. `cmd_performance` agrega los resultados por tipo de señal

**Criterio de acierto:**
- COMPRA / COMPRA_FUERTE: correcto si retorno ≥ +1% en 3 días
- VENDE / VENDE_FUERTE: correcto si retorno < +1% en 3 días
- ESPERA: no evaluado

---

## Notificaciones Telegram

### Crear un bot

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
│   └── settings.yaml            # Configuración centralizada
├── data/
│   ├── raw/                     # CSV con datos OHLCV descargados
│   ├── processed/               # CSV con los 33 indicadores calculados
│   └── signals.db               # Base de datos SQLite de señales
├── logs/
│   └── agent.log                # Log de la aplicación
├── src/
│   ├── main.py                  # CLI — punto de entrada
│   ├── agent/
│   │   └── signal_generator.py  # Generación de señal en tiempo real
│   ├── analysis/
│   │   └── shap_analysis.py     # Importancia de features (SHAP)
│   ├── backtesting/
│   │   └── backtest.py          # Simulación histórica
│   ├── data/
│   │   └── fetch_data.py        # Descarga de datos (yfinance)
│   ├── database/
│   │   ├── signal_store.py      # Persistencia en SQLite
│   │   └── performance_tracker.py  # Evaluación de señales
│   ├── features/
│   │   ├── indicators.py        # Agregador de todos los indicadores
│   │   ├── earnings.py          # Calendario de earnings
│   │   ├── elliott_waves.py     # ZigZag + Fibonacci
│   │   ├── market_context.py    # SPX, VIX
│   │   ├── momentum.py          # MACD, ATR, ADX
│   │   ├── regime.py            # MA50, MA200, bull/bear
│   │   └── sector.py            # XLC, META, put/call ratio
│   ├── models/
│   │   ├── lstm_model.py        # Modelo LSTM (Keras)
│   │   ├── xgboost_model.py     # Modelo XGBoost
│   │   ├── ensemble.py          # Fusión LSTM + XGBoost
│   │   ├── walkforward.py       # Validación walk-forward
│   │   ├── calibration.py       # Platt Scaling (desactivado)
│   │   └── optuna_tuner.py      # Búsqueda bayesiana de hiperparámetros
│   ├── notifications/
│   │   └── telegram_notifier.py # Envío de alertas a Telegram
│   └── utils/
│       ├── config.py            # Carga y acceso a settings.yaml
│       └── logger.py            # Logger con salida a consola y fichero
├── tests/                       # Suite de tests (pytest)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Dependencias

```
tensorflow==2.16.2     # Modelo LSTM (Keras)
xgboost==2.1.4         # Modelo XGBoost
optuna==4.2.1          # Optimización bayesiana de hiperparámetros
shap==0.46.0           # Importancia de features
scikit-learn==1.8.0    # MinMaxScaler, métricas
pandas==2.2.3
numpy==1.26.4
yfinance==1.2.1        # Datos de mercado (OHLCV, earnings, opciones)
joblib==1.4.2          # Serialización de modelos
pyyaml==6.0.2          # Configuración YAML
python-dotenv==1.0.1   # Variables de entorno (.env)
requests==2.33.1       # API de Telegram
schedule==1.2.2        # Scheduler de ejecución diaria
streamlit==1.45.0      # Dashboard web (opcional)
matplotlib==3.10.8     # Gráficos SHAP
pytest==8.3.5          # Tests
```

---

## Licencia

MIT
