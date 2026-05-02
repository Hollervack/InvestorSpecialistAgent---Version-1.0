# InvestorSpecialistAgent

Sistema de inversión automatizado multi-ticker que combina un ensemble supervisado (Transformer + XGBoost + meta-learner), agentes PPO de Deep RL individuales por ticker, un Portfolio RL con Continual Learning (EWC), y ejecución automática en Alpaca con estrategia Signal Gate + Hysteresis + Conviction Scaling.

---

## Tabla de contenidos

1. [Descripción general](#descripción-general)
2. [Arquitectura del sistema](#arquitectura-del-sistema)
3. [Instalación](#instalación)
4. [Configuración](#configuración)
5. [Comandos CLI](#comandos-cli)
6. [Pipeline de datos y features](#pipeline-de-datos-y-features)
7. [Modelos](#modelos)
8. [Señales y ejecución](#señales-y-ejecución)
9. [Scheduler automático](#scheduler-automático)
10. [Backtesting y resultados](#backtesting-y-resultados)
11. [Estructura del proyecto](#estructura-del-proyecto)
12. [Dependencias](#dependencias)

---

## Descripción general

InvestorSpecialistAgent opera sobre una cartera de **9 tickers** (GOOGL, AAPL, MSFT, AMZN, AVGO, NVDA, JPM, LLY, XOM) de forma completamente autónoma:

- Genera señales individuales por ticker mediante un ensemble Transformer + XGBoost + meta-learner con 36 features
- Calcula pesos de cartera óptimos mediante un agente Portfolio RL (PPO Dirichlet, G1)
- Adapta el Portfolio RL a condiciones recientes mediante Continual Learning con EWC (G2)
- Ejecuta órdenes automáticamente en Alpaca con estrategia **Signal Gate + Hysteresis + Conviction Scaling** (G3)
- Se mantiene autónomamente: checks intradiarios 3×/día, mantenimiento semanal y reentrenamiento trimestral automático

---

## Arquitectura del sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                    CAPA DE SEÑALES (por ticker)                   │
│                                                                   │
│  OHLCV + 36 features  →  Transformer-largo  (window=40, MPS)    │
│  (Yahoo Finance)      →  Transformer-corto  (window=20, MPS)    │  → prob_up ∈ [0,1]
│                       →  XGBoost            (último día, CPU)   │
│                       →  Agente RL PPO      (window=40, MPS)    │
│                            └→ Meta-learner stacking (9 features) │
└──────────────────────────────────────┬──────────────────────────┘
                                       │ prob_up × 9 tickers
┌──────────────────────────────────────▼──────────────────────────┐
│                   CAPA DE PORTFOLIO (G1 + G2)                     │
│                                                                   │
│  Estado: (9 tickers, window=40, 35 features)                     │
│  SharedLSTM(256×2) + CrossTicker → Dirichlet policy              │  → pesos ∈ [0,1]⁹
│  Continual Learning EWC (G2): fine-tuning diario sin catástrofe  │
└──────────────────────────────────────┬──────────────────────────┘
                                       │ target_weight[ticker]
┌──────────────────────────────────────▼──────────────────────────┐
│                   CAPA DE EJECUCIÓN (G3)                          │
│                                                                   │
│  Signal Gate: ESPERA → no operar                                 │
│  Hysteresis (5%): |actual − target| > 5pp para operar           │  → orden Alpaca
│  Conviction Scaling: position_size = weight × f(prob_up)        │
│  _sold_today por ticker: máx 1 venta/ticker/día                  │
└─────────────────────────────────────────────────────────────────┘
```

### Conviction Scaling

```
f(prob_up) = max(0.30, min(1.0, 0.30 + (prob_up − 0.50) × 2.0))

prob_up 0.50 → 0.30 × target  (mínimo operativo)
prob_up 0.65 → 0.60 × target
prob_up 0.75 → 0.80 × target
prob_up 0.85 → 1.00 × target  (posición completa)
```

Las ventas no se escalan — si hay señal de venta, se ejecuta al tamaño completo.

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/hollervack/investorspecialistagent.git
cd InvestorSpecialistAgent

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Instalar PyTorch
# CPU (VPS Linux):
pip install torch --index-url https://download.pytorch.org/whl/cpu
# macOS Apple Silicon (MPS):
pip install torch

# 4. Resto de dependencias
pip install -r requirements.txt

# 5. Variables de entorno
cp .env.example .env
# Editar .env con credenciales de Telegram y Alpaca
```

### Variables de entorno (`.env`)

```env
# Telegram — obligatorio para notificaciones
TELEGRAM_BOT_TOKEN=<token de tu bot>
TELEGRAM_CHAT_ID=<tu chat id>

# Alpaca — necesario para G3 (ejecución de órdenes)
ALPACA_API_KEY=PKxxxxxxxxxxxxxxxxxx
ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Las claves de Alpaca se obtienen en `alpaca.markets` → Paper Trading → API Keys.

---

## Configuración

Todos los parámetros viven en `config/settings.yaml`. Las secciones principales:

```yaml
model:
  window: 40                        # lookback Transformer-largo
  target_horizon: 3                 # días a futuro para el target
  features: [Close, Volume, RSI, …] # lista de las 36 features

signals:
  lstm_threshold: 0.60              # prob ≥ 0.60 → COMPRA
  strong_threshold: 0.70            # prob ≥ 0.70 → COMPRA_FUERTE
  uncertainty_threshold: 0.12       # std > 0.12 → ESPERA

alpaca:
  paper: true                       # false para cuenta live
  position_size_pct: 0.20           # fracción base single-ticker
  max_position_pct: 0.50            # máximo single-ticker
  hysteresis_pct: 0.05              # banda de hysteresis portfolio (5%)

portfolio_rl:
  tickers: [GOOGL, AAPL, MSFT, AMZN, AVGO, NVDA, JPM, LLY, XOM]
  window: 40
  max_single_weight: 0.80           # cap máximo por ticker

continual_learning:
  ewc_lambda: 500                   # peso de la penalización EWC
  n_ppo_epochs: 5
  update_window: 60                 # días de datos recientes para update

scheduler:
  run_time: '15:00'                 # hora Madrid (single-ticker mode)
  portfolio_run_times: ['15:00', '18:30', '22:00']  # Madrid = 9:00/12:30/16:00 ET
  retrain_day: saturday
  retrain_time: '08:00'             # inicio mantenimiento semanal
  portfolio_update_day: monday
  portfolio_update_time: '07:00'    # EWC update semanal
  quarterly_retrain_time: '23:00'   # retrain_all.sh cada ~90 días (viernes)
```

---

## Comandos CLI

Todos con `python -m src.main <comando> [opciones]`.

### Entrenamiento individual por ticker

```bash
# Ensemble supervisado (Transformer + XGBoost + meta-learner)
python -m src.main train --ticker GOOGL

# Agente RL individual (PPO LSTM Actor-Critic)
python -m src.main train-rl --ticker GOOGL [--epochs 500] [--no-eval] [--quiet]

# Re-entrenar meta-learner con prob_rl actualizado (segunda pasada)
python -m src.main train --ticker GOOGL
```

### Entrenamiento del portfolio (G1 / G2)

```bash
# Portfolio RL — SharedLSTM + Dirichlet (9 tickers)
python -m src.main train-portfolio-rl [--epochs 3000] [--no-eval]

# Inicializar Fisher EWC — una vez tras train-portfolio-rl
python -m src.main portfolio-init-ewc [--fisher-samples 100]

# Update diario EWC — fine-tuning con datos recientes
python -m src.main portfolio-update
```

### Señales

```bash
# Señal individual
python -m src.main signal --ticker GOOGL

# Señales los 9 tickers + pesos portfolio → 1 Telegram
python -m src.main signal-all

# Pesos de cartera del agente Portfolio RL
python -m src.main portfolio-signal
```

### Paper trading (G3)

```bash
# Multi-ticker: Signal Gate + Hysteresis + Conviction Scaling
python -m src.main paper-trade-all              # ejecuta en Alpaca paper
python -m src.main paper-trade-all --dry-run   # simula sin operar

# Single-ticker (legado)
python -m src.main paper-trade --ticker GOOGL [--dry-run]
```

### Backtesting y validación

```bash
python -m src.main backtest --ticker GOOGL [--start 2022-01-01] [--end 2025-12-31]
python -m src.main walkforward --ticker GOOGL [--step quarterly]
python -m src.main simulate --ticker GOOGL [--start 2024-01-01] [--capital 2000]
python -m src.main portfolio-backtest          # backtest agente Portfolio RL
python -m src.main portfolio-simulate [--start 2024-01-01] [--capital 2000]
```

### Scheduler autónomo

```bash
# Modo portfolio G3 — 3 checks/día + mantenimiento semanal + retrain trimestral
python -m src.main schedule

# Modo single-ticker (legado) — con check urgente cada 30 min
python -m src.main schedule --ticker GOOGL
```

### Utilidades

```bash
python -m src.main performance --ticker GOOGL  # hit rate en producción
python -m src.main history --ticker GOOGL [--limit 20]
python -m src.main shap --ticker GOOGL [--top 20]
python -m src.main tune --ticker GOOGL [--trials 50] [--mode both]
python -m src.main build-sentiment --ticker GOOGL
```

### Reentrenamiento completo

```bash
# 5 pasos secuenciales, 14-18h. Incluye RL individual + Portfolio RL + EWC.
bash retrain_all.sh | tee logs/retrain_all.log
```

---

## Pipeline de datos y features

```
yfinance.history(period="2y")
    │
    ▼
[Open, High, Low, Close, Volume]  →  calculate_all_indicators()
    │
    ├── Precio y volumen        : Close, Volume
    ├── Indicadores clásicos    : RSI(14), BB_upper, BB_lower, MA20
    ├── Elliott Wave — ZigZag   : zz_trend, zz_swing_pct
    ├── Elliott Wave — Fibonacci: fib_dist_236/382/500/618/786, fib_nearest
    ├── Elliott Wave — Posición : wave_maturity, correction_depth, impulse_strength
    ├── Contexto de mercado     : spx_ret_5d, vix, vix_ret_1d, googl_vs_spx, qqq_ret_1d
    ├── Macro (GLD)             : gld_ret_1d, gld_ret_5d          ← añadido G0
    ├── Momentum                : macd, macd_signal, atr_pct, adx, di_plus, di_minus
    ├── Régimen                 : price_vs_ma200, ma50_vs_ma200, ma50_slope,
    │                             year_position, realized_vol
    ├── Earnings                : days_to_earnings
    ├── Sector                  : ticker_vs_qqq, meta_ret_1d
    └── Sentimiento             : sentiment_score (FinBERT, caché SQLite)
    │
    ▼
36 features totales  →  per-window MinMaxScaler  →  ventanas (40 / 20 días)
    │
    ├──→ Transformer-largo  (batch, 40, 36)
    ├──→ Transformer-corto  (batch, 20, 36)
    ├──→ XGBoost            (batch, 36)   — última fila
    └──→ Agente RL          (batch, 40, 36)
```

---

## Modelos

### Transformer (largo y corto)

```
Input (batch, window, 36)
  → Linear(36, d_model=32) → Positional Encoding
  → TransformerEncoder (n_layers=2, n_heads=4, d_ff=64)
  → Last token → Dense(1, sigmoid)  →  prob_up ∈ [0, 1]
```

Optimizador Adam (lr=5e-4, wd=1e-4). Early stopping patience=20. Gating automático: excluido si val_acc < 50.5%. Dispositivo: MPS / CUDA / CPU.

### XGBoost

```
Input (batch, 36)  →  XGBClassifier  →  prob_up ∈ [0, 1]
n_estimators=450, max_depth=3, lr=0.086, subsample=0.7
```

### Agente RL individual (PPO LSTM Actor-Critic)

```
State: (window=40, 36 features) — datos 2010-2021 (independientes del test)

LSTM (hidden=128, layers=2)  →  last hidden state
  ├── Actor:  Linear → Tanh → Linear(2) → softplus+1 → Beta(α, β)
  │           acción ∈ [0,1] = fracción en largo
  └── Critic: Linear → Tanh → Linear(1) → V(s)

Reward: position × log_return − 0.0025 × |Δposition|
GAE-λ=0.95, γ=0.99, PPO clip_eps=0.2, 4 epochs/update
```

**BetaMPS**: distribución Beta compatible con Apple MPS usando Kumaraswamy sampling.  
**Champion protection**: el nuevo agente solo reemplaza al campeón si su Sortino en test es superior.  
**Compatibilidad de features**: si el checkpoint tiene diferente `n_features`, se descarta automáticamente.

### Meta-learner (stacking)

```
Meta-features (9): [prob_long, prob_xgb, prob_short, prob_rl,
                    rsi, vix, price_vs_ma200, ma50_vs_ma200, realized_vol]
  →  LogisticRegression (C=1.0)  →  prob_final ∈ [0, 1]
```

Fallback a pesos fijos [0.30, 0.55, 0.15] si no existe modelo. Backward-compatible con 8 features (sin prob_rl).

### Portfolio RL — G1 (Dirichlet policy)

```
Estado: (9 tickers, window=40, 35 features) = 34 features mercado + 1 prob_up

SharedLSTM(256×2) → CrossTickerAttention → Dirichlet policy
  → pesos ∈ [0,1]⁹, suma=1, cap máximo por ticker=80%

Training: 2010-2023  |  Test: 2024-2026
Resultado test: Retorno +62.87%, Sharpe 1.421, Sortino 1.760, Max DD -18.98%
```

### Continual Learning EWC — G2

Evita el olvido catastrófico en el fine-tuning diario del Portfolio RL:

```
L_total = L_PPO + (λ/2) × Σ F_i × (θ_i − θ*_i)²

F_i = Fisher Information Matrix (ancla)
θ*_i = pesos del modelo entrenado en G1
λ = ewc_lambda (default: 500)
```

---

## Señales y ejecución

### Niveles de señal

| Señal | Condición |
|-------|-----------|
| COMPRA_FUERTE | prob_final ≥ 0.70 y RSI < 70 |
| COMPRA | prob_final ≥ 0.60 y RSI < 70 |
| ESPERA | prob entre 0.40–0.60 o std ensemble > 0.12 |
| VENDE | prob_down ≥ 0.60 y RSI > 30 |
| VENDE_FUERTE | prob_down ≥ 0.70 y RSI > 30 |

Fallback Bollinger: precio < BB_lower → COMPRA; precio > BB_upper → VENDE.

### Estrategia de ejecución multi-ticker (G3)

Para cada ticker en cada check intradiario:

```
1. Obtener peso target del Portfolio RL (ej. XOM=40%)
2. Obtener señal individual (COMPRA / VENDE / ESPERA)
3. Calcular posición actual (% del equity)

BUY:  señal alcista  AND  actual < target − hysteresis(5%)
      → order_size = target × conviction(prob_up)

SELL: VENDE_FUERTE → siempre ejecuta
      VENDE → solo si actual > target + hysteresis(5%)

ESPERA → sin operación (mantener posición)
```

Límite: máximo **1 venta por ticker por día natural**.

---

## Scheduler automático

El sistema es completamente autónomo. Arrancar con:

```bash
python -m src.main schedule        # modo portfolio G3 (recomendado)
```

### Calendario de ejecución

| Cuándo | Tarea |
|--------|-------|
| 15:00 Madrid (9:00 ET) | paper-trade-all — check apertura |
| 18:30 Madrid (12:30 ET) | paper-trade-all — check mediodía |
| **22:00 Madrid (16:00 ET)** | **paper-trade-all — check cierre + Telegram resumen diario** |
| Lunes 07:00 Madrid | EWC portfolio-update (fine-tuning semanal) |
| Sábado 08:00 Madrid | Mantenimiento semanal secuencial: |
| | &nbsp;&nbsp;1. Hit rate check 9 tickers → retrain si < 55% |
| | &nbsp;&nbsp;2. Refresh CSVs (datos frescos) |
| | &nbsp;&nbsp;3. Re-init Fisher EWC |
| Viernes 23:00 Madrid | Check trimestral: si han pasado ≥85 días → `retrain_all.sh` completo (14-18h) |

**Telegram inteligente**: los checks de 15:00 y 18:30 solo envían mensaje si hay órdenes ejecutadas. El de 22:00 siempre envía el resumen del día.

**Lock trimestral**: cuando el retrain trimestral está en curso, el mantenimiento del sábado se omite automáticamente para evitar solapamientos en el VPS.

---

## Backtesting y resultados

### Ensemble individual (test 2022-2026)

| Ticker | Hit rate | Retorno | Sharpe | Max DD | vs B&H |
|--------|----------|---------|--------|--------|--------|
| GOOGL | 65.4% | +899% | 7.71 | -18.2% | +679pp |
| AAPL | 65.7% | +564% | 6.40 | -28.4% | +471pp |
| MSFT | 62.6% | +75% | 2.05 | -24.3% | +8pp |
| AMZN | 68.0% | +368% | 3.03 | -40.3% | +234pp |
| AVGO | 68.2% | +608% | 3.62 | -57.4% | — |
| NVDA | 78.5% | +249% | 6.48 | -17.2% | — |
| JPM | 62.7% | +378% | 5.30 | -15.1% | +206pp |
| LLY | 67.3% | +392% | 4.31 | -33.9% | +189pp |
| XOM | 62.3% | +270% | 4.20 | -11.6% | +195pp |

### Portfolio RL G1 (test 2024-2026)

| Métrica | Valor |
|---------|-------|
| Retorno | +62.87% |
| vs equal-weight B&H | +68.33% |
| Sharpe | 1.421 |
| Sortino | 1.760 |
| Max DD | -18.98% |

---

## Estructura del proyecto

```
InvestorSpecialistAgent/
├── config/
│   └── settings.yaml                      # Configuración centralizada
├── data/
│   ├── raw/                               # CSVs OHLCV descargados
│   ├── processed/                         # CSVs con 36 indicadores
│   ├── signals.db                         # SQLite: señales + performance
│   ├── .last_quarterly_retrain            # Fecha del último retrain trimestral
│   └── .retrain_in_progress               # Lock durante retrain trimestral
├── logs/
│   └── agent.log
├── src/
│   ├── main.py                            # CLI — punto de entrada
│   ├── agent/
│   │   ├── signal_generator.py            # Señal en tiempo real (single-ticker)
│   │   └── portfolio_signal_generator.py  # Pesos cartera (Portfolio RL)
│   ├── backtesting/
│   │   ├── backtest.py                    # Backtest ensemble
│   │   ├── simulate.py                    # Simulación paper trading
│   │   └── portfolio_simulate.py          # Simulación portfolio G1
│   ├── dashboard/
│   │   └── app.py                         # Dashboard Streamlit (7 tabs)
│   ├── data/
│   │   ├── fetch_data.py                  # Descarga yfinance
│   │   └── trade_logger.py                # Log de operaciones ejecutadas
│   ├── database/
│   │   ├── signal_store.py                # Persistencia SQLite
│   │   └── performance_tracker.py         # Evaluación + reentrenamiento automático
│   ├── execution/
│   │   └── alpaca_executor.py             # Cliente Alpaca (Signal Gate + Hysteresis)
│   ├── features/
│   │   ├── indicators.py                  # Agregador de las 36 features
│   │   ├── elliott_waves.py               # ZigZag + Fibonacci
│   │   ├── market_context.py              # SPX, VIX, QQQ, GLD
│   │   ├── momentum.py                    # MACD, ATR, ADX
│   │   ├── regime.py                      # MA50, MA200, bull/bear
│   │   ├── sector.py                      # QQQ, META, put/call
│   │   ├── earnings.py                    # Calendario earnings
│   │   ├── sentiment.py                   # Feature FinBERT (caché)
│   │   ├── sentiment_downloader.py
│   │   └── sentiment_historical.py
│   ├── models/
│   │   ├── transformer_model.py           # Transformer PyTorch (largo/corto)
│   │   ├── xgboost_model.py               # XGBoost
│   │   ├── meta_learner.py                # Stacking (9 features)
│   │   ├── ensemble.py                    # Fusión + gating + incertidumbre
│   │   ├── walkforward.py                 # Walk-forward validation
│   │   ├── calibration.py                 # Platt Scaling (opcional)
│   │   └── optuna_tuner.py                # Búsqueda bayesiana de hiperparámetros
│   ├── notifications/
│   │   └── telegram_notifier.py           # Alertas Telegram
│   ├── rl/
│   │   ├── environment.py                 # TradingEnv individual (reward, state)
│   │   ├── policy.py                      # LSTMActorCritic + BetaMPS
│   │   ├── agent.py                       # PPOAgent (GAE + clipped update)
│   │   ├── trainer.py                     # Entrenamiento + champion protection
│   │   ├── rl_predictor.py                # Inferencia RL individual
│   │   ├── portfolio_environment.py       # PortfolioEnv (9 tickers, Dirichlet)
│   │   ├── portfolio_policy.py            # SharedLSTM + CrossTicker
│   │   ├── portfolio_trainer.py           # Entrenamiento Portfolio RL G1
│   │   ├── portfolio_continual.py         # EWC: init_ewc() + daily_update()
│   │   └── ewc.py                         # Fisher Information Matrix + penalización
│   └── utils/
│       ├── config.py                      # Carga settings.yaml (per-ticker aware)
│       └── logger.py
├── tests/                                 # pytest (132 tests)
│   ├── test_indicators.py
│   ├── test_elliott_waves.py
│   ├── test_signal_store.py
│   ├── test_signal_generator.py
│   ├── test_backtest.py
│   ├── test_model_versioning.py
│   ├── test_alpaca_executor.py            # G3: _sold_today per-ticker
│   └── test_paper_trade_all.py            # G3: hysteresis + conviction scaling
├── retrain_all.sh                         # Reentrenamiento completo (14-18h)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Flujo de primer despliegue

```bash
# 1. Reentrenamiento completo (14-18h — hacer una vez en VPS)
bash retrain_all.sh | tee logs/retrain_all.log

# 2. Verificar señales
python -m src.main signal-all
python -m src.main portfolio-signal

# 3. Dry-run paper trading
python -m src.main paper-trade-all --dry-run

# 4. Arrancar scheduler autónomo
python -m src.main schedule
```

---

## Tests

```bash
# Suite completa (132 tests, ~2s)
python -m pytest tests/ -q

# Por módulo
python -m pytest tests/test_paper_trade_all.py -v   # G3: hysteresis + conviction
python -m pytest tests/test_alpaca_executor.py -v    # G3: _sold_today per-ticker
```

---

## Dependencias principales

```
torch>=2.0          # Transformer + PPO RL (MPS/CUDA/CPU)
xgboost>=2.0        # Clasificador individual
scikit-learn>=1.3   # Meta-learner, scalers, métricas
optuna>=3.0         # Optimización bayesiana
shap>=0.44          # Importancia de features
pandas>=2.0
numpy>=1.24
yfinance>=0.2       # Datos OHLCV + earnings + opciones
transformers>=4.30  # FinBERT (sentimiento)
alpaca-py           # Ejecución de órdenes en Alpaca
schedule            # Scheduler diario/semanal
python-dotenv
PyYAML
requests            # Telegram API
streamlit           # Dashboard (opcional)
pytest
```

---

## Licencia

MIT
