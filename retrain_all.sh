#!/usr/bin/env bash
# Reentrenamiento completo de todos los modelos.
# Orden:
#   1. train        — Transformer + XGBoost + meta-learner (sin RL en meta esta pasada)
#   2. train-rl     — Agente PPO individual por ticker (36 features)
#   3. train        — Segunda pasada: meta-learner ahora SÍ incluye el RL actualizado
#   4. train-portfolio-rl — Portfolio RL G1
#   5. portfolio-init-ewc — Fisher Matrix G2
# Tiempo estimado: 14-18 horas.
# Uso: bash retrain_all.sh | tee logs/retrain_all.log

set -euo pipefail

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
START_TOTAL=$(date +%s)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_step() {
    local label="$1"
    shift
    log "▶ INICIO — $label"
    local t0=$(date +%s)
    if "$@"; then
        local t1=$(date +%s)
        log "✓ OK    — $label  ($(( (t1 - t0) / 60 ))m $(( (t1 - t0) % 60 ))s)"
    else
        log "✗ ERROR — $label (código $?)"
        log "  El script continúa con el siguiente paso."
    fi
    echo ""
}

# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — Transformer + XGBoost + meta-learner (sin RL todavía)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 1/5 — Entrenar Transformer + XGB (9 tickers)"
log "═══════════════════════════════════════"
echo ""

TICKERS=(GOOGL AAPL MSFT AMZN AVGO NVDA JPM LLY XOM)

for ticker in "${TICKERS[@]}"; do
    run_step "train $ticker" python -m src.main train --ticker "$ticker"
done

# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — Agentes RL individuales (necesitan los modelos del paso 1)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 2/5 — Entrenar agentes RL individuales (9 tickers)"
log "═══════════════════════════════════════"
echo ""

for ticker in "${TICKERS[@]}"; do
    run_step "train-rl $ticker" python -m src.main train-rl --ticker "$ticker"
done

# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — Segunda pasada: meta-learner ahora incluye el RL actualizado
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 3/5 — Reentrenar meta-learner con RL incluido (9 tickers)"
log "═══════════════════════════════════════"
echo ""

for ticker in "${TICKERS[@]}"; do
    run_step "train $ticker (meta+RL)" python -m src.main train --ticker "$ticker"
done

# ─────────────────────────────────────────────────────────────────────────────
# PASO 4 — Portfolio RL (G1)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 4/5 — Entrenar Portfolio RL (G1)"
log "═══════════════════════════════════════"
echo ""

run_step "train-portfolio-rl" python -m src.main train-portfolio-rl

# ─────────────────────────────────────────────────────────────────────────────
# PASO 5 — Fisher Information Matrix (G2 EWC)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 5/5 — Inicializar EWC (G2)"
log "═══════════════════════════════════════"
echo ""

run_step "portfolio-init-ewc" python -m src.main portfolio-init-ewc

# ─────────────────────────────────────────────────────────────────────────────
# Resumen final
# ─────────────────────────────────────────────────────────────────────────────
END_TOTAL=$(date +%s)
TOTAL_MIN=$(( (END_TOTAL - START_TOTAL) / 60 ))

log "═══════════════════════════════════════"
log "REENTRENAMIENTO COMPLETADO"
log "Tiempo total: ${TOTAL_MIN} minutos"
log "═══════════════════════════════════════"
echo ""
log "Próximos pasos:"
log "  python -m src.main signal-all          # verificar señales con nuevos modelos"
log "  python -m src.main portfolio-signal    # verificar pesos del portfolio"
