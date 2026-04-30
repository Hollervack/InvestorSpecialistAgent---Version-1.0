#!/usr/bin/env bash
# Reentrenamiento completo tras añadir gld_ret_1d y gld_ret_5d como features macro.
# Tiempo estimado: 8-10 horas.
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
# PASO 1 — Tickers individuales (Transformer + XGBoost + RL)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 1/3 — Entrenar 9 tickers individuales"
log "═══════════════════════════════════════"
echo ""

TICKERS=(GOOGL AAPL MSFT AMZN AVGO NVDA JPM LLY XOM)

for ticker in "${TICKERS[@]}"; do
    run_step "train $ticker" python -m src.main train --ticker "$ticker"
done

# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — Portfolio RL (G1) — estado (9, 40, 37) en lugar de (9, 40, 35)
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 2/3 — Entrenar Portfolio RL (G1)"
log "═══════════════════════════════════════"
echo ""

run_step "train-portfolio-rl" python -m src.main train-portfolio-rl

# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — Fisher Information Matrix (G2 EWC) — una vez tras G1
# ─────────────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════"
log "PASO 3/3 — Inicializar EWC (G2)"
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
log "  python -m src.main portfolio-signal   # verificar pesos del portfolio"
log "  python -m src.main signal --ticker GOOGL  # verificar señal individual"
