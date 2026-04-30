"""
Dashboard Streamlit para InvestorSpecialistAgent — G3 ready.

Ejecutar con:
    streamlit run src/dashboard/app.py
"""
import glob
import json
import os
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="InvestorSpecialistAgent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────

TICKERS = ["GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"]

SIGNAL_EMOJI = {
    "COMPRA_FUERTE": "🟢",
    "COMPRA":        "🟩",
    "ESPERA":        "🟡",
    "VENDE":         "🟥",
    "VENDE_FUERTE":  "🔴",
}
SIGNAL_BORDER = {
    "COMPRA_FUERTE": "#1a7a3e",
    "COMPRA":        "#28a745",
    "ESPERA":        "#ffc107",
    "VENDE":         "#dc3545",
    "VENDE_FUERTE":  "#8b0000",
}

# ── DB helpers ────────────────────────────────────────────────────────────────

def _db_path() -> str:
    return os.environ.get("DB_PATH", "data/signals.db")


@st.cache_data(ttl=60)
def load_today_signals() -> pd.DataFrame:
    db = _db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    today = date.today().isoformat()
    with sqlite3.connect(db) as conn:
        df = pd.read_sql_query(
            """
            SELECT s.* FROM signals s
            INNER JOIN (
                SELECT ticker, MAX(id) AS max_id
                FROM signals
                WHERE source = 'live' AND date(timestamp) = ?
                GROUP BY ticker
            ) t ON s.id = t.max_id
            ORDER BY s.ticker
            """,
            conn, params=[today],
        )
    if not df.empty:
        df["prob_up"] = df["predicted_price"]
    return df


@st.cache_data(ttl=300)
def load_performance() -> pd.DataFrame:
    db = _db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    with sqlite3.connect(db) as conn:
        return pd.read_sql_query(
            """
            SELECT ticker,
                   COUNT(*)  AS total,
                   SUM(CASE WHEN outcome_correct = 1 THEN 1 ELSE 0 END) AS aciertos,
                   ROUND(100.0 * SUM(CASE WHEN outcome_correct = 1 THEN 1 ELSE 0 END)
                         / COUNT(*), 1) AS hit_rate,
                   ROUND(AVG(outcome_return_pct), 2) AS ret_medio
            FROM signals
            WHERE outcome_correct IS NOT NULL AND source = 'live'
            GROUP BY ticker
            ORDER BY hit_rate DESC
            """,
            conn,
        )


@st.cache_data(ttl=120)
def load_evaluated(limit: int = 50) -> pd.DataFrame:
    db = _db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    with sqlite3.connect(db) as conn:
        return pd.read_sql_query(
            """
            SELECT ticker, timestamp, signal, current_price,
                   predicted_price, outcome_return_pct, outcome_correct, evaluated_at
            FROM signals
            WHERE outcome_correct IS NOT NULL AND source = 'live'
            ORDER BY evaluated_at DESC LIMIT ?
            """,
            conn, params=[limit],
        )


@st.cache_data(ttl=60)
def load_signals_history(
    tickers: tuple,
    signals: tuple,
    source: str | None,
    days_back: int,
    limit: int = 3000,
) -> pd.DataFrame:
    db = _db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    clauses, params = [], []
    if source:
        clauses.append("source = ?")
        params.append(source)
    if tickers:
        clauses.append(f"ticker IN ({','.join('?'*len(tickers))})")
        params.extend(tickers)
    if signals:
        clauses.append(f"signal IN ({','.join('?'*len(signals))})")
        params.extend(signals)
    cutoff = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%S")
    clauses.append("timestamp >= ?")
    params.append(cutoff)
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    params.append(limit)
    with sqlite3.connect(db) as conn:
        df = pd.read_sql_query(
            f"SELECT * FROM signals {where} ORDER BY timestamp DESC LIMIT ?",
            conn, params=params,
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["prob_up"] = df["predicted_price"]
    return df


# ── Macro context ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_macro_context() -> dict:
    try:
        import sys
        sys.path.insert(0, ".")
        from src.data.cache_manager import get_cached_ohlcv
        result = {}
        specs = {
            "SPX":  ("^GSPC",  "ret"),
            "VIX":  ("^VIX",   "level"),
            "GLD":  ("GLD",    "ret"),
            "TNX":  ("^TNX",   "bps"),
        }
        for label, (ticker, mode) in specs.items():
            try:
                s = get_cached_ohlcv(ticker)["Close"].dropna()
                if len(s) < 2:
                    continue
                last, prev = float(s.iloc[-1]), float(s.iloc[-2])
                if mode == "ret":
                    result[label] = {"value": last, "delta": (last - prev) / prev * 100, "unit": "%"}
                elif mode == "level":
                    result[label] = {"value": last, "delta": last - prev, "unit": "pts"}
                elif mode == "bps":
                    result[label] = {"value": last, "delta": (last - prev) * 100, "unit": "bps"}
            except Exception:
                pass
        return result
    except Exception:
        return {}


# ── Scheduler status ──────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def load_scheduler_status() -> dict:
    log_path = "logs/agent.log"
    if not os.path.exists(log_path):
        return {}
    try:
        with open(log_path, "r") as f:
            lines = f.readlines()[-200:]
        last_signal = last_portfolio = last_train = None
        for line in reversed(lines):
            if "MODO SIGNAL" in line and not last_signal:
                m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
                last_signal = m.group(1) if m else None
            if "MODO PORTFOLIO-SIGNAL" in line and not last_portfolio:
                m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
                last_portfolio = m.group(1) if m else None
            if "MODO TRAIN" in line and not last_train:
                m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
                last_train = m.group(1) if m else None
        return {
            "last_signal":    last_signal,
            "last_portfolio": last_portfolio,
            "last_train":     last_train,
            "log_lines":      len(lines),
        }
    except Exception:
        return {}


# ── Model info ────────────────────────────────────────────────────────────────

def _model_info(ticker: str) -> dict[str, str]:
    t = ticker.upper()
    result = {}
    for kind, pattern in [
        ("Transformer", f"src/models/{t}_transformer_long_s0_*.pt"),
        ("XGBoost",     f"src/models/{t}_xgb_*.pkl"),
        ("RL agent",    f"src/models/{t}_rl_*.pt"),
        ("Meta",        f"src/models/{t}_meta_*.pkl"),
    ]:
        files = sorted(glob.glob(pattern), reverse=True)
        if files:
            name  = os.path.basename(files[0])
            parts = name.replace(".pt", "").replace(".pkl", "").split("_")
            ts    = "_".join(parts[-2:]) if len(parts) >= 2 else name
            result[kind] = ts
    return result


def _load_json(path: str) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Config")

    source_opt = st.radio("Fuente de señales", ["live", "backtest", "todas"], horizontal=True)
    source_val = None if source_opt == "todas" else source_opt

    days_back = st.slider("Historial — últimos N días", 7, 365, 60)

    st.divider()

    detail_ticker = st.selectbox("Detalle modelos", TICKERS)
    info = _model_info(detail_ticker)
    if info:
        st.caption(f"**Modelos activos — {detail_ticker}**")
        for kind, ts in info.items():
            st.caption(f"`{kind}`: {ts}")
    else:
        st.warning(f"Sin modelos para {detail_ticker}")

    st.divider()

    sched = load_scheduler_status()
    st.caption("**Scheduler**")
    st.caption(f"Última señal: `{sched.get('last_signal', '—')}`")
    st.caption(f"Último portfolio: `{sched.get('last_portfolio', '—')}`")
    st.caption(f"Último train: `{sched.get('last_train', '—')}`")

    st.divider()
    st.caption(f"DB: `{_db_path()}`")
    st.caption(f"Hoy: {date.today().isoformat()}")


# ── Macro context bar ─────────────────────────────────────────────────────────

st.title("📈 InvestorSpecialistAgent")

macro = load_macro_context()
if macro:
    mc1, mc2, mc3, mc4 = st.columns(4)
    for col, (label, ticker_label, positive_is_good) in zip(
        [mc1, mc2, mc3, mc4],
        [("SPX", "S&P 500", True), ("VIX", "VIX", False), ("GLD", "Oro (GLD)", None), ("TNX", "T-Note 10Y", None)],
    ):
        m = macro.get(label)
        if m:
            delta = m["delta"]
            unit  = m["unit"]
            if label == "VIX":
                delta_str = f"{delta:+.2f} pts"
            elif label == "TNX":
                delta_str = f"{delta:+.0f} bps"
            else:
                delta_str = f"{delta:+.2f}%"
            col.metric(
                ticker_label,
                f"{'$' if label in ('SPX','GLD') else ''}{m['value']:.2f}"
                f"{'%' if label == 'TNX' else ''}",
                delta=delta_str,
                delta_color="normal" if positive_is_good else ("inverse" if positive_is_good is False else "off"),
            )

st.divider()

# ── Top KPIs ──────────────────────────────────────────────────────────────────

df_today = load_today_signals()
df_perf  = load_performance()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Señales hoy", f"{len(df_today)} / {len(TICKERS)}")
with kpi2:
    if not df_today.empty:
        nc = int(df_today["signal"].str.contains("COMPRA").sum())
        nv = int(df_today["signal"].str.contains("VENDE").sum())
        st.metric("COMPRA / VENDE hoy", f"{nc} / {nv}")
    else:
        st.metric("COMPRA / VENDE hoy", "— / —")
with kpi3:
    if not df_perf.empty:
        st.metric("Hit rate medio", f"{df_perf['hit_rate'].mean():.1f}%",
                  help="Media de tickers con señales evaluadas")
    else:
        st.metric("Hit rate medio", "—")
with kpi4:
    if not df_perf.empty:
        best = df_perf.iloc[0]
        st.metric(f"Mejor: {best['ticker']}", f"{best['hit_rate']:.1f}%",
                  help=f"{int(best['aciertos'])} / {int(best['total'])}")
    else:
        st.metric("Mejor ticker", "—")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "📊 Señales del día",
    "💼 Portfolio G1",
    "📈 Performance",
    "📉 Backtest & Simulate",
    "📋 Historial",
    "🔍 SHAP & Análisis",
    "🏦 Alpaca",
])
tab_hoy, tab_port, tab_perf, tab_bt, tab_hist, tab_shap, tab_alpaca = tabs


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Señales del día
# ─────────────────────────────────────────────────────────────────────────────
with tab_hoy:
    col_refresh, col_info = st.columns([1, 3])
    with col_refresh:
        if st.button("🔄 Actualizar señales"):
            st.cache_data.clear()
            st.rerun()

    if df_today.empty:
        st.info(
            "No hay señales live generadas hoy. "
            "El scheduler las genera a las 15:00 (Madrid) o usa el botón de abajo."
        )

    # Grid 3×3 de cards
    cols = st.columns(3)
    for i, ticker in enumerate(TICKERS):
        row = df_today[df_today["ticker"] == ticker] if not df_today.empty else pd.DataFrame()
        with cols[i % 3]:
            if row.empty:
                st.markdown(
                    f'<div style="border:1px solid #444;border-radius:8px;padding:12px;'
                    f'margin-bottom:8px;opacity:0.55"><b>{ticker}</b> — sin señal hoy</div>',
                    unsafe_allow_html=True,
                )
            else:
                r     = row.iloc[0]
                sig   = r["signal"]
                emoji = SIGNAL_EMOJI.get(sig, "⬜")
                color = SIGNAL_BORDER.get(sig, "#888")
                prob  = float(r["prob_up"])       if pd.notna(r.get("prob_up"))       else None
                rsi   = float(r["rsi"])            if pd.notna(r.get("rsi"))           else None
                price = float(r["current_price"]) if pd.notna(r.get("current_price")) else None
                st.markdown(
                    f'<div style="border:2px solid {color};border-radius:8px;padding:12px;margin-bottom:8px">'
                    f'<b style="font-size:1.05em">{ticker}</b><br>'
                    f'{emoji} <b>{sig}</b><br>'
                    f'<small>'
                    f'{"$"+f"{price:.2f}" if price else "—"}'
                    f' &nbsp;|&nbsp; Prob↑: {f"{prob:.1%}" if prob else "—"}'
                    f' &nbsp;|&nbsp; RSI: {f"{rsi:.0f}" if rsi else "—"}'
                    f'</small></div>',
                    unsafe_allow_html=True,
                )

    # Tabla resumen
    if not df_today.empty:
        st.divider()
        st.subheader("Resumen del día")
        rows = []
        for ticker in TICKERS:
            r = df_today[df_today["ticker"] == ticker]
            if not r.empty:
                r = r.iloc[0]
                rows.append({
                    "Ticker": ticker,
                    "Señal":  r["signal"],
                    "Precio": f"${float(r['current_price']):.2f}" if pd.notna(r.get("current_price")) else "—",
                    "Prob↑":  f"{float(r['prob_up']):.1%}"        if pd.notna(r.get("prob_up"))       else "—",
                    "RSI":    f"{float(r['rsi']):.0f}"             if pd.notna(r.get("rsi"))           else "—",
                    "Hora":   pd.to_datetime(r["timestamp"]).strftime("%H:%M") if pd.notna(r.get("timestamp")) else "—",
                })
        if rows:
            def _sig_bg(val: str) -> str:
                if "COMPRA" in str(val): return "background-color:#d4edda;color:#155724"
                if "VENDE"  in str(val): return "background-color:#f8d7da;color:#721c24"
                return "background-color:#fff3cd;color:#856404"
            st.dataframe(
                pd.DataFrame(rows).style.applymap(_sig_bg, subset=["Señal"]),
                use_container_width=True, hide_index=True,
            )

    # Generar señal en un click
    st.divider()
    st.subheader("⚡ Generar señal ahora")
    gen_ticker = st.selectbox("Ticker", TICKERS, key="gen_ticker_select")
    if st.button(f"Generar señal para {gen_ticker}"):
        with st.spinner(f"Generando señal {gen_ticker}..."):
            try:
                import sys
                sys.path.insert(0, ".")
                from src.utils import config as cfg_module
                cfg_module.load_config()["data"]["ticker"] = gen_ticker
                from src.agent.signal_generator import generate_signal
                signal, prob_up, reason = generate_signal()
                emoji = SIGNAL_EMOJI.get(signal, "⬜")
                st.success(f"{emoji} **{signal}** — Prob↑: {prob_up:.1%} — {reason}")
                st.cache_data.clear()
            except Exception as exc:
                st.error(f"Error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Portfolio G1
# ─────────────────────────────────────────────────────────────────────────────
with tab_port:
    st.subheader("Asignación de cartera — Portfolio RL (G1/G2)")
    st.caption("Genera los pesos del día usando el agente Portfolio RL (~30s).")

    if "portfolio_weights" not in st.session_state:
        st.session_state["portfolio_weights"] = None
        st.session_state["portfolio_ts"] = None

    if st.button("🔄 Generar pesos de cartera"):
        with st.spinner("Ejecutando agente Portfolio RL para los 9 tickers..."):
            try:
                import sys
                sys.path.insert(0, ".")
                from src.agent.portfolio_signal_generator import generate_portfolio_weights
                weights = generate_portfolio_weights(verbose=False)
                st.session_state["portfolio_weights"] = weights
                st.session_state["portfolio_ts"] = datetime.now().strftime("%H:%M:%S")
                st.success("Pesos generados.")
            except Exception as exc:
                st.error(f"Error: {exc}")

    weights = st.session_state["portfolio_weights"]
    if weights:
        st.caption(f"Generado a las {st.session_state['portfolio_ts']}")
        df_w = pd.DataFrame([
            {"Ticker": t, "Peso (%)": round(w * 100, 1)}
            for t, w in sorted(weights.items(), key=lambda x: -x[1])
        ])
        col_c, col_t = st.columns([2, 1])
        with col_c:
            st.bar_chart(df_w.set_index("Ticker")["Peso (%)"], use_container_width=True)
        with col_t:
            st.dataframe(df_w, use_container_width=True, hide_index=True)
        st.caption(f"Suma: {sum(weights.values()):.1%}  |  Max por ticker: 80%")
    else:
        st.info("Haz click en el botón para generar los pesos del día.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Performance
# ─────────────────────────────────────────────────────────────────────────────
with tab_perf:
    st.subheader("Hit rate por ticker — señales evaluadas (live)")
    if df_perf.empty:
        st.info("Sin señales evaluadas aún. Se evalúan automáticamente pasados los días del horizonte (3d).")
    else:
        df_disp = df_perf.rename(columns={
            "ticker": "Ticker", "total": "Total", "aciertos": "Aciertos",
            "hit_rate": "Hit rate (%)", "ret_medio": "Ret. medio (%)",
        })
        def _hr_color(v):
            if not isinstance(v, (int, float)): return ""
            if v >= 65: return "background-color:#d4edda;color:#155724"
            if v >= 55: return "background-color:#fff3cd;color:#856404"
            return "background-color:#f8d7da;color:#721c24"
        st.dataframe(
            df_disp.style.applymap(_hr_color, subset=["Hit rate (%)"]),
            use_container_width=True, hide_index=True,
        )
        st.bar_chart(df_perf.set_index("ticker")["hit_rate"], use_container_width=True)

    st.subheader("Últimas señales evaluadas")
    df_eval = load_evaluated()
    if not df_eval.empty:
        df_eval["✓/✗"]   = df_eval["outcome_correct"].map({1: "✅", 0: "❌"})
        df_eval["Prob↑"]  = df_eval["predicted_price"].apply(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        df_eval["Retorno"] = df_eval["outcome_return_pct"].apply(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
        st.dataframe(
            df_eval[["ticker", "timestamp", "signal", "current_price", "Prob↑", "Retorno", "✓/✗"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Sin señales evaluadas aún.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Backtest & Simulate
# ─────────────────────────────────────────────────────────────────────────────
with tab_bt:
    st.subheader("KPIs de backtest por ticker")

    # Leer JSONs guardados
    bt_rows = []
    for t in TICKERS:
        d = _load_json(f"data/backtest_{t}.json")
        if d:
            bt_rows.append({
                "Ticker":      t,
                "Periodo":     d.get("period", "—"),
                "Hit rate (%)": d.get("hit_rate_pct", "—"),
                "Retorno (%)": d.get("total_return_pct", "—"),
                "Sharpe":      d.get("sharpe_ratio", "—"),
                "Max DD (%)":  d.get("max_drawdown_pct", "—"),
                "B&H (%)":     d.get("buy_hold_return_pct", "—"),
                "Actualizado": d.get("saved_at", "—")[:10],
            })

    if bt_rows:
        df_bt = pd.DataFrame(bt_rows)
        def _ret_color(v):
            if not isinstance(v, (int, float)): return ""
            return "background-color:#d4edda" if v > 0 else "background-color:#f8d7da"
        st.dataframe(
            df_bt.style.applymap(_ret_color, subset=["Retorno (%)"]),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info(
            "Sin datos de backtest guardados. "
            "Ejecuta: `python -m src.main backtest --ticker GOOGL`"
        )

    st.divider()
    st.subheader("Equity curve — Simulate")

    sim_ticker = st.selectbox("Ticker para equity curve", TICKERS, key="sim_ticker_sel")
    sim_data   = _load_json(f"data/simulate_{sim_ticker}.json")

    col_run, col_info2 = st.columns([1, 3])
    with col_run:
        if st.button(f"▶ Ejecutar simulate {sim_ticker}"):
            with st.spinner(f"Simulando {sim_ticker}... (puede tardar ~2 min)"):
                try:
                    import sys
                    sys.path.insert(0, ".")
                    from src.utils import config as cfg_module
                    cfg_module.load_config()["data"]["ticker"] = sim_ticker
                    from src.backtesting.simulate import run_simulate
                    result = run_simulate(ticker=sim_ticker)
                    # Guardar JSON manualmente (igual que cmd_simulate)
                    import json as _json
                    save = {k: v for k, v in result.items() if k != "trade_log"}
                    save["saved_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
                    Path("data").mkdir(exist_ok=True)
                    Path(f"data/simulate_{sim_ticker}.json").write_text(_json.dumps(save, indent=2))
                    st.cache_data.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")

    if sim_data:
        # KPIs del simulate
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Capital inicial", f"${sim_data.get('initial_capital', 0):,.0f}")
        k2.metric("Capital final",   f"${sim_data.get('final_capital', 0):,.0f}",
                  delta=f"{sim_data.get('total_return_pct', 0):+.1f}%")
        k3.metric("Sharpe",    f"{sim_data.get('sharpe_ratio', 0):.3f}")
        k4.metric("Max DD",    f"{sim_data.get('max_drawdown_pct', 0):.1f}%")
        k5.metric("Win rate",  f"{sim_data.get('win_rate_pct', 0):.1f}%")

        # Equity curve
        ec = sim_data.get("equity_curve", [])
        ed = sim_data.get("equity_dates", [])
        if ec:
            if ed and len(ed) == len(ec):
                df_ec = pd.DataFrame({"Capital ($)": ec}, index=pd.to_datetime(ed))
            else:
                df_ec = pd.DataFrame({"Capital ($)": ec})
            # B&H para comparación
            bh_cap = sim_data.get("buy_hold_capital")
            ic     = sim_data.get("initial_capital", ec[0])
            if bh_cap and len(ec) > 1:
                bh_curve = np.linspace(ic, bh_cap, len(ec))
                df_ec["Buy & Hold ($)"] = bh_curve
            st.line_chart(df_ec, use_container_width=True)
            st.caption(
                f"Periodo: {sim_data.get('period', '—')} | "
                f"Operaciones: {sim_data.get('n_trades', 0)} | "
                f"Actualizado: {sim_data.get('saved_at', '—')[:10]}"
            )
    else:
        st.info(f"Sin datos de simulate para {sim_ticker}. Haz click en '▶ Ejecutar simulate'.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Historial & Calendar heatmap
# ─────────────────────────────────────────────────────────────────────────────
with tab_hist:
    st.subheader("Historial de señales")

    cf1, cf2 = st.columns(2)
    with cf1:
        ticker_filter = st.multiselect("Tickers", TICKERS, default=TICKERS, key="hist_tickers")
    with cf2:
        sig_filter = st.multiselect(
            "Tipos de señal",
            ["COMPRA_FUERTE", "COMPRA", "ESPERA", "VENDE", "VENDE_FUERTE"],
            default=["COMPRA_FUERTE", "COMPRA", "VENDE", "VENDE_FUERTE"],
            key="hist_sigs",
        )

    df_hist = load_signals_history(
        tickers=tuple(ticker_filter) if ticker_filter else (),
        signals=tuple(sig_filter)    if sig_filter    else (),
        source=source_val,
        days_back=days_back,
    )

    if not df_hist.empty:
        # Calendar heatmap — señales alcistas (+1) vs bajistas (-1) por día
        st.subheader("Heatmap de señales por día")
        df_cal = df_hist.copy()
        df_cal["date"]  = df_cal["timestamp"].dt.date
        df_cal["score"] = df_cal["signal"].map({
            "COMPRA_FUERTE": 2, "COMPRA": 1, "ESPERA": 0, "VENDE": -1, "VENDE_FUERTE": -2,
        }).fillna(0)
        daily_score = df_cal.groupby("date")["score"].mean().reset_index()
        daily_score["date"] = pd.to_datetime(daily_score["date"])
        daily_score["week"]    = daily_score["date"].dt.isocalendar().week.astype(int)
        daily_score["weekday"] = daily_score["date"].dt.weekday
        daily_score["year"]    = daily_score["date"].dt.isocalendar().year.astype(int)
        daily_score["label"]   = daily_score["date"].dt.strftime("%Y-%m-%d")

        try:
            import altair as alt
            chart = (
                alt.Chart(daily_score)
                .mark_rect(cornerRadius=2)
                .encode(
                    x=alt.X("week:O", title="Semana"),
                    y=alt.Y("weekday:O", title="Día",
                            axis=alt.Axis(labelExpr="['L','M','X','J','V','S','D'][datum.value]")),
                    color=alt.Color("score:Q",
                                    scale=alt.Scale(scheme="redyellowgreen", domain=[-2, 2]),
                                    legend=alt.Legend(title="Score (verde=alcista)")),
                    tooltip=["label:N", alt.Tooltip("score:Q", format=".2f")],
                )
                .properties(height=160)
            )
            st.altair_chart(chart, use_container_width=True)
            st.caption("Verde = señales alcistas dominantes | Rojo = señales bajistas")
        except ImportError:
            st.bar_chart(daily_score.set_index("date")["score"])

        st.divider()

        # Distribución
        col_d1, col_d2 = st.columns([1, 2])
        with col_d1:
            st.dataframe(
                df_hist["signal"].value_counts().rename_axis("Señal").reset_index(name="Total"),
                use_container_width=True, hide_index=True,
            )
        with col_d2:
            st.bar_chart(df_hist["signal"].value_counts(), use_container_width=True)

        st.caption(f"{len(df_hist)} señales — últimos {days_back} días")
        st.divider()

        # Tabla
        df_show = df_hist[["timestamp", "ticker", "signal", "current_price", "prob_up", "rsi", "source"]].copy()
        df_show["prob_up"]       = df_show["prob_up"].apply(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        df_show["current_price"] = df_show["current_price"].apply(lambda x: f"${float(x):.2f}" if pd.notna(x) else "—")
        df_show["rsi"]           = df_show["rsi"].apply(lambda x: f"{float(x):.1f}" if pd.notna(x) else "—")

        def _sc(val: str) -> str:
            if "COMPRA" in str(val): return "background-color:#d4edda"
            if "VENDE"  in str(val): return "background-color:#f8d7da"
            return "background-color:#fff3cd"
        st.dataframe(
            df_show.style.applymap(_sc, subset=["signal"]),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Sin resultados para los filtros seleccionados.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — SHAP & Análisis
# ─────────────────────────────────────────────────────────────────────────────
with tab_shap:
    st.subheader("SHAP — Importancia de features")

    shap_ticker = st.selectbox("Ticker", TICKERS, key="shap_ticker_sel")
    shap_path   = f"data/{shap_ticker}_shap_summary.png"

    col_shap_btn, _ = st.columns([1, 3])
    with col_shap_btn:
        if st.button(f"🔬 Generar SHAP para {shap_ticker}"):
            with st.spinner(f"Calculando SHAP {shap_ticker}... (~30s)"):
                try:
                    import sys
                    import subprocess
                    result = subprocess.run(
                        [sys.executable, "-m", "src.main", "shap", "--ticker", shap_ticker],
                        capture_output=True, text=True, timeout=180,
                    )
                    if result.returncode == 0:
                        st.success("SHAP generado.")
                        st.rerun()
                    else:
                        st.error(f"Error: {result.stderr[-500:]}")
                except Exception as exc:
                    st.error(f"Error: {exc}")

    if os.path.exists(shap_path):
        st.image(shap_path, caption=f"SHAP feature importance — {shap_ticker}", use_container_width=True)
    else:
        st.info(
            f"Sin imagen SHAP para {shap_ticker}. "
            f"Haz click en el botón o ejecuta: `python -m src.main shap --ticker {shap_ticker}`"
        )

    # Backtest KPIs detallados del ticker seleccionado
    st.divider()
    st.subheader(f"Detalle backtest — {shap_ticker}")
    bt_detail = _load_json(f"data/backtest_{shap_ticker}.json")
    if bt_detail:
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Hit rate",      f"{bt_detail.get('hit_rate_pct', '—')}%")
        d2.metric("Retorno total",  f"{bt_detail.get('total_return_pct', '—'):+.1f}%")
        d3.metric("Sharpe",        f"{bt_detail.get('sharpe_ratio', '—'):.3f}")
        d4.metric("Max DD",        f"{bt_detail.get('max_drawdown_pct', '—'):.1f}%")
        d5.metric("Buy & Hold",    f"{bt_detail.get('buy_hold_return_pct', '—'):+.1f}%")
        st.caption(f"Periodo: {bt_detail.get('period', '—')} | Actualizado: {bt_detail.get('saved_at', '—')[:10]}")
    else:
        st.info(f"Ejecuta `python -m src.main backtest --ticker {shap_ticker}` para ver KPIs.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 7 — Alpaca
# ─────────────────────────────────────────────────────────────────────────────
with tab_alpaca:
    st.subheader("🏦 Alpaca Paper Trading")

    try:
        import sys
        sys.path.insert(0, ".")
        from src.execution.alpaca_executor import AlpacaExecutor
        executor = AlpacaExecutor()

        # Account
        acc = executor.get_account()
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Equity",        f"${acc['equity']:,.2f}")
        a2.metric("Cash",          f"${acc['cash']:,.2f}")
        a3.metric("Buying power",  f"${acc['buying_power']:,.2f}")
        a4.metric("Estado",        acc["status"])

        st.divider()

        # Positions
        st.subheader("Posiciones abiertas")
        pos_rows = []
        for t in TICKERS:
            pos = executor.get_position(t)
            if pos:
                pos_rows.append({
                    "Ticker":      t,
                    "Qty":         pos["qty"],
                    "Valor ($)":   f"${pos['market_value']:,.2f}",
                    "Precio medio":f"${pos['avg_entry']:,.2f}",
                    "P&L no real.":f"${pos['unrealized_pl']:+,.2f}",
                    "P&L (%)":     f"{pos['unrealized_plpc']*100:+.2f}%",
                })

        if pos_rows:
            df_pos = pd.DataFrame(pos_rows)
            def _pnl_color(v: str) -> str:
                return "background-color:#d4edda" if "+" in str(v) else "background-color:#f8d7da"
            st.dataframe(
                df_pos.style.applymap(_pnl_color, subset=["P&L no real.", "P&L (%)"]),
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("Sin posiciones abiertas en los 9 tickers del portfolio.")

        # Recent orders
        st.divider()
        st.subheader("Órdenes recientes")
        try:
            orders = executor.get_orders(limit=10)
            if orders:
                df_orders = pd.DataFrame([
                    {
                        "Ticker": o.get("symbol", "—"),
                        "Lado":   o.get("side", "—"),
                        "Qty":    o.get("qty", "—"),
                        "Estado": o.get("status", "—"),
                        "Fecha":  str(o.get("submitted_at", "—"))[:16],
                    }
                    for o in orders
                ])
                st.dataframe(df_orders, use_container_width=True, hide_index=True)
            else:
                st.info("Sin órdenes recientes.")
        except Exception:
            st.info("No se pudieron cargar las órdenes.")

    except Exception as exc:
        st.warning(
            "Alpaca no disponible. "
            "Configura `ALPACA_API_KEY` y `ALPACA_SECRET_KEY` en el fichero `.env` "
            "y asegúrate de que `alpaca.paper = true` en `config/settings.yaml`."
        )
        st.caption(f"Error: {exc}")
