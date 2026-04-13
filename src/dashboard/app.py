"""
Dashboard Streamlit para el InvestorSpecialistAgent.

Ejecutar con:
    streamlit run src/dashboard/app.py

O desde Docker:
    docker compose up dashboard
"""
import sqlite3
import os
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

# ── Configuración de página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="InvestorSpecialistAgent",
    page_icon="📈",
    layout="wide",
)

# ── Helpers de base de datos ───────────────────────────────────────────────────

def _db_path() -> str:
    # Compatible con ejecución local y dentro de Docker
    return os.environ.get("DB_PATH", "data/signals.db")


def _load_signals(ticker: str = None, source: str = None, limit: int = 500) -> pd.DataFrame:
    db = _db_path()
    if not os.path.exists(db):
        return pd.DataFrame()

    clauses, params = [], []
    if ticker:
        clauses.append("ticker = ?")
        params.append(ticker.upper())
    if source:
        clauses.append("source = ?")
        params.append(source)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with sqlite3.connect(db) as conn:
        df = pd.read_sql_query(
            f"SELECT * FROM signals {where} ORDER BY timestamp DESC LIMIT ?",
            conn, params=params,
        )
    return df


def _available_tickers() -> list[str]:
    db = _db_path()
    if not os.path.exists(db):
        return []
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT DISTINCT ticker FROM signals ORDER BY ticker"
        ).fetchall()
    return [r[0] for r in rows]


def _model_versions(ticker: str) -> list[str]:
    import glob
    pattern = f"src/models/{ticker.upper()}_lstm_*.keras"
    return sorted(glob.glob(pattern), reverse=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Configuración")

tickers = _available_tickers()
default_ticker = tickers[0] if tickers else "GOOGL"
selected_ticker = st.sidebar.selectbox(
    "Ticker", options=tickers if tickers else [default_ticker]
)

source_filter = st.sidebar.radio(
    "Fuente de señales", ["Todas", "live", "backtest"], horizontal=True
)
source = None if source_filter == "Todas" else source_filter

st.sidebar.markdown("---")
st.sidebar.caption(f"Base de datos: `{_db_path()}`")
versions = _model_versions(selected_ticker)
if versions:
    st.sidebar.caption(f"Modelos disponibles para {selected_ticker}: **{len(versions)}**")
    st.sidebar.caption(f"Más reciente: `{os.path.basename(versions[0])}`")
else:
    st.sidebar.warning(f"No hay modelos entrenados para {selected_ticker}")

# ── Cabecera ───────────────────────────────────────────────────────────────────

st.title("📈 InvestorSpecialistAgent — Dashboard")
st.markdown(f"Análisis de señales de inversión para **{selected_ticker}**")

df_all = _load_signals(ticker=selected_ticker, source=source)

if df_all.empty:
    st.info(
        "No hay señales registradas aún. "
        "Ejecuta `python -m src.main signal` o `backtest` para generar datos."
    )
    st.stop()

# ── KPIs superiores ────────────────────────────────────────────────────────────

latest = df_all.iloc[0]
signal_colors = {"COMPRA": "🟢", "VENDE": "🔴", "ESPERA": "🟡"}

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Última señal",
    f"{signal_colors.get(latest['signal'], '')} {latest['signal']}",
    help=latest.get("reason", ""),
)
col2.metric(
    "Precio actual",
    f"${latest['current_price']:.2f}" if latest["current_price"] else "—",
)
if latest["predicted_price"]:
    change = latest.get("price_change_pct")
    col3.metric(
        "Precio predicho",
        f"${latest['predicted_price']:.2f}",
        delta=f"{change:+.2f}%" if change else None,
    )
else:
    col3.metric("Precio predicho", "—")

col4.metric("RSI", f"{latest['rsi']:.1f}" if latest["rsi"] else "—")

st.markdown(f"*Última actualización: `{latest['timestamp']}` UTC*")
st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_hist, tab_dist, tab_backtest = st.tabs(
    ["📋 Historial", "📊 Distribución", "🔬 Backtest"]
)

# ── Tab 1: Historial ───────────────────────────────────────────────────────────
with tab_hist:
    st.subheader(f"Señales recientes — {selected_ticker}")

    display_cols = [
        "timestamp", "ticker", "signal", "current_price",
        "predicted_price", "price_change_pct", "rsi", "reason", "source",
    ]
    existing_cols = [c for c in display_cols if c in df_all.columns]
    df_display = df_all[existing_cols].copy()

    # Formatear columnas numéricas
    for col in ("current_price", "predicted_price"):
        if col in df_display.columns:
            df_display[col] = df_display[col].apply(
                lambda x: f"${x:.2f}" if pd.notna(x) else "—"
            )
    if "price_change_pct" in df_display.columns:
        df_display["price_change_pct"] = df_display["price_change_pct"].apply(
            lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"
        )
    if "rsi" in df_display.columns:
        df_display["rsi"] = df_display["rsi"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "—"
        )

    # Colorear señales
    def _highlight_signal(val):
        colors = {"COMPRA": "#d4edda", "VENDE": "#f8d7da", "ESPERA": "#fff3cd"}
        return f"background-color: {colors.get(val, '')}"

    st.dataframe(
        df_display.style.applymap(_highlight_signal, subset=["signal"]),
        use_container_width=True,
        hide_index=True,
    )

# ── Tab 2: Distribución ────────────────────────────────────────────────────────
with tab_dist:
    st.subheader(f"Distribución de señales — {selected_ticker}")

    col_a, col_b = st.columns(2)

    with col_a:
        counts = df_all["signal"].value_counts().reset_index()
        counts.columns = ["Señal", "Total"]
        st.bar_chart(counts.set_index("Señal"), color=["#4CAF50"])

    with col_b:
        st.markdown("**Resumen estadístico**")
        for sig, color in [("COMPRA", "🟢"), ("VENDE", "🔴"), ("ESPERA", "🟡")]:
            n = int((df_all["signal"] == sig).sum())
            pct = n / len(df_all) * 100
            st.markdown(f"{color} **{sig}**: {n} señales ({pct:.1f}%)")

        st.markdown("---")
        if "price_change_pct" in df_all.columns:
            actionable = df_all[df_all["signal"].isin(["COMPRA", "VENDE"])]
            if not actionable.empty:
                avg = actionable["price_change_pct"].mean()
                st.markdown(f"**Cambio medio en señales activas:** {avg:+.2f}%")

    # Evolución temporal
    if len(df_all) > 1:
        st.subheader("Señales a lo largo del tiempo")
        df_time = df_all.copy()
        df_time["timestamp"] = pd.to_datetime(df_time["timestamp"])
        df_time = df_time.sort_values("timestamp")
        signal_num = {"COMPRA": 1, "ESPERA": 0, "VENDE": -1}
        df_time["signal_value"] = df_time["signal"].map(signal_num)
        st.line_chart(df_time.set_index("timestamp")["signal_value"],
                      use_container_width=True)
        st.caption("1 = COMPRA · 0 = ESPERA · -1 = VENDE")

# ── Tab 3: Backtest ────────────────────────────────────────────────────────────
with tab_backtest:
    st.subheader(f"Resultados de backtest — {selected_ticker}")

    df_bt = _load_signals(ticker=selected_ticker, source="backtest")

    if df_bt.empty:
        st.info(
            "No hay datos de backtest. "
            f"Ejecuta: `python -m src.main backtest --ticker {selected_ticker}`"
        )
    else:
        bt_counts = df_bt["signal"].value_counts()
        total = len(df_bt)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total señales", total)
        col2.metric("COMPRA", int(bt_counts.get("COMPRA", 0)))
        col3.metric("VENDE",  int(bt_counts.get("VENDE",  0)))
        col4.metric("ESPERA", int(bt_counts.get("ESPERA", 0)))

        if "price_change_pct" in df_bt.columns:
            actionable_bt = df_bt[df_bt["signal"].isin(["COMPRA", "VENDE"])].copy()
            if not actionable_bt.empty:
                # Retorno simulado: COMPRA → seguir el movimiento, VENDE → movimiento inverso
                actionable_bt["trade_return"] = actionable_bt.apply(
                    lambda r: r["price_change_pct"] if r["signal"] == "COMPRA"
                              else -r["price_change_pct"],
                    axis=1,
                )
                avg_ret = actionable_bt["trade_return"].mean()
                total_ret = actionable_bt["trade_return"].sum()

                st.markdown("---")
                c1, c2 = st.columns(2)
                c1.metric("Retorno medio por operación", f"{avg_ret:+.2f}%")
                c2.metric("Retorno acumulado simulado",  f"{total_ret:+.2f}%")

                st.subheader("Distribución de retornos por operación")
                st.bar_chart(
                    actionable_bt.set_index(
                        pd.to_datetime(actionable_bt["timestamp"])
                    )["trade_return"],
                    use_container_width=True,
                )
