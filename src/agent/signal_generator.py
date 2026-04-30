import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.data.cache_manager import get_cached_ohlcv
from src.features.indicators import calculate_all_indicators
from src.models.transformer_model import (
    get_latest_transformer_ensemble,
    get_latest_short_transformer_ensemble,
)
from src.notifications.telegram_notifier import send_telegram_message
from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_fresh_data(window: int = None) -> "pd.DataFrame":
    """
    Descarga datos frescos del ticker configurado y calcula indicadores.
    """
    import pandas as pd

    ticker_symbol = get("data", "ticker")
    period = get("data", "period_live")
    window = window or get("model", "window")

    logger.info("Cargando datos de %s (period=%s, caché incremental)...", ticker_symbol, period)

    try:
        df = get_cached_ohlcv(ticker_symbol, fallback_period=period)
    except Exception as e:
        logger.error("Error al obtener datos de %s: %s", ticker_symbol, e)
        raise

    if df.empty:
        raise ValueError(
            f"No se obtuvieron datos para {ticker_symbol}. "
            "Revisa la conexión o el ticker."
        )

    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = calculate_all_indicators(df)
    df = df.dropna()

    if len(df) < window:
        raise ValueError(
            f"Solo hay {len(df)} filas tras calcular indicadores, "
            f"pero se necesitan al menos {window}."
        )

    logger.info("%d días de datos disponibles", len(df))
    return df


def prepare_latest_window(df, window: int = None):
    """
    Prepara la última ventana de N días para predecir mañana.
    """
    window = window or get("model", "window")
    features = get("model", "features")

    data = df[features].values[-window:]
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    X = np.array([data_scaled])  # shape: (1, window, n_features)
    return X, scaler


def generate_signal(send_telegram: bool = True):
    """
    Genera la señal de inversión para el siguiente día.
    El modelo LSTM devuelve una probabilidad de subida (0-1).
    Retorna (signal, prob_up, current_price).
    """
    ticker_symbol    = get("data", "ticker")
    lstm_threshold   = get("signals", "lstm_threshold")
    strong_threshold = get("signals", "strong_threshold")
    rsi_overbought   = get("signals", "rsi_overbought")
    rsi_oversold     = get("signals", "rsi_oversold")
    target_horizon   = get("model", "target_horizon")
    target_min_pct   = get("model", "target_min_pct")

    # 1. Datos frescos
    df = get_fresh_data()

    # 2. Ventana de predicción
    X, _ = prepare_latest_window(df)

    # 3. Cargar ensemble de modelos (Transformer largo + XGBoost + Transformer corto)
    try:
        model_long = get_latest_transformer_ensemble(ticker_symbol)
        logger.info("Ensemble Transformer largo cargado (%d seeds)", len(model_long.wrappers))
    except Exception as e:
        logger.error("No se pudo cargar el ensemble Transformer: %s", e)
        raise

    # 4. Fase F — cargar agente RL antes del ensemble (meta-learner necesita prob_rl)
    _prob_rl_arr = None
    try:
        from src.rl.rl_predictor import load_rl_agent, predict_rl
        _rl_agent = load_rl_agent(ticker_symbol)
        if _rl_agent is not None:
            _prob_rl_arr = np.array([predict_rl(_rl_agent, X)])
            logger.info("Agente RL (PPO) cargado: prob_rl=%.3f", float(_prob_rl_arr[0]))
    except Exception as rl_exc:
        logger.debug("Agente RL no disponible (omitido): %s", rl_exc)

    # 5. Predicción — ensemble Transformer-largo + XGBoost + Transformer-corto + RL
    try:
        from src.models.xgboost_model import load_xgboost
        from src.models.ensemble import ensemble_predict
        from src.models.meta_learner import load_meta_learner
        xgb_model    = load_xgboost(ticker_symbol)
        tr_short     = get_latest_short_transformer_ensemble(ticker_symbol)
        meta_learner = load_meta_learner(ticker_symbol)
        n_models     = 2 + (1 if tr_short is not None else 0)
        prob_up      = ensemble_predict(
            model_long, xgb_model, X,
            lstm_short=tr_short,
            meta_learner=meta_learner,
            probs_rl=_prob_rl_arr,
        )
        rl_str   = " + RL-PPO" if _prob_rl_arr is not None else ""
        mode_str = "meta-learner" if meta_learner is not None else "pesos fijos"
        logger.info(
            "Predicción: ensemble %d grupos (Transformer×%d + XGBoost%s%s) [%s]",
            n_models, len(model_long.wrappers),
            f" + Transformer-corto×{len(tr_short.wrappers)}" if tr_short else "",
            rl_str, mode_str,
        )
    except FileNotFoundError:
        prob_up = float(model_long.predict(X, verbose=0)[0, 0])
        logger.info("Predicción: solo ensemble Transformer (XGBoost no disponible aún)")

    # Incertidumbre epistémica: std entre semillas del ensemble largo
    uncertainty = None
    if hasattr(model_long, "predict_with_uncertainty"):
        _, unc_arr  = model_long.predict_with_uncertainty(X)
        uncertainty = float(unc_arr[0])

    current_price = df["Close"].iloc[-1]
    rsi = df["RSI"].iloc[-1]
    bb_upper = df["BB_upper"].iloc[-1]
    bb_lower = df["BB_lower"].iloc[-1]

    logger.info(
        "Precio actual=%.2f | Prob. +%.0f%% en %dd = %.1f%% | RSI=%.1f | σ=%.3f",
        current_price, target_min_pct * 100, target_horizon, prob_up * 100, rsi,
        uncertainty if uncertainty is not None else 0.0,
    )

    # 5. Lógica de señal con 5 niveles de confianza + puerta de incertidumbre epistémica
    unc_threshold = get("signals", "uncertainty_threshold") or 0.12
    prob_down     = 1 - prob_up

    if uncertainty is not None and uncertainty > unc_threshold:
        signal = "ESPERA"
        reason = f"Ensemble discrepa (σ={uncertainty:.2f} > {unc_threshold}) — señal suprimida"
    elif prob_up >= strong_threshold and rsi < rsi_overbought:
        signal = "COMPRA_FUERTE"
        reason = f"Alta convicción alcista ({prob_up:.0%}) — RSI no sobrecomprado"
    elif prob_up >= lstm_threshold and rsi < rsi_overbought:
        signal = "COMPRA"
        reason = f"Probabilidad de subida {prob_up:.0%} — RSI no sobrecomprado"
    elif prob_down >= strong_threshold and rsi > rsi_oversold:
        signal = "VENDE_FUERTE"
        reason = f"Alta convicción bajista ({prob_down:.0%}) — RSI no sobrevendido"
    elif prob_down >= lstm_threshold and rsi > rsi_oversold:
        signal = "VENDE"
        reason = f"Probabilidad de bajada {prob_down:.0%} — RSI no sobrevendido"
    elif current_price <= bb_lower:
        signal = "COMPRA"
        reason = "Precio en banda inferior de Bollinger"
    elif current_price >= bb_upper:
        signal = "VENDE"
        reason = "Precio en banda superior de Bollinger"
    else:
        signal = "ESPERA"
        reason = "Convicción insuficiente para operar"

    logger.info("Señal generada: %s | prob_up=%.1f%% | RSI=%.1f", signal, prob_up * 100, rsi)

    signal_icons = {
        "COMPRA_FUERTE": "🟢🟢",
        "COMPRA":        "🟢",
        "ESPERA":        "🟡",
        "VENDE":         "🔴",
        "VENDE_FUERTE":  "🔴🔴",
    }
    signal_display = f"{signal_icons.get(signal, '')} {signal}"

    # Barra de confianza visual (10 bloques)
    filled = round(prob_up * 10)
    confidence_bar = "█" * filled + "░" * (10 - filled)

    # Put/Call ratio (live, no entra en el modelo LSTM)
    from src.features.sector import get_put_call_ratio
    pc_ratio = get_put_call_ratio(ticker_symbol)
    if pc_ratio is not None:
        if pc_ratio > 1.5:
            pc_line = f"⚠️ Put/Call ratio: <b>{pc_ratio:.2f}</b> — presión bajista en opciones"
        elif pc_ratio < 0.7:
            pc_line = f"🟢 Put/Call ratio: <b>{pc_ratio:.2f}</b> — presión alcista en opciones"
        else:
            pc_line = f"⚖️ Put/Call ratio: <b>{pc_ratio:.2f}</b> — mercado de opciones neutral"
        pc_section = f"\n{pc_line}"
    else:
        pc_section = ""

    # days_to_earnings (si está en el df)
    dte = int(df["days_to_earnings"].iloc[-1]) if "days_to_earnings" in df.columns else None
    dte_line = f"\n📅 Earnings en: <b>{dte}d</b>" if dte is not None and dte <= 14 else ""

    message = (
        f"<b>📊 {ticker_symbol} — Señal del día</b>\n\n"
        f"💰 Precio actual:           <b>${current_price:.2f}</b>\n"
        f"📈 Prob. +{target_min_pct:.0%} en {target_horizon}d: <b>{prob_up:.0%}</b>\n"
        f"📊 RSI:                     <b>{rsi:.1f}</b>\n"
        f"📉 Confianza: <code>[{confidence_bar}]</code>\n"
        f"{pc_section}{dte_line}\n\n"
        f"🎯 Señal: <b>{signal_display}</b>\n"
        f"📝 {reason}"
    )
    if send_telegram:
        send_telegram_message(message)

    return signal, prob_up, current_price


def check_urgent_threshold() -> tuple[bool, float, str, float]:
    """
    Ejecuta la predicción del ensemble y comprueba si se superan los umbrales urgentes.
    No envía Telegram — el llamador decide si enviar según lógica de deduplicación.

    Returns:
        (triggered, prob_up, signal, current_price)
        triggered: True si el umbral urgente fue superado.
        prob_up:   probabilidad de subida [0, 1].
        signal:    "COMPRA_FUERTE", "VENDE_FUERTE" o "ESPERA".
        current_price: precio de cierre más reciente.
    """
    ticker_symbol  = get("data", "ticker")
    urgent_high    = get("scheduler", "urgent_high")  or 0.75
    urgent_low     = get("scheduler", "urgent_low")   or 0.25
    target_horizon = get("model", "target_horizon")
    target_min_pct = get("model", "target_min_pct")

    df = get_fresh_data()
    X, _ = prepare_latest_window(df)
    current_price = df["Close"].iloc[-1]

    try:
        model_long = get_latest_transformer_ensemble(ticker_symbol)
    except Exception as e:
        logger.error("check_urgent: no se pudo cargar ensemble Transformer: %s", e)
        return False, 0.5, "ESPERA", current_price

    try:
        from src.models.xgboost_model import load_xgboost
        from src.models.ensemble import ensemble_predict
        xgb_model = load_xgboost(ticker_symbol)
        tr_short  = get_latest_short_transformer_ensemble(ticker_symbol)
        prob_up   = ensemble_predict(model_long, xgb_model, X, lstm_short=tr_short)
    except FileNotFoundError:
        prob_up = float(model_long.predict(X, verbose=0)[0, 0])

    # Suprimir alertas urgentes si el ensemble discrepa
    if hasattr(model_long, "predict_with_uncertainty"):
        _, unc_arr = model_long.predict_with_uncertainty(X)
        unc_threshold = get("signals", "uncertainty_threshold") or 0.12
        if float(unc_arr[0]) > unc_threshold:
            logger.info("check_urgent suprimido por alta incertidumbre (σ=%.3f)", float(unc_arr[0]))
            return False, float(prob_up), "ESPERA", current_price

    logger.info("check_urgent: ticker=%s prob_up=%.1f%% precio=%.2f", ticker_symbol, prob_up * 100, current_price)

    if prob_up >= urgent_high:
        signal = "COMPRA_FUERTE"
    elif prob_up <= urgent_low:
        signal = "VENDE_FUERTE"
    else:
        return False, prob_up, "ESPERA", current_price

    filled  = round(prob_up * 10)
    bar     = "█" * filled + "░" * (10 - filled)
    icon    = "🟢🟢" if signal == "COMPRA_FUERTE" else "🔴🔴"
    direction = "alcista" if signal == "COMPRA_FUERTE" else "bajista"
    message = (
        f"⚡ <b>ALERTA URGENTE — {ticker_symbol}</b>\n\n"
        f"💰 Precio: <b>${current_price:.2f}</b>\n"
        f"📈 Prob. +{target_min_pct:.0%} en {target_horizon}d: <b>{prob_up:.0%}</b>\n"
        f"📉 Confianza: <code>[{bar}]</code>\n\n"
        f"🎯 Señal: <b>{icon} {signal}</b>\n"
        f"📝 Umbral urgente {direction} superado ({prob_up:.0%})"
    )
    send_telegram_message(message)
    return True, prob_up, signal, current_price


if __name__ == "__main__":
    generate_signal()
