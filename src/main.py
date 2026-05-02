"""
Punto de entrada principal del InvestorSpecialistAgent.

Modos de ejecución:
  train                    — descarga datos, calcula indicadores y entrena el ensemble
                             (Transformer-largo + XGBoost + Transformer-corto + calibrador + meta-learner)
  train-rl                 — entrena el agente PPO (Deep RL, Fase F)
  signal                   — genera la señal del día para un ticker y la envía por Telegram
  schedule                 — ejecuta señales diarias automáticas con ejecución Alpaca opcional
  paper-trade              — ejecuta una señal puntual contra Alpaca paper trading
  backtest                 — ejecuta el backtest con el ensemble sobre datos históricos
  simulate                 — simulación de portfolio con capital inicial y comisiones
  walkforward              — validación walk-forward del ensemble (sin look-ahead bias)
  performance              — muestra el hit rate y retornos de las señales en producción
  history                  — muestra las últimas N señales guardadas en la base de datos
  tune                     — búsqueda bayesiana de hiperparámetros con Optuna
  shap                     — análisis de importancia de features con SHAP sobre XGBoost
  build-sentiment          — construye la caché de scores de sentimiento (FinBERT)
  download-sentiment-data  — descarga noticias históricas para el pipeline de sentimiento
  portfolio-init-ewc       — G2: computa la Fisher Information Matrix para EWC (una vez tras G1)
  portfolio-update         — G2: actualiza el agente portfolio con datos recientes (uso diario)

Ejemplos:
  python -m src.main train --ticker GOOGL
  python -m src.main train-rl --ticker GOOGL
  python -m src.main signal --ticker GOOGL
  python -m src.main schedule --ticker GOOGL
  python -m src.main backtest --ticker GOOGL --start 2023-01-01
  python -m src.main simulate --ticker GOOGL --capital 10000
  python -m src.main performance --ticker GOOGL
  python -m src.main history --ticker GOOGL --limit 20
  python -m src.main tune --ticker GOOGL --trials 50
"""
from src.utils.logger import get_logger
from src.utils.config import get
import sys
import argparse
import os
# PyTorch MPS y XGBoost comparten OpenMP en macOS Apple Silicon.
# Estos flags previenen el crash "pthread_mutex_init failed / OMP Error #179".
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


logger = get_logger(__name__)


# ── helpers ────────────────────────────────────────────────────────────────────

def _resolve_ticker(args_ticker: str | None) -> str:
    """Devuelve el ticker del argumento CLI o, si no se proporcionó, el del config."""
    return (args_ticker or get("data", "ticker")).upper()


def _resolve_paths(ticker: str) -> None:
    """
    Sustituye el placeholder {ticker} en las rutas del config en tiempo de ejecución,
    sin modificar el fichero YAML (se hace sobre la caché en memoria).
    """
    from src.utils import config as cfg_module
    cfg = cfg_module.load_config()
    for section in ("data",):
        for key in ("raw_path", "processed_path"):
            if "{ticker}" in cfg[section][key]:
                cfg[section][key] = cfg[section][key].replace(
                    "{ticker}", ticker)
    if "{ticker}" in cfg["model"]["model_path"]:
        cfg["model"]["model_path"] = cfg["model"]["model_path"].replace(
            "{ticker}", ticker)


# ── modos ──────────────────────────────────────────────────────────────────────

def _download_and_process(ticker: str) -> str:
    """Descarga y procesa datos para un ticker. Devuelve la ruta del CSV procesado."""
    import os
    from src.data.fetch_data import download_ticker_data
    from src.features.indicators import calculate_all_indicators
    from src.utils import config as cfg_module

    cfg = cfg_module.load_config()
    raw_path = f"data/raw/{ticker.upper()}_raw.csv"
    proc_path = f"data/processed/{ticker.upper()}_processed.csv"
    os.makedirs("data/raw",       exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Guarda el ticker actual en config temporalmente para que los indicadores
    # (earnings, sector) descarguen el activo correcto
    original_ticker = cfg["data"].get("ticker")
    cfg["data"]["ticker"] = ticker.upper()
    cfg["data"]["raw_path"] = raw_path
    cfg["data"]["processed_path"] = proc_path

    df = download_ticker_data(ticker, raw_path=raw_path)
    df = calculate_all_indicators(df)
    df.to_csv(proc_path)
    logger.info("Datos procesados de %s guardados en %s", ticker, proc_path)

    # Restaura el ticker original
    cfg["data"]["ticker"] = original_ticker
    return proc_path


def cmd_train(args: argparse.Namespace) -> None:
    """Descarga datos, calcula indicadores y entrena el ensemble Transformer + XGBoost."""
    import os
    ticker = _resolve_ticker(args.ticker)
    _resolve_paths(ticker)

    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker

    extra_tickers = getattr(args, "extra_tickers", None) or []
    multi_mode = bool(extra_tickers)
    all_tickers = [ticker] + [t.upper() for t in extra_tickers]

    logger.info(
        "=== MODO TRAIN | ticker=%s%s ===",
        ticker,
        f" | multi-ticker={all_tickers}" if multi_mode else "",
    )

    from src.data.fetch_data import download_googl_data
    from src.features.indicators import calculate_all_indicators
    from src.models.lstm_model import prepare_data, prepare_data_multi
    from src.models.transformer_model import build_transformer, train_transformer, train_transformer_ensemble
    from src.utils.config import get

    raw_path = get("data", "raw_path")
    processed_path = get("data", "processed_path")
    os.makedirs(os.path.dirname(raw_path),       exist_ok=True)
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    os.makedirs("src/models",                    exist_ok=True)

    # 1. Descarga y procesado del ticker principal
    df = download_googl_data()
    df = calculate_all_indicators(df)
    df.to_csv(processed_path)
    logger.info("Datos procesados guardados en %s", processed_path)

    # 1b. Descarga y procesado de tickers extra (multi-ticker)
    if multi_mode:
        for t in extra_tickers:
            print(f"Procesando ticker extra: {t}...")
            try:
                _download_and_process(t)
            except Exception as e:
                logger.warning("No se pudo procesar %s: %s — omitido", t, e)

    # 2. Preparar ventanas (multi-ticker o single)
    if multi_mode:
        print(f"\nEntrenando con datos combinados de: {all_tickers}")
        X_train, X_test, y_train, y_test = prepare_data_multi(all_tickers)
    else:
        X_train, X_test, y_train, y_test, _, _ = prepare_data(processed_path)

    # 3. Entrenar ensemble Transformer largo (N semillas, ventana principal)
    n_seeds = get("transformer", "n_ensemble_seeds") or 3
    print(
        f"\nEntrenando ensemble Transformer largo (window={X_train.shape[1]}d, seeds={n_seeds})...")
    wrapper_long, long_paths = train_transformer_ensemble(
        X_train.shape[1], X_train.shape[2],
        X_train, y_train, X_test, y_test,
        ticker=ticker, variant="long", n_seeds=n_seeds,
    )
    print(
        f"\nEnsemble largo guardado: {len([p for p in long_paths if p])} archivos")

    # 4. Entrenar ensemble Transformer corto (ventana 20d) — señales de momentum
    window_short = get("model", "window_short") or 20
    print(
        f"\nEntrenando ensemble Transformer corto (window={window_short}d, seeds={n_seeds})...")
    if multi_mode:
        Xs_tr, Xs_te, ys_tr, ys_te = prepare_data_multi(
            all_tickers, window=window_short)
    else:
        Xs_tr, Xs_te, ys_tr, ys_te, _, _ = prepare_data(
            processed_path, window=window_short)
    wrapper_short, short_paths = train_transformer_ensemble(
        Xs_tr.shape[1], Xs_tr.shape[2],
        Xs_tr, ys_tr, Xs_te, ys_te,
        ticker=ticker, variant="short", n_seeds=n_seeds,
    )
    print(
        f"Ensemble corto guardado: {len([p for p in short_paths if p])} archivos")

    # 5. Liberar recursos MPS antes de XGBoost (evita crash OMP/pthread en macOS)
    try:
        import torch
        import gc
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
        gc.collect()
    except Exception:
        pass

    # 6. Entrenar XGBoost (ensemble)
    from src.models.xgboost_model import train_xgboost
    xgb_model, xgb_path = train_xgboost(
        X_train, y_train, X_test, y_test, ticker=ticker)
    print(f"XGBoost            guardado en: {xgb_path}")

    # 7. Calibración de probabilidades (Platt Scaling sobre el conjunto de test)
    from src.models.calibration import fit_calibrator
    from src.models.ensemble import ensemble_predict_batch

    logger.info("Calibrando probabilidades del ensemble...")
    raw_probs = ensemble_predict_batch(
        wrapper_long, xgb_model, X_test, lstm_short=wrapper_short)
    _, cal_path, brier_raw, brier_cal = fit_calibrator(
        raw_probs, y_test, ticker=ticker)
    mejora = (brier_raw - brier_cal) / brier_raw * 100
    print(f"Calibrador         guardado en: {cal_path}")
    print(
        f"Brier score: {brier_raw:.4f} → {brier_cal:.4f}  ({mejora:+.1f}%)\n")

    # 8. Meta-learner de stacking (LogisticRegression sobre predicciones base + régimen)
    from src.models.meta_learner import train_meta_learner

    logger.info("Entrenando meta-learner de stacking...")
    print("\nEntrenando meta-learner (LogisticRegression stacking)...")

    # Predicciones individuales de cada modelo base sobre el test set
    _probs_long_te = wrapper_long.predict(
        X_test, verbose=0).flatten() if wrapper_long else None
    _X_xgb_te = X_test[:, -1, :]
    _probs_xgb_te = xgb_model.predict_proba(_X_xgb_te)[:, 1]

    _probs_short_te = None
    if wrapper_short is not None:
        _sw = wrapper_short.input_shape[1]
        _probs_short_te = wrapper_short.predict(
            X_test[:, -_sw:, :], verbose=0).flatten()

    if _probs_long_te is None:
        _probs_long_te = _probs_xgb_te  # fallback si Transformer excluido

    # Step 8b — si existe agente RL, incluir prob_rl como 9ª meta-feature
    _probs_rl_te = None
    try:
        from src.rl.rl_predictor import load_rl_agent, predict_rl_batch, get_latest_rl_path
        if get_latest_rl_path(ticker):
            _rl_agent = load_rl_agent(ticker)
            if _rl_agent is not None:
                _probs_rl_te = predict_rl_batch(_rl_agent, X_test)
                print("Agente RL detectado — meta-learner incluirá prob_rl (9 features)")
    except Exception as _rl_e:
        logger.debug("Agente RL no disponible para meta-learner: %s", _rl_e)

    _, _, meta_path = train_meta_learner(
        probs_long=_probs_long_te,
        probs_xgb=_probs_xgb_te,
        X_lstm=X_test,
        y=y_test,
        ticker=ticker,
        probs_short=_probs_short_te,
        probs_rl=_probs_rl_te,
    )
    print(f"Meta-learner       guardado en: {meta_path}\n")


def cmd_signal(args: argparse.Namespace) -> None:
    """Genera una señal para el ticker, evalúa señales pendientes y persiste el resultado en DB."""
    ticker = _resolve_ticker(args.ticker)
    _resolve_paths(ticker)

    # Actualiza el ticker en config para que lo usen los módulos internos
    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker

    logger.info("=== MODO SIGNAL | ticker=%s ===", ticker)

    # 0. Evaluar señales pendientes de días anteriores
    from src.database.performance_tracker import evaluate_pending_signals
    evaluated = evaluate_pending_signals(ticker)
    if evaluated:
        hits = sum(1 for e in evaluated if e.get("outcome_correct") == 1)
        logger.info("Evaluadas %d señales pasadas | aciertos: %d/%d",
                    len(evaluated), hits, len(evaluated))

    from src.agent.signal_generator import generate_signal
    from src.database.signal_store import save_signal

    signal, prob_up, current_price = generate_signal()

    # Persistir en la base de datos
    save_signal(
        ticker=ticker,
        current_price=current_price,
        signal=signal,
        reason="Señal combinada LSTM + RSI + Bollinger",
        predicted_price=prob_up,
        source="live",
    )


def cmd_signal_all(args: argparse.Namespace) -> None:
    """Genera señales para los 9 tickers del portfolio y envía UN único mensaje Telegram."""
    from datetime import date as _date
    from src.utils import config as cfg_module
    from src.utils.config import get as cfg_get
    from src.agent.signal_generator import generate_signal
    from src.database.signal_store import save_signal
    from src.database.performance_tracker import evaluate_pending_signals
    from src.notifications.telegram_notifier import send_telegram_message

    tickers = cfg_get("portfolio_rl", "tickers") or [
        "GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"
    ]

    EMOJI = {
        "COMPRA_FUERTE": "🟢", "COMPRA": "🟩", "ESPERA": "🟡",
        "VENDE": "🟥", "VENDE_FUERTE": "🔴",
    }

    results, errors = [], []

    for ticker in tickers:
        try:
            _resolve_paths(ticker)
            cfg_module.load_config()["data"]["ticker"] = ticker
            evaluate_pending_signals(ticker)
            signal, prob_up, current_price = generate_signal(
                send_telegram=False)
            save_signal(
                ticker=ticker, current_price=current_price, signal=signal,
                reason="Señal combinada LSTM + RSI + Bollinger",
                predicted_price=prob_up, source="live",
            )
            results.append((ticker, signal, prob_up, current_price))
            logger.info("signal-all | %s → %s (%.0f%%)",
                        ticker, signal, prob_up * 100)
        except Exception as exc:
            logger.error("signal-all | error en %s: %s", ticker, exc)
            errors.append(ticker)

    if not results:
        logger.warning("signal-all: sin resultados")
        return

    # Ordenar: alcistas primero (prob_up descendente)
    results.sort(key=lambda x: -x[2])

    lines = [f"📊 <b>Señales del día — {_date.today()}</b>\n"]
    for ticker, signal, prob_up, price in results:
        emoji = EMOJI.get(signal, "⬜")
        lines.append(
            f"{emoji} <code>{ticker:<6}</code> <b>{signal:<14}</b>  "
            f"{prob_up:.0%}  <code>${price:.2f}</code>"
        )
    if errors:
        lines.append(f"\n⚠️ Error en: {', '.join(errors)}")

    send_telegram_message("\n".join(lines))

    # Portfolio signal al final (con su propio mensaje de pesos)
    try:
        from src.agent.portfolio_signal_generator import generate_portfolio_weights
        generate_portfolio_weights(verbose=False)
    except Exception as exc:
        logger.error("signal-all | error portfolio signal: %s", exc)


def cmd_backtest(args: argparse.Namespace) -> None:
    """Ejecuta el backtest con el ensemble entrenado y muestra resumen de métricas."""
    ticker = _resolve_ticker(args.ticker)
    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker
    logger.info("=== MODO BACKTEST | ticker=%s ===", ticker)

    from src.backtesting.backtest import run_backtest
    summary = run_backtest(
        ticker=ticker,
        start_date=args.start or None,
        end_date=args.end or None,
        save_to_db=not args.no_db,
    )

    import json
    from datetime import datetime
    from pathlib import Path
    _bt_save = {k: v for k, v in summary.items() if k != "trades"}
    _bt_save["saved_at"] = datetime.today().strftime("%Y-%m-%dT%H:%M:%S")
    Path("data").mkdir(exist_ok=True)
    Path(
        f"data/backtest_{ticker}.json").write_text(json.dumps(_bt_save, indent=2))

    w = 60
    bd = summary["signals_breakdown"]
    mode = summary.get("mode", "ensemble")
    print("\n" + "=" * w)
    print(f"  BACKTEST  {summary['ticker']}  |  {summary['period']}")
    print(f"  Modo: {mode}")
    print("=" * w)
    print(f"  Señales totales     : {summary['total_signals']}")
    print(f"    COMPRA_FUERTE : {bd.get('COMPRA_FUERTE', 0)}")
    print(f"    COMPRA        : {bd.get('COMPRA', 0)}")
    print(f"    ESPERA        : {bd.get('ESPERA', 0)}")
    print(f"    VENDE         : {bd.get('VENDE', 0)}")
    print(f"    VENDE_FUERTE  : {bd.get('VENDE_FUERTE', 0)}")
    print(f"  Accionables         : {summary['actionable_signals']}")
    print("-" * w)
    print(f"  Hit rate (accion.)  : {summary['hit_rate_pct']:.1f}%")
    print(f"  Retorno medio/op.   : {summary['avg_return_pct']:+.2f}%")
    print(f"  Retorno acumulado   : {summary['total_return_pct']:+.2f}%")
    print(f"  Max drawdown        : {summary['max_drawdown_pct']:.2f}%")
    print(f"  Sharpe ratio        : {summary['sharpe_ratio']:.3f}")
    print(f"  Buy & Hold          : {summary['buy_hold_return_pct']:+.2f}%")
    if mode != "ensemble":
        print(f"\n  AVISO: modelos no disponibles — se usó RSI+Bollinger.")
        print(f"  Para usar el ensemble entrena primero: python -m src.main train")
    print("=" * w + "\n")


def cmd_train_rl(args: argparse.Namespace) -> None:
    """
    Fase F — entrena el agente PPO (Deep Reinforcement Learning).

    Pipeline:
      1. Descarga datos históricos desde rl.train_start hasta rl.train_end
      2. Entrena PPO con LSTM Actor-Critic + distribución Beta
      3. Evalúa en el periodo test (2022+) con métricas comparables al backtest
      4. Guarda el modelo en src/models/{TICKER}_rl_{ts}.pt

    Tras entrenar, el agente se integra automáticamente en 'signal' y 'backtest'
    como componente adicional (peso configurable en rl.weight del settings.yaml).

    Para incluir prob_rl en el meta-learner, re-ejecutar:
      python -m src.main train --ticker GOOGL
    """
    ticker = _resolve_ticker(args.ticker)
    logger.info("=== MODO TRAIN-RL | ticker=%s ===", ticker)

    from src.rl.trainer import train_rl_agent, evaluate_rl_agent

    agent, path = train_rl_agent(
        ticker=ticker,
        n_epochs=args.epochs or None,
        verbose=not args.quiet,
    )

    print(f"\n[RL] Modelo guardado: {path}")

    if not args.no_eval:
        print(
            "[RL] Evaluando en conjunto de test (2022+ — mismo que backtest supervisado)...")
        evaluate_rl_agent(agent, ticker=ticker, verbose=True)

    print(
        "\n[RL] Siguiente paso recomendado:\n"
        f"  1. Reentrenar meta-learner con RL como feature:\n"
        f"       python -m src.main train --ticker {ticker}\n"
        f"  2. Ver impacto del agente RL en backtest:\n"
        f"       python -m src.main backtest --ticker {ticker}\n"
    )


def cmd_train_portfolio_rl(args: argparse.Namespace) -> None:
    """Fase G1 — entrena el agente PPO de portfolio multi-activo."""
    logger.info("=== MODO TRAIN-PORTFOLIO-RL ===")
    from src.rl.portfolio_trainer import train_portfolio_agent, evaluate_portfolio_agent

    agent, path = train_portfolio_agent(
        n_epochs=args.epochs or None,
        verbose=not args.quiet,
    )
    print(f"\n[G1] Modelo guardado: {path}")

    if not args.no_eval:
        print("[G1] Evaluando en periodo test (2022+)...")
        evaluate_portfolio_agent(agent, verbose=True)

    print(
        "\n[G1] Siguiente paso:\n"
        "  Ver señal de cartera del día:\n"
        "    python -m src.main portfolio-signal\n"
        "  Re-evaluar en test:\n"
        "    python -m src.main portfolio-backtest\n"
    )


def cmd_portfolio_signal(args: argparse.Namespace) -> None:
    """Genera los pesos de cartera del día con el agente Portfolio RL."""
    logger.info("=== MODO PORTFOLIO-SIGNAL ===")
    from src.agent.portfolio_signal_generator import generate_portfolio_weights
    generate_portfolio_weights(verbose=True)


def cmd_portfolio_backtest(args: argparse.Namespace) -> None:
    """Evalúa el agente Portfolio RL en el periodo de test (2022+)."""
    logger.info("=== MODO PORTFOLIO-BACKTEST ===")
    from src.rl.portfolio_trainer import load_portfolio_agent, evaluate_portfolio_agent

    agent = load_portfolio_agent()
    if agent is None:
        print("ERROR: no hay modelo Portfolio RL entrenado.")
        print("Ejecuta primero: python -m src.main train-portfolio-rl")
        return
    evaluate_portfolio_agent(agent, verbose=True)


def cmd_portfolio_simulate(args: argparse.Namespace) -> None:
    """Simulación del agente de portfolio G1 con capital real y comisiones."""
    logger.info("=== MODO PORTFOLIO-SIMULATE ===")
    from src.backtesting.portfolio_simulate import run_portfolio_simulate
    run_portfolio_simulate(
        start_date=args.start or None,
        end_date=args.end or None,
        initial_capital=args.capital,
        commission_rate=args.commission / 100,
        verbose=True,
    )


def cmd_portfolio_init_ewc(args: argparse.Namespace) -> None:
    """
    G2 — Computa la Fisher Information Matrix y guarda el estado EWC.
    Ejecutar una vez tras completar train-portfolio-rl.
    """
    logger.info("=== MODO PORTFOLIO-INIT-EWC ===")
    from src.rl.portfolio_continual import init_ewc
    init_ewc(fisher_samples=args.fisher_samples or None)


def cmd_portfolio_update(args: argparse.Namespace) -> None:
    """
    G2 — Actualiza el agente portfolio con datos recientes usando EWC.
    Ejecutar diariamente tras portfolio-init-ewc.
    """
    logger.info("=== MODO PORTFOLIO-UPDATE ===")
    from src.rl.portfolio_continual import daily_update
    daily_update(verbose=True)


def cmd_simulate(args: argparse.Namespace) -> None:
    """Simulación de portfolio con capital inicial, comisiones y log detallado de operaciones."""
    ticker = _resolve_ticker(args.ticker)
    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker
    logger.info("=== MODO SIMULATE | ticker=%s | capital=$%.0f ===",
                ticker, args.capital)

    from src.backtesting.simulate import run_simulate
    summary = run_simulate(
        ticker=ticker,
        start_date=args.start or None,
        end_date=args.end or None,
        initial_capital=args.capital,
        commission_rate=args.commission / 100,
    )

    import json
    from datetime import datetime
    from pathlib import Path
    _sim_save = {k: v for k, v in summary.items() if k != "trade_log"}
    _sim_save["saved_at"] = datetime.today().strftime("%Y-%m-%dT%H:%M:%S")
    Path("data").mkdir(exist_ok=True)
    Path(
        f"data/simulate_{ticker}.json").write_text(json.dumps(_sim_save, indent=2))

    w = 60
    delta = summary["final_capital"] - summary["initial_capital"]
    sign = "+" if delta >= 0 else ""
    print("\n" + "=" * w)
    print(f"  SIMULATE  {summary['ticker']}  |  {summary['period']}")
    print(f"  Comisión: {summary['commission_rate_pct']:.2f}% por operación")
    print("=" * w)
    print(f"  Capital inicial   : ${summary['initial_capital']:>10.2f}")
    print(
        f"  Capital final     : ${summary['final_capital']:>10.2f}  ({sign}{delta:+.2f})")
    print(f"  Retorno total     : {summary['total_return_pct']:+.2f}%")
    print("-" * w)
    print(f"  Max drawdown      : {summary['max_drawdown_pct']:.2f}%")
    print(f"  Sharpe ratio      : {summary['sharpe_ratio']:.3f}")
    print(f"  Operaciones       : {summary['n_trades']}  "
          f"(gana={summary['wins']}  pierde={summary['losses']}  "
          f"win rate={summary['win_rate_pct']:.1f}%)")
    print("-" * w)
    print(f"  Buy & Hold        : {summary['buy_hold_return_pct']:+.2f}%  "
          f"(${summary['buy_hold_capital']:.2f})")
    bh_diff = summary["final_capital"] - summary["buy_hold_capital"]
    print(
        f"  vs Buy & Hold     : {'+' if bh_diff >= 0 else ''}{bh_diff:.2f} USD")
    print("=" * w)

    if summary["trade_log"]:
        print(
            f"\n  {'Fecha':>12}  {'Acción':>12}  {'%':>4}  {'Precio':>8}  {'PnL':>8}  {'Prob↑':>6}")
        print(f"  {'-'*12}  {'-'*12}  {'-'*4}  {'-'*8}  {'-'*8}  {'-'*6}")
        for t in summary["trade_log"]:
            pnl_str = f"{t['pnl']:+.2f}" if "pnl" in t else "       "
            prob_str = f"{t['prob_up']:.2f}" if t.get(
                "prob_up") is not None else "  — "
            frac_str = f"{int(t.get('fraction', 1.0) * 100)}%"
            print(f"  {t['date']:>12}  {t['action']:>12}  {frac_str:>4}  ${t['price']:>7.2f}  "
                  f"{pnl_str:>8}  {prob_str:>6}")
    print()


def cmd_history(args: argparse.Namespace) -> None:
    """Muestra las últimas N señales registradas en la base de datos."""
    ticker = _resolve_ticker(args.ticker) if args.ticker else None
    logger.info("=== MODO HISTORY | ticker=%s | limit=%d ===",
                ticker or "ALL", args.limit)

    from src.database.signal_store import get_signals
    signals = get_signals(ticker=ticker, limit=args.limit)

    if not signals:
        print("No hay señales registradas aún.")
        return

    header = f"{'Fecha':>20}  {'Ticker':>6}  {'Señal':>7}  {'Precio':>8}  {'Predicho':>8}  {'RSI':>5}"
    print("\n" + header)
    print("-" * len(header))
    for s in signals:
        pred = f"${s['predicted_price']:.2f}" if s["predicted_price"] else "  —  "
        rsi = f"{s['rsi']:.1f}" if s["rsi"] else " —"
        print(
            f"{s['timestamp']:>20}  {s['ticker']:>6}  {s['signal']:>7}  "
            f"${s['current_price']:>7.2f}  {pred:>8}  {rsi:>5}"
        )
    print()


def cmd_walkforward(args: argparse.Namespace) -> None:
    """Walk-forward validation del ensemble Transformer + XGBoost."""
    import os
    ticker = _resolve_ticker(args.ticker)
    _resolve_paths(ticker)

    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker

    logger.info("=== MODO WALKFORWARD | ticker=%s ===", ticker)

    from src.utils.config import get
    processed_path = get("data", "processed_path")

    # Si no existe el CSV procesado, generarlo automáticamente
    if not os.path.exists(processed_path):
        logger.info(
            "CSV procesado no encontrado — descargando y calculando indicadores...")
        from src.data.fetch_data import download_googl_data
        from src.features.indicators import calculate_all_indicators
        raw_path = get("data", "raw_path")
        os.makedirs(os.path.dirname(raw_path),       exist_ok=True)
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df = download_googl_data()
        df = calculate_all_indicators(df)
        df.to_csv(processed_path)

    step_map = {"monthly": 21, "quarterly": 63, "weekly": 5}
    try:
        step_days = int(args.step)
    except (TypeError, ValueError):
        step_days = step_map.get(args.step, 63)

    from src.models.walkforward import run_walkforward
    print(f"\nEjecutando walk-forward para {ticker} (paso={step_days}d)...\n")

    summary = run_walkforward(
        filepath=processed_path,
        step_days=step_days,
        min_train_days=args.min_train,
    )

    w = 58
    print(f"\n{'=' * w}")
    print(
        f"  WALK-FORWARD  {summary['ticker']}  |  {summary['n_iterations']} iteraciones")
    print(f"{'=' * w}")
    print(
        f"  Accuracy media     : {summary['accuracy_mean']:.1%} ± {summary['accuracy_std']:.1%}")
    print(
        f"  Accuracy máxima    : {summary['accuracy_max']:.1%}  —  {summary['best_period']}")
    print(
        f"  Accuracy mínima    : {summary['accuracy_min']:.1%}  —  {summary['worst_period']}")
    print(f"  Periodos > 50 %    : {summary['above_50_pct']:.1f}%")
    print(f"  Brier score medio  : {summary['brier_mean']:.4f}")
    print(f"  Ret. medio/iter.   : {summary['avg_trade_return']:+.2f}%")
    print(f"{'=' * w}\n")


def cmd_shap(args: argparse.Namespace) -> None:
    """Análisis SHAP de importancia de features sobre el modelo XGBoost."""
    import os
    ticker = _resolve_ticker(args.ticker)
    _resolve_paths(ticker)

    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker

    logger.info("=== MODO SHAP | ticker=%s ===", ticker)

    from src.utils.config import get
    processed_path = get("data", "processed_path")

    if not os.path.exists(processed_path):
        print("ERROR: CSV procesado no encontrado. Ejecuta primero:\n"
              f"  python -m src.main train --ticker {ticker}")
        return

    from src.analysis.shap_analysis import run_shap_analysis
    print(f"\nCalculando SHAP values para {ticker}...\n")

    result = run_shap_analysis(
        filepath=processed_path,
        ticker=ticker,
        max_display=args.top,
    )

    fi = result["feature_importance"]
    w = 57
    print(f"\n{'=' * w}")
    print(
        f"  SHAP Feature Importance — {result['ticker']}  ({result['n_samples']} muestras test)")
    print(f"{'=' * w}")
    print(f"  {'#':>3}  {'Feature':<22}  {'|SHAP| medio':>12}  {'% total':>7}")
    print(f"  {'-'*3}  {'-'*22}  {'-'*12}  {'-'*7}")
    for _, row in fi.head(args.top).iterrows():
        bar = "█" * int(row["pct"] / 2)
        print(
            f"  {int(row['rank']):>3}  {row['feature']:<22}  {row['importance']:>12.5f}  {row['pct']:>6.1f}%  {bar}")
    print(f"{'=' * w}")
    print(f"\nPlot guardado en: {result['plot_path']}\n")


def cmd_download_sentiment_data(args: argparse.Namespace) -> None:
    """
    Descarga datasets de noticias financieras históricas y los fusiona.

    Fuentes:
      - HuggingFace (automático, sin cuenta): ashraq/financial-news-articles ~306k artículos Reuters
      - Kaggle (opcional, requiere ~/.kaggle/kaggle.json): ~2.7M titulares con ticker

    Tras la descarga ejecuta automáticamente build-sentiment sobre el CSV fusionado.
    """
    from pathlib import Path
    from src.features.sentiment_downloader import download_and_merge, _kaggle_token_exists

    output_dir = Path(args.output_dir)
    merged_path = output_dir / "sentiment_news_merged.csv"

    kaggle_available = _kaggle_token_exists()
    print("\n=== DOWNLOAD-SENTIMENT-DATA ===")
    print(f"  HuggingFace (ashraq ~1.8M + Bloomberg/Reuters): siempre")
    print(
        f"  Kaggle (Stock News ~2.7M)    : {'disponible ✓' if kaggle_available else 'no configurado (omitido)'}")
    if not kaggle_available:
        print(
            "\n  Para habilitar Kaggle:\n"
            "    1. Cuenta gratuita en kaggle.com\n"
            "    2. Account → Settings → API → Create New Token\n"
            "    3. mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json\n"
            "    4. chmod 600 ~/.kaggle/kaggle.json && pip install kaggle\n"
            "    5. Vuelve a ejecutar este comando"
        )
    print()

    try:
        merged_path = download_and_merge(
            output_dir=output_dir,
            merged_path=merged_path,
            skip_hf=args.skip_hf,
            skip_kaggle=args.skip_kaggle,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return

    print(f"\n  Dataset fusionado guardado en: {merged_path}")

    if args.no_build:
        print("  (--no-build activo: omitiendo build-sentiment)\n")
        return

    # Ejecutar build-sentiment automáticamente sobre el CSV fusionado
    tickers = [t.upper() for t in args.tickers] if args.tickers else [
        get("data", "ticker").upper()]
    print(f"\n  Ejecutando build-sentiment para: {', '.join(tickers)}…")

    build_args = argparse.Namespace(
        dataset=str(merged_path),
        tickers=tickers,
        date_col="date",
        text_col="title",
        ticker_col="ticker",
        finbert=args.finbert,
        overwrite=False,
    )
    cmd_build_sentiment(build_args)


def cmd_build_sentiment(args: argparse.Namespace) -> None:
    """Procesa un dataset CSV de noticias y rellena el caché de sentiment histórico."""
    from src.features.sentiment_historical import populate_historical_cache, get_cache_coverage
    from src.utils.config import get

    tickers = [t.upper() for t in args.tickers] if args.tickers else [
        get("data", "ticker").upper()]

    # Si no se especifica dataset, intentar leerlo del config
    csv_path = args.dataset
    if not csv_path:
        try:
            csv_path = get("sentiment", "historical_dataset_path")
        except Exception:
            pass
    if not csv_path:
        print("ERROR: especifica la ruta al CSV con --dataset <path>\n"
              "  Ejemplo: python -m src.main build-sentiment --dataset data/news.csv\n"
              "\nDatasets recomendados (Kaggle, gratuitos):\n"
              "  - Massive Stock News: kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-eb-investor-sentiment\n"
              "  - All the News:       kaggle.com/datasets/snapcrack/all-the-news\n"
              "  - Financial News NLP: kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news\n")
        return

    date_col = args.date_col or _sentiment_cfg_main(
        "historical_date_col",   "date") or "date"
    text_col = args.text_col or _sentiment_cfg_main(
        "historical_text_col",   "title") or "title"
    ticker_col = args.ticker_col or _sentiment_cfg_main(
        "historical_ticker_col", None)
    use_finbert = args.finbert

    scorer = "FinBERT" if use_finbert else "VADER"
    print(f"\nProcesando dataset: {csv_path}")
    print(f"Tickers: {', '.join(tickers)}  |  Scorer: {scorer}")
    print(f"Columnas — fecha: '{date_col}'  texto: '{text_col}'"
          + (f"  ticker: '{ticker_col}'" if ticker_col else "") + "\n")

    results = populate_historical_cache(
        csv_path=csv_path,
        tickers=tickers,
        date_col=date_col,
        text_col=text_col,
        ticker_col=ticker_col or None,
        use_finbert=use_finbert,
        overwrite=args.overwrite,
    )

    w = 55
    print(f"\n{'=' * w}")
    print(f"  BUILD-SENTIMENT — resumen")
    print(f"{'=' * w}")
    for ticker, n_days in results.items():
        cov = get_cache_coverage(ticker)
        if n_days > 0:
            print(f"  {ticker:<6}  {n_days:>5} días insertados  "
                  f"({cov['date_min']} → {cov['date_max']})  "
                  f"score medio: {cov['mean_score']:+.3f}")
        else:
            print(f"  {ticker:<6}  0 días — ticker no encontrado en el dataset")
    print(f"{'=' * w}")
    total = sum(results.values())
    print(f"\nTotal: {total} entradas añadidas al caché de sentiment.")
    print("Ahora puedes reentrenar: python -m src.main train\n")


def cmd_paper_trade(args: argparse.Namespace) -> None:
    """
    Genera la señal del día y la ejecuta automáticamente en Alpaca paper trading.

    Flujo:
      1. Genera señal con el ensemble completo (igual que 'signal')
      2. Conecta a Alpaca paper y muestra estado de cuenta + posición
      3. Traduce la señal en una orden de mercado (BUY notional / SELL / SKIP)
      4. Envía notificación Telegram con el resultado de la ejecución

    Credenciales — en orden de preferencia:
      - .env en la raíz del proyecto (ALPACA_API_KEY, ALPACA_SECRET_KEY)
      - Variables de entorno del shell
      - alpaca.api_key / alpaca.secret_key en config/settings.yaml (no recomendado)

    Ejemplos:
      python -m src.main paper-trade --ticker GOOGL
      python -m src.main paper-trade --ticker GOOGL --dry-run
    """
    ticker = _resolve_ticker(args.ticker)
    dry_run = args.dry_run
    _resolve_paths(ticker)

    from src.utils import config as cfg_module
    cfg_module.load_config()["data"]["ticker"] = ticker

    mode_label = "DRY-RUN" if dry_run else "ALPACA PAPER"
    logger.info(
        "=== MODO PAPER-TRADE [%s] | ticker=%s ===", mode_label, ticker)

    w = 57
    print(f"\n{'=' * w}")
    print(f"  PAPER-TRADE  {ticker}  [{mode_label}]")
    print(f"{'=' * w}")

    # 1. Generar señal (también envía Telegram con la señal del día)
    print("  Generando señal del ensemble...")
    from src.agent.signal_generator import generate_signal
    from src.database.signal_store import save_signal

    signal, prob_up, current_price = generate_signal()
    save_signal(
        ticker=ticker,
        current_price=current_price,
        signal=signal,
        reason="paper-trade automático",
        predicted_price=prob_up,
        source="paper_trade",
    )

    signal_icons = {
        "COMPRA_FUERTE": "🟢🟢", "COMPRA": "🟢",
        "ESPERA": "🟡",
        "VENDE": "🔴", "VENDE_FUERTE": "🔴🔴",
    }
    print(f"  Señal:  {signal_icons.get(signal, '')} {signal}")
    print(f"  Prob↑:  {prob_up:.1%}")
    print(f"  Precio: ${current_price:.2f}")
    print(f"{'-' * w}")

    # 2. Conectar a Alpaca
    try:
        from src.execution.alpaca_executor import AlpacaExecutor, CredentialsError
    except ImportError:
        print(
            "\n  ERROR: alpaca-py no está instalado. Ejecuta:\n    pip install alpaca-py\n")
        return

    try:
        executor = AlpacaExecutor(paper=True)
    except CredentialsError as exc:
        print(f"\n  ERROR de credenciales:\n{exc}\n")
        return
    except Exception as exc:
        print(f"\n  ERROR al conectar con Alpaca: {exc}\n")
        return

    # 3. Estado de cuenta y posición actual
    try:
        acc = executor.get_account()
        print(f"  Cuenta:   equity=${acc['equity']:>10,.2f}  "
              f"cash=${acc['cash']:>10,.2f}  ({acc['status']})")
        pos = executor.get_position(ticker)
        if pos:
            print(f"  Posición: {pos['qty']} acc. @ avg ${pos['avg_entry']:.2f}  "
                  f"PnL {pos['unrealized_pl']:+.2f} ({pos['unrealized_plpc']*100:+.1f}%)")
        else:
            print(f"  Posición: sin posición abierta en {ticker}")
        print(f"{'-' * w}")
    except Exception as exc:
        print(f"  AVISO: no se pudo obtener estado de cuenta: {exc}")

    # 4. Colocar orden
    try:
        result = executor.place_order(
            ticker=ticker,
            signal=signal,
            prob_up=prob_up,
            current_price=current_price,
            dry_run=dry_run,
        )
    except Exception as exc:
        print(f"\n  ERROR al colocar orden: {exc}\n")
        return

    # 5. Mostrar resultado
    side_display = {"BUY": "🟢 BUY", "SELL": "🔴 SELL", "SKIP": "🟡 SKIP"}
    print(f"\n  Acción:   {side_display.get(result.side, result.side)}")
    print(f"  Detalle:  {result.message}")
    if result.order_id and result.order_id not in ("", "dry-run", "closed", "skipped"):
        print(f"  Order ID: {result.order_id}  [{result.status}]")
    print(f"{'=' * w}\n")

    # 6. Notificación Telegram del resultado de ejecución (solo si se operó de verdad)
    if result.side in ("BUY", "SELL") and not dry_run:
        from src.notifications.telegram_notifier import send_telegram_message
        icon = "🟢" if result.side == "BUY" else "🔴"
        notional_str = f"${result.notional:,.2f}" if result.notional else "—"
        msg = (
            f"{icon} <b>ORDEN EJECUTADA — {ticker} [PAPER]</b>\n\n"
            f"💰 Precio: <b>${current_price:.2f}</b>\n"
            f"🎯 Señal: <b>{signal}</b>  ({prob_up:.0%})\n"
            f"📋 {result.side}  {notional_str}\n"
            f"🆔 {result.order_id}"
        )
        send_telegram_message(msg)


def _conviction_factor(prob_up: float) -> float:
    """
    Mapea prob_up [0.5, 1.0] → conviction [0.30, 1.0] para sizing de compras.

    prob_up 0.50 → 0.30 (mínimo para evitar órdenes de cents)
    prob_up 0.65 → 0.60
    prob_up 0.75 → 0.80
    prob_up 0.85 → 1.00 (posición completa desde aquí)
    """
    return max(0.30, min(1.0, 0.30 + (prob_up - 0.50) * 2.0))


def _paper_trade_all_execute(
    executor,
    ticker:     str,
    signal:     str,
    prob_up:    float,
    price:      float,
    weight:     float,
    equity:     float,
    hysteresis: float,
    dry_run:    bool,
):
    """
    Decide y ejecuta una orden para un ticker en modo portfolio.

    Lógica Signal Gate + Hysteresis + Conviction Scaling:
      BUY:  señal alcista, posición actual < (target - hysteresis) × equity.
            Tamaño: target_weight × conviction(prob_up) — más convicción = posición más grande.
      SELL: VENDE_FUERTE → siempre; VENDE → sólo si posición > (target + hysteresis) × equity.
            Tamaño fijo (fracción definida por _SELL_FRACTION) — las ventas no se escalan.
      ESPERA: sin operación.
    """
    _BUY_SIGNALS = frozenset({"COMPRA_FUERTE", "COMPRA"})
    _SELL_SIGNALS = frozenset({"VENDE_FUERTE", "VENDE"})

    if signal not in (_BUY_SIGNALS | _SELL_SIGNALS):
        return None  # ESPERA — sin operación

    position = executor.get_position(ticker)
    current_val = position["market_value"] if position else 0.0
    current_alloc = current_val / equity if equity > 0 else 0.0

    if signal in _BUY_SIGNALS:
        if current_alloc >= weight - hysteresis:
            return None
        conviction = _conviction_factor(prob_up)
        sized_weight = weight * conviction
        max_weight = min(weight * 1.15, 0.80)
        return executor.place_order(
            ticker=ticker,
            signal=signal,
            prob_up=prob_up,
            current_price=price,
            position_size_pct=sized_weight,
            max_position_pct=max_weight,
            dry_run=dry_run,
        )

    # SELL — sin conviction scaling, comprometemos la venta completa
    if signal == "VENDE":
        if current_alloc <= weight + hysteresis:
            return None
    return executor.place_order(
        ticker=ticker,
        signal=signal,
        prob_up=prob_up,
        current_price=price,
        position_size_pct=weight,
        max_position_pct=min(weight * 1.15, 0.80),
        dry_run=dry_run,
    )


def cmd_paper_trade_all(args: argparse.Namespace) -> None:
    """
    Paper trading multi-ticker: combina pesos del Portfolio RL con señales individuales.

    Estrategia Signal Gate + Hysteresis (alpaca.hysteresis_pct en settings.yaml):
      - BUY:  señal alcista Y posición actual < target_weight - hysteresis
      - SELL: VENDE_FUERTE siempre; VENDE sólo si posición > target_weight + hysteresis
      - ESPERA: sin operación (mantiene posición)

    Ejecución única por día, sin check intradiario (evita micro-trades).

    Ejemplos:
      python -m src.main paper-trade-all
      python -m src.main paper-trade-all --dry-run
    """
    from datetime import date as _date
    from src.utils import config as cfg_module
    from src.utils.config import get as cfg_get
    from src.agent.signal_generator import generate_signal
    from src.database.signal_store import save_signal
    from src.database.performance_tracker import evaluate_pending_signals
    from src.agent.portfolio_signal_generator import generate_portfolio_weights

    dry_run = args.dry_run
    hysteresis = cfg_get("alpaca", "hysteresis_pct") or 0.05
    tickers = cfg_get("portfolio_rl", "tickers") or [
        "GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"
    ]

    mode_label = "DRY-RUN" if dry_run else "ALPACA PAPER"
    w = 72
    print(f"\n{'='*w}")
    print(f"  PAPER-TRADE-ALL  [{mode_label}]  —  {_date.today()}")
    print(f"{'='*w}")

    # 1. Pesos Portfolio RL
    print("  Generando pesos Portfolio RL...")
    try:
        weights = generate_portfolio_weights(verbose=False)
    except Exception as exc:
        logger.error("Error generando portfolio weights: %s", exc)
        n = len(tickers)
        weights = {t: round(1.0 / n, 4) for t in tickers}
        logger.warning("Usando pesos iguales como fallback")

    # 2. Señales individuales
    print("  Generando señales individuales...")
    signals: dict = {}
    errors: list = []

    for ticker in tickers:
        try:
            _resolve_paths(ticker)
            cfg_module.load_config()["data"]["ticker"] = ticker
            evaluate_pending_signals(ticker)
            signal, prob_up, price = generate_signal(send_telegram=False)
            save_signal(
                ticker=ticker, current_price=price, signal=signal,
                reason="paper-trade-all automático", predicted_price=prob_up,
                source="paper_trade_all",
            )
            signals[ticker] = (signal, prob_up, price)
        except Exception as exc:
            logger.error("paper-trade-all | error señal %s: %s", ticker, exc)
            errors.append(ticker)

    # 3. Conectar Alpaca
    executor = None
    equity = 0.0
    try:
        from src.execution.alpaca_executor import AlpacaExecutor, CredentialsError
        executor = AlpacaExecutor(paper=True)
        acc = executor.get_account()
        equity = acc["equity"]
        print(
            f"  Cuenta: equity=${equity:,.2f}  cash=${acc['cash']:,.2f}  ({acc['status']})")
    except Exception as exc:
        print(f"  Alpaca no disponible: {exc}")
        if not dry_run:
            logger.error(
                "No se puede conectar a Alpaca (usa --dry-run para simular): %s", exc)
            return

    print(
        f"  Hysteresis: {hysteresis:.0%}  —  sólo opera si |actual − target| > {hysteresis:.0%}")
    print(f"{'─'*w}")
    hdr = f"  {'TICKER':<6}  {'TARGET':>6}  {'ACTUAL':>6}  {'SEÑAL':<14}  {'PROB':>5}  {'PRECIO':>8}  ORDEN"
    print(hdr)
    print(f"{'─'*w}")

    # 4. Órdenes
    EMOJI = {
        "COMPRA_FUERTE": "🟢", "COMPRA": "🟩", "ESPERA": "🟡",
        "VENDE": "🟥", "VENDE_FUERTE": "🔴",
    }
    order_results = []

    for ticker in tickers:
        if ticker not in signals:
            print(f"  {ticker:<6}  —  ERROR al generar señal")
            continue

        signal, prob_up, price = signals[ticker]
        weight = weights.get(ticker, 0.0)
        emoji = EMOJI.get(signal, "⬜")

        current_alloc = 0.0
        if executor is not None:
            try:
                pos = executor.get_position(ticker)
                current_alloc = (pos["market_value"] /
                                 equity) if (pos and equity > 0) else 0.0
            except Exception:
                pass

        order_tag = "—"
        result = None
        if executor is not None:
            try:
                result = _paper_trade_all_execute(
                    executor, ticker, signal, prob_up, price,
                    weight, equity, hysteresis, dry_run,
                )
                if result is not None:
                    order_tag = result.side
                    order_results.append(
                        (ticker, signal, prob_up, price, weight, result))
            except Exception as exc:
                logger.error("Error orden %s: %s", ticker, exc)
                order_tag = "ERR"

        print(
            f"  {ticker:<6}  {weight:>5.1%}  {current_alloc:>5.1%}  "
            f"{emoji} {signal:<13}  {prob_up:>4.0%}  ${price:>7.2f}  {order_tag}"
        )

    print(f"{'='*w}\n")

    # 5. Telegram consolidado
    _send_paper_trade_all_telegram(
        signals, weights, order_results, dry_run, tickers, errors, equity,
    )


def _send_paper_trade_all_telegram(
    signals:       dict,
    weights:       dict,
    order_results: list,
    dry_run:       bool,
    tickers:       list,
    errors:        list,
    equity:        float,
) -> None:
    """Envía el resumen consolidado de paper-trade-all a Telegram."""
    try:
        from datetime import date
        from src.notifications.telegram_notifier import send_telegram_message

        EMOJI = {
            "COMPRA_FUERTE": "🟢", "COMPRA": "🟩", "ESPERA": "🟡",
            "VENDE": "🟥", "VENDE_FUERTE": "🔴",
        }
        mode = "DRY-RUN" if dry_run else "PAPER"
        lines = [f"🤖 <b>PAPER-TRADE-ALL [{mode}] — {date.today()}</b>"]
        if equity > 0:
            lines.append(f"💼 Equity: <b>${equity:,.2f}</b>\n")

        # Tabla señales + pesos
        lines.append("<b>Ticker  Target  Señal</b>")
        for ticker in tickers:
            if ticker not in signals:
                lines.append(f"  ❌ <code>{ticker}</code>  error")
                continue
            signal, prob_up, price = signals[ticker]
            weight = weights.get(ticker, 0.0)
            emoji = EMOJI.get(signal, "⬜")
            lines.append(
                f"  {emoji} <code>{ticker:<6}</code> {weight:4.1%}  "
                f"<b>{signal}</b> ({prob_up:.0%})"
            )

        # Resumen órdenes ejecutadas
        executed = [(t, s, r) for t, s, *_,
                    r in order_results if r and r.side in ("BUY", "SELL")]
        if executed:
            lines.append(f"\n<b>Órdenes ejecutadas ({len(executed)}):</b>")
            for ticker, signal, result in executed:
                icon = "🟢" if result.side == "BUY" else "🔴"
                notional_str = f"${result.notional:,.2f}" if result.notional else "—"
                lines.append(f"  {icon} {ticker} {result.side} {notional_str}")
        else:
            lines.append(
                "\n<i>Sin órdenes ejecutadas hoy (hysteresis o ESPERA)</i>")

        if errors:
            lines.append(f"\n⚠️ Error en: {', '.join(errors)}")

        send_telegram_message("\n".join(lines))
    except Exception as exc:
        logger.warning("No se pudo enviar Telegram paper-trade-all: %s", exc)


def _sentiment_cfg_main(key: str, default):
    try:
        return get("sentiment", key)
    except Exception:
        return default


def cmd_performance(args: argparse.Namespace) -> None:
    """Muestra el rendimiento histórico de las señales en producción."""
    ticker = _resolve_ticker(args.ticker)
    logger.info("=== MODO PERFORMANCE | ticker=%s ===", ticker)

    from src.database.performance_tracker import get_performance_report, evaluate_pending_signals

    # Evaluar cualquier señal pendiente antes de mostrar el reporte
    evaluate_pending_signals(ticker)

    report = get_performance_report(ticker)
    overall = report["overall"]

    if not overall["total"]:
        print(f"\nAún no hay señales evaluadas para {ticker}.")
        print("Las señales se evalúan automáticamente pasados los días del horizonte.\n")
        return

    w = 57
    since = (overall["since"] or "")[:10]
    print(f"\n{'=' * w}")
    print(f"  PERFORMANCE  {ticker}  |  desde {since}")
    print(f"{'=' * w}")
    print(f"  Señales evaluadas  : {overall['total']}")
    print(f"  Tasa de acierto    : {overall['hit_rate_pct']:.1f}%  "
          f"({int(overall['correct'])} de {overall['total']})")
    avg = overall['avg_return_pct'] or 0.0
    print(f"  Retorno medio      : {avg:+.2f}%")
    print(
        f"\n  {'Señal':<16}  {'Total':>5}  {'Aciertos':>8}  {'Hit Rate':>8}  {'Ret. medio':>10}")
    print(f"  {'-'*16}  {'-'*5}  {'-'*8}  {'-'*8}  {'-'*10}")
    for row in report["by_signal"]:
        hit = (row["correct"] / row["total"] * 100) if row["total"] else 0.0
        avg_r = row["avg_return_pct"] or 0.0
        print(f"  {row['signal']:<16}  {row['total']:>5}  {int(row['correct']):>8}  "
              f"{hit:>7.1f}%  {avg_r:>+10.2f}%")
    print(f"{'=' * w}\n")


def cmd_tune(args: argparse.Namespace) -> None:
    """Búsqueda bayesiana de hiperparámetros con Optuna."""
    import os
    ticker = _resolve_ticker(args.ticker)
    _resolve_paths(ticker)
    logger.info(
        "=== MODO TUNE | ticker=%s | trials=%d | modo=%s ===",
        ticker, args.trials, args.mode,
    )

    processed_path = get("data", "processed_path")
    if not os.path.exists(processed_path):
        print(
            f"ERROR: CSV procesado no encontrado en '{processed_path}'.\n"
            f"Ejecuta primero: python -m src.main train --ticker {ticker}"
        )
        return

    from src.models.optuna_tuner import run_optuna
    results = run_optuna(
        filepath=processed_path,
        ticker=ticker,
        n_trials=args.trials,
        mode=args.mode,
    )

    w = 57
    print(f"\n{'=' * w}")
    print(f"  OPTUNA — Mejores hiperparámetros  |  ticker={ticker}")
    print(f"{'=' * w}")
    if "lstm" in results:
        print(f"  LSTM  val_accuracy : {results['lstm']['best_value']:.2%}")
        for k, v in results["lstm"]["best_params"].items():
            print(f"    {k:<22} = {v}")
    if "xgboost" in results:
        print(f"  XGBoost accuracy   : {results['xgboost']['best_value']:.2%}")
        for k, v in results["xgboost"]["best_params"].items():
            print(f"    {k:<22} = {v}")
    print(f"{'=' * w}")
    print("\nParámetros guardados en config/settings.yaml — reentrenar con: python -m src.main train\n")


def cmd_schedule(args: argparse.Namespace) -> None:
    """
    Arranca el scheduler para señales diarias automáticas con ejecución Alpaca opcional.

    Modos:
      Sin --ticker (G3 portfolio):  paper-trade-all — 9 tickers, Signal Gate + Hysteresis,
                                    una ejecución diaria (sin check urgente intradiario).
      Con --ticker SYMBOL:          modo single-ticker con check urgente cada 30 min.

    Tareas comunes a ambos modos:
      - Check de reentrenamiento : scheduler.retrain_day/retrain_time (default sábado 08:00)
      - Portfolio G2 EWC update  : scheduler.portfolio_update_day/time (default lunes 07:00)
      - Refresh CSVs + re-init   : cada sábado 09:00 / 10:30
    """
    import schedule
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    portfolio_mode = args.ticker is None
    ticker = None if portfolio_mode else _resolve_ticker(args.ticker)

    run_time = get("scheduler", "run_time")
    check_min = get("scheduler", "check_interval_min") or 30
    cooldown_h = get("scheduler", "urgent_cooldown_hours") or 2
    retrain_day = (get("scheduler", "retrain_day") or "saturday").lower()
    retrain_time = get("scheduler", "retrain_time") or "08:00"
    portfolio_update_day = (
        get("scheduler", "portfolio_update_day") or "monday").lower()
    portfolio_update_time = get(
        "scheduler", "portfolio_update_time") or "07:00"
    portfolio_refresh_time = get(
        "scheduler", "portfolio_refresh_time") or "09:00"
    portfolio_reinit_time = get(
        "scheduler", "portfolio_reinit_ewc_time") or "10:30"

    run_times = [run_time] if isinstance(run_time, str) else list(run_time)

    # G3: checks intradiarios del portfolio — por defecto 3 veces/día (~3h entre checks)
    _pt = get("scheduler", "portfolio_run_times")
    portfolio_run_times = (list(_pt) if isinstance(_pt, list) else [
                           _pt]) if _pt else ["15:45", "18:30", "21:30"]

    executor = None  # sólo usado en modo single-ticker

    if portfolio_mode:
        logger.info("=== MODO SCHEDULE PORTFOLIO (G3) | horas=%s ===",
                    portfolio_run_times)
        print(
            f"Scheduler activo — modo PORTFOLIO (9 tickers) a las: {', '.join(portfolio_run_times)}")
        print(f"Estrategia: Signal Gate + Hysteresis + Conviction Scaling")
    else:
        # Inicializar executor Alpaca para modo single-ticker
        try:
            from src.execution.alpaca_executor import AlpacaExecutor, CredentialsError
            executor = AlpacaExecutor(paper=True)
            print("Ejecución automática: Alpaca PAPER activada")
            logger.info(
                "AlpacaExecutor iniciado — órdenes automáticas activas")
        except Exception as _exc:
            print(
                f"Ejecución automática: desactivada (modo solo-señales) — {_exc}")
            logger.info("Alpaca no disponible: %s", _exc)

        logger.info(
            "=== MODO SCHEDULE SINGLE | ticker=%s | horas=%s ===", ticker, run_times)
        print(
            f"Scheduler activo — señal de {ticker} a las: {', '.join(run_times)}")
        print(
            f"Monitoreo urgente : cada {check_min} min en horario de mercado (9:30–16:00 ET)")

    print(
        f"Portfolio G2 update: cada {portfolio_update_day} a las {portfolio_update_time}")
    print(f"Refresh CSVs      : cada sábado a las {portfolio_refresh_time}")
    print(f"Re-init EWC       : cada sábado a las {portfolio_reinit_time}")
    print(f"Reentrenamiento   : cada {retrain_day} a las {retrain_time}")
    print("Pulsa Ctrl+C para detener.\n")

    # ── Jobs modo portfolio (G3) ──────────────────────────────────────────────

    def _job_all(full_report: bool = False):
        """
        Ejecuta paper-trade-all: pesos RL + señales + órdenes + Telegram.

        full_report=True  → siempre envía el resumen completo (último check del día).
        full_report=False → Telegram solo si hay órdenes ejecutadas (checks intradiarios).
        """
        run_label = "cierre" if full_report else "intradiario"
        logger.info("Scheduler G3 [%s]: ejecutando paper-trade-all", run_label)
        try:
            from src.utils import config as cfg_module
            from src.utils.config import get as cfg_get
            from src.agent.signal_generator import generate_signal
            from src.database.signal_store import save_signal
            from src.database.performance_tracker import evaluate_pending_signals
            from src.agent.portfolio_signal_generator import generate_portfolio_weights
            from src.execution.alpaca_executor import AlpacaExecutor, CredentialsError

            hysteresis = cfg_get("alpaca", "hysteresis_pct") or 0.05
            _tickers = cfg_get("portfolio_rl", "tickers") or [
                "GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"
            ]

            weights = generate_portfolio_weights(verbose=False)

            signals: dict = {}
            errors: list = []
            for t in _tickers:
                try:
                    _resolve_paths(t)
                    cfg_module.load_config()["data"]["ticker"] = t
                    evaluate_pending_signals(t)
                    sig, prob, price = generate_signal(send_telegram=False)
                    save_signal(
                        ticker=t, current_price=price, signal=sig,
                        reason=f"scheduler G3 {run_label}", predicted_price=prob,
                        source="schedule_all",
                    )
                    signals[t] = (sig, prob, price)
                except Exception as exc:
                    logger.error("Scheduler G3 | error señal %s: %s", t, exc)
                    errors.append(t)

            _executor = None
            equity = 0.0
            try:
                _executor = AlpacaExecutor(paper=True)
                acc = _executor.get_account()
                equity = acc["equity"]
            except Exception as exc:
                logger.warning(
                    "Scheduler G3: Alpaca no disponible — sólo señales: %s", exc)

            order_results = []
            for t in _tickers:
                if t not in signals or _executor is None:
                    continue
                sig, prob, price = signals[t]
                weight = weights.get(t, 0.0)
                try:
                    result = _paper_trade_all_execute(
                        _executor, t, sig, prob, price,
                        weight, equity, hysteresis, dry_run=False,
                    )
                    if result is not None:
                        order_results.append(
                            (t, sig, prob, price, weight, result))
                except Exception as exc:
                    logger.error("Scheduler G3 | error orden %s: %s", t, exc)

            executed = [
                r for *_, r in order_results if r and r.side in ("BUY", "SELL")]
            if full_report or executed or errors:
                _send_paper_trade_all_telegram(
                    signals, weights, order_results, False, _tickers, errors, equity,
                )
            else:
                logger.info(
                    "Scheduler G3 [%s]: sin órdenes ejecutadas — Telegram omitido",
                    run_label,
                )
        except Exception as exc:
            logger.error("Error en scheduler G3 _job_all: %s", exc)

    # ── Jobs modo single-ticker ───────────────────────────────────────────────

    _urgent: dict = {"last_signal": None, "last_ts": None}

    def _is_market_hours() -> bool:
        now_et = datetime.now(ZoneInfo("America/New_York"))
        if now_et.weekday() >= 5:
            return False
        open_ = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
        close_ = now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
        return open_ <= now_et <= close_

    def _execute(signal: str, prob_up: float, current_price: float) -> None:
        if executor is None:
            return
        try:
            result = executor.place_order(
                ticker, signal, prob_up, current_price)
            if result.side not in ("BUY", "SELL"):
                return
            logger.info("Orden Alpaca: %s", result.message)
            from src.notifications.telegram_notifier import send_telegram_message
            icon = "🟢" if result.side == "BUY" else "🔴"
            notional_str = f"${result.notional:,.2f}" if result.notional else "—"
            send_telegram_message(
                f"{icon} <b>ORDEN EJECUTADA — {ticker} [PAPER]</b>\n\n"
                f"💰 Precio: <b>${current_price:.2f}</b>\n"
                f"🎯 Señal: <b>{signal}</b>  ({prob_up:.0%})\n"
                f"📋 {result.side}  {notional_str}\n"
                f"🆔 {result.order_id}"
            )
        except Exception as exc:
            logger.error("Error al ejecutar orden Alpaca: %s", exc)

    def _job():
        logger.info("Scheduler: ejecutando señal para %s", ticker)
        try:
            from src.utils import config as cfg_module
            cfg_module.load_config()["data"]["ticker"] = ticker

            from src.database.performance_tracker import evaluate_pending_signals
            from src.agent.signal_generator import generate_signal
            from src.database.signal_store import save_signal

            evaluate_pending_signals(ticker)
            signal, prob_up, current_price = generate_signal()
            save_signal(
                ticker=ticker, current_price=current_price, signal=signal,
                reason="scheduler automático", predicted_price=prob_up, source="schedule",
            )
            _execute(signal, prob_up, current_price)
        except Exception as exc:
            logger.error("Error durante la ejecución programada: %s", exc)

    def _urgent_check():
        if not _is_market_hours():
            return
        logger.info("Scheduler: check urgente para %s", ticker)

        from src.utils import config as cfg_module
        cfg_module.load_config()["data"]["ticker"] = ticker

        try:
            from src.agent.signal_generator import check_urgent_threshold
            triggered, prob_up, signal, current_price = check_urgent_threshold()
        except Exception as exc:
            logger.error("Error en check urgente: %s", exc)
            return

        if not triggered:
            return

        now = datetime.now()
        cooldown_ok = (_urgent["last_ts"] is None or
                       (now - _urgent["last_ts"]).total_seconds() / 3600 >= cooldown_h)
        signal_changed = signal != _urgent["last_signal"]

        if signal_changed or cooldown_ok:
            _urgent["last_signal"] = signal
            _urgent["last_ts"] = now
            logger.info("Alerta urgente: %s prob_up=%.1f%%",
                        signal, prob_up * 100)
            _execute(signal, prob_up, current_price)

    def _portfolio_update_job():
        logger.info("Scheduler: portfolio-update G2 (EWC continual learning)")
        try:
            from src.rl.portfolio_continual import daily_update
            result = daily_update(verbose=False)
            logger.info(
                "Portfolio G2 actualizado | reward=%.5f | checkpoint=%s",
                result["episode_reward"], result["saved_path"],
            )
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(
                f"🔄 <b>Portfolio G2 actualizado</b>\n\n"
                f"📅 Fecha: {result['date']}\n"
                f"📊 Recompensa reciente: {result['episode_reward']:+.5f}\n"
                f"🧠 EWC loss: {result['losses']['ewc']:.4f}\n"
                f"💾 {result['saved_path'].split('/')[-1]}"
            )
        except Exception as exc:
            logger.error("Error en portfolio-update G2: %s", exc)

    def _portfolio_data_refresh_job():
        """Descarga y recalcula features de los 9 tickers del portfolio sin reentrenar modelos."""
        from src.rl.portfolio_trainer import _get_portfolio_config
        tickers = _get_portfolio_config()["tickers"]
        logger.info(
            "Scheduler: refresh CSVs portfolio (%d tickers)", len(tickers))
        failed = []
        for t in tickers:
            try:
                _download_and_process(t)
                logger.info("Refresh OK: %s", t)
            except Exception as exc:
                logger.error("Refresh FAIL %s: %s", t, exc)
                failed.append(t)
        msg_lines = [f"📥 <b>Refresh CSVs portfolio</b>\n"]
        msg_lines += [f"  ✅ {t}" for t in tickers if t not in failed]
        msg_lines += [f"  ❌ {t}" for t in failed]
        if failed:
            msg_lines.append(
                f"\n⚠️ {len(failed)} ticker(s) fallaron — revisar logs")
        try:
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message("\n".join(msg_lines))
        except Exception:
            pass

    def _portfolio_reinit_ewc_job():
        """Recomputa la Fisher Information Matrix con los CSVs recién actualizados."""
        logger.info("Scheduler: re-init EWC Fisher (portfolio G2)")
        try:
            from src.rl.portfolio_continual import init_ewc
            init_ewc()
            logger.info("EWC re-inicializado correctamente")
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(
                "🧠 <b>EWC Fisher re-computada</b>\n\n"
                "Los anclas EWC están sincronizadas con los modelos actuales.\n"
                "El portfolio-update del lunes usará la Fisher actualizada."
            )
        except Exception as exc:
            logger.error("Error en re-init EWC: %s", exc)

    _QUARTERLY_LOCK = "data/.retrain_in_progress"
    _QUARTERLY_DATE = "data/.last_quarterly_retrain"

    def _saturday_maintenance_job():
        """
        Mantenimiento semanal completo — orden secuencial garantizado:
          1. Hit rate check → retrain modelos individuales si degradan
          2. Refresh CSVs de los 9 tickers (siempre, con datos más recientes)
          3. Re-init Fisher EWC (siempre, tras refresh + posibles retrains)

        Si el reentrenamiento trimestral está en curso (lock file presente),
        este job se omite — correrá el sábado siguiente sin problema.
        """
        import os
        from src.database.performance_tracker import check_and_retrain
        from src.utils.config import get as cfg_get

        if os.path.exists(_QUARTERLY_LOCK):
            logger.info(
                "Mantenimiento semanal omitido: reentrenamiento trimestral en curso — "
                "se ejecutará el próximo sábado"
            )
            try:
                from src.notifications.telegram_notifier import send_telegram_message
                send_telegram_message(
                    "⏳ <b>Mantenimiento semanal omitido</b>\n"
                    "Reentrenamiento trimestral en curso — se retomará el próximo sábado."
                )
            except Exception:
                pass
            return

        logger.info("Scheduler: iniciando mantenimiento semanal")
        try:
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(
                "🔧 <b>Mantenimiento semanal iniciado</b>\n\nOrden: retrain → CSV refresh → EWC reinit")
        except Exception:
            pass

        # ── Paso 1: hit rate check + retrain individual ───────────────────────
        retrained, skipped = [], []
        if portfolio_mode:
            _tickers = cfg_get("portfolio_rl", "tickers") or [
                "GOOGL", "AAPL", "MSFT", "AMZN", "AVGO", "NVDA", "JPM", "LLY", "XOM"
            ]
            logger.info(
                "Mantenimiento: comprobando hit rate para %d tickers", len(_tickers))
            for t in _tickers:
                try:
                    result = check_and_retrain(ticker=t, recent_n=30)
                    if result["triggered"] and "completado" in result["message"].lower():
                        retrained.append(t)
                    elif result["triggered"]:
                        skipped.append(t)  # disparado pero falló
                except Exception as exc:
                    logger.error(
                        "Mantenimiento: error check_and_retrain %s: %s", t, exc)
        else:
            try:
                result = check_and_retrain(
                    ticker=ticker,
                    recent_n=30,
                    extra_tickers=getattr(args, "extra_tickers", None) or [],
                )
                if result["triggered"] and "completado" in result["message"].lower():
                    retrained.append(ticker)
            except Exception as exc:
                logger.error(
                    "Mantenimiento: error check_and_retrain %s: %s", ticker, exc)

        if retrained:
            logger.info("Mantenimiento paso 1: reentrenados %s",
                        ", ".join(retrained))
        else:
            logger.info(
                "Mantenimiento paso 1: todos los modelos OK — sin reentrenamiento")

        # ── Paso 2: refresh CSVs (siempre) ───────────────────────────────────
        logger.info("Mantenimiento paso 2: refresh CSVs")
        _portfolio_data_refresh_job()

        # ── Paso 3: re-init EWC (siempre, con datos frescos + modelos actualizados)
        logger.info("Mantenimiento paso 3: re-init Fisher EWC")
        _portfolio_reinit_ewc_job()

        # ── Resumen final ─────────────────────────────────────────────────────
        logger.info("Scheduler: mantenimiento semanal completado")
        try:
            from src.notifications.telegram_notifier import send_telegram_message
            lines = ["✅ <b>Mantenimiento semanal completado</b>\n"]
            if retrained:
                lines.append(f"🔄 Reentrenados: {', '.join(retrained)}")
            else:
                lines.append(
                    "✓ Todos los modelos dentro del umbral de hit rate")
            if skipped:
                lines.append(
                    f"⚠️ Reentrenamiento fallido: {', '.join(skipped)}")
            lines.append("📥 CSVs actualizados")
            lines.append("🧠 Fisher EWC sincronizada")
            send_telegram_message("\n".join(lines))
        except Exception:
            pass

    if portfolio_mode:
        for i, hora in enumerate(portfolio_run_times):
            is_last = (i == len(portfolio_run_times) - 1)
            schedule.every().day.at(hora).do(_job_all, full_report=is_last)
            tag = "resumen completo" if is_last else "intradiario"
            logger.info("Programado: paper-trade-all [%s] a las %s", tag, hora)
    else:
        for hora in run_times:
            schedule.every().day.at(hora).do(_job)
            logger.info("Programado: %s a las %s", ticker, hora)
        schedule.every(check_min).minutes.do(_urgent_check)
        logger.info(
            "Check urgente programado cada %d min durante horario de mercado", check_min)

    quarterly_retrain_time = get(
        "scheduler", "quarterly_retrain_time") or "23:00"

    def _quarterly_retrain_job():
        """
        Reentrenamiento trimestral completo vía retrain_all.sh.

        Se ejecuta cada viernes a las 23:00 Madrid, pero solo opera si han
        pasado ≥85 días desde el último run (≈ cada trimestre).
        Crea un lock file durante la ejecución para que _saturday_maintenance_job
        se salte ese sábado y evitar solapamientos.
        """
        import os
        import subprocess
        from datetime import date

        # ── Comprobar si toca trimestre ───────────────────────────────────────
        try:
            if os.path.exists(_QUARTERLY_DATE):
                last = date.fromisoformat(open(_QUARTERLY_DATE).read().strip())
                days_since = (date.today() - last).days
                if days_since < 85:
                    logger.info(
                        "Reentrenamiento trimestral: faltan %d días para el próximo "
                        "(mínimo 85 — próximo aprox. %s)",
                        85 - days_since,
                        date.fromordinal(last.toordinal() + 90).isoformat(),
                    )
                    return
        except Exception as exc:
            logger.warning(
                "No se pudo leer fecha de último trimestral: %s — ejecutando igualmente", exc)

        logger.info("Scheduler: iniciando reentrenamiento trimestral completo")
        os.makedirs("data", exist_ok=True)

        # ── Lock ─────────────────────────────────────────────────────────────
        try:
            with open(_QUARTERLY_LOCK, "w") as f:
                f.write(str(date.today()))
        except Exception as exc:
            logger.error("No se pudo crear lock file: %s", exc)

        try:
            from src.notifications.telegram_notifier import send_telegram_message
            send_telegram_message(
                "🔁 <b>Reentrenamiento trimestral iniciado</b>\n\n"
                "Pasos: Transformer+XGB → RL individual → meta+RL → Portfolio RL → EWC\n"
                "Tiempo estimado: 14–18 horas\n"
                "⏳ El mantenimiento del sábado se omitirá este ciclo."
            )
        except Exception:
            pass

        # ── Ejecutar retrain_all.sh ───────────────────────────────────────────
        try:
            result = subprocess.run(["bash", "retrain_all.sh"])
            if result.returncode == 0:
                with open(_QUARTERLY_DATE, "w") as f:
                    f.write(str(date.today()))
                logger.info(
                    "Reentrenamiento trimestral completado correctamente")
                try:
                    from src.notifications.telegram_notifier import send_telegram_message
                    send_telegram_message(
                        "✅ <b>Reentrenamiento trimestral completado</b>\n\n"
                        "Todos los modelos actualizados:\n"
                        "  • Transformer + XGBoost + meta-learner (9 tickers)\n"
                        "  • RL individual (9 tickers)\n"
                        "  • Portfolio RL (G1)\n"
                        "  • Fisher EWC (G2)\n"
                        "El scheduler retoma operación normal."
                    )
                except Exception:
                    pass
            else:
                logger.error(
                    "retrain_all.sh terminó con código %d", result.returncode)
                try:
                    from src.notifications.telegram_notifier import send_telegram_message
                    send_telegram_message(
                        f"❌ <b>Error en reentrenamiento trimestral</b>\n"
                        f"Código de salida: {result.returncode}\n"
                        "Revisa los logs. La fecha del último trimestral NO se ha actualizado."
                    )
                except Exception:
                    pass
        except Exception as exc:
            logger.error("Error ejecutando retrain_all.sh: %s", exc)
            try:
                from src.notifications.telegram_notifier import send_telegram_message
                send_telegram_message(
                    f"❌ <b>Error crítico en reentrenamiento trimestral</b>\n{exc}")
            except Exception:
                pass
        finally:
            try:
                os.remove(_QUARTERLY_LOCK)
            except Exception:
                pass

    getattr(schedule.every(), retrain_day).at(
        retrain_time).do(_saturday_maintenance_job)
    logger.info(
        "Mantenimiento semanal programado: cada %s a las %s (retrain → CSV refresh → EWC reinit)",
        retrain_day, retrain_time,
    )

    schedule.every().friday.at(quarterly_retrain_time).do(_quarterly_retrain_job)
    logger.info(
        "Reentrenamiento trimestral programado: cada viernes a las %s (activo cada ~90 días)",
        quarterly_retrain_time,
    )

    getattr(schedule.every(), portfolio_update_day).at(
        portfolio_update_time).do(_portfolio_update_job)
    logger.info("Portfolio G2 update programado: cada %s a las %s",
                portfolio_update_day, portfolio_update_time)

    while True:
        schedule.run_pending()
        time.sleep(30)


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de la CLI con todos los subcomandos disponibles."""
    parser = argparse.ArgumentParser(
        prog="investor-agent",
        description="InvestorSpecialistAgent — señales de inversión basadas en LSTM + indicadores técnicos",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser(
        "train", help="Descarga datos y entrena el modelo LSTM")
    p_train.add_argument("--ticker", default=None,
                         help="Símbolo del activo (ej. GOOGL)")
    p_train.add_argument(
        "--extra-tickers", nargs="+", default=None, dest="extra_tickers",
        metavar="TICKER",
        help="Tickers adicionales para entrenamiento multi-activo (ej. AAPL MSFT NVDA)",
    )

    # signal
    p_signal = sub.add_parser("signal", help="Genera la señal del día")
    p_signal.add_argument("--ticker", default=None,
                          help="Símbolo del activo (ej. AAPL)")

    # signal-all
    sub.add_parser(
        "signal-all", help="Genera señales para los 9 tickers y envía un único Telegram")

    # backtest
    p_bt = sub.add_parser("backtest", help="Ejecuta el backtest histórico")
    p_bt.add_argument("--ticker", default=None, help="Símbolo del activo")
    p_bt.add_argument("--start", default=None, help="Fecha inicio YYYY-MM-DD")
    p_bt.add_argument("--end",   default=None, help="Fecha fin YYYY-MM-DD")
    p_bt.add_argument("--no-db", action="store_true",
                      help="No guardar en base de datos")

    # history
    p_hist = sub.add_parser("history", help="Muestra el historial de señales")
    p_hist.add_argument("--ticker", default=None, help="Filtrar por ticker")
    p_hist.add_argument("--limit",  type=int, default=20,
                        help="Número de registros")

    # schedule
    p_sched = sub.add_parser(
        "schedule", help="Ejecuta la señal diariamente de forma automática")
    p_sched.add_argument("--ticker", default=None, help="Símbolo del activo")

    # walkforward
    p_wf = sub.add_parser(
        "walkforward", help="Walk-forward validation del modelo LSTM")
    p_wf.add_argument("--ticker",    default=None,
                      help="Símbolo del activo")
    p_wf.add_argument("--step",      default="quarterly",
                      help="Paso: monthly (21d), quarterly (63d), weekly (5d) o número de días")
    p_wf.add_argument("--min-train", default=500, type=int, dest="min_train",
                      help="Mínimo de barras de entrenamiento inicial (default: 500)")

    # shap
    p_shap = sub.add_parser(
        "shap", help="Análisis SHAP de importancia de features (XGBoost)")
    p_shap.add_argument("--ticker", default=None,  help="Símbolo del activo")
    p_shap.add_argument("--top",    default=20, type=int,
                        help="Número de features a mostrar (default: 20)")

    # performance
    p_perf = sub.add_parser(
        "performance", help="Muestra el rendimiento histórico de las señales")
    p_perf.add_argument("--ticker", default=None, help="Símbolo del activo")

    # tune
    p_tune = sub.add_parser(
        "tune", help="Búsqueda bayesiana de hiperparámetros con Optuna")
    p_tune.add_argument("--ticker",  default=None, help="Símbolo del activo")
    p_tune.add_argument("--trials",  default=30, type=int,
                        help="Número de trials por modelo (default: 30)")
    p_tune.add_argument("--mode",    default="both", choices=["lstm", "xgboost", "both"],
                        help="Qué optimizar: lstm, xgboost o both (default: both)")

    # download-sentiment-data
    p_dl = sub.add_parser(
        "download-sentiment-data",
        help="Descarga noticias históricas (HuggingFace + Kaggle opcional) y puebla el caché",
    )
    p_dl.add_argument("--tickers", nargs="+", default=None, metavar="TICKER",
                      help="Tickers a procesar (default: ticker del config)")
    p_dl.add_argument("--output-dir", default="data", dest="output_dir",
                      help="Directorio de salida para los CSV (default: data/)")
    p_dl.add_argument("--skip-hf",     action="store_true", dest="skip_hf",
                      help="No descargar desde HuggingFace")
    p_dl.add_argument("--skip-kaggle", action="store_true", dest="skip_kaggle",
                      help="No descargar desde Kaggle aunque esté configurado")
    p_dl.add_argument("--no-build",    action="store_true", dest="no_build",
                      help="Solo descargar, no ejecutar build-sentiment")
    p_dl.add_argument("--finbert", action="store_true",
                      help="Usar FinBERT en vez de VADER para puntuar")

    # build-sentiment
    p_bs = sub.add_parser(
        "build-sentiment",
        help="Procesa un CSV de noticias históricas y rellena el caché de sentiment",
    )
    p_bs.add_argument(
        "--dataset", default=None,
        help="Ruta al CSV de noticias (ej. data/news.csv). "
             "Si no se especifica, se usa sentiment.historical_dataset_path del config.",
    )
    p_bs.add_argument("--tickers", nargs="+", default=None, metavar="TICKER",
                      help="Tickers a procesar (default: ticker del config)")
    p_bs.add_argument("--date-col",   default=None, dest="date_col",
                      help="Nombre de la columna de fecha (default: 'date')")
    p_bs.add_argument("--text-col",   default=None, dest="text_col",
                      help="Nombre de la columna de texto/titular (default: 'title')")
    p_bs.add_argument("--ticker-col", default=None, dest="ticker_col",
                      help="Nombre de la columna de ticker si existe (opcional)")
    p_bs.add_argument("--finbert", action="store_true",
                      help="Usar FinBERT en vez de VADER (más lento, más preciso)")
    p_bs.add_argument("--overwrite", action="store_true",
                      help="Sobreescribir entradas existentes en el caché")

    # paper-trade
    p_pt = sub.add_parser(
        "paper-trade",
        help="Genera señal y la ejecuta en Alpaca paper trading (requiere ALPACA_API_KEY en .env)",
    )
    p_pt.add_argument("--ticker",   default=None,
                      help="Símbolo del activo (ej. GOOGL)")
    p_pt.add_argument("--dry-run",  action="store_true", dest="dry_run",
                      help="Simula la orden sin enviarla a Alpaca")

    # paper-trade-all  (G3)
    p_pta = sub.add_parser(
        "paper-trade-all",
        help="G3 — Paper trading multi-ticker con Signal Gate + Hysteresis (9 tickers del portfolio)",
    )
    p_pta.add_argument("--dry-run", action="store_true", dest="dry_run",
                       help="Simula las órdenes sin enviarlas a Alpaca")

    # train-rl
    p_rl = sub.add_parser(
        "train-rl",
        help="Fase F — entrena el agente PPO (Deep RL) para trading de posición",
    )
    p_rl.add_argument("--ticker",   default=None,
                      help="Símbolo del activo (ej. GOOGL)")
    p_rl.add_argument("--epochs",   default=None,  type=int,
                      help="Épocas de entrenamiento (default: rl.n_epochs del config)")
    p_rl.add_argument("--no-eval",  action="store_true", dest="no_eval",
                      help="Omitir evaluación en test set tras entrenamiento")
    p_rl.add_argument("--quiet",    action="store_true",
                      help="Suprimir progreso por pantalla")

    # train-portfolio-rl  (G1)
    p_prl = sub.add_parser(
        "train-portfolio-rl",
        help="Fase G1 — entrena el agente PPO de portfolio multi-activo (9 tickers)",
    )
    p_prl.add_argument("--epochs",  default=None, type=int,
                       help="Épocas (default: portfolio_rl.n_epochs del config)")
    p_prl.add_argument("--no-eval", action="store_true", dest="no_eval",
                       help="Omitir evaluación en test set")
    p_prl.add_argument("--quiet",   action="store_true",
                       help="Suprimir progreso por pantalla")

    # portfolio-signal  (G1)
    sub.add_parser(
        "portfolio-signal",
        help="Genera los pesos de cartera del día con el agente Portfolio RL (G1)",
    )

    # portfolio-backtest  (G1)
    sub.add_parser(
        "portfolio-backtest",
        help="Evalúa el agente Portfolio RL en el periodo test (2022+)",
    )

    # portfolio-simulate  (G1/G2)
    p_psim = sub.add_parser(
        "portfolio-simulate",
        help="Simulación del portfolio G1 con capital real, comisiones y log de rebalanceos",
    )
    p_psim.add_argument("--start",      default=None,
                        help="Fecha inicio YYYY-MM-DD (default: backtesting.start_date)")
    p_psim.add_argument("--end",        default=None,
                        help="Fecha fin YYYY-MM-DD (default: hoy)")
    p_psim.add_argument("--capital",    default=2000.0, type=float,
                        help="Capital inicial en USD (default: 2000)")
    p_psim.add_argument("--commission", default=0.25,    type=float,
                        help="Comisión por rotación en %% (default: 0.25)")

    # portfolio-init-ewc  (G2)
    p_ewc = sub.add_parser(
        "portfolio-init-ewc",
        help="G2 — Computa la Fisher Information Matrix para EWC (ejecutar una vez tras G1)",
    )
    p_ewc.add_argument(
        "--fisher-samples", default=None, type=int, dest="fisher_samples",
        help="Número de muestras para estimar la FIM (default: continual_learning.fisher_samples del config)",
    )

    # portfolio-update  (G2)
    sub.add_parser(
        "portfolio-update",
        help="G2 — Actualiza el agente portfolio con datos recientes usando EWC (uso diario)",
    )

    # simulate
    p_sim = sub.add_parser(
        "simulate",
        help="Paper trading con el ensemble real — simula portfolio con capital inicial",
    )
    p_sim.add_argument("--ticker",     default=None,
                       help="Símbolo del activo")
    p_sim.add_argument("--start",      default=None,
                       help="Fecha inicio YYYY-MM-DD")
    p_sim.add_argument("--end",        default=None,
                       help="Fecha fin YYYY-MM-DD")
    p_sim.add_argument("--capital",    default=2000.0, type=float,
                       help="Capital inicial en USD (default: 2000)")
    p_sim.add_argument("--commission", default=0.25,   type=float,
                       help="Comisión por operación en %% (default: 0.25)")

    return parser


def main() -> None:
    """Punto de entrada de la CLI — parsea argumentos y despacha al subcomando correspondiente."""
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train":                   cmd_train,
        "train-rl":                cmd_train_rl,
        "train-portfolio-rl":      cmd_train_portfolio_rl,
        "signal":                  cmd_signal,
        "signal-all":              cmd_signal_all,
        "portfolio-signal":        cmd_portfolio_signal,
        "portfolio-backtest":      cmd_portfolio_backtest,
        "portfolio-simulate":      cmd_portfolio_simulate,
        "portfolio-init-ewc":      cmd_portfolio_init_ewc,
        "portfolio-update":        cmd_portfolio_update,
        "paper-trade":             cmd_paper_trade,
        "paper-trade-all":         cmd_paper_trade_all,
        "backtest":                cmd_backtest,
        "history":                 cmd_history,
        "schedule":                cmd_schedule,
        "walkforward":             cmd_walkforward,
        "shap":                    cmd_shap,
        "performance":             cmd_performance,
        "tune":                    cmd_tune,
        "simulate":                cmd_simulate,
        "build-sentiment":         cmd_build_sentiment,
        "download-sentiment-data": cmd_download_sentiment_data,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
