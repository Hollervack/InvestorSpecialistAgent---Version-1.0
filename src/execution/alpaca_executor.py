"""
Alpaca executor — traduce señales del ensemble en órdenes de mercado.

Credenciales (en orden de precedencia):
  1. Variables de entorno: ALPACA_API_KEY, ALPACA_SECRET_KEY
  2. .env en la raíz del proyecto
  3. alpaca.api_key / alpaca.secret_key en config/settings.yaml (no recomendado)

Instalación:
  pip install alpaca-py
"""
import os
from dataclasses import dataclass
from datetime import date as _date
from typing import Optional

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

_BUY_SIGNALS  = frozenset({"COMPRA_FUERTE", "COMPRA"})
_SELL_SIGNALS = frozenset({"VENDE_FUERTE", "VENDE"})

# Multiplicador sobre position_size_pct según convicción
# Fracción de la posición abierta que se cierra según nivel de señal
_SELL_FRACTION = {
    "VENDE_FUERTE": 1.0,   # cierra todo
    "VENDE":        0.5,   # cierra la mitad
}

# Multiplicador sobre position_size_pct para señales de compra
_BUY_CONVICTION = {
    "COMPRA_FUERTE": 1.5,
    "COMPRA":        1.0,
}


@dataclass
class OrderResult:
    """Resultado de una orden enviada (o simulada) a Alpaca."""
    symbol:   str
    side:     str     # "BUY" | "SELL" | "SKIP"
    qty:      float
    notional: float
    order_id: str
    status:   str
    dry_run:  bool
    message:  str


class CredentialsError(ValueError):
    """Se lanza cuando faltan las credenciales de Alpaca en env/config."""
    pass


class AlpacaExecutor:
    """
    Cliente de ejecución Alpaca (paper o live).

    Límite diario de venta: la suma de todas las ventas ejecutadas en un día
    natural no puede superar max_daily_sell_pct (default 50%) de la posición.
    Esto aplica tanto a la señal de las 15:00 como a los checks urgentes.
    El presupuesto se reinicia automáticamente cada día.
    """

    def __init__(
        self,
        api_key:    str  = None,
        secret_key: str  = None,
        paper:      bool = True,
    ):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        api_key    = api_key    or os.environ.get("ALPACA_API_KEY")    or (get("alpaca", "api_key")    or "")
        secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY") or (get("alpaca", "secret_key") or "")

        if not api_key or not secret_key:
            raise CredentialsError(
                "Credenciales de Alpaca no encontradas.\n"
                "Añádelas a un fichero .env en la raíz del proyecto:\n"
                "  ALPACA_API_KEY=PKxxxxxxxxxxxxxxxx\n"
                "  ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n"
                "O expórtalas como variables de entorno antes de ejecutar el comando."
            )

        try:
            from alpaca.trading.client import TradingClient
        except ImportError:
            raise ImportError(
                "alpaca-py no está instalado. Ejecuta:\n  pip install alpaca-py"
            )

        self._client = TradingClient(api_key, secret_key, paper=paper)
        self.paper   = paper

        # Presupuesto diario de venta — se reinicia cada día natural
        self._daily_sold_frac:  float        = 0.0
        self._daily_reset_date: _date | None = None

        logger.info("AlpacaExecutor listo [%s]", "PAPER" if paper else "LIVE")

    # ── Account ────────────────────────────────────────────────────────────────

    def get_account(self) -> dict:
        """Devuelve equity, cash, buying_power y status de la cuenta Alpaca."""
        acc = self._client.get_account()
        return {
            "equity":       float(acc.equity),
            "cash":         float(acc.cash),
            "buying_power": float(acc.buying_power),
            "status":       str(acc.status),
        }

    # ── Positions ──────────────────────────────────────────────────────────────

    def get_position(self, ticker: str) -> Optional[dict]:
        """Devuelve la posición abierta para el ticker o None si no existe."""
        try:
            pos = self._client.get_open_position(ticker.upper())
            return {
                "qty":             float(pos.qty),
                "market_value":    float(pos.market_value),
                "avg_entry":       float(pos.avg_entry_price),
                "unrealized_pl":   float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc),
            }
        except Exception:
            return None

    # ── Orders ────────────────────────────────────────────────────────────────

    def place_order(
        self,
        ticker:            str,
        signal:            str,
        prob_up:           float,
        current_price:     float,
        position_size_pct: float = None,
        max_position_pct:  float = None,
        dry_run:           bool  = False,
    ) -> OrderResult:
        """
        Traduce una señal en una orden de mercado.

        BUY:   COMPRA / COMPRA_FUERTE → compra fracción del equity disponible
        SELL:  VENDE  / VENDE_FUERTE  → cierra la posición abierta si existe
        ESPERA: devuelve OrderResult con side=SKIP sin operar
        """
        if signal not in (_BUY_SIGNALS | _SELL_SIGNALS):
            return OrderResult(ticker, "SKIP", 0, 0, "", "skipped", dry_run,
                               f"Señal {signal} — no se opera")

        position_size_pct = position_size_pct or (get("alpaca", "position_size_pct") or 0.20)
        max_position_pct  = max_position_pct  or (get("alpaca", "max_position_pct")  or 0.50)

        acc      = self.get_account()
        position = self.get_position(ticker)

        # Capturar P&L realizado antes de que la posición se cierre
        pnl_usd = position["unrealized_pl"]  * 1.0 if signal in _SELL_SIGNALS and position else None
        pnl_pct = position["unrealized_plpc"] * 100 if signal in _SELL_SIGNALS and position else None

        if signal in _BUY_SIGNALS:
            result = self._buy(ticker, signal, acc, current_price,
                               position, position_size_pct, max_position_pct, dry_run)
        else:
            result = self._sell(ticker, signal, position, acc["buying_power"], dry_run)

        if not result.dry_run and result.side in ("BUY", "SELL"):
            try:
                from src.data.trade_logger import log_trade
                log_trade(
                    ticker=ticker,
                    side=result.side,
                    qty=result.qty,
                    notional=result.notional,
                    current_price=current_price,
                    signal=signal,
                    prob_up=prob_up,
                    order_id=result.order_id,
                    status=result.status,
                    paper=self.paper,
                    pnl_usd=pnl_usd if result.side == "SELL" else None,
                    pnl_pct=pnl_pct if result.side == "SELL" else None,
                )
            except Exception as exc:
                logger.warning("No se pudo registrar operación en trades_log.csv: %s", exc)

        return result

    def _buy(
        self, ticker, signal, acc, price,
        position, size_pct, max_pct, dry_run,
    ) -> OrderResult:
        """Calcula el importe nocional y envía una orden de compra de mercado."""
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums    import OrderSide, TimeInForce

        equity     = acc["equity"]
        conviction = _BUY_CONVICTION[signal]
        target     = equity * size_pct * conviction
        current    = position["market_value"] if position else 0.0
        headroom   = equity * max_pct - current
        notional   = min(target, headroom, acc["buying_power"])

        if notional < 1.0:
            msg = (f"BUY omitido: posición actual ${current:.2f} ya "
                   f"alcanza el máximo ({max_pct:.0%} de ${equity:.2f})")
            logger.info(msg)
            return OrderResult(ticker, "SKIP", 0, 0, "", "skipped", dry_run, msg)

        notional = round(notional, 2)

        if dry_run:
            qty_est = round(notional / price, 4) if price > 0 else 0
            msg = (f"[DRY-RUN] BUY ${notional:.2f} de {ticker} "
                   f"(~{qty_est} acc. @ ${price:.2f})")
            logger.info(msg)
            return OrderResult(ticker, "BUY", qty_est, notional, "dry-run", "dry_run", True, msg)

        order_req = MarketOrderRequest(
            symbol=ticker.upper(),
            notional=notional,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        order = self._client.submit_order(order_req)
        msg = f"BUY ${notional:.2f} de {ticker} — order_id={order.id}"
        logger.info("Orden colocada: %s", msg)
        return OrderResult(ticker, "BUY", 0, notional, str(order.id), str(order.status), False, msg)

    def _consume_sell_budget(self, requested_frac: float) -> float:
        """
        Aplica el límite diario de venta y devuelve la fracción real permitida.

        Reinicia el presupuesto al inicio de cada día natural. Si ya se ha
        alcanzado el límite, devuelve 0.0. Si queda presupuesto parcial,
        devuelve la fracción consumible (puede ser menor que requested_frac).
        """
        today = _date.today()
        if self._daily_reset_date != today:
            self._daily_sold_frac  = 0.0
            self._daily_reset_date = today

        max_daily = get("alpaca", "max_daily_sell_pct") or 0.50
        remaining = max_daily - self._daily_sold_frac
        if remaining <= 0:
            return 0.0

        actual = min(requested_frac, remaining)
        self._daily_sold_frac += actual
        return actual

    def _sell(self, ticker, signal, position, buying_power, dry_run) -> OrderResult:
        """
        Cierra parcial (VENDE 50%) o totalmente (VENDE_FUERTE 100%) la posición abierta,
        respetando el límite diario de venta configurado en max_daily_sell_pct.
        """
        if not position:
            msg = f"SELL omitido: no hay posición abierta en {ticker}"
            logger.info(msg)
            return OrderResult(ticker, "SKIP", 0, 0, "", "skipped", dry_run, msg)

        frac = self._consume_sell_budget(_SELL_FRACTION[signal])
        if frac == 0:
            max_daily = get("alpaca", "max_daily_sell_pct") or 0.50
            msg = (f"SELL omitido: límite diario de venta alcanzado "
                   f"(ya vendido {self._daily_sold_frac:.0%} / máx {max_daily:.0%} hoy)")
            logger.info(msg)
            return OrderResult(ticker, "SKIP", 0, 0, "", "skipped", dry_run, msg)

        total_qty = position["qty"]
        sell_qty  = round(total_qty * frac, 6)
        sell_val  = position["market_value"] * frac
        pl        = position["unrealized_pl"]
        plpc      = position["unrealized_plpc"] * 100
        label     = "TOTAL" if frac >= 1.0 else f"{frac:.0%}"

        if dry_run:
            msg = (f"[DRY-RUN] SELL {sell_qty} {ticker} [{label}] "
                   f"(valor=${sell_val:.2f}, PnL acum. {pl:+.2f} / {plpc:+.1f}%)")
            logger.info(msg)
            return OrderResult(ticker, "SELL", sell_qty, sell_val, "dry-run", "dry_run", True, msg)

        if frac == 1.0:
            self._client.close_position(ticker.upper())
            msg = f"SELL {sell_qty} {ticker} [TOTAL] (valor=${sell_val:.2f}, PnL {pl:+.2f})"
        else:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums    import OrderSide, TimeInForce
            order_req = MarketOrderRequest(
                symbol=ticker.upper(),
                qty=sell_qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            order = self._client.submit_order(order_req)
            msg = (f"SELL {sell_qty} {ticker} [50%] (valor≈${sell_val:.2f}) "
                   f"— order_id={order.id}")

        logger.info("Orden de venta: %s", msg)
        return OrderResult(ticker, "SELL", sell_qty, sell_val, "submitted", "submitted", False, msg)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def get_orders(self, limit: int = 10) -> list:
        """Devuelve las últimas N órdenes (ALL status) del historial de Alpaca."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums    import QueryOrderStatus
        req    = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=limit)
        orders = self._client.get_orders(filter=req)
        return [
            {
                "id":               str(o.id),
                "symbol":           str(o.symbol),
                "side":             str(o.side),
                "qty":              float(o.qty or 0),
                "notional":         float(o.notional) if o.notional else None,
                "status":           str(o.status),
                "created_at":       str(o.created_at),
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else None,
            }
            for o in orders
        ]

    def close_all(self, dry_run: bool = False) -> None:
        """Cierra todas las posiciones abiertas y cancela órdenes pendientes."""
        if dry_run:
            logger.info("[DRY-RUN] close_all — no se opera")
            return
        self._client.close_all_positions(cancel_orders=True)
        logger.info("Todas las posiciones cerradas")
