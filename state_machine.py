import asyncio
import logging
from typing import Optional, Tuple

from common import (
    get_db_connection,
    release_db_connection,
    persist_executed_trade_with_retry,
    send_telegram_notification,
    normalize_symbol,
    STRATEGY_CONFIG,
)
from event_bus import event_bus
from live_executor import (
    LiveExecutionEngine,
    PAPER_OCO_REGISTRY,
    evaluate_paper_oco_tick,
    safe_float,
)

logger = logging.getLogger("state_machine")

MAX_CONCURRENT_POSITIONS = int(STRATEGY_CONFIG.get("max_concurrent_positions", 5))
MAX_SAME_DIRECTION_POSITIONS = int(STRATEGY_CONFIG.get("max_same_direction_positions", 3))


def _check_db_entry_eligibility(symbol: str, direction: str) -> Tuple[bool, str]:
    """Synchronous DB eligibility check (executed via asyncio.to_thread)."""
    conn = get_db_connection()
    if not conn:
        return False, "Database connection unavailable"
    try:
        norm_sym = normalize_symbol(symbol)
        is_long = direction.upper() in ("BUY", "LONG")
        dir_group = ("BUY", "LONG") if is_long else ("SELL", "SHORT")

        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM trade_setups 
                WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s
                  AND status = 'EXECUTED' AND trade_state != 'CLOSED';
            """, (norm_sym,))
            if cur.fetchone()[0] > 0:
                return False, "Active trade already present in DB"

            cur.execute("""
                SELECT COUNT(*) FROM trade_setups 
                WHERE status = 'EXECUTED' AND trade_state != 'CLOSED';
            """)
            if cur.fetchone()[0] >= MAX_CONCURRENT_POSITIONS:
                return False, f"Max open positions cap ({MAX_CONCURRENT_POSITIONS}) reached"

            cur.execute("""
                SELECT COUNT(*) FROM trade_setups 
                WHERE status = 'EXECUTED' AND trade_state != 'CLOSED'
                  AND UPPER(direction) IN %s;
            """, (dir_group,))
            if cur.fetchone()[0] >= MAX_SAME_DIRECTION_POSITIONS:
                return False, f"Max same-direction correlation cap ({MAX_SAME_DIRECTION_POSITIONS}) reached"

        return True, "OK"
    finally:
        release_db_connection(conn)


def _persist_executed_trade(
    symbol: str,
    direction: str,
    fill_price: float,
    stop_loss: float,
    executed_qty: float,
    account_balance: float,
    risk_pct_value: float,
) -> Optional[int]:
    """Synchronous upsert into trade_setups backed by uq_trade_setups_active_pair partial unique index."""
    conn_db = get_db_connection()
    if not conn_db:
        return None
    try:
        with conn_db.cursor() as cur:
            cur.execute("""
                INSERT INTO trade_setups 
                (pair, direction, entry_price, stop_loss, initial_stop_loss, take_profit,
                 highest_price, lowest_price, position_size, account_balance, risk_pct,
                 status, trade_state, updated_at)
                VALUES (%s, %s, %s, %s, %s, 0.0, %s, %s, %s, %s, %s, 'EXECUTED', 'OPEN', NOW())
                ON CONFLICT (pair) WHERE trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                DO UPDATE SET
                    direction = EXCLUDED.direction,
                    entry_price = EXCLUDED.entry_price,
                    stop_loss = COALESCE(NULLIF(EXCLUDED.stop_loss, 0.0), trade_setups.stop_loss),
                    initial_stop_loss = COALESCE(NULLIF(EXCLUDED.initial_stop_loss, 0.0), trade_setups.initial_stop_loss),
                    take_profit = 0.0,
                    highest_price = EXCLUDED.highest_price,
                    lowest_price = EXCLUDED.lowest_price,
                    position_size = EXCLUDED.position_size,
                    account_balance = EXCLUDED.account_balance,
                    risk_pct = EXCLUDED.risk_pct,
                    updated_at = NOW()
                RETURNING id;
            """, (
                symbol, direction, fill_price, stop_loss, stop_loss,
                fill_price, fill_price, executed_qty, account_balance, risk_pct_value
            ))
            row = cur.fetchone()
            conn_db.commit()
            return row[0] if row else None
    finally:
        release_db_connection(conn_db)


class StateMachineEngine:
    """Single-consumer state machine processing signals, paper OCO ticks, and emergency local stops."""

    def __init__(self, executor: LiveExecutionEngine):
        self.executor = executor

    async def run(self):
        logger.info("State Machine Engine started. Waiting for events...")
        while True:
            event = await event_bus.consume()
            event_type = event.get("type")
            payload = event.get("payload", {})

            try:
                if event_type == "TRADE_SIGNAL":
                    await self._handle_trade_signal(payload)
                elif event_type == "TICKER_UPDATE":
                    await self._handle_ticker_update(payload)
                elif event_type == "EXECUTION_REPORT":
                    await self._handle_execution_report(payload)
            except Exception as e:
                logger.error(f"Error processing event {event_type}: {e}")

    async def _handle_trade_signal(self, payload: dict):
        symbol = payload["symbol"]

        acquired = await event_bus.guard.try_acquire_trade_lock(symbol)
        if not acquired:
            logger.warning(f"[{symbol}] Active execution in-flight. Blocking duplicate order.")
            return

        try:
            direction = str(payload["direction"]).upper()
            eligible, reason = await asyncio.to_thread(_check_db_entry_eligibility, symbol, direction)
            if not eligible:
                logger.info(f"[{symbol}] Execution blocked: {reason}.")
                return

            entry_price = safe_float(payload.get("entry_price"), 0.0)
            stop_loss = safe_float(payload.get("stop_loss"), 0.0)
            take_profit = 0.0
            amount_usd = safe_float(payload.get("amount_usd"), 25.0)
            account_balance = safe_float(payload.get("account_balance"), 100.0)
            leverage = int(safe_float(payload.get("leverage"), 5))

            default_risk = safe_float(STRATEGY_CONFIG.get("risk_pct"), 1.0) if isinstance(STRATEGY_CONFIG, dict) else 1.0
            risk_pct_value = safe_float(payload.get("risk_pct"), default=default_risk)

            pos_info = await asyncio.to_thread(self.executor.get_futures_position, symbol)
            if pos_info.get("contracts", 0.0) > 0.001:
                logger.warning(
                    f"[{symbol}] Exchange Guard Triggered: Active {pos_info['side']} position "
                    f"({pos_info['contracts']} contracts) already exists on Bybit. Skipping."
                )
                return

            logger.info(
                f"[{symbol}] Processing {direction} signal via State Machine "
                f"(Ref Entry: ${entry_price:.5f} | Initial SL: ${stop_loss:.5f} | Risk: {risk_pct_value}%)..."
            )

            try:
                from reconciler import mark_symbol_recently_opened
                mark_symbol_recently_opened(symbol)
            except Exception:
                pass

            exec_result = await asyncio.to_thread(
                self.executor.order_futures_bybit,
                symbol,
                direction,
                amount_usd,
                entry_price,
                stop_loss,
                take_profit,
                leverage,
                account_balance,
                risk_pct_value,
            )

            if exec_result.get("status") == "SUCCESS" and safe_float(exec_result.get("executed_qty", 0)) > 0.001:
                executed_qty = exec_result["executed_qty"]
                fill_price = exec_result["fill_price"]
                sl_attached = exec_result.get("stop_loss_attached", False)
                entry_order_id = exec_result.get("order_id")

                trade_id = None
                try:
                    trade_id = await asyncio.to_thread(
                        persist_executed_trade_with_retry,
                        symbol,
                        direction,
                        fill_price,
                        stop_loss,
                        executed_qty,
                        account_balance,
                        risk_pct_value,
                    )
                except Exception as persist_err:
                    logger.critical(
                        f"[{symbol}] CRITICAL POST-FILL DB PERSISTENCE FAILURE (Order ID: {entry_order_id}, "
                        f"Qty: {executed_qty}, Entry: ${fill_price:.5f}): {persist_err}"
                    )
                    await asyncio.to_thread(
                        send_telegram_notification,
                        f"<b>🚨 POST-FILL DB SAVE FAILED</b>\n\n"
                        f"<b>Pair:</b> <code>{symbol}</code> ({direction})\n"
                        f"<b>Order ID:</b> <code>{entry_order_id}</code>\n"
                        f"<b>Entry / Qty:</b> ${fill_price:.5f} / {executed_qty}\n"
                        f"<b>Error:</b> <code>{persist_err}</code>"
                    )

                if trade_id is not None:
                    if entry_order_id:
                        try:
                            from reconciler import mark_trade_entry_order
                            mark_trade_entry_order(trade_id, entry_order_id)
                        except Exception:
                            pass

                    emoji = "🟢" if direction in ["BUY", "LONG"] else "🔴"
                    sl_status = "✅ Attached" if sl_attached else "🛡️ Local Guard Armed"
                    await asyncio.to_thread(
                        send_telegram_notification,
                        f"<b>{emoji} LIVE BYBIT FUTURES ORDER EXECUTED ({direction})</b>\n\n"
                        f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
                        f"<b>Pair:</b> <code>{symbol}</code>\n"
                        f"<b>Entry:</b> ${fill_price:.5f}\n"
                        f"<b>Qty:</b> {executed_qty}\n"
                        f"<b>Risk %:</b> {risk_pct_value}%\n"
                        f"<b>Initial SL:</b> ${stop_loss:.5f} ({sl_status})\n"
                        f"<b>Exit Mode:</b> Donchian-20 + 3.0x ATR Chandelier (@ +1.5R)"
                    )
                else:
                    logger.error(f"[{symbol}] Upsert returned no trade_id — DB state may be inconsistent.")
            else:
                logger.error(f"[{symbol}] Futures Trade Execution failed: {exec_result.get('error') or exec_result.get('reason')}")
        finally:
            await event_bus.guard.release_trade_lock(symbol)

    async def _handle_ticker_update(self, payload: dict):
        symbol = payload["symbol"]
        price = safe_float(payload.get("price"), 0.0)
        if price <= 0:
            return

        # 1. Evaluate virtual paper OCO brackets in real time
        norm_sym = normalize_symbol(symbol)
        if norm_sym in PAPER_OCO_REGISTRY:
            await asyncio.to_thread(evaluate_paper_oco_tick, symbol, price)

        # 2. Evaluate emergency local Stop-Loss guard (armed if native exchange SL ever failed)
        guard = event_bus.get_local_sl_guard(symbol)
        if guard:
            direction = guard["direction"]
            sl_price = guard["stop_loss"]
            triggered = (direction in ["BUY", "LONG"] and price <= sl_price) or (
                direction in ["SELL", "SHORT"] and price >= sl_price
            )
            if triggered:
                logger.critical(f"[{norm_sym}] EMERGENCY LOCAL SL TRIGGERED ({direction}) @ ${price:.5f}")
                event_bus.disarm_local_sl_guard(symbol)
                await asyncio.to_thread(
                    self.executor.close_live_position_bybit,
                    symbol,
                    guard["quantity"],
                    price,
                    "EMERGENCY_LOCAL_SL",
                )

    async def _handle_execution_report(self, report: dict):
        symbol = report.get("symbol", "").replace(":", "")
        order_status = report.get("orderStatus")
        price = safe_float(report.get("avgPrice"), 0.0)
        if order_status in ["Filled", "Cancelled"]:
            logger.info(f"[{symbol}] Bybit execution report received: Status={order_status}, Price={price}")