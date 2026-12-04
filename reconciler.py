import os
import time
import logging
import threading
from typing import Dict, Any, List, Set, Optional, Tuple

from common import (
    get_db_connection,
    release_db_connection,
    finalize_trade_in_db,
    persist_executed_trade_with_retry,
    calculate_pnl,
    send_telegram_notification,
    normalize_symbol,
    to_standard_pair,
    STRATEGY_CONFIG,
    logger,
)
from live_executor import BybitFuturesLiveExecutor, safe_float, format_ccxt_futures_symbol
from event_bus import event_bus
from strategy import fetch_klines, calculate_atr, EXECUTION_TIMEFRAME, ATR_SL_MULTIPLIER

DUST_THRESHOLD = 0.001
RETRY_THRESHOLD = 3
GRACE_PERIOD_SECONDS = 30.0
GHOST_MIN_SUSTAINED_ZERO_SECONDS = 300

reconciler_lock = threading.Lock()
consecutive_zero_counts: Dict[int, int] = {}
first_zero_at: Dict[int, float] = {}

RECENTLY_OPENED_CACHE: Dict[str, float] = {}
ENTRY_ORDER_CACHE: Dict[int, Tuple[str, float]] = {}


def normalize_pair(pair_str: str) -> str:
    return normalize_symbol(pair_str)


def _trade_created_ms(trade: Dict[str, Any]) -> Optional[int]:
    created_at = trade.get("created_at")
    if created_at is not None and hasattr(created_at, "timestamp"):
        try:
            return int(created_at.timestamp() * 1000)
        except Exception:
            return None
    return None


def mark_symbol_recently_opened(ccxt_symbol: str) -> None:
    norm_key = normalize_symbol(ccxt_symbol)
    if norm_key:
        with reconciler_lock:
            RECENTLY_OPENED_CACHE[norm_key] = time.time()


def is_symbol_under_grace_period(ccxt_symbol: str) -> bool:
    norm_key = normalize_symbol(ccxt_symbol)
    with reconciler_lock:
        if norm_key in RECENTLY_OPENED_CACHE:
            elapsed = time.time() - RECENTLY_OPENED_CACHE[norm_key]
            if elapsed < GRACE_PERIOD_SECONDS:
                return True
            del RECENTLY_OPENED_CACHE[norm_key]
    return False


def mark_trade_entry_order(trade_id: int, entry_order_id: str) -> None:
    if trade_id and entry_order_id:
        with reconciler_lock:
            ENTRY_ORDER_CACHE[trade_id] = (str(entry_order_id), time.time())


def check_active_or_pending_orders(executor: BybitFuturesLiveExecutor, ccxt_symbol: str) -> bool:
    is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
    if is_paper_mode:
        return False

    try:
        open_orders = executor.exchange.fetch_open_orders(ccxt_symbol)
        for oo in open_orders:
            info = oo.get("info", {}) or {}
            stop_order_type = str(info.get("stopOrderType", "") or "").strip()
            if stop_order_type in ("StopLoss", "TakeProfit", "TrailingStop", "Stop"):
                continue
            return True

        since = int((time.time() - 300) * 1000)
        recent_closed = executor.exchange.fetch_closed_orders(ccxt_symbol, since=since, limit=10)
        for order in recent_closed:
            status = str(order.get("status", "")).lower()
            if status not in ["open", "untriggered", "new"]:
                continue
            info = order.get("info", {}) or {}
            stop_order_type = str(info.get("stopOrderType", "") or "").strip()
            if stop_order_type in ("StopLoss", "TakeProfit", "TrailingStop", "Stop"):
                continue
            return True
    except Exception as e:
        logger.debug(f"[{ccxt_symbol}] Exception checking pending orders: {e}")
        return False
    return False


def check_entry_order_never_filled(
    executor: BybitFuturesLiveExecutor,
    trade_id: int,
    ccxt_symbol: str,
) -> Optional[str]:
    is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
    if is_paper_mode:
        return None

    with reconciler_lock:
        cache_entry = ENTRY_ORDER_CACHE.get(trade_id)

    if not cache_entry:
        return None

    entry_order_id = cache_entry[0] if isinstance(cache_entry, tuple) else cache_entry

    try:
        order = executor.exchange.fetch_order(entry_order_id, ccxt_symbol)
        status = str(order.get("status", "")).lower()
        filled = safe_float(order.get("filled", 0))

        if status in ("canceled", "rejected", "expired") and filled < DUST_THRESHOLD:
            logger.warning(
                f"[Trade #{trade_id}] Entry order {entry_order_id} never filled "
                f"(status={status}, filled={filled}). Marking as CANCELLED."
            )
            return status.upper()
    except Exception as e:
        logger.debug(f"[Trade #{trade_id}] Entry order lookup failed: {e}")
    return None


def check_unprocessed_execution_close(
    executor: BybitFuturesLiveExecutor,
    symbol: str,
) -> bool:
    try:
        execs = executor.fetch_recent_executions(symbol, lookback_ms=60_000)
        for e in execs:
            if str(e.get("execType", "")) != "Trade":
                continue
            closed_size = safe_float(e.get("closedSize", 0))
            if closed_size > DUST_THRESHOLD:
                return True
    except Exception as e:
        logger.debug(f"[{symbol}] execution/list check failed: {e}")
    return False


def fetch_all_live_exchange_positions(executor: BybitFuturesLiveExecutor) -> Dict[str, dict]:
    """
    Fetches all active non-zero USDT linear positions directly from Bybit V5 /v5/position/list.
    """
    is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
    if is_paper_mode:
        return {}

    active_positions: Dict[str, dict] = {}
    try:
        resp = executor.exchange.private_get_v5_position_list({
            "category": "linear",
            "settleCoin": "USDT",
            "limit": 200,
        })
        entries = resp.get("result", {}).get("list", []) or []
        for p in entries:
            contracts = safe_float(p.get("size"), 0.0)
            if contracts <= DUST_THRESHOLD:
                continue

            raw_symbol = str(p.get("symbol", "")).strip()
            ccxt_symbol = format_ccxt_futures_symbol(raw_symbol, executor.exchange)
            side_raw = str(p.get("side", "")).upper()
            side = "LONG" if side_raw == "BUY" else ("SHORT" if side_raw == "SELL" else side_raw)

            sl_val = safe_float(p.get("stopLoss"), 0.0)
            tp_val = safe_float(p.get("takeProfit"), 0.0)

            active_positions[ccxt_symbol] = {
                "symbol": ccxt_symbol,
                "raw_symbol": raw_symbol,
                "normalized_symbol": normalize_pair(raw_symbol),
                "side": side,
                "contracts": contracts,
                "entry_price": safe_float(p.get("avgPrice"), 0.0),
                "stop_loss": sl_val,
                "take_profit": tp_val,
                "unrealized_pnl": safe_float(p.get("unrealisedPnl"), 0.0),
                "leverage": safe_float(p.get("leverage"), 1.0),
                "position_idx": int(safe_float(p.get("positionIdx"), 0)),
            }
    except Exception as e:
        logger.error(f"[Reconciler] Error fetching bulk positions: {e}. Preserving DB state.")
        return {}

    return active_positions


def _compute_fallback_atr_stop(std_pair: str, side: str, entry_price: float) -> float:
    """Computes a 2.5x 4H ATR stop-loss if an adopted orphan position lacks an exchange SL."""
    try:
        df = fetch_klines(std_pair, interval=EXECUTION_TIMEFRAME, limit=60)
        if df is not None and not df.empty and len(df) >= 20:
            atr_series = calculate_atr(df.iloc[:-1], period=14)
            atr_val = float(atr_series.iloc[-1]) if len(atr_series) > 0 else 0.0
            if atr_val > 0:
                if side == "LONG":
                    return round(entry_price - (atr_val * ATR_SL_MULTIPLIER), 6)
                else:
                    return round(entry_price + (atr_val * ATR_SL_MULTIPLIER), 6)
    except Exception as e:
        logger.warning(f"[{std_pair}] Fallback ATR stop calculation failed: {e}")

    return round(entry_price * (0.96 if side == "LONG" else 1.04), 6)


def _adopt_orphan_exchange_position(
    executor: BybitFuturesLiveExecutor,
    pos: Dict[str, Any],
) -> Optional[int]:
    """
    Adopts an untracked live Bybit position into trade_setups so DynamicTradeManager
    immediately begins tracking extremes, Donchian-20 structural exits, and Chandelier trailing stops.
    """
    raw_symbol = pos.get("raw_symbol") or pos.get("symbol", "")
    std_pair = to_standard_pair(raw_symbol)
    side = str(pos.get("side", "")).upper()
    direction = "BUY" if side == "LONG" else "SELL"
    entry_price = safe_float(pos.get("entry_price"), 0.0)
    contracts = safe_float(pos.get("contracts"), 0.0)
    live_sl = safe_float(pos.get("stop_loss"), 0.0)
    pos_idx = int(pos.get("position_idx", 0) or 0)

    if entry_price <= 0 or contracts <= DUST_THRESHOLD:
        return None

    stop_loss = live_sl
    sl_attached_on_exchange = live_sl > 0

    if stop_loss <= 0:
        stop_loss = _compute_fallback_atr_stop(std_pair, side, entry_price)
        logger.warning(
            f"[{std_pair}] Adopted position had NO exchange SL. Attaching fallback SL @ ${stop_loss:.5f}..."
        )
        sl_attached_on_exchange = executor.set_position_trading_stop(
            symbol=std_pair,
            stop_loss=stop_loss,
            take_profit=None,
            position_idx=pos_idx,
            direction=direction,
        )

    equity = executor.fetch_total_usdt_equity()
    if equity <= 1.0:
        equity = float(os.getenv("ACCOUNT_BALANCE", str(STRATEGY_CONFIG.get("account_balance", 100.0))))
    risk_pct = float(os.getenv("ACCOUNT_RISK_PCT", str(STRATEGY_CONFIG.get("risk_pct", 1.0))))

    try:
        trade_id = persist_executed_trade_with_retry(
            symbol=std_pair,
            direction=direction,
            fill_price=entry_price,
            stop_loss=stop_loss,
            executed_qty=contracts,
            account_balance=equity,
            risk_pct_value=risk_pct,
        )
        logger.info(
            f"[AUTO-ADOPTED] Untracked Bybit position {std_pair} ({side} {contracts} @ ${entry_price:.5f}) "
            f"adopted as Trade #{trade_id} with SL=${stop_loss:.5f}."
        )
        send_telegram_notification(
            f"<b>🔄 ORPHAN POSITION AUTO-ADOPTED</b>\n\n"
            f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
            f"<b>Pair:</b> <code>{std_pair}</code> ({side})\n"
            f"<b>Size:</b> <code>{contracts}</code>\n"
            f"<b>Entry Price:</b> <code>${entry_price:.5f}</code>\n"
            f"<b>Active SL:</b> <code>${stop_loss:.5f}</code> "
            f"({'✅ Exchange Synced' if sl_attached_on_exchange else '⚠️ Check Exchange SL'})\n"
            f"<b>Status:</b> Now actively tracked by Dynamic Trade Manager"
        )
        return trade_id
    except Exception as adopt_err:
        logger.error(f"[{std_pair}] Failed to auto-adopt orphan position into DB: {adopt_err}", exc_info=True)
        return None


class PositionReconciler:
    """Synchronizes local database trade records with live exchange position state."""

    def __init__(self, executor: Optional[BybitFuturesLiveExecutor] = None):
        self.executor = executor or BybitFuturesLiveExecutor()

    def fetch_open_db_trades(self) -> List[Dict[str, Any]]:
        conn = get_db_connection()
        if not conn:
            logger.error("[Reconciler] Unable to establish DB connection for active trade query.")
            return []

        trades = []
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, pair, direction, entry_price, stop_loss, take_profit, 
                           position_size, account_balance, trade_state, status, created_at
                    FROM trade_setups
                    WHERE status IN ('EXECUTED', 'PENDING')
                      AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                    FOR UPDATE SKIP LOCKED;
                """)
                columns = [desc[0] for desc in cur.description]
                for row in cur.fetchall():
                    trades.append(dict(zip(columns, row)))
        except Exception as e:
            logger.error(f"[Reconciler] Error querying open DB trades: {e}")
        finally:
            release_db_connection(conn)

        return trades

    def run_reconciliation_cycle(self) -> int:
        global consecutive_zero_counts, first_zero_at
        logger.info("Running Database <-> Bybit Futures Position Reconciliation & Auto-Healing...")

        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            return 0

        db_trades = self.fetch_open_db_trades()
        live_exchange_positions = fetch_all_live_exchange_positions(self.executor)

        reconciled_count = 0
        current_trade_ids: Set[int] = {t["id"] for t in db_trades}

        with reconciler_lock:
            for cached_id in list(consecutive_zero_counts.keys()):
                if cached_id not in current_trade_ids:
                    del consecutive_zero_counts[cached_id]
            for cached_id in list(first_zero_at.keys()):
                if cached_id not in current_trade_ids:
                    del first_zero_at[cached_id]
            for cached_id in list(ENTRY_ORDER_CACHE.keys()):
                if cached_id not in current_trade_ids:
                    del ENTRY_ORDER_CACHE[cached_id]

        for trade in db_trades:
            trade_id = trade["id"]
            pair = trade["pair"]
            direction = str(trade["direction"]).upper()
            entry_price = safe_float(trade.get("entry_price"))
            position_size = safe_float(trade.get("position_size"))
            account_balance = safe_float(trade.get("account_balance"), 100.0)
            db_sl = safe_float(trade.get("stop_loss"))
            db_tp = safe_float(trade.get("take_profit"))
            since_ms = _trade_created_ms(trade)

            ccxt_symbol = format_ccxt_futures_symbol(pair, self.executor.exchange)
            normalized_db_pair = normalize_pair(pair)

            try:
                pos_info = self.executor.get_futures_position(pair)
                if not pos_info or pos_info.get("error", True) or "contracts" not in pos_info:
                    logger.warning(f"[{pair}] Connectivity glitch during check. Skipping trade #{trade_id}.")
                    continue

                live_contracts = safe_float(pos_info.get("contracts", 0))

                if live_contracts < DUST_THRESHOLD:
                    terminal_status = check_entry_order_never_filled(self.executor, trade_id, ccxt_symbol)
                    if terminal_status:
                        finalize_trade_in_db(
                            trade_id=trade_id,
                            exit_price=entry_price,
                            pnl_usd=0.0,
                            pnl_pct=0.0,
                            outcome="CANCELLED",
                            fee_usd=0.0,
                        )
                        event_bus.guard.release_trade_lock_sync(pair)
                        with reconciler_lock:
                            consecutive_zero_counts.pop(trade_id, None)
                            first_zero_at.pop(trade_id, None)
                            ENTRY_ORDER_CACHE.pop(trade_id, None)
                        reconciled_count += 1
                        send_telegram_notification(
                            f"<b>🛑 ENTRY ORDER CANCELLED</b>\n\n"
                            f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
                            f"<b>Pair:</b> <code>{pair}</code>\n"
                            f"<b>Reason:</b> <code>Entry order {terminal_status} without fill</code>"
                        )
                        continue

                    real_pnl_pre, real_fee_pre, real_exit_pre = self.executor.fetch_real_closed_pnl(
                        pair, since_ms=since_ms
                    )
                    if real_exit_pre > 0:
                        pnl_usd_pre, pnl_pct_pre, outcome_pre = calculate_pnl(
                            direction=direction,
                            entry_price=entry_price,
                            current_price=real_exit_pre,
                            quantity=position_size,
                            account_balance=account_balance,
                            total_fees=real_fee_pre,
                            exchange_closed_pnl=real_pnl_pre,
                        )
                        finalize_trade_in_db(
                            trade_id=trade_id,
                            exit_price=real_exit_pre,
                            pnl_usd=pnl_usd_pre,
                            pnl_pct=pnl_pct_pre,
                            outcome=outcome_pre,
                            fee_usd=real_fee_pre,
                        )
                        event_bus.guard.release_trade_lock_sync(pair)
                        event_bus.disarm_local_sl_guard(pair)
                        reconciled_count += 1
                        with reconciler_lock:
                            consecutive_zero_counts.pop(trade_id, None)
                            first_zero_at.pop(trade_id, None)
                            ENTRY_ORDER_CACHE.pop(trade_id, None)
                        emoji = "🟢" if pnl_usd_pre > 0 else ("🔴" if pnl_usd_pre < 0 else "⚪")
                        send_telegram_notification(
                            f"<b>{emoji} POSITION CLOSED ({outcome_pre})</b>\n\n"
                            f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
                            f"<b>Pair:</b> <code>{pair}</code> ({direction})\n"
                            f"<b>Entry:</b> <code>${entry_price:.5f}</code>\n"
                            f"<b>Exit:</b> <code>${real_exit_pre:.5f}</code>\n"
                            f"<b>Net PnL:</b> <code>${pnl_usd_pre:+.2f} ({pnl_pct_pre:+.2f}%)</code>\n"
                            f"<b>Fees:</b> <code>${real_fee_pre:.4f}</code>"
                        )
                        continue

                    if check_unprocessed_execution_close(self.executor, pair) or check_active_or_pending_orders(
                        self.executor, ccxt_symbol
                    ):
                        with reconciler_lock:
                            consecutive_zero_counts[trade_id] = 0
                            first_zero_at.pop(trade_id, None)
                        continue

                    now_ts = time.time()
                    with reconciler_lock:
                        if trade_id not in first_zero_at:
                            first_zero_at[trade_id] = now_ts
                        zero_duration = now_ts - first_zero_at[trade_id]
                        consecutive_zero_counts[trade_id] = consecutive_zero_counts.get(trade_id, 0) + 1
                        current_zeros = consecutive_zero_counts[trade_id]

                    if current_zeros < RETRY_THRESHOLD or zero_duration < GHOST_MIN_SUSTAINED_ZERO_SECONDS:
                        logger.info(
                            f"[{pair}] Zero contracts ({current_zeros}/{RETRY_THRESHOLD}, "
                            f"{zero_duration:.0f}s/{GHOST_MIN_SUSTAINED_ZERO_SECONDS}s). Awaiting confirmation."
                        )
                        continue

                    real_closed_pnl, real_fee, fetched_exit = self.executor.fetch_real_closed_pnl(
                        pair, since_ms=since_ms
                    )
                    exit_price = fetched_exit if fetched_exit > 0 else entry_price
                    pnl_usd, pnl_pct, outcome = calculate_pnl(
                        direction=direction,
                        entry_price=entry_price,
                        current_price=exit_price,
                        quantity=position_size,
                        account_balance=account_balance,
                        total_fees=real_fee,
                        exchange_closed_pnl=real_closed_pnl,
                    )
                    if real_closed_pnl is None and fetched_exit <= 0:
                        pnl_usd = 0.0
                        pnl_pct = 0.0
                        outcome = "GHOST_CLOSED"

                    finalize_trade_in_db(
                        trade_id=trade_id,
                        exit_price=exit_price,
                        pnl_usd=pnl_usd,
                        pnl_pct=pnl_pct,
                        outcome=outcome,
                        fee_usd=real_fee,
                    )
                    event_bus.guard.release_trade_lock_sync(pair)
                    event_bus.disarm_local_sl_guard(pair)
                    reconciled_count += 1

                    with reconciler_lock:
                        consecutive_zero_counts.pop(trade_id, None)
                        first_zero_at.pop(trade_id, None)
                        ENTRY_ORDER_CACHE.pop(trade_id, None)

                    send_telegram_notification(
                        f"<b>⚠️ DB RECONCILIATION APPLIED</b>\n\n"
                        f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
                        f"<b>Pair:</b> <code>{pair}</code>\n"
                        f"<b>Action:</b> <code>AUTO_CLOSED ({outcome})</code>\n"
                        f"<b>Net PnL:</b> <code>${pnl_usd:+.2f}</code>"
                    )

                else:
                    with reconciler_lock:
                        consecutive_zero_counts[trade_id] = 0
                        first_zero_at.pop(trade_id, None)

                    ex_pos = live_exchange_positions.get(ccxt_symbol)
                    if not ex_pos:
                        for pos_data in live_exchange_positions.values():
                            if pos_data.get("normalized_symbol") == normalized_db_pair:
                                ex_pos = pos_data
                                break

                    if ex_pos:
                        live_sl = ex_pos.get("stop_loss", 0.0)
                        live_tp = ex_pos.get("take_profit", 0.0)

                        if (live_sl > 0 and db_sl == 0.0) or (live_tp > 0 and db_tp == 0.0):
                            conn_sync = get_db_connection()
                            if conn_sync:
                                try:
                                    with conn_sync.cursor() as cursor:
                                        cursor.execute("""
                                            UPDATE trade_setups 
                                            SET stop_loss = COALESCE(NULLIF(%s, 0.0), stop_loss),
                                                take_profit = COALESCE(NULLIF(%s, 0.0), take_profit),
                                                updated_at = CURRENT_TIMESTAMP
                                            WHERE id = %s;
                                        """, (live_sl, live_tp, trade_id))
                                        conn_sync.commit()
                                except Exception as sync_err:
                                    logger.error(f"Failed to sync exchange SL/TP to DB: {sync_err}")
                                finally:
                                    release_db_connection(conn_sync)

                        if db_sl > 0 and (live_sl == 0.0 or abs(db_sl - live_sl) / db_sl > 0.005):
                            logger.warning(
                                f"[{pair}] DB Stop Loss (${db_sl:.5f}) misaligned with exchange (${live_sl:.5f}). Re-aligning..."
                            )
                            self.executor.set_position_trading_stop(
                                symbol=pair,
                                stop_loss=db_sl,
                                take_profit=db_tp if db_tp > 0 else None,
                                position_idx=ex_pos.get("position_idx", 0),
                                direction=direction,
                            )

            except Exception as trade_err:
                logger.error(f"Error during trade #{trade_id} reconciliation: {trade_err}", exc_info=True)

        # Auto-adopt any untracked active Bybit positions into trade_setups immediately
        for ccxt_sym, pos in live_exchange_positions.items():
            if is_symbol_under_grace_period(ccxt_sym):
                continue

            normalized_sym = pos.get("normalized_symbol", "")
            db_has_symbol = any(normalize_pair(t["pair"]) == normalized_sym for t in db_trades)

            if not db_has_symbol and pos.get("contracts", 0.0) > DUST_THRESHOLD:
                logger.warning(
                    f"ORPHAN POSITION DETECTED: {pos['raw_symbol']} has {pos['contracts']} "
                    f"contracts active on Bybit with 0 active setups in DB! Auto-adopting..."
                )
                adopted_id = _adopt_orphan_exchange_position(self.executor, pos)
                if adopted_id is not None:
                    reconciled_count += 1
                    db_trades.append({"id": adopted_id, "pair": to_standard_pair(pos["raw_symbol"])})

        logger.info(f"[Reconciler] Cycle finished. Reconciled count: {reconciled_count}")
        return reconciled_count


def reconcile_open_trades(executor: Optional[BybitFuturesLiveExecutor] = None) -> int:
    reconciler = PositionReconciler(executor=executor)
    return reconciler.run_reconciliation_cycle()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    PositionReconciler().run_reconciliation_cycle()