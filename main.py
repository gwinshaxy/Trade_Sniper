import os
import sys

# Append clean hostnames to NO_PROXY without wiping user-configured proxies unless desired
_EXTRA_NO_PROXY = "binance.com,mexc.com,api.telegram.org,.supabase.co,bybit.com,localhost,127.0.0.1"
_existing_no_proxy = os.environ.get("NO_PROXY", "")
os.environ["NO_PROXY"] = f"{_existing_no_proxy},{_EXTRA_NO_PROXY}".strip(",")
os.environ["no_proxy"] = os.environ["NO_PROXY"]

import asyncio
import logging
import json
import time
import pandas as pd
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()

from config import BYBIT_API_KEY, BYBIT_SECRET_KEY, BYBIT_TESTNET, STRATEGY_CONFIG
from common import (
    init_db_pool,
    get_db_connection,
    release_db_connection,
    calculate_pnl,
    send_telegram_notification,
    check_daily_circuit_breaker,
    ensure_schema_updated,
    finalize_trade_in_db,
    check_asset_cooldown,
    normalize_symbol,
)
from event_bus import event_bus
from live_executor import BybitFuturesLiveExecutor as LiveExecutionEngine
from reconciler import reconcile_open_trades
from state_machine import StateMachineEngine
from strategy import (
    evaluate_signals,
    load_symbol_config,
    fetch_klines,
    precompute_indicators,
    compute_macro_regime,
    EXECUTION_TIMEFRAME,
    ATR_TRAIL_MULTIPLIER,
    TRAIL_ACTIVATION_R,
)
from dynamic_trade_manager import DynamicTradeManager

root_logger = logging.getLogger()
if root_logger.hasHandlers():
    root_logger.handlers.clear()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("main_orchestrator")


def load_vetted_watchlist(json_file: str = "vetted_symbols.json") -> List[str]:
    """Loads vetted liquid crypto symbols from JSON output or config fallback."""
    if os.path.exists(json_file):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                symbols = data.get("vetted_symbols", [])
                if symbols:
                    return symbols
        except Exception as e:
            logger.warning(f"Failed to load vetted symbols from {json_file}: {e}")

    cfg_symbols = STRATEGY_CONFIG.get("watchlist", []) if isinstance(STRATEGY_CONFIG, dict) else []
    if cfg_symbols:
        return cfg_symbols

    raw_symbols = (
        os.getenv("TRADING_SYMBOLS")
        or os.getenv("WATCHLIST")
        or "BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT,DOGE/USDT,ADA/USDT,AVAX/USDT,LINK/USDT,SUI/USDT"
    )
    return [s.strip() for s in raw_symbols.split(",") if s.strip()]


TIMEFRAME = os.getenv("TIMEFRAME", EXECUTION_TIMEFRAME)
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))
ACCOUNT_RISK_PCT = float(os.getenv("ACCOUNT_RISK_PCT", str(STRATEGY_CONFIG.get("risk_pct", 1.0))))
FALLBACK_BALANCE = float(os.getenv("ACCOUNT_BALANCE", str(STRATEGY_CONFIG.get("account_balance", 100.0))))
MAX_CONCURRENT_POSITIONS = int(
    os.getenv("MAX_CONCURRENT_POSITIONS", str(STRATEGY_CONFIG.get("max_concurrent_positions", 5)))
)
MAX_SAME_DIRECTION_POSITIONS = int(
    os.getenv("MAX_SAME_DIRECTION_POSITIONS", str(STRATEGY_CONFIG.get("max_same_direction_positions", 3)))
)
SYMBOL_FETCH_STAGGER_SEC = float(os.getenv("SYMBOL_FETCH_STAGGER_SEC", "0.35"))

last_evaluated_bar_ts: Dict[str, Any] = {}
_btc_regime_cache: Dict[str, Any] = {"bar_ts": None, "regime": None}

executor = LiveExecutionEngine()
state_machine = StateMachineEngine(executor)

enable_dyn_manager = STRATEGY_CONFIG.get("enable_dynamic_trade_manager", True)
trade_manager = DynamicTradeManager(
    trailing_mult=float(STRATEGY_CONFIG.get("atr_trail_multiplier", ATR_TRAIL_MULTIPLIER)),
    trail_activation_r=float(STRATEGY_CONFIG.get("trail_activation_r", TRAIL_ACTIVATION_R)),
    disable_static_tp=True,
    enabled=enable_dyn_manager,
    executor=executor,
)


def _expected_latest_closed_bar_ts(timeframe: str = TIMEFRAME) -> pd.Timestamp:
    """Computes the open timestamp of the most recently completed candle (with a 5s exchange buffer)."""
    tf_map = {
        "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
        "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400,
    }
    sec = tf_map.get(str(timeframe).lower().strip(), 14400)
    now_buffered = int(time.time()) - 5
    current_open_sec = (now_buffered // sec) * sec
    last_closed_open_sec = current_open_sec - sec
    return pd.Timestamp(last_closed_open_sec, unit="s")


def _fetch_active_trades_sync() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, pair, direction, entry_price, stop_loss, initial_stop_loss,
                       take_profit, trade_state, position_size, account_balance,
                       highest_price, lowest_price, created_at
                FROM trade_setups 
                WHERE status = 'EXECUTED' AND trade_state != 'CLOSED';
            """)
            columns = [col[0] for col in cur.description]
            trades = [dict(zip(columns, row)) for row in cur.fetchall()]

            for trade in trades:
                if trade.get("initial_stop_loss") is None and trade.get("stop_loss") is not None:
                    trade["initial_stop_loss"] = trade["stop_loss"]
                    cur.execute(
                        "UPDATE trade_setups SET initial_stop_loss = %s WHERE id = %s;",
                        (trade["stop_loss"], trade["id"]),
                    )
            conn.commit()
            return trades
    finally:
        release_db_connection(conn)


def _update_trade_extreme_sync(trade_id: int, new_high: Any, new_low: Any) -> None:
    conn = get_db_connection()
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE trade_setups
                SET highest_price = COALESCE(%s, highest_price),
                    lowest_price = COALESCE(%s, lowest_price),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'EXECUTED';
            """, (new_high, new_low, trade_id))
            conn.commit()
    finally:
        release_db_connection(conn)


def _update_trade_sl_sync(trade_id: int, new_sl: float, new_high: Any, new_low: Any, new_state: str) -> None:
    conn = get_db_connection()
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE trade_setups
                SET stop_loss = %s,
                    trailing_stop_price = %s,
                    highest_price = COALESCE(%s, highest_price),
                    lowest_price = COALESCE(%s, lowest_price),
                    trade_state = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'EXECUTED';
            """, (round(new_sl, 6), round(new_sl, 6), new_high, new_low, new_state, trade_id))
            conn.commit()
    finally:
        release_db_connection(conn)


async def dynamic_trade_management_loop():
    logger.info(
        f"Starting Dynamic Structural + Chandelier Trailing Stop Loop "
        f"(Timeframe: {TIMEFRAME} | Activation: {trade_manager.trail_activation_r}R | Trail: {trade_manager.trailing_mult}x ATR)."
    )
    while True:
        try:
            active_trades = await asyncio.to_thread(_fetch_active_trades_sync)
            for trade in active_trades:
                trade_id = trade["id"]
                pair = trade["pair"]
                pos_qty = float(trade.get("position_size", 0.0))

                df_active = await asyncio.to_thread(fetch_klines, symbol=pair, interval=TIMEFRAME, limit=250)
                if df_active is None or df_active.empty or len(df_active) < 50:
                    logger.warning(f"[{pair}] Kline data insufficient for active trade #{trade_id}. Skipping.")
                    continue

                df_ind = precompute_indicators(df_active)
                latest_candle = df_ind.iloc[-1].to_dict()
                live_pos = await executor.get_futures_position_async(pair)

                result = trade_manager.process_trade(trade, latest_candle, live_pos_info=live_pos)
                action = result.get("action", "HOLD")

                if action == "UPDATE_EXTREME":
                    await asyncio.to_thread(
                        _update_trade_extreme_sync,
                        trade_id,
                        result.get("highest_price"),
                        result.get("lowest_price"),
                    )

                elif action == "UPDATE_SL":
                    new_sl = result.get("new_sl")
                    if new_sl is not None and new_sl > 0:
                        new_state = result.get("new_state", "TRAILING")
                        sl_updated = await asyncio.to_thread(
                            executor.set_position_trading_stop,
                            pair,
                            new_sl,
                            None,
                            None,
                            trade["direction"],
                        )
                        if sl_updated:
                            await asyncio.to_thread(
                                _update_trade_sl_sync,
                                trade_id,
                                new_sl,
                                result.get("highest_price"),
                                result.get("lowest_price"),
                                new_state,
                            )
                            msg = result.get("msg", f"[{pair}] Stop updated to ${new_sl:.5f}") + " (Bybit SL Synced)"
                            await asyncio.to_thread(send_telegram_notification, msg)

                elif action == "SYNC_CLOSED_FROM_EXCHANGE":
                    logger.info(f"[{pair}] Trade #{trade_id} detected closed on exchange; triggering reconciler.")
                    await event_bus.publish("EXECUTION_EVENT", {
                        "symbol": pair, "order_status": "Filled", "exec_type": "Trade"
                    })

                elif action in ["EXECUTE_CLOSE_SL", "EXECUTE_CLOSE_TP"]:
                    target_exit = result.get("target_price", float(latest_candle.get("close")))
                    close_res = await asyncio.to_thread(
                        executor.close_live_position_bybit, pair, pos_qty, target_exit, action
                    )
                    actual_exit_price = float(close_res.get("exit_price", target_exit))
                    created_at = trade.get("created_at")
                    since_ms = int(created_at.timestamp() * 1000) if hasattr(created_at, "timestamp") else None
                    real_closed_pnl, real_fee, verified_exit = await asyncio.to_thread(
                        executor.fetch_real_closed_pnl, pair, since_ms
                    )
                    if verified_exit > 0:
                        actual_exit_price = verified_exit
                    est_fees = real_fee if real_fee > 0 else (
                        (float(trade["entry_price"]) + actual_exit_price) * pos_qty * 0.00055
                    )
                    acct_bal = float(trade.get("account_balance") or FALLBACK_BALANCE)
                    pnl_usd, pnl_pct, outcome = calculate_pnl(
                        trade["direction"],
                        float(trade["entry_price"]),
                        actual_exit_price,
                        pos_qty,
                        acct_bal,
                        total_fees=est_fees,
                        exchange_closed_pnl=real_closed_pnl,
                    )
                    await asyncio.to_thread(
                        finalize_trade_in_db, trade_id, actual_exit_price, pnl_usd, pnl_pct, outcome, est_fees
                    )
                    await asyncio.to_thread(
                        send_telegram_notification,
                        f"🔴 POSITION CLOSED ({action})\n\n"
                        f"Trade ID: #{trade_id}\n"
                        f"Symbol: {pair}\n"
                        f"Actual Fill Exit: ${actual_exit_price:.5f}\n"
                        f"Net PnL: ${pnl_usd:.2f} ({pnl_pct:.2f}%) [Fees: ${est_fees:.2f}]"
                    )
        except Exception as e:
            logger.error(f"Error in dynamic trade management loop: {e}")
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


def _get_open_portfolio_summary_sync() -> Dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"total": 0, "longs": 0, "shorts": 0, "pairs": set()}
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT pair, UPPER(direction)
                FROM trade_setups
                WHERE status = 'EXECUTED' AND trade_state != 'CLOSED';
            """)
            rows = cur.fetchall()
            pairs = {normalize_symbol(r[0]) for r in rows}
            longs = sum(1 for r in rows if r[1] in ("BUY", "LONG"))
            shorts = sum(1 for r in rows if r[1] in ("SELL", "SHORT"))
            return {"total": len(rows), "longs": longs, "shorts": shorts, "pairs": pairs}
    finally:
        release_db_connection(conn)


async def strategy_evaluation_loop():
    logger.info(f"Bybit Futures 4H Donchian Breakout Evaluator initialized (Timeframe: {TIMEFRAME}).")
    while True:
        try:
            watchlist = load_vetted_watchlist()
            expected_closed_ts = _expected_latest_closed_bar_ts(TIMEFRAME)

            # Skip REST kline polling completely if every watchlist symbol was already evaluated for the latest closed bar
            pending_symbols = [
                sym for sym in watchlist
                if last_evaluated_bar_ts.get(normalize_symbol(sym)) is None
                or last_evaluated_bar_ts[normalize_symbol(sym)] < expected_closed_ts
            ]
            if not pending_symbols:
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"

            total_equity = await asyncio.to_thread(executor.fetch_total_usdt_equity)
            if total_equity < 0 and not is_paper_mode:
                logger.warning("Could not fetch live Bybit wallet equity due to API error. Skipping scan cycle.")
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            active_equity = total_equity if total_equity > 1.0 else (FALLBACK_BALANCE if is_paper_mode else 0.0)
            if active_equity <= 1.0:
                logger.warning(f"Insufficient account equity (${active_equity:.2f}). Skipping scan cycle.")
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            tripped = await asyncio.to_thread(check_daily_circuit_breaker, 3.0, active_equity)
            if tripped:
                logger.warning("Daily Circuit Breaker Triggered. Pausing strategy evaluations.")
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            portfolio_state = await asyncio.to_thread(_get_open_portfolio_summary_sync)
            if portfolio_state["total"] >= MAX_CONCURRENT_POSITIONS:
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            # Fetch BTC 4H macro regime once per closed bar (cached across 60s polls)
            if _btc_regime_cache["bar_ts"] is not None and _btc_regime_cache["bar_ts"] >= expected_closed_ts:
                btc_regime: Optional[str] = _btc_regime_cache["regime"]
            else:
                btc_klines = await asyncio.to_thread(fetch_klines, "BTC/USDT", TIMEFRAME, 250)
                if btc_klines is not None and len(btc_klines) > 210:
                    btc_closed_df = btc_klines.iloc[:-1]
                    btc_regime = compute_macro_regime(btc_closed_df)
                    _btc_regime_cache["bar_ts"] = btc_closed_df["timestamp"].iloc[-1]
                    _btc_regime_cache["regime"] = btc_regime
                else:
                    btc_regime = _btc_regime_cache["regime"]
                await asyncio.sleep(SYMBOL_FETCH_STAGGER_SEC)

            allocated_margin_per_trade = active_equity / max(MAX_CONCURRENT_POSITIONS, 1)

            for symbol in pending_symbols:
                if portfolio_state["total"] >= MAX_CONCURRENT_POSITIONS:
                    break

                norm_sym = normalize_symbol(symbol)
                if norm_sym in portfolio_state["pairs"]:
                    continue

                in_cooldown = await asyncio.to_thread(check_asset_cooldown, symbol)
                if in_cooldown:
                    continue

                df_klines = await asyncio.to_thread(fetch_klines, symbol, TIMEFRAME, 300)
                await asyncio.sleep(SYMBOL_FETCH_STAGGER_SEC)

                if df_klines is None or df_klines.empty or len(df_klines) < 215:
                    continue

                closed_candle_df = df_klines.iloc[:-1]
                latest_closed_ts = closed_candle_df["timestamp"].iloc[-1]

                if last_evaluated_bar_ts.get(norm_sym) == latest_closed_ts:
                    continue

                last_evaluated_bar_ts[norm_sym] = latest_closed_ts
                cfg = load_symbol_config(symbol)
                signal = evaluate_signals(
                    df=closed_candle_df,
                    symbol=symbol,
                    account_balance=active_equity,
                    risk_pct=cfg.get("risk_pct", ACCOUNT_RISK_PCT),
                    use_ema_200_filter=cfg.get("use_ema_200_filter", True),
                    use_btc_regime_filter=cfg.get("use_btc_regime_filter", True),
                    long_only=cfg.get("long_only", True),
                    btc_oracle_only=cfg.get("btc_oracle_only", True),
                    custom_atr_mult=cfg.get("atr_sl_multiplier", 2.5),
                    leverage=cfg.get("leverage", 5),
                    btc_regime=btc_regime,
                )
                action = signal.get("action", "HOLD")
                reason = signal.get("reason", "No reason provided")
                logger.info(
                    f"[{symbol}] Live: {df_klines['close'].iloc[-1]:.4f} | BTC Regime: {btc_regime or 'N/A'} | "
                    f"Action: {action} | {reason}"
                )

                if action in ["BUY", "LONG", "SELL", "SHORT"]:
                    is_long_sig = action in ("BUY", "LONG")
                    if is_long_sig and portfolio_state["longs"] >= MAX_SAME_DIRECTION_POSITIONS:
                        logger.info(f"[{symbol}] Skipping LONG signal: directional cap ({MAX_SAME_DIRECTION_POSITIONS}) full.")
                        continue
                    if (not is_long_sig) and portfolio_state["shorts"] >= MAX_SAME_DIRECTION_POSITIONS:
                        logger.info(f"[{symbol}] Skipping SHORT signal: directional cap ({MAX_SAME_DIRECTION_POSITIONS}) full.")
                        continue

                    raw_sl = float(signal.get("stop_loss") or 0.0)
                    raw_symbol = signal.get("symbol") or symbol
                    await event_bus.publish("TRADE_SIGNAL", {
                        "pair": raw_symbol,
                        "symbol": raw_symbol,
                        "direction": action,
                        "side": action,
                        "entry_price": float(signal.get("entry_price", 0.0)),
                        "stop_loss": raw_sl,
                        "sl_price": raw_sl,
                        "take_profit": 0.0,
                        "tp_price": 0.0,
                        "trailing_atr_mult": float(signal.get("trailing_atr_mult", ATR_TRAIL_MULTIPLIER)),
                        "trail_activation_r": float(TRAIL_ACTIVATION_R),
                        "amount_usd": allocated_margin_per_trade,
                        "account_balance": active_equity,
                        "leverage": cfg.get("leverage", 5),
                        "risk_pct": float(cfg.get("risk_pct", ACCOUNT_RISK_PCT)),
                    })

                    portfolio_state["pairs"].add(norm_sym)
                    portfolio_state["total"] += 1
                    if is_long_sig:
                        portfolio_state["longs"] += 1
                    else:
                        portfolio_state["shorts"] += 1
        except Exception as e:
            logger.error(f"Error in strategy loop: {e}")
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def reconciler_background_task(exec_engine):
    exec_queue: asyncio.Queue = asyncio.Queue()

    async def on_execution_event(payload):
        await exec_queue.put(payload)

    event_bus.subscribe("EXECUTION_EVENT", on_execution_event)
    safety_interval = 300
    while True:
        try:
            try:
                event_payload = await asyncio.wait_for(exec_queue.get(), timeout=safety_interval)
                logger.info(
                    f"[Event-Driven] Triggering reconciliation via WS execution event ({event_payload.get('symbol')})."
                )
            except asyncio.TimeoutError:
                logger.info("[Safety Check] Running scheduled background position reconciliation...")
            reconciled_count = await asyncio.to_thread(reconcile_open_trades, exec_engine)
            if reconciled_count > 0:
                logger.info(f"Reconciliation finished: {reconciled_count} record(s) healed/updated.")
        except Exception as rec_err:
            logger.error(f"Reconciler task error: {rec_err}")
        await asyncio.sleep(10)


async def main():
    logger.info("Starting Bybit Futures Event-Driven Engine (4H Donchian Breakout + Structural/Chandelier Trail)...")
    init_db_pool()
    ensure_schema_updated()

    logger.info("[Startup Reconciliation] Syncing DB state with live Bybit positions before strategy loop...")
    try:
        initial_reconciled = await asyncio.to_thread(reconcile_open_trades, executor)
        logger.info(f"[Startup Reconciliation] Complete: {initial_reconciled} record(s) healed/adopted.")
    except Exception as startup_rec_err:
        logger.error(f"[Startup Reconciliation] Warning during boot sync: {startup_rec_err}")

    from ws_engine import UnifiedWebSocketEngine
    initial_watchlist = load_vetted_watchlist()
    ws_engine = UnifiedWebSocketEngine(
        symbols=initial_watchlist,
        is_testnet=BYBIT_TESTNET,
        api_key=BYBIT_API_KEY,
        api_secret=BYBIT_SECRET_KEY,
    )
    await asyncio.gather(
        ws_engine.start(),
        state_machine.run(),
        strategy_evaluation_loop(),
        dynamic_trade_management_loop(),
        reconciler_background_task(executor),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bybit Futures Trading Agent shut down cleanly.")
        sys.exit(0)