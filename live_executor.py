import asyncio
import logging
import os
import time
from typing import Dict, Any, Optional, Tuple, List

import ccxt
import ccxt.async_support as ccxt_async

from config import BYBIT_API_KEY, BYBIT_SECRET_KEY, BYBIT_TESTNET
from common import (
    get_db_connection,
    release_db_connection,
    finalize_trade_in_db,
    calculate_pnl,
    normalize_symbol,
    logger,
)
from event_bus import event_bus
from strategy import fetch_klines

BYBIT_WS_URL = (
    "wss://stream-testnet.bybit.com/v5/public/linear"
    if BYBIT_TESTNET
    else "wss://stream.bybit.com/v5/public/linear"
)

POLL_INTERVAL_SECONDS = 10
MIN_DUST_THRESHOLD = 0.001
MAX_SLIPPAGE_PCT = 0.002
MAX_ALLOWED_SPREAD_PCT = 0.003

ENTRY_TOLERANCE_PCT_LIVE = 0.003
ENTRY_TOLERANCE_PCT_TESTNET = 0.03

USE_MAKER_ORDERS = os.getenv("USE_MAKER_ORDERS", "false").lower() == "true"

SL_VERIFY_MAX_ATTEMPTS_LIVE = 8
SL_VERIFY_MAX_ATTEMPTS_TESTNET = 20
SL_API_MAX_RETRIES = 3
MAX_SL_TO_LIQ_RATIO = 0.70


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


# Normalized symbol -> active virtual paper OCO bracket
PAPER_OCO_REGISTRY: Dict[str, Dict[str, Any]] = {}


def execute_virtual_paper_trade(
    symbol: str,
    direction: str,
    amount_usd: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    account_balance: float,
    risk_pct: float,
    is_market_order: bool = True
) -> dict:
    """
    Simulates paper execution using live WebSocket prices,
    injecting 2 ticks of adverse slippage, subtracting fees, and registering normalized OCO brackets.
    """
    dir_clean = direction.upper()
    is_long = dir_clean in ["BUY", "LONG"]

    tick_size = 0.0001 if entry_price < 10 else 0.01
    slip_penalty = tick_size * 2

    if is_long:
        fill_price = entry_price + slip_penalty if is_market_order else entry_price
    else:
        fill_price = entry_price - slip_penalty if is_market_order else entry_price

    risk_amount = account_balance * (risk_pct / 100.0)
    sl_distance = abs(fill_price - stop_loss) if stop_loss > 0 else fill_price * 0.02
    position_size = risk_amount / sl_distance if sl_distance > 0 else 0.0

    fee_rate = 0.00055 if is_market_order else 0.0002
    entry_fee = fill_price * position_size * fee_rate
    order_id = f"paper_{int(time.time() * 1000)}"

    norm_key = normalize_symbol(symbol)
    if norm_key and (stop_loss > 0 or take_profit > 0):
        PAPER_OCO_REGISTRY[norm_key] = {
            "symbol": symbol,
            "order_id": order_id,
            "direction": dir_clean,
            "is_long": is_long,
            "entry_price": fill_price,
            "position_size": position_size,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "account_balance": account_balance,
            "created_at": time.time(),
        }
        logger.info(f"[{symbol}] [PAPER OCO] Registered simulated bracket -> SL: ${stop_loss} | TP: ${take_profit}")

    return {
        "status": "SUCCESS",
        "fill_price": round(fill_price, 5),
        "executed_qty": round(position_size, 6),
        "stop_loss_attached": stop_loss > 0,
        "estimated_fee": round(entry_fee, 4),
        "order_id": order_id,
    }


def evaluate_paper_oco_tick(symbol: str, current_tick_price: float) -> bool:
    """
    Evaluates real-time WebSocket tick prices against active virtual paper OCO orders.
    Returns True if a bracket triggered and closed.
    """
    norm_key = normalize_symbol(symbol)
    if not norm_key or norm_key not in PAPER_OCO_REGISTRY or current_tick_price <= 0:
        return False

    pos = PAPER_OCO_REGISTRY[norm_key]
    is_long = pos["is_long"]
    sl = pos["stop_loss"]
    tp = pos["take_profit"]

    hit_sl = (is_long and sl > 0 and current_tick_price <= sl) or (not is_long and sl > 0 and current_tick_price >= sl)
    hit_tp = (is_long and tp > 0 and current_tick_price >= tp) or (not is_long and tp > 0 and current_tick_price <= tp)

    if not (hit_sl or hit_tp):
        return False

    exit_price = sl if hit_sl else tp
    outcome_type = "STOP_LOSS" if hit_sl else "TAKE_PROFIT"
    logger.info(
        f"[{symbol}] [PAPER OCO TRIGGERED] Price ${current_tick_price} breached "
        f"{outcome_type} (${exit_price}). Closing virtual position."
    )

    PAPER_OCO_REGISTRY.pop(norm_key, None)

    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id FROM trade_setups 
                    WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s 
                      AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                    ORDER BY id DESC LIMIT 1;
                """, (norm_key,))
                row = cur.fetchone()
                if row:
                    trade_id = row[0]
                    est_fees = (pos["entry_price"] + exit_price) * pos["position_size"] * 0.00055
                    pnl_usd, pnl_pct, outcome = calculate_pnl(
                        direction=pos["direction"],
                        entry_price=pos["entry_price"],
                        current_price=exit_price,
                        quantity=pos["position_size"],
                        account_balance=pos["account_balance"],
                        total_fees=est_fees,
                    )
                    finalize_trade_in_db(
                        trade_id=trade_id,
                        exit_price=exit_price,
                        pnl_usd=pnl_usd,
                        pnl_pct=pnl_pct,
                        outcome=outcome,
                        fee_usd=est_fees,
                    )
        except Exception as e:
            logger.error(f"Failed to finalize paper OCO trade in DB: {e}")
        finally:
            release_db_connection(conn)
    return True


def resolve_and_verify_symbol(exchange: ccxt.Exchange, base_symbol: str, quote_symbol: str = "USDT") -> str:
    """Dynamically resolves CCXT unified symbol notation across Mainnet and Testnet environments."""
    if not exchange.markets:
        exchange.load_markets()

    candidates = [
        f"{base_symbol}/{quote_symbol}:{quote_symbol}",
        f"{base_symbol}/{quote_symbol}",
    ]

    for candidate in candidates:
        if candidate in exchange.markets and exchange.markets[candidate].get("active", True):
            return candidate

    for key, market in exchange.markets.items():
        if key.startswith(f"{base_symbol}/{quote_symbol}") and market.get("active", True):
            return key

    return f"{base_symbol}/{quote_symbol}:{quote_symbol}"


def format_ccxt_futures_symbol(symbol: str, exchange: Optional[ccxt.Exchange] = None) -> str:
    if not symbol:
        return ""

    clean_base = symbol.split(":")[0]
    raw = clean_base.replace("/", "").replace("_", "").replace("-", "").upper()
    if raw.endswith("USDTUSDT"):
        raw = raw[:-4]

    if raw.endswith("USDT"):
        base_symbol = raw[:-4]
        quote_symbol = "USDT"
    elif raw.endswith("USDC"):
        base_symbol = raw[:-4]
        quote_symbol = "USDC"
    else:
        base_symbol = raw
        quote_symbol = "USDT"

    if exchange is not None:
        try:
            return resolve_and_verify_symbol(exchange, base_symbol, quote_symbol)
        except Exception as e:
            logger.warning(f"Failed to resolve market via exchange: {e}. Falling back to default format.")

    if hasattr(exchange, "sandboxMode") and exchange.sandboxMode:
        return f"{base_symbol}/{quote_symbol}"

    return f"{base_symbol}/{quote_symbol}:{quote_symbol}"


class BybitFuturesLiveExecutor:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        api_key = "" if is_paper_mode else BYBIT_API_KEY
        secret_key = "" if is_paper_mode else BYBIT_SECRET_KEY

        self.exchange = ccxt.bybit({
            "apiKey": api_key,
            "secret": secret_key,
            "enableRateLimit": True,
            "options": {
                "defaultType": "linear",
                "fetchMarkets": {"types": ["linear"]},
                "recvWindow": 20000,
                "adjustForTimeDifference": True,
            },
        })

        self.public_exchange = ccxt.bybit({
            "enableRateLimit": True,
            "options": {"defaultType": "linear", "fetchMarkets": {"types": ["linear"]}},
        })

        self.exchange.set_sandbox_mode(bool(BYBIT_TESTNET))
        self.public_exchange.set_sandbox_mode(bool(BYBIT_TESTNET))

        try:
            self.exchange.load_markets()
            self.public_exchange.load_markets()
        except Exception as e:
            logger.warning(f"Could not load market structures at startup: {e}")

        self.position_mode = "MergedSingle"
        if not is_paper_mode and api_key and secret_key:
            try:
                acct_info = self.exchange.private_get_v5_account_info()
                result = acct_info.get("result", {}) if isinstance(acct_info, dict) else {}
                self.position_mode = result.get("positionMode", "MergedSingle")
                logger.info(f"Bybit account position mode locked: {self.position_mode}")
            except Exception as e:
                logger.warning(f"Could not determine account position mode at startup, defaulting to MergedSingle: {e}")
        else:
            logger.info("Running in Keyless/Paper Mode: Skipping private account initialization.")

    def resolve_symbol(self, symbol: str) -> str:
        if not symbol:
            return ""

        if isinstance(self.config, dict):
            symbols_map = self.config.get("symbols", {})
            if symbol in symbols_map:
                mapped = symbols_map[symbol]
                if isinstance(mapped, dict):
                    mapped = mapped.get("bybit", mapped.get("binance", symbol))
                symbol = str(mapped)

        clean_base = symbol.split(":")[0]
        raw = clean_base.replace("/", "").replace("_", "").replace("-", "").upper()
        if raw.endswith("USDTUSDT"):
            raw = raw[:-4]

        base_symbol = raw[:-4] if raw.endswith("USDT") else raw
        quote_symbol = "USDT"

        try:
            return resolve_and_verify_symbol(self.exchange, base_symbol, quote_symbol)
        except Exception as e:
            logger.warning(f"[{symbol}] Symbol resolution fallback: {e}")
            return format_ccxt_futures_symbol(symbol, self.exchange)

    def format_ccxt_futures_symbol(self, symbol: str) -> str:
        return self.resolve_symbol(symbol)

    def validate_sl_vs_liquidation_distance(
        self,
        symbol: str,
        is_long: bool,
        ref_price: float,
        stop_loss: float,
        leverage: float,
    ) -> Tuple[bool, str]:
        if stop_loss <= 0:
            return False, f"[{symbol}] Order Rejected: Leveraged futures order requires a positive Stop Loss."
        if ref_price <= 0:
            return False, f"[{symbol}] Invalid reference price (${ref_price})."

        lev = max(safe_float(leverage, 5.0), 1.0)
        sl_distance_pct = abs(ref_price - stop_loss) / ref_price
        max_safe_sl_pct = MAX_SL_TO_LIQ_RATIO / lev

        if is_long and stop_loss >= ref_price:
            return False, f"[{symbol}] Invalid LONG SL (${stop_loss:.6f}) >= ref price (${ref_price:.6f})"
        if (not is_long) and stop_loss <= ref_price:
            return False, f"[{symbol}] Invalid SHORT SL (${stop_loss:.6f}) <= ref price (${ref_price:.6f})"

        if sl_distance_pct > max_safe_sl_pct:
            msg = (
                f"[{symbol}] Order Rejected: SL distance ({sl_distance_pct * 100:.2f}%) exceeds "
                f"safe {lev:.0f}x isolated liquidation cap ({max_safe_sl_pct * 100:.2f}%)."
            )
            logger.error(msg)
            return False, msg

        return True, "SL distance within safe pre-liquidation threshold."

    def _get_position_idx(self, ccxt_symbol: str, direction: str) -> int:
        if self.position_mode == "MergedSingle":
            return 0
        clean_dir = str(direction or "").upper()
        return 1 if clean_dir in ("BUY", "LONG") else 2

    def fetch_real_closed_pnl(self, symbol: str, since_ms: Optional[int] = None) -> tuple:
        """
        Queries Bybit /v5/position/closed-pnl filtered by trade creation timestamp (since_ms)
        so older historical trades on the same symbol are never misattributed.
        """
        real_closed_pnl = None
        real_fee = 0.0
        avg_exit_price = 0.0
        try:
            formatted_symbol = normalize_symbol(symbol)
            params: Dict[str, Any] = {"category": "linear", "symbol": formatted_symbol, "limit": 20}
            if since_ms is not None and since_ms > 0:
                params["startTime"] = max(int(since_ms) - 5000, 0)

            resp = self.exchange.private_get_v5_position_closed_pnl(params)
            records = resp.get("result", {}).get("list", []) or []
            for rec in records:
                rec_time = int(rec.get("updatedTime") or rec.get("createdTime") or 0)
                if since_ms is not None and since_ms > 0 and rec_time > 0 and rec_time < (since_ms - 5000):
                    continue
                raw_pnl = rec.get("closedPnl")
                real_closed_pnl = safe_float(raw_pnl, None) if raw_pnl not in (None, "") else None
                real_fee = abs(safe_float(rec.get("openFee"), 0.0)) + abs(safe_float(rec.get("closeFee"), 0.0))
                avg_exit_price = safe_float(rec.get("avgExitPrice"), 0.0)
                break
        except Exception as e:
            logger.warning(f"[{symbol}] fetch_real_closed_pnl error: {e}")

        return real_closed_pnl, real_fee, avg_exit_price

    def fetch_recent_executions(self, symbol: str, lookback_ms: int = 300_000) -> List[Dict[str, Any]]:
        try:
            formatted = normalize_symbol(symbol)
            since = int((time.time() - lookback_ms / 1000) * 1000)
            resp = self.exchange.private_get_v5_execution_list({
                "category": "linear",
                "symbol": formatted,
                "startTime": since,
                "limit": 50,
            })
            return resp.get("result", {}).get("list", []) or []
        except Exception as e:
            logger.warning(f"[{symbol}] execution/list lookup failed: {e}")
            return []

    def _recompute_fill_from_trades(self, ccxt_symbol: str, order_id: Optional[str]) -> Tuple[float, float]:
        """Queries recent user executions matching order_id so IOC fills are never missed."""
        if not order_id:
            return 0.0, 0.0
        try:
            trades = self.exchange.fetch_my_trades(ccxt_symbol, limit=15)
            recent = [t for t in trades if str(t.get("order")) == str(order_id)]
            if recent:
                total_cost = sum(safe_float(t.get("price"), 0.0) * safe_float(t.get("amount"), 0.0) for t in recent)
                total_qty = sum(safe_float(t.get("amount"), 0.0) for t in recent)
                avg_price = (total_cost / total_qty) if total_qty > 0 else 0.0
                return total_qty, avg_price
        except Exception as e:
            logger.debug(f"[{ccxt_symbol}] fetch_my_trades lookup warning for order {order_id}: {e}")
        return 0.0, 0.0

    def _verify_sl(
        self,
        ccxt_symbol: str,
        formatted_sl: float,
        target_sl: Optional[float],
    ) -> bool:
        if not target_sl or target_sl <= 0:
            return True

        max_attempts = SL_VERIFY_MAX_ATTEMPTS_TESTNET if BYBIT_TESTNET else SL_VERIFY_MAX_ATTEMPTS_LIVE
        last_live_sl = 0.0
        raw_symbol = normalize_symbol(ccxt_symbol)

        for attempt in range(max_attempts):
            time.sleep(0.5 + (attempt * 0.25))
            try:
                resp = self.exchange.private_get_v5_position_list({
                    "category": "linear", "symbol": raw_symbol
                })
                entries = resp.get("result", {}).get("list", [])
                for p in entries:
                    size = safe_float(p.get("size", 0))
                    if size > MIN_DUST_THRESHOLD:
                        live_sl = safe_float(p.get("stopLoss", 0))
                        last_live_sl = live_sl
                        if live_sl > 0 and abs(live_sl - formatted_sl) / max(formatted_sl, 1e-9) < 0.01:
                            logger.info(
                                f"[SL VERIFIED] {ccxt_symbol} SL=${live_sl} "
                                f"confirmed on exchange (attempt {attempt + 1}/{max_attempts})."
                            )
                            return True
            except Exception as verify_err:
                logger.debug(f"[{ccxt_symbol}] SL verification attempt {attempt + 1} failed: {verify_err}")

        logger.error(
            f"[SL VERIFY FAILED] {ccxt_symbol} expected ${formatted_sl}, "
            f"exchange reports ${last_live_sl} after {max_attempts} attempts."
        )
        return False

    def set_position_trading_stop(
        self,
        symbol: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        position_idx: Optional[int] = None,
        direction: str = "",
    ) -> bool:
        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            norm_key = normalize_symbol(symbol)
            if norm_key in PAPER_OCO_REGISTRY:
                if stop_loss is not None and stop_loss > 0:
                    PAPER_OCO_REGISTRY[norm_key]["stop_loss"] = float(stop_loss)
                if take_profit is not None and take_profit >= 0:
                    PAPER_OCO_REGISTRY[norm_key]["take_profit"] = float(take_profit)
            logger.info(f"[{symbol}] Paper mode active: Synced SL=${stop_loss} / TP=${take_profit}.")
            return True

        try:
            if not self.exchange.markets:
                try:
                    self.exchange.load_markets(True)
                except Exception as load_err:
                    logger.warning(f"Failed to load CCXT markets on demand: {load_err}")

            ccxt_symbol = self.format_ccxt_futures_symbol(symbol)
            formatted_symbol = normalize_symbol(ccxt_symbol)

            if position_idx is None:
                position_idx = self._get_position_idx(ccxt_symbol, direction)

            params: Dict[str, Any] = {
                "category": "linear",
                "symbol": formatted_symbol,
                "tpslMode": "Full",
                "positionIdx": position_idx,
                "slTriggerBy": "LastPrice",
                "tpTriggerBy": "LastPrice",
            }

            if stop_loss is not None and stop_loss > 0:
                formatted_sl = safe_float(self.exchange.price_to_precision(ccxt_symbol, stop_loss))
                params["stopLoss"] = str(formatted_sl)
                params["slOrderType"] = "Market"
            else:
                formatted_sl = 0.0

            if take_profit is not None:
                if take_profit > 0:
                    formatted_tp = safe_float(self.exchange.price_to_precision(ccxt_symbol, take_profit))
                    params["takeProfit"] = str(formatted_tp)
                    params["tpOrderType"] = "Market"
                else:
                    params["takeProfit"] = "0"

            candidates = [
                "private_post_v5_position_trading_stop",
                "private_linear_post_v5_position_trading_stop",
                "privatePostV5PositionTradingStop",
            ]
            method = None
            for name in candidates:
                if hasattr(self.exchange, name):
                    method = getattr(self.exchange, name)
                    break

            if method is None:
                logger.critical(f"[{symbol}] FATAL: No CCXT trading_stop method found.")
                return False

            for api_attempt in range(SL_API_MAX_RETRIES):
                try:
                    response = method(params)
                except Exception as api_err:
                    logger.warning(f"[{symbol}] trading-stop API attempt {api_attempt + 1} raised: {api_err}")
                    response = None

                if isinstance(response, dict) and response.get("retCode") in (0, 34040):
                    if formatted_sl <= 0 or self._verify_sl(ccxt_symbol, formatted_sl, stop_loss):
                        logger.info(f"[{symbol}] Confirmed SL (${stop_loss}) / TP (${take_profit}) on Bybit.")
                        return True
                    logger.warning(
                        f"[{symbol}] trading-stop retCode=0 but verification failed "
                        f"(attempt {api_attempt + 1}/{SL_API_MAX_RETRIES}). Retrying..."
                    )
                else:
                    ret_code = response.get("retCode") if isinstance(response, dict) else "N/A"
                    ret_msg = response.get("retMsg") if isinstance(response, dict) else "N/A"
                    logger.error(f"[SL SET ERROR] {formatted_symbol} | retCode: {ret_code} | retMsg: {ret_msg}")

                time.sleep(1.0 + api_attempt)

            return False
        except Exception as e:
            logger.exception(f"[SL SET EXCEPTION] Failed to set Stop Loss for {symbol}: {e}")
            return False

    async def fetch_ticker_direct_async(self, symbol: str) -> float:
        ccxt_symbol = self.format_ccxt_futures_symbol(symbol)
        async_public = ccxt_async.bybit({"enableRateLimit": True, "options": {"defaultType": "linear"}})
        try:
            if BYBIT_TESTNET:
                async_public.set_sandbox_mode(True)
            ticker = await async_public.fetch_ticker(ccxt_symbol)
            return safe_float(ticker.get("last") or ticker.get("close"))
        except Exception as e:
            logger.error(f"[{ccxt_symbol}] Direct async ticker fetch error: {e}")
            return 0.0
        finally:
            await async_public.close()

    async def fetch_tickers_batch_async(self, symbols: List[str]) -> Dict[str, float]:
        formatted_symbols = [self.format_ccxt_futures_symbol(s) for s in symbols]
        async_public = ccxt_async.bybit({"enableRateLimit": True, "options": {"defaultType": "linear"}})
        try:
            if BYBIT_TESTNET:
                async_public.set_sandbox_mode(True)
            tickers = await async_public.fetch_tickers(formatted_symbols)
            price_map = {}
            for sym_raw, ccxt_sym in zip(symbols, formatted_symbols):
                ticker = tickers.get(ccxt_sym, {})
                price_map[sym_raw] = safe_float(ticker.get("last") or ticker.get("close"))
            return price_map
        except Exception as e:
            logger.error(f"Batch async ticker fetch error: {e}")
            return {s: 0.0 for s in symbols}
        finally:
            await async_public.close()

    def fetch_ticker_data(self, symbol: str) -> Dict[str, Any]:
        ccxt_symbol = self.format_ccxt_futures_symbol(symbol)
        try:
            ticker = self.public_exchange.fetch_ticker(ccxt_symbol)
            bid = safe_float(ticker.get("bid"))
            ask = safe_float(ticker.get("ask"))
            last = safe_float(ticker.get("last"))
            info = ticker.get("info", {}) or {}
            mark_price = safe_float(ticker.get("markPrice") or info.get("markPrice") or info.get("indexPrice"))

            if last > 0:
                exec_price = last
            elif bid > 0 and ask > 0:
                exec_price = (bid + ask) / 2.0
            else:
                exec_price = mark_price

            spread_pct = (ask - bid) / bid if (bid > 0 and ask > 0) else 0.0
            return {
                "exec_price": exec_price,
                "bid": bid,
                "ask": ask,
                "last": last,
                "mark_price": mark_price,
                "spread_pct": spread_pct,
            }
        except Exception as e:
            logger.error(f"[{ccxt_symbol}] Failed to fetch public ticker data: {e}")
            return {
                "exec_price": 0.0, "bid": 0.0, "ask": 0.0,
                "last": 0.0, "mark_price": 0.0, "spread_pct": 0.0,
            }

    def fetch_ticker_price(self, symbol: str) -> float:
        return self.fetch_ticker_data(symbol)["exec_price"]

    def validate_entry_price_deviation(
        self, symbol: str, strategy_entry_price: float, ticker_data: Dict[str, Any]
    ) -> Tuple[bool, str]:
        if strategy_entry_price <= 0:
            return True, "No strategy entry price specified; skipping deviation check."

        exec_price = ticker_data.get("exec_price", 0.0)
        mark_price = ticker_data.get("mark_price", 0.0)

        if exec_price <= 0:
            return False, f"[{symbol}] Invalid live execution price: {exec_price}"

        tolerance_pct = ENTRY_TOLERANCE_PCT_TESTNET if BYBIT_TESTNET else ENTRY_TOLERANCE_PCT_LIVE
        price_dev = abs(exec_price - strategy_entry_price) / strategy_entry_price

        if price_dev > tolerance_pct:
            msg = (
                f"[{symbol}] Execution Rejected: Live market price (${exec_price:.5f}) "
                f"deviates from Strategy Entry (${strategy_entry_price:.5f}) by {price_dev * 100:.2f}% "
                f"(Max allowed: {tolerance_pct * 100:.2f}% | Mark Price: ${mark_price:.5f})."
            )
            logger.error(msg)
            return False, msg

        return True, "Price deviation within accepted tolerance."

    async def get_futures_position_async(self, symbol: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self.get_futures_position, symbol)

    def get_futures_position(self, symbol: str) -> Dict[str, Any]:
        """
        Queries Bybit V5 /v5/position/list directly using normalized symbol ('SOLUSDT')
        so unified symbol suffix differences ('SOL/USDT' vs 'SOL/USDT:USDT') never cause
        false zero-contract reads.
        """
        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            norm_key = normalize_symbol(symbol)
            paper_pos = PAPER_OCO_REGISTRY.get(norm_key)
            if paper_pos:
                return {
                    "symbol": symbol,
                    "side": paper_pos["direction"],
                    "contracts": safe_float(paper_pos["position_size"]),
                    "entry_price": safe_float(paper_pos["entry_price"]),
                    "stop_loss": safe_float(paper_pos["stop_loss"]),
                    "take_profit": safe_float(paper_pos["take_profit"]),
                    "leverage": 5.0,
                    "unrealized_pnl": 0.0,
                    "error": False,
                }
            return {
                "symbol": symbol, "side": "NONE", "contracts": 0.0,
                "entry_price": 0.0, "stop_loss": 0.0, "take_profit": 0.0,
                "leverage": 1.0, "unrealized_pnl": 0.0, "error": False,
            }

        raw_symbol = normalize_symbol(symbol)
        try:
            resp = self.exchange.private_get_v5_position_list({
                "category": "linear",
                "symbol": raw_symbol,
            })
            entries = resp.get("result", {}).get("list", []) or []
            for p in entries:
                contracts = safe_float(p.get("size"), 0.0)
                if contracts > 0:
                    side_raw = str(p.get("side", "")).upper()
                    side = "LONG" if side_raw == "BUY" else ("SHORT" if side_raw == "SELL" else side_raw)
                    return {
                        "symbol": symbol,
                        "side": side,
                        "contracts": contracts,
                        "entry_price": safe_float(p.get("avgPrice"), 0.0),
                        "stop_loss": safe_float(p.get("stopLoss"), 0.0),
                        "take_profit": safe_float(p.get("takeProfit"), 0.0),
                        "leverage": safe_float(p.get("leverage"), 1.0),
                        "unrealized_pnl": safe_float(p.get("unrealisedPnl"), 0.0),
                        "position_idx": int(safe_float(p.get("positionIdx"), 0)),
                        "error": False,
                    }

            return {
                "symbol": symbol, "side": "NONE", "contracts": 0.0,
                "entry_price": 0.0, "stop_loss": 0.0, "take_profit": 0.0,
                "leverage": 1.0, "unrealized_pnl": 0.0, "error": False,
            }
        except Exception as e:
            logger.error(f"Failed to fetch futures position for {raw_symbol}: {e}")
            return {
                "symbol": symbol, "side": "NONE", "contracts": 0.0,
                "entry_price": 0.0, "stop_loss": 0.0, "take_profit": 0.0,
                "leverage": 1.0, "unrealized_pnl": 0.0, "error": True,
            }

    def fetch_total_usdt_equity(self) -> float:
        """
        Fetches TOTAL USDT account equity (including margin deployed in active positions)
        for accurate risk-per-trade sizing and daily circuit breaker thresholds.
        Returns -1.0 on API error so callers never trade blindly on fallback balances.
        """
        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            return float(os.getenv("ACCOUNT_BALANCE", 100.0))
        try:
            res = self.exchange.privateGetV5AccountWalletBalance({"accountType": "UNIFIED", "coin": "USDT"})
            list_data = res.get("result", {}).get("list", [])
            if list_data:
                total_eq = safe_float(list_data[0].get("totalEquity"), 0.0)
                for c in list_data[0].get("coin", []):
                    if c.get("coin") == "USDT":
                        coin_eq = safe_float(c.get("equity") or c.get("walletBalance"), 0.0)
                        if coin_eq > 0:
                            return coin_eq
                if total_eq > 0:
                    return total_eq

            balance = self.exchange.fetch_balance({"type": "linear"})
            usdt_total = safe_float(balance.get("USDT", {}).get("total", 0.0))
            if usdt_total == 0.0:
                usdt_total = safe_float(balance.get("total", {}).get("USDT", 0.0))
            return usdt_total
        except Exception as e:
            logger.error(f"Failed to fetch total USDT equity: {e}")
            return -1.0

    def fetch_available_usdt_balance(self) -> float:
        """Fetches FREE available USDT margin for new order margin verification."""
        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            return float(os.getenv("ACCOUNT_BALANCE", 100.0))
        try:
            balance = self.exchange.fetch_balance({"type": "linear"})
            usdt_free = safe_float(balance.get("USDT", {}).get("free", 0.0))
            if usdt_free == 0.0:
                usdt_free = safe_float(balance.get("free", {}).get("USDT", 0.0))
            if usdt_free > 0.0:
                return usdt_free

            res = self.exchange.privateGetV5AccountWalletBalance({"accountType": "UNIFIED", "coin": "USDT"})
            list_data = res.get("result", {}).get("list", [])
            if list_data:
                for c in list_data[0].get("coin", []):
                    if c.get("coin") == "USDT":
                        return safe_float(c.get("availableToWithdraw") or c.get("walletBalance") or 0.0)
            return 0.0
        except Exception as e:
            logger.error(f"Failed to fetch available USDT balance: {e}")
            return 0.0

    def get_available_usdt_balance(self) -> float:
        return self.fetch_available_usdt_balance()

    def execute_live_order(
        self,
        pair: str,
        direction: str = "BUY",
        entry_price: float = 0.0,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        amount_usd: float = 25.0,
        leverage: int = 5,
        account_balance: float = 100.0,
        risk_pct: float = 1.0,
    ) -> bool:
        clean_direction = direction.upper().strip()
        if clean_direction not in ["BUY", "LONG", "SELL", "SHORT"]:
            logger.warning(f"[{pair}] Invalid order direction: {clean_direction}")
            return False

        res = self.order_futures_bybit(
            symbol=pair,
            direction=clean_direction,
            amount_usd=amount_usd,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            leverage=leverage,
            account_balance=account_balance,
            risk_pct=risk_pct,
        )
        if res.get("status") == "SUCCESS":
            return True
        logger.error(f"[{pair}] Live Bybit futures order execution failed: {res.get('error') or res.get('reason')}")
        return False

    def execute_order_and_attach_sl(self, symbol: str, side: str, amount: float, target_sl: float) -> Dict[str, Any]:
        return self.order_futures_bybit(
            symbol=symbol, direction=side, amount_usd=amount, stop_loss=target_sl
        )

    def order_futures_bybit(
        self,
        symbol: str,
        direction: str,
        amount_usd: float,
        entry_price: float = 0.0,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        leverage: float = 5.0,
        account_balance: float = 100.0,
        risk_pct: float = 2.0,
    ) -> Dict[str, Any]:
        ccxt_symbol = self.format_ccxt_futures_symbol(symbol)
        dir_clean = direction.upper().strip()
        is_long = dir_clean in ["BUY", "LONG"]
        side = "buy" if is_long else "sell"

        pos_info = self.get_futures_position(ccxt_symbol)
        if pos_info.get("error"):
            logger.warning(f"[{symbol}] Guard Triggered: Could not verify existing position due to API error.")
            return {"status": "FAILED", "error": "API error checking position before entry"}

        if pos_info["contracts"] > MIN_DUST_THRESHOLD:
            logger.warning(
                f"[{symbol}] Guard Triggered: Active position exists ({pos_info['contracts']} {pos_info['side']})."
            )
            return {"status": "SKIPPED", "reason": "Active futures position detected on exchange"}

        available_usdt = self.fetch_available_usdt_balance()
        if available_usdt <= 1.0:
            return {"status": "FAILED", "error": f"Insufficient free USDT margin: ${available_usdt:.2f}"}

        ticker_data = self.fetch_ticker_data(ccxt_symbol)
        ref_price = (
            ticker_data["ask"]
            if (is_long and ticker_data["ask"] > 0)
            else ticker_data["bid"]
            if (not is_long and ticker_data["bid"] > 0)
            else ticker_data["exec_price"]
        )
        spread_pct = ticker_data["spread_pct"]

        if ref_price <= 0:
            return {"status": "FAILED", "error": "Invalid reference ticker price prior to execution"}

        is_valid_entry, dev_reason = self.validate_entry_price_deviation(symbol, entry_price, ticker_data)
        if not is_valid_entry:
            return {"status": "FAILED", "error": dev_reason}

        is_sl_safe, sl_liq_reason = self.validate_sl_vs_liquidation_distance(
            symbol=symbol,
            is_long=is_long,
            ref_price=ref_price,
            stop_loss=stop_loss,
            leverage=leverage,
        )
        if not is_sl_safe:
            return {"status": "FAILED", "error": sl_liq_reason}

        if spread_pct > MAX_ALLOWED_SPREAD_PCT and not BYBIT_TESTNET:
            logger.warning(f"[{symbol}] Order Rejected: High Spread ({spread_pct * 100:.3f}%).")
            return {"status": "FAILED", "error": f"Spread too high ({spread_pct * 100:.3f}%)"}

        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            ref_p = ref_price
            if ref_p <= 0:
                latest_df = fetch_klines(symbol, interval="15m", limit=5)
                ref_p = float(latest_df["close"].iloc[-1]) if not latest_df.empty else entry_price
            return execute_virtual_paper_trade(
                symbol=symbol,
                direction=direction,
                amount_usd=amount_usd,
                entry_price=ref_p,
                stop_loss=stop_loss,
                take_profit=take_profit,
                account_balance=account_balance,
                risk_pct=risk_pct,
                is_market_order=True,
            )

        try:
            self.exchange.set_margin_mode("isolated", ccxt_symbol, params={"category": "linear"})
            self.exchange.set_leverage(
                int(leverage),
                ccxt_symbol,
                params={
                    "category": "linear",
                    "buyLeverage": str(int(leverage)),
                    "sellLeverage": str(int(leverage)),
                },
            )
        except Exception as lev_err:
            if "110043" not in str(lev_err) and "110026" not in str(lev_err):
                logger.error(f"[{symbol}] FAILED to enforce margin mode/leverage: {lev_err}")
                pos_check_pre = self.get_futures_position(ccxt_symbol)
                actual_lev_pre = safe_float(pos_check_pre.get("leverage", 0), 0.0)
                if actual_lev_pre and abs(actual_lev_pre - leverage) > 0.5:
                    return {
                        "status": "FAILED",
                        "error": f"Leverage mismatch: requested {leverage}x, exchange reports {actual_lev_pre}x",
                    }

        risk_amount_usd = account_balance * (risk_pct / 100.0)
        sl_distance = abs(ref_price - stop_loss)
        target_contracts = risk_amount_usd / sl_distance

        effective_margin_cap = min(amount_usd, available_usdt * 0.95)
        required_margin = (target_contracts * ref_price) / leverage
        if required_margin > effective_margin_cap:
            logger.info(
                f"[{symbol}] Fixed-Risk margin (${required_margin:.2f}) capped by available/equal-weight cap (${effective_margin_cap:.2f})."
            )
            required_margin = effective_margin_cap
            target_contracts = (required_margin * leverage) / ref_price

        raw_qty = target_contracts
        trade_amount_usd = required_margin

        prefer_taker_due_to_momentum = False
        if entry_price > 0 and ref_price > 0:
            deviation_pct = abs(ref_price - entry_price) / entry_price
            if deviation_pct > 0.005:
                prefer_taker_due_to_momentum = True

        if USE_MAKER_ORDERS and not prefer_taker_due_to_momentum:
            try:
                tick_size = float(self.exchange.markets[ccxt_symbol]["precision"]["price"])
            except Exception:
                tick_size = 0.0

            book = self.fetch_ticker_data(ccxt_symbol)
            best_bid, best_ask = book["bid"], book["ask"]

            if is_long and best_bid > 0:
                limit_price = best_bid - tick_size if tick_size > 0 else best_bid * 0.9995
            elif not is_long and best_ask > 0:
                limit_price = best_ask + tick_size if tick_size > 0 else best_ask * 1.0005
            else:
                limit_price = ref_price

            if is_long and best_ask > 0 and limit_price >= best_ask:
                limit_price = best_ask - tick_size if tick_size > 0 else best_ask * 0.999
            if (not is_long) and best_bid > 0 and limit_price <= best_bid:
                limit_price = best_bid + tick_size if tick_size > 0 else best_bid * 1.001

            params: Dict[str, Any] = {"timeInForce": "PostOnly", "reduceOnly": False}
        else:
            limit_price = (
                ref_price * (1.0 + MAX_SLIPPAGE_PCT)
                if is_long
                else ref_price * (1.0 - MAX_SLIPPAGE_PCT)
            )
            params = {"timeInForce": "IOC", "reduceOnly": False}

        try:
            if not self.exchange.markets:
                self.exchange.load_markets(True)
            formatted_qty = safe_float(self.exchange.amount_to_precision(ccxt_symbol, raw_qty))
            formatted_limit_price = safe_float(self.exchange.price_to_precision(ccxt_symbol, limit_price))
        except Exception:
            formatted_qty = round(raw_qty, 4)
            formatted_limit_price = round(limit_price, 6)

        try:
            market_meta = self.exchange.market(ccxt_symbol)
            min_amount = safe_float(market_meta.get("limits", {}).get("amount", {}).get("min", 0.001))
            if formatted_qty < min_amount:
                return {"status": "FAILED", "error": f"Quantity ({formatted_qty}) below exchange minAmount ({min_amount})"}
        except Exception as lot_err:
            logger.warning(f"[{symbol}] Could not verify exchange minAmount limit: {lot_err}")

        target_sl = stop_loss
        formatted_sl = safe_float(self.exchange.price_to_precision(ccxt_symbol, target_sl))
        params["stopLoss"] = str(formatted_sl)
        params["slTriggerBy"] = "LastPrice"

        target_tp = 0.0
        formatted_tp = 0.0
        if take_profit > 0:
            if (is_long and take_profit > ref_price) or (not is_long and take_profit < ref_price):
                target_tp = take_profit
                formatted_tp = safe_float(self.exchange.price_to_precision(ccxt_symbol, target_tp))
                params["takeProfit"] = str(formatted_tp)
                params["tpTriggerBy"] = "LastPrice"

        if self.position_mode == "BothSide":
            params["positionIdx"] = self._get_position_idx(ccxt_symbol, dir_clean)

        logger.info(
            f"[{symbol}] Initiating Futures {side.upper()} (TIF={params.get('timeInForce', 'IOC')}): "
            f"Margin=${trade_amount_usd:.2f} @ {leverage}x ({formatted_qty} @ ${formatted_limit_price:.6f}) SL=${formatted_sl}"
        )

        try:
            try:
                order = self.exchange.create_order(
                    symbol=ccxt_symbol, type="limit", side=side,
                    amount=formatted_qty, price=formatted_limit_price, params=params
                )
            except ccxt.OrderImmediatelyFillable:
                params["timeInForce"] = "GTC"
                order = self.exchange.create_order(
                    symbol=ccxt_symbol, type="limit", side=side,
                    amount=formatted_qty, price=formatted_limit_price, params=params
                )

            order_id = order.get("id")
            final_order = order
            filled = safe_float(order.get("filled"), 0.0)
            avg_price = safe_float(order.get("average") or order.get("price"), 0.0)

            deadline = time.time() + (12.0 if params.get("timeInForce") == "IOC" else 20.0)
            while time.time() < deadline and filled <= 0:
                status = str(final_order.get("status", "")).lower()
                if status in ("closed", "canceled", "rejected", "expired") and filled > 0:
                    break
                time.sleep(1.0)
                try:
                    final_order = self.exchange.fetch_order(order_id, ccxt_symbol)
                    filled = safe_float(final_order.get("filled"), 0.0)
                    avg_price = safe_float(final_order.get("average") or final_order.get("price"), 0.0)
                    status = str(final_order.get("status", "")).lower()
                    if status in ("closed", "canceled", "rejected", "expired"):
                        break
                except ccxt.OrderNotFound:
                    # Bybit V5 removes filled IOC orders from /v5/order/realtime immediately;
                    # check executions & live position instead of aborting early.
                    t_qty, t_avg = self._recompute_fill_from_trades(ccxt_symbol, order_id)
                    if t_qty > MIN_DUST_THRESHOLD:
                        filled = t_qty
                        avg_price = t_avg
                        break
                    pos_probe = self.get_futures_position(ccxt_symbol)
                    if not pos_probe.get("error") and pos_probe["contracts"] > MIN_DUST_THRESHOLD:
                        filled = pos_probe["contracts"]
                        avg_price = pos_probe["entry_price"]
                        break
                except Exception as poll_err:
                    logger.debug(f"[{symbol}] fetch_order poll warning: {poll_err}")

            status = str(final_order.get("status", "")).lower()
            if filled <= 0 or (status == "canceled" and filled < formatted_qty):
                t_qty, t_avg = self._recompute_fill_from_trades(ccxt_symbol, order_id)
                if t_qty > filled:
                    filled = t_qty
                    avg_price = t_avg if t_avg > 0 else avg_price

            if filled <= 0 and USE_MAKER_ORDERS:
                try:
                    self.exchange.cancel_order(order_id, ccxt_symbol)
                except Exception:
                    pass

                fresh_book = self.fetch_ticker_data(ccxt_symbol)
                ioc_limit_price = (
                    (fresh_book["ask"] or ref_price) * (1.0 + MAX_SLIPPAGE_PCT)
                    if is_long
                    else (fresh_book["bid"] or ref_price) * (1.0 - MAX_SLIPPAGE_PCT)
                )
                try:
                    formatted_ioc_price = safe_float(self.exchange.price_to_precision(ccxt_symbol, ioc_limit_price))
                except Exception:
                    formatted_ioc_price = round(ioc_limit_price, 6)

                fallback_params: Dict[str, Any] = {
                    "timeInForce": "IOC",
                    "reduceOnly": False,
                    "stopLoss": str(formatted_sl),
                    "slTriggerBy": "LastPrice",
                }
                if target_tp > 0:
                    fallback_params["takeProfit"] = str(formatted_tp)
                    fallback_params["tpTriggerBy"] = "LastPrice"
                if self.position_mode == "BothSide":
                    fallback_params["positionIdx"] = self._get_position_idx(ccxt_symbol, dir_clean)

                fallback_order = self.exchange.create_order(
                    symbol=ccxt_symbol, type="limit", side=side,
                    amount=formatted_qty, price=formatted_ioc_price, params=fallback_params,
                )
                final_order = fallback_order
                order_id = fallback_order.get("id")
                filled = safe_float(fallback_order.get("filled"), 0.0)
                avg_price = safe_float(fallback_order.get("average") or fallback_order.get("price"), 0.0)
                if filled <= 0 and order_id:
                    time.sleep(1.5)
                    t_qty, t_avg = self._recompute_fill_from_trades(ccxt_symbol, order_id)
                    if t_qty > MIN_DUST_THRESHOLD:
                        filled = t_qty
                        avg_price = t_avg

            # Multi-attempt live position probe so Bybit V5 propagation lag never hides a fill
            if filled <= 0:
                for delay_sec in (0.8, 1.5, 2.5, 3.5):
                    time.sleep(delay_sec)
                    t_qty, t_avg = self._recompute_fill_from_trades(ccxt_symbol, order_id)
                    if t_qty > MIN_DUST_THRESHOLD:
                        filled = t_qty
                        avg_price = t_avg
                        break
                    final_pos_check = self.get_futures_position(ccxt_symbol)
                    if not final_pos_check.get("error") and final_pos_check["contracts"] > MIN_DUST_THRESHOLD:
                        filled = final_pos_check["contracts"]
                        avg_price = final_pos_check["entry_price"]
                        break

            if filled <= 0:
                try:
                    self.exchange.cancel_order(order_id, ccxt_symbol)
                except Exception:
                    pass
                return {"status": "FAILED", "error": "Order unfilled."}

            fill_price = avg_price if avg_price > 0 else ref_price
            executed_qty = filled

            sl_confirmed = False
            try:
                time.sleep(0.8)
                verify_pos = self.get_futures_position(ccxt_symbol)
                if verify_pos.get("contracts", 0) > MIN_DUST_THRESHOLD:
                    actual_lev = safe_float(verify_pos.get("leverage", 0), 0.0)
                    if actual_lev and abs(actual_lev - leverage) > 0.5:
                        logger.critical(
                            f"[{symbol}] LEVERAGE MISMATCH ({actual_lev}x vs {leverage}x). Closing immediately."
                        )
                        self.close_live_position_bybit(
                            symbol=symbol, position_size=executed_qty,
                            current_price=fill_price, outcome="LEVERAGE_MISMATCH"
                        )
                        return {"status": "FAILED", "error": f"Leverage mismatch: {actual_lev}x vs {leverage}x"}

                    live_sl = safe_float(verify_pos.get("stop_loss", 0.0))
                    if live_sl > 0:
                        sl_confirmed = True
            except Exception as verify_err:
                logger.warning(f"[{symbol}] Post-fill verification warning: {verify_err}")

            if not sl_confirmed:
                sl_confirmed = self.set_position_trading_stop(
                    symbol=ccxt_symbol, stop_loss=target_sl, take_profit=target_tp if target_tp > 0 else None,
                    direction=dir_clean
                )
                if not sl_confirmed:
                    event_bus.arm_local_sl_guard(ccxt_symbol, dir_clean, executed_qty, target_sl)

            return {
                "status": "SUCCESS",
                "order_id": order_id,
                "fill_price": fill_price,
                "executed_qty": executed_qty,
                "cost_usd": trade_amount_usd,
                "stop_loss_attached": sl_confirmed,
                "raw_order": final_order,
            }

        except Exception as e:
            logger.error(f"[{symbol}] Bybit Futures Order Exception: {e}")
            return {"status": "FAILED", "error": str(e)}

    def close_live_position_bybit(
        self,
        symbol: str,
        position_size: float,
        current_price: float,
        outcome: str = "CLOSE",
    ) -> Dict[str, Any]:
        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        if is_paper_mode:
            norm_key = normalize_symbol(symbol)
            PAPER_OCO_REGISTRY.pop(norm_key, None)
            event_bus.disarm_local_sl_guard(symbol)
            return {
                "status": "SUCCESS",
                "order_id": f"paper_close_{int(time.time() * 1000)}",
                "exit_price": current_price,
                "executed_qty": position_size,
            }

        ccxt_symbol = self.format_ccxt_futures_symbol(symbol)

        try:
            open_orders = self.exchange.fetch_open_orders(ccxt_symbol)
            for oo in open_orders:
                try:
                    self.exchange.cancel_order(oo["id"], ccxt_symbol)
                except Exception:
                    pass
        except Exception:
            pass

        pos_info = self.get_futures_position(ccxt_symbol)
        if pos_info.get("error"):
            return {"status": "FAILED", "error": "Network/API glitch preventing close verification"}

        contracts = pos_info["contracts"]
        current_side = str(pos_info["side"]).upper()

        conn = get_db_connection()
        trade_id = None
        trade_created_ms = None
        if conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, created_at FROM trade_setups 
                        WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s 
                          AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                        ORDER BY id DESC LIMIT 1;
                        """,
                        (normalize_symbol(symbol),),
                    )
                    row = cur.fetchone()
                    if row:
                        trade_id = row[0]
                        if row[1] is not None:
                            trade_created_ms = int(row[1].timestamp() * 1000)
            finally:
                release_db_connection(conn)

        if contracts >= MIN_DUST_THRESHOLD:
            close_side = "sell" if current_side in ["BUY", "LONG"] else "buy"
            reduce_position_idx = self._get_position_idx(ccxt_symbol, current_side)

            try:
                close_params: Dict[str, Any] = {"reduceOnly": True}
                if self.position_mode == "BothSide" or reduce_position_idx in (1, 2):
                    close_params["positionIdx"] = reduce_position_idx

                order = self.exchange.create_order(
                    symbol=ccxt_symbol,
                    type="market",
                    side=close_side,
                    amount=contracts,
                    params=close_params,
                )
                fill_price = safe_float(order.get("average") or order.get("price"), current_price)
                if fill_price <= 0:
                    fill_price = current_price

                event_bus.disarm_local_sl_guard(symbol)
                return {
                    "status": "SUCCESS",
                    "order_id": order.get("id"),
                    "exit_price": fill_price,
                    "executed_qty": contracts,
                }
            except Exception as close_err:
                logger.error(f"[{symbol}] Market close failed: {close_err}")
                return {"status": "FAILED", "error": str(close_err)}

        event_bus.disarm_local_sl_guard(symbol)

        if trade_id:
            real_closed_pnl, real_fee, verified_exit = self.fetch_real_closed_pnl(
                symbol, since_ms=trade_created_ms
            )
            conn = get_db_connection()
            if conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT direction, entry_price, position_size, account_balance "
                            "FROM trade_setups WHERE id = %s;",
                            (trade_id,),
                        )
                        row = cur.fetchone()
                        if row:
                            direction, entry_p, pos_qty, acc_bal = row
                            entry_p = safe_float(entry_p)
                            exit_price = verified_exit if verified_exit > 0 else entry_p

                            pnl_usd, pnl_pct, outcome_verified = calculate_pnl(
                                direction=direction,
                                entry_price=entry_p,
                                current_price=exit_price,
                                quantity=safe_float(pos_qty),
                                account_balance=safe_float(acc_bal, 100.0),
                                total_fees=real_fee,
                                exchange_closed_pnl=real_closed_pnl,
                            )
                            if real_closed_pnl is None and verified_exit <= 0:
                                outcome_verified = "UNKNOWN"

                            finalize_trade_in_db(
                                trade_id, exit_price, pnl_usd, pnl_pct, outcome_verified, fee_usd=real_fee
                            )
                finally:
                    release_db_connection(conn)

        return {
            "status": "FORCE_CLOSED_DB_ONLY",
            "order_id": "GHOST_POSITION_DB_CLOSED",
            "exit_price": current_price,
            "executed_qty": position_size,
        }


LiveExecutionEngine = BybitFuturesLiveExecutor