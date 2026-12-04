import os
import asyncio
import json
import logging
import ssl
import time
import hmac
import hashlib
from typing import List, Dict, Optional, Tuple

import ccxt
import websockets

from config import BYBIT_API_KEY, BYBIT_SECRET_KEY, BYBIT_TESTNET
from event_bus import event_bus
from common import (
    get_db_connection,
    release_db_connection,
    finalize_trade_in_db,
    calculate_pnl,
    send_telegram_notification,
    normalize_symbol,
    to_standard_pair,
)

logger = logging.getLogger("ws_engine")

_ws_verify_client = None


def _get_ws_rest_client() -> Optional[ccxt.bybit]:
    global _ws_verify_client
    is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
    if is_paper_mode or not BYBIT_API_KEY or not BYBIT_SECRET_KEY:
        return None
    if _ws_verify_client is None:
        _ws_verify_client = ccxt.bybit({
            "apiKey": BYBIT_API_KEY,
            "secret": BYBIT_SECRET_KEY,
            "enableRateLimit": True,
            "options": {"defaultType": "linear", "recvWindow": 20000},
        })
        _ws_verify_client.set_sandbox_mode(bool(BYBIT_TESTNET))
    return _ws_verify_client


def _get_live_remaining_contracts(symbol: str) -> float:
    """Verifies on Bybit V5 REST whether any contracts remain open before closing DB state."""
    client = _get_ws_rest_client()
    if client is None:
        return 0.0

    try:
        resp = client.private_get_v5_position_list({
            "category": "linear",
            "symbol": normalize_symbol(symbol),
        })
        entries = resp.get("result", {}).get("list", []) or []
        return sum(float(p.get("size") or 0.0) for p in entries)
    except Exception as e:
        logger.warning(f"[Private WS] Could not verify live contracts for {symbol}: {e}")
        return -1.0


def _fetch_ws_verified_closed_pnl(symbol: str, since_ms: Optional[int]) -> Tuple[Optional[float], float, float]:
    """Queries Bybit V5 /v5/position/closed-pnl for exact aggregated exit price, net PnL, and fees."""
    client = _get_ws_rest_client()
    if client is None:
        return None, 0.0, 0.0

    try:
        params: Dict[str, object] = {
            "category": "linear",
            "symbol": normalize_symbol(symbol),
            "limit": 10,
        }
        if since_ms is not None and since_ms > 0:
            params["startTime"] = max(int(since_ms) - 5000, 0)

        resp = client.private_get_v5_position_closed_pnl(params)
        records = resp.get("result", {}).get("list", []) or []
        for rec in records:
            rec_time = int(rec.get("updatedTime") or rec.get("createdTime") or 0)
            if since_ms is not None and since_ms > 0 and rec_time > 0 and rec_time < (since_ms - 5000):
                continue
            raw_pnl = rec.get("closedPnl")
            real_pnl = float(raw_pnl) if raw_pnl not in (None, "") else None
            real_fee = abs(float(rec.get("openFee") or 0.0)) + abs(float(rec.get("closeFee") or 0.0))
            avg_exit = float(rec.get("avgExitPrice") or 0.0)
            return real_pnl, real_fee, avg_exit
    except Exception as e:
        logger.warning(f"[Private WS] closed-pnl lookup warning for {symbol}: {e}")
    return None, 0.0, 0.0


def _sync_finalize_ws_close(
    symbol: str,
    exec_price: float,
    closed_pnl: float,
    closed_size: float,
    exec_fee: float,
    stop_order_type: str = "",
) -> None:
    """Thread-safe DB finalization + Telegram closure notification for private stream closes."""
    conn = get_db_connection()
    if not conn:
        return
    try:
        norm_sym = normalize_symbol(symbol)
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, pair, direction, entry_price, position_size, account_balance, created_at
                FROM trade_setups 
                WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s 
                  AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                ORDER BY id DESC LIMIT 1;
            """, (norm_sym,))
            row = cur.fetchone()
            if not row:
                return

            trade_id, db_pair, direction, entry_price, position_size, account_balance, created_at = row
            pos_qty = float(position_size or 0.0)
            since_ms = int(created_at.timestamp() * 1000) if hasattr(created_at, "timestamp") else None

            # Confirm live remaining position on Bybit so partial closes never orphan active positions
            remaining = _get_live_remaining_contracts(symbol)
            if remaining > 0.001:
                cur.execute(
                    """
                    UPDATE trade_setups
                    SET position_size = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s;
                    """,
                    (remaining, trade_id),
                )
                conn.commit()
                logger.info(
                    f"[Private WS] Partial close on {symbol} for #{trade_id}: "
                    f"{remaining} contracts still open on Bybit; updated DB position_size."
                )
                return

            if remaining < 0 and pos_qty > 0 and closed_size < (pos_qty * 0.95):
                logger.info(
                    f"[Private WS] Partial close ({closed_size}/{pos_qty}) on {symbol} for #{trade_id}; "
                    f"deferring full closure to reconciler."
                )
                return

            # Allow Bybit 1.5s to index /v5/position/closed-pnl so multi-fill closes get aggregated PnL
            time.sleep(1.5)
            verified_pnl, verified_fee, verified_exit = _fetch_ws_verified_closed_pnl(symbol, since_ms)

            final_exit_price = verified_exit if verified_exit > 0 else exec_price
            final_fee = verified_fee if verified_fee > 0 else abs(exec_fee)
            exchange_pnl = (
                verified_pnl
                if verified_pnl is not None
                else (closed_pnl if closed_pnl != 0.0 else None)
            )

            entry_f = float(entry_price or 0.0)
            acct_bal = float(account_balance or 100.0)
            pnl_usd, pnl_pct, outcome = calculate_pnl(
                direction=direction,
                entry_price=entry_f,
                current_price=final_exit_price,
                quantity=pos_qty,
                account_balance=acct_bal,
                total_fees=final_fee,
                exchange_closed_pnl=exchange_pnl,
            )

            finalize_trade_in_db(
                trade_id=trade_id,
                exit_price=final_exit_price,
                pnl_usd=pnl_usd,
                pnl_pct=pnl_pct,
                outcome=outcome,
                fee_usd=final_fee,
            )
            event_bus.guard.release_trade_lock_sync(symbol)
            event_bus.disarm_local_sl_guard(symbol)

            std_pair = db_pair or to_standard_pair(symbol)
            trigger_label = stop_order_type if stop_order_type else "EXCHANGE_EXIT"
            emoji = "🟢" if pnl_usd > 0 else ("🔴" if pnl_usd < 0 else "⚪")
            send_telegram_notification(
                f"<b>{emoji} POSITION CLOSED ({outcome})</b>\n\n"
                f"<b>Trade ID:</b> <code>#{trade_id}</code>\n"
                f"<b>Pair:</b> <code>{std_pair}</code> ({str(direction).upper()})\n"
                f"<b>Trigger:</b> <code>{trigger_label}</code>\n"
                f"<b>Entry Price:</b> <code>${entry_f:.5f}</code>\n"
                f"<b>Exit Price:</b> <code>${final_exit_price:.5f}</code>\n"
                f"<b>Net PnL:</b> <code>${pnl_usd:+.2f} ({pnl_pct:+.2f}%)</code>\n"
                f"<b>Fees:</b> <code>${final_fee:.4f}</code>"
            )
            logger.info(
                f"[Private WS Execution] Trade #{trade_id} ({std_pair}) finalized & notified "
                f"(Exit: ${final_exit_price:.5f}, PnL: ${pnl_usd:+.2f}, Outcome: {outcome})."
            )
    except Exception as db_err:
        logger.error(f"Error handling private WS execution data for DB sync: {db_err}", exc_info=True)
    finally:
        release_db_connection(conn)


class UnifiedWebSocketEngine:
    """
    Connects to Bybit's official V5 public linear stream and private stream
    with full TLS certificate verification and managed ping tasks.
    """
    def __init__(self, symbols: List[str], is_testnet: bool = False, api_key: str = None, api_secret: str = None):
        self.symbols = [normalize_symbol(s) for s in symbols if normalize_symbol(s)]
        self.last_prices: Dict[str, float] = {}
        self.is_testnet = is_testnet
        self.api_key = api_key
        self.api_secret = api_secret

        ws_base_domain = "stream-testnet.bybit.com" if is_testnet else "stream.bybit.com"
        self.ws_endpoints = [f"wss://{ws_base_domain}/v5/public/linear"]
        self.private_ws_endpoint = f"wss://{ws_base_domain}/v5/private"
        self.current_ep_idx = 0

    def _get_active_endpoint(self) -> str:
        return self.ws_endpoints[self.current_ep_idx]

    def _switch_endpoint(self):
        self.current_ep_idx = (self.current_ep_idx + 1) % len(self.ws_endpoints)

    async def _ping_loop(self, ws):
        try:
            while True:
                await asyncio.sleep(18)
                await ws.send(json.dumps({"op": "ping"}))
        except (asyncio.CancelledError, Exception):
            return

    async def _authenticate_private_ws(self, ws) -> bool:
        if not self.api_key or not self.api_secret:
            logger.warning("Private WebSocket credentials not provided. Skipping private stream authentication.")
            return False

        expires = int((time.time() + 10) * 1000)
        signature_payload = f"GET/realtime{expires}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            signature_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        auth_payload = {"op": "auth", "args": [self.api_key, expires, signature]}
        await ws.send(json.dumps(auth_payload))

        deadline = time.time() + 5.0
        while time.time() < deadline:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 1.5))
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"WS auth frame read error: {e}")
                return False

            try:
                data = json.loads(raw)
            except Exception:
                continue

            if data.get("op") == "auth":
                if data.get("success") is True:
                    logger.info("Bybit Private WebSocket Authenticated Successfully.")
                    return True
                logger.error(f"Bybit Private WebSocket Authentication Failed: {data.get('ret_msg')}")
                return False

        return False

    async def _handle_private_execution(self, execution_data: dict):
        try:
            exec_type = execution_data.get("execType")
            order_status = execution_data.get("orderStatus")

            if order_status not in ["Filled", "Deactivated", "Cancelled"] and exec_type not in ["Trade"]:
                return

            symbol = execution_data.get("symbol", "")
            exec_price = float(execution_data.get("execPrice", 0) or 0)
            closed_pnl = float(execution_data.get("closedPnl", 0) or 0)
            closed_size = float(execution_data.get("closedSize", 0) or 0)
            exec_fee = float(execution_data.get("execFee", 0) or 0)
            stop_order_type = str(execution_data.get("stopOrderType", "") or "").strip()

            if exec_type == "Trade" and closed_size > 0 and exec_price > 0:
                await asyncio.to_thread(
                    _sync_finalize_ws_close,
                    symbol,
                    exec_price,
                    closed_pnl,
                    closed_size,
                    exec_fee,
                    stop_order_type,
                )

            await event_bus.publish("EXECUTION_EVENT", {
                "symbol": symbol,
                "order_status": order_status,
                "exec_type": exec_type,
            })
        except Exception as e:
            logger.error(f"Error processing execution websocket message: {e}")

    async def start_private_listener(self):
        ssl_context = ssl.create_default_context()
        retry_delay = 5

        while True:
            ping_task = None
            try:
                async with websockets.connect(
                    self.private_ws_endpoint, ssl=ssl_context, open_timeout=20, close_timeout=5
                ) as ws:
                    logger.info(f"Connected to Bybit Private Feed: {self.private_ws_endpoint}")
                    retry_delay = 5

                    if not await self._authenticate_private_ws(ws):
                        await asyncio.sleep(10)
                        continue

                    ping_task = asyncio.create_task(self._ping_loop(ws))
                    await ws.send(json.dumps({"op": "subscribe", "args": ["execution"]}))

                    async for msg in ws:
                        data = json.loads(msg)
                        if data.get("topic") == "execution":
                            for exec_item in data.get("data", []):
                                await self._handle_private_execution(exec_item)
            except Exception as e:
                logger.warning(f"Private WS dropped: {e}. Reconnecting in {retry_delay}s...")
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60)
            finally:
                if ping_task is not None:
                    ping_task.cancel()

    async def start(self):
        ssl_context = ssl.create_default_context()

        is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
        private_task = None
        if self.api_key and self.api_secret and not is_paper_mode:
            private_task = asyncio.create_task(self.start_private_listener())

        retry_delay = 3
        try:
            while True:
                endpoint = self._get_active_endpoint()
                logger.info(f"Connecting to Bybit WebSocket Feed: {endpoint}...")
                ping_task = None
                try:
                    async with websockets.connect(
                        endpoint, ssl=ssl_context, open_timeout=20, close_timeout=5
                    ) as ws:
                        logger.info(f"Connected to Bybit Public Feed: {endpoint}")
                        retry_delay = 3

                        ping_task = asyncio.create_task(self._ping_loop(ws))
                        sub_args = [f"tickers.{symbol}" for symbol in self.symbols]
                        if sub_args:
                            await ws.send(json.dumps({"op": "subscribe", "args": sub_args}))

                        async for msg in ws:
                            data = json.loads(msg)
                            if data.get("ret_msg") == "pong" or data.get("op") == "pong":
                                continue

                            topic = data.get("topic", "")
                            if topic.startswith("tickers."):
                                symbol = topic.split(".")[1]
                                ticker_data = data.get("data", {})
                                last_price = float(ticker_data.get("lastPrice", 0.0) or 0.0)
                                if last_price > 0:
                                    self.last_prices[symbol] = last_price
                                    await event_bus.publish("TICKER_UPDATE", {
                                        "symbol": symbol,
                                        "price": last_price,
                                    })
                except Exception as e:
                    logger.warning(f"WebSocket error ({endpoint}): {e}. Reconnecting in {retry_delay}s...")
                    self._switch_endpoint()
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 60)
                finally:
                    if ping_task is not None:
                        ping_task.cancel()
        finally:
            if private_task is not None:
                private_task.cancel()