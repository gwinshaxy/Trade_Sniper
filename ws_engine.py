import os
import asyncio
import json
import logging
import ssl
import time
import hmac
import hashlib
from typing import List, Dict

import ccxt
import websockets

from config import BYBIT_API_KEY, BYBIT_SECRET_KEY, BYBIT_TESTNET
from event_bus import event_bus
from common import (
    get_db_connection,
    release_db_connection,
    finalize_trade_in_db,
    calculate_pnl,
    normalize_symbol,
)

logger = logging.getLogger("ws_engine")

_ws_verify_client = None


def _get_live_remaining_contracts(symbol: str) -> float:
    """Verifies on Bybit V5 REST whether any contracts remain open before closing DB state."""
    global _ws_verify_client
    is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"
    if is_paper_mode or not BYBIT_API_KEY or not BYBIT_SECRET_KEY:
        return 0.0

    try:
        if _ws_verify_client is None:
            _ws_verify_client = ccxt.bybit({
                "apiKey": BYBIT_API_KEY,
                "secret": BYBIT_SECRET_KEY,
                "enableRateLimit": True,
                "options": {"defaultType": "linear", "recvWindow": 20000},
            })
            _ws_verify_client.set_sandbox_mode(bool(BYBIT_TESTNET))

        resp = _ws_verify_client.private_get_v5_position_list({
            "category": "linear",
            "symbol": normalize_symbol(symbol),
        })
        entries = resp.get("result", {}).get("list", []) or []
        total_size = sum(float(p.get("size") or 0.0) for p in entries)
        return total_size
    except Exception as e:
        logger.warning(f"[Private WS] Could not verify live contracts for {symbol}: {e}")
        return -1.0


def _sync_finalize_ws_close(symbol: str, exec_price: float, closed_pnl: float, closed_size: float, exec_fee: float) -> None:
    """Thread-safe DB finalization helper for full position closes reported on the private stream."""
    conn = get_db_connection()
    if not conn:
        return
    try:
        norm_sym = normalize_symbol(symbol)
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, direction, entry_price, position_size, account_balance 
                FROM trade_setups 
                WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s 
                  AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                ORDER BY id DESC LIMIT 1;
            """, (norm_sym,))
            row = cur.fetchone()
            if not row:
                return

            trade_id, direction, entry_price, position_size, account_balance = row
            pos_qty = float(position_size or 0.0)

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

            acct_bal = float(account_balance or 100.0)
            exchange_pnl = closed_pnl if closed_pnl != 0.0 else None
            pnl_usd, pnl_pct, outcome = calculate_pnl(
                direction=direction,
                entry_price=float(entry_price or 0.0),
                current_price=exec_price,
                quantity=pos_qty,
                account_balance=acct_bal,
                total_fees=abs(exec_fee),
                exchange_closed_pnl=exchange_pnl,
            )

            finalize_trade_in_db(
                trade_id=trade_id,
                exit_price=exec_price,
                pnl_usd=pnl_usd,
                pnl_pct=pnl_pct,
                outcome=outcome,
                fee_usd=abs(exec_fee),
            )
            event_bus.guard.release_trade_lock_sync(symbol)
            logger.info(f"[Private WS Execution] Trade #{trade_id} ({symbol}) finalized via execution stream.")
    except Exception as db_err:
        logger.error(f"Error handling private WS execution data for DB sync: {db_err}")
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

            if exec_type == "Trade" and closed_size > 0 and exec_price > 0:
                await asyncio.to_thread(
                    _sync_finalize_ws_close, symbol, exec_price, closed_pnl, closed_size, exec_fee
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