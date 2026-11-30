import asyncio
import logging
import threading
from typing import Dict, Any, Callable, List

logger = logging.getLogger("event_bus")


def _clean_symbol_key(symbol: str) -> str:
    if not symbol:
        return ""
    base = symbol.split(":")[0].strip()
    cleaned = base.replace("/", "").replace("_", "").replace("-", "").upper()
    if cleaned.endswith("USDTUSDT"):
        cleaned = cleaned[:-4]
    return cleaned


class PositionStateGuard:
    """Thread-safe & async-compatible atomic lock guard preventing duplicate trade execution per symbol."""

    def __init__(self):
        self._active_locks = set()
        self._mutex = threading.Lock()

    def try_acquire_trade_lock_sync(self, symbol: str) -> bool:
        clean_symbol = _clean_symbol_key(symbol)
        with self._mutex:
            if clean_symbol in self._active_locks:
                return False
            self._active_locks.add(clean_symbol)
            return True

    def release_trade_lock_sync(self, symbol: str) -> None:
        clean_symbol = _clean_symbol_key(symbol)
        with self._mutex:
            self._active_locks.discard(clean_symbol)

    async def try_acquire_trade_lock(self, symbol: str) -> bool:
        return self.try_acquire_trade_lock_sync(symbol)

    async def release_trade_lock(self, symbol: str) -> None:
        self.release_trade_lock_sync(symbol)


class CentralEventBus:
    """Single-writer Event Bus connecting Market Streams, Strategy Signals, and Execution Pipelines."""

    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()
        self.guard: PositionStateGuard = PositionStateGuard()
        self.active_local_sl_guards: Dict[str, Dict[str, Any]] = {}
        self._sl_lock = threading.Lock()
        self._subscribers: Dict[str, List[Callable]] = {}

    def subscribe(self, event_type: str, callback: Callable):
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)
        logger.info(f"Registered subscriber for event type: {event_type}")

    async def publish(self, event_type: str, payload: Dict[str, Any]):
        event = {"type": event_type, "payload": payload}
        await self.queue.put(event)

        if event_type in self._subscribers:
            for callback in self._subscribers[event_type]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(payload))
                    else:
                        callback(payload)
                except Exception as e:
                    logger.error(f"Error executing callback for {event_type}: {e}", exc_info=True)

    async def consume(self) -> Dict[str, Any]:
        return await self.queue.get()

    def arm_local_sl_guard(self, symbol: str, direction: str, quantity: float, stop_loss: float):
        clean_symbol = _clean_symbol_key(symbol)
        with self._sl_lock:
            self.active_local_sl_guards[clean_symbol] = {
                "direction": direction.upper(),
                "quantity": quantity,
                "stop_loss": stop_loss,
            }
        logger.warning(
            f"[{clean_symbol}] EMERGENCY LOCAL SL GUARD ARMED ({direction.upper()}) "
            f"@ ${stop_loss:.5f} for {quantity} units."
        )

    def disarm_local_sl_guard(self, symbol: str):
        clean_symbol = _clean_symbol_key(symbol)
        with self._sl_lock:
            if clean_symbol in self.active_local_sl_guards:
                del self.active_local_sl_guards[clean_symbol]
                logger.info(f"[{clean_symbol}] Local SL Guard disarmed.")

    def get_local_sl_guard(self, symbol: str):
        clean_symbol = _clean_symbol_key(symbol)
        with self._sl_lock:
            guard = self.active_local_sl_guards.get(clean_symbol)
            return dict(guard) if guard else None


# Global Event Bus Singleton
event_bus = CentralEventBus()
