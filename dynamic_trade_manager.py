import logging
import os
from typing import Dict, Any

from live_executor import BybitFuturesLiveExecutor

logger = logging.getLogger("dynamic_trade_manager")


class DynamicTradeManager:
    """
    Pure, non-blocking active position state manager:
    - Ratchets stops along the 20-bar Donchian opposite structural channel (cuts stalled breakouts early)
    - Activates 3.0x ATR Chandelier trailing stop at +1.5R without premature breakeven snaps
    - Persists high/low watermarks on every advance (UPDATE_EXTREME)
    - Detects exchange-side position closures (SYNC_CLOSED_FROM_EXCHANGE)
    Note: Exchange API calls are performed once asynchronously by main.py to prevent duplicate REST hits.
    """

    def __init__(
        self,
        trailing_mult: float = 3.0,
        trail_activation_r: float = 1.5,
        min_sl_step_pct: float = 0.0005,
        disable_static_tp: bool = True,
        enabled: bool = True,
        executor: BybitFuturesLiveExecutor = None,
    ):
        self.trailing_mult = trailing_mult
        self.trail_activation_r = trail_activation_r
        self.min_sl_step_pct = min_sl_step_pct
        self.disable_static_tp = disable_static_tp
        self.enabled = enabled
        self.executor = executor

        if not self.enabled:
            logger.info("DynamicTradeManager is currently DISABLED via configuration.")

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        if value is None:
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    def process_trade(
        self,
        trade: Dict[str, Any],
        latest_candle: Dict[str, Any],
        live_pos_info: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {"action": "HOLD"}

        try:
            if not trade or not latest_candle:
                return {"action": "HOLD"}

            from config import BYBIT_TESTNET
            is_paper_mode = os.getenv("ENABLE_PAPER_TRADING", "false").lower() == "true"

            # Detect if exchange already closed the position via native SL/TP
            if (
                live_pos_info is not None
                and not is_paper_mode
                and not BYBIT_TESTNET
                and not live_pos_info.get("error", False)
                and self._safe_float(live_pos_info.get("contracts"), 0.0) <= 0.001
            ):
                return {"action": "SYNC_CLOSED_FROM_EXCHANGE"}

            trade_id = trade.get("id")
            direction = str(trade.get("direction") or "").upper()

            entry_price = self._safe_float(trade.get("entry_price"))
            current_sl = self._safe_float(trade.get("stop_loss"))
            initial_sl = self._safe_float(trade.get("initial_stop_loss"), current_sl)

            atr_trail_mult = self._safe_float(trade.get("trailing_atr_mult"), self.trailing_mult)
            activation_r = self._safe_float(trade.get("trail_activation_r"), self.trail_activation_r)

            high_p = self._safe_float(latest_candle.get("high"))
            low_p = self._safe_float(latest_candle.get("low"))
            close_p = self._safe_float(latest_candle.get("close"))
            atr = self._safe_float(latest_candle.get("atr"))
            exit_low = self._safe_float(latest_candle.get("donchian_exit_low"))
            exit_high = self._safe_float(latest_candle.get("donchian_exit_high"))

            if high_p <= 0:
                high_p = close_p
            if low_p <= 0:
                low_p = close_p

            if entry_price <= 0 or close_p <= 0:
                return {"action": "HOLD"}

            is_long = direction in ["BUY", "LONG"]
            initial_risk_dist = abs(entry_price - initial_sl) if initial_sl > 0 else (entry_price * 0.02)

            if is_long:
                prev_highest = self._safe_float(trade.get("highest_price"), entry_price)
                highest_price = max(prev_highest, high_p, close_p)
                extreme_updated = highest_price > prev_highest

                candidate_sl = current_sl
                new_state = trade.get("trade_state") or "OPEN"

                # 1. Structural 20-bar Donchian low cuts stalled breakouts without choking retests
                if exit_low > candidate_sl and exit_low < (close_p * 0.999):
                    candidate_sl = exit_low
                    if new_state == "OPEN":
                        new_state = "STRUCTURAL_TRAIL"

                # 2. Chandelier 3.0x ATR Trail once trade reaches +1.5R
                unrealized_dist = highest_price - entry_price
                if atr > 0 and unrealized_dist >= (initial_risk_dist * activation_r):
                    chandelier_sl = highest_price - (atr * atr_trail_mult)
                    if chandelier_sl > candidate_sl and chandelier_sl < (close_p * 0.999):
                        candidate_sl = chandelier_sl
                        new_state = "TRAILING"

                step_ok = (current_sl <= 0) or ((candidate_sl - current_sl) / current_sl >= self.min_sl_step_pct)
                if candidate_sl > current_sl and step_ok:
                    return {
                        "action": "UPDATE_SL",
                        "new_sl": candidate_sl,
                        "highest_price": highest_price,
                        "new_state": new_state,
                        "msg": f"📈 {new_state} Stop ratcheted for #{trade_id} -> SL @ ${candidate_sl:.5f}",
                    }

                if extreme_updated:
                    return {
                        "action": "UPDATE_EXTREME",
                        "highest_price": highest_price,
                        "lowest_price": trade.get("lowest_price"),
                    }

            else:  # SHORT
                prev_lowest = self._safe_float(trade.get("lowest_price"), entry_price)
                lowest_price = min(prev_lowest, low_p, close_p) if prev_lowest > 0 else min(low_p, close_p)
                extreme_updated = (prev_lowest <= 0) or (lowest_price < prev_lowest)

                candidate_sl = current_sl
                new_state = trade.get("trade_state") or "OPEN"

                # 1. Structural 20-bar Donchian high
                if exit_high > 0 and (candidate_sl == 0 or exit_high < candidate_sl) and exit_high > (close_p * 1.001):
                    candidate_sl = exit_high
                    if new_state == "OPEN":
                        new_state = "STRUCTURAL_TRAIL"

                # 2. Chandelier 3.0x ATR Trail once trade reaches +1.5R
                unrealized_dist = entry_price - lowest_price
                if atr > 0 and unrealized_dist >= (initial_risk_dist * activation_r):
                    chandelier_sl = lowest_price + (atr * atr_trail_mult)
                    if (candidate_sl == 0 or chandelier_sl < candidate_sl) and chandelier_sl > (close_p * 1.001):
                        candidate_sl = chandelier_sl
                        new_state = "TRAILING"

                step_ok = (current_sl <= 0) or ((current_sl - candidate_sl) / current_sl >= self.min_sl_step_pct)
                if candidate_sl > 0 and (current_sl == 0 or (candidate_sl < current_sl and step_ok)):
                    return {
                        "action": "UPDATE_SL",
                        "new_sl": candidate_sl,
                        "lowest_price": lowest_price,
                        "new_state": new_state,
                        "msg": f"📉 {new_state} Stop ratcheted for #{trade_id} -> SL @ ${candidate_sl:.5f}",
                    }

                if extreme_updated:
                    return {
                        "action": "UPDATE_EXTREME",
                        "highest_price": trade.get("highest_price"),
                        "lowest_price": lowest_price,
                    }

            return {"action": "HOLD"}
        except Exception as err:
            logger.error(f"Error in DynamicTradeManager.process_trade: {err}")
            return {"action": "HOLD"}
