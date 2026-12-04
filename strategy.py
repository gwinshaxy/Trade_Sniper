import json
import logging
import os
import threading
import time
from typing import Dict, Any, Optional, List, Tuple

import ccxt
import numpy as np
import pandas as pd

logger = logging.getLogger("breakout_strategy_engine")

# Load strategy configuration defaults without triggering live-safety sys.exit on import
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_CFG_PATH = os.path.join(_BASE_DIR, "config.json")
try:
    with open(_CFG_PATH, "r", encoding="utf-8") as _f:
        _CFG: Dict[str, Any] = json.load(_f)
except Exception:
    _CFG = {}

# ---------------------------------------------------------------------------
# GLOBAL TREND-BREAKOUT TIMEFRAME & UNIVERSAL PARAMETERS (4H VALIDATED)
# ---------------------------------------------------------------------------
EXECUTION_TIMEFRAME = str(_CFG.get("timeframe", "4h"))
DONCHIAN_PERIOD = int(_CFG.get("donchian_period", 48))            # 48 bars on 4H = 8-day breakout channel
DONCHIAN_EXIT_PERIOD = int(_CFG.get("donchian_exit_period", 20))  # 20 bars on 4H = ~3.3-day structural stall exit
EMA_TREND_PERIOD = int(_CFG.get("ema_trend_period", 200))         # 200-bar macro trend filter
VOLUME_SMA_PERIOD = 20
ADX_PERIOD = int(_CFG.get("adx_period", 14))
MIN_ADX_THRESHOLD = float(_CFG.get("min_adx", 16.0))
ADX_SQUEEZE_FLOOR = float(_CFG.get("adx_squeeze_floor", 12.0))    # Rising-ADX floor for low-vol squeeze breakouts
MAX_BREAKOUT_BAR_ATR_MULT = float(_CFG.get("max_breakout_bar_atr_mult", 3.5))  # Reject >3.5x ATR blow-off candles
ATR_PERIOD = int(_CFG.get("atr_period", 14))
ATR_SL_MULTIPLIER = float(_CFG.get("atr_sl_multiplier", 2.5))
ATR_TRAIL_MULTIPLIER = float(_CFG.get("atr_trail_multiplier", 3.0))
TRAIL_ACTIVATION_R = float(_CFG.get("trail_activation_r", 1.5))
ROUND_TRIP_FEE_PCT = 0.0011
MIN_DAILY_QUOTE_VOLUME = 20_000_000.0
MAX_ATR_PCT_OF_PRICE = 0.06
MAX_SL_TO_LIQ_RATIO = 0.70
DEFAULT_LEVERAGE = float(_CFG.get("leverage", 5.0))
LONG_ONLY_DEFAULT = bool(_CFG.get("long_only", False))
BTC_ORACLE_ONLY_DEFAULT = bool(_CFG.get("btc_oracle_only", True))

EXCLUDED_SYNTHETIC_PREFIXES = (
    "XAU", "XAG", "CL", "QQQ", "SPY", "NVDA", "AMD", "MU", "INTC",
    "SOXL", "SOXS", "SNDK", "MSTR", "SAMSUNG", "SKHYNIX", "SKHY",
    "TSLA", "META", "AAPL", "GOOG", "AMZN", "MSFT", "CRCL", "SPCX", "KORU"
)

_public_exchange_lock = threading.Lock()
_public_exchange: Optional[ccxt.bybit] = None

# Thread-safe kline cache & Bybit 10006 rate-limit circuit breaker
_kline_cache_lock = threading.Lock()
_KLINE_CACHE: Dict[Tuple[str, str, int], Tuple[float, int, pd.DataFrame]] = {}
_RATE_LIMIT_UNTIL: float = 0.0
KLINE_CACHE_TTL_SECONDS = int(os.getenv("KLINE_CACHE_TTL_SECONDS", "240"))


def _interval_seconds(interval: str) -> int:
    mapping = {
        "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
        "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400,
    }
    return mapping.get(str(interval).lower().strip(), 14400)


def _get_public_bybit() -> ccxt.bybit:
    global _public_exchange
    with _public_exchange_lock:
        if _public_exchange is None:
            _public_exchange = ccxt.bybit({
                "enableRateLimit": True,
                "rateLimit": 250,
                "options": {"defaultType": "linear", "fetchMarkets": {"types": ["linear"]}},
            })
        return _public_exchange


def get_symbol_overrides(symbol: str) -> dict:
    """Universal parameters across all assets — zero per-coin curve-fitting."""
    return {
        "atr_period": ATR_PERIOD,
        "atr_sl_multiplier": ATR_SL_MULTIPLIER,
        "atr_trail_multiplier": ATR_TRAIL_MULTIPLIER,
        "trail_activation_r": TRAIL_ACTIVATION_R,
        "donchian_exit_period": DONCHIAN_EXIT_PERIOD,
        "use_ema_200_filter": bool(_CFG.get("use_ema_200_filter", True)),
        "use_btc_regime_filter": bool(_CFG.get("use_btc_regime_filter", True)),
        "long_only": LONG_ONLY_DEFAULT,
        "btc_oracle_only": BTC_ORACLE_ONLY_DEFAULT,
        "leverage": int(DEFAULT_LEVERAGE),
        "risk_pct": float(_CFG.get("risk_pct", 1.0)),
    }


def format_price(price: float) -> float:
    if price <= 0:
        return 0.0
    elif price < 0.0001:
        return round(price, 8)
    elif price < 0.01:
        return round(price, 6)
    elif price < 1.0:
        return round(price, 5)
    elif price < 100.0:
        return round(price, 4)
    else:
        return round(price, 2)


def _to_bybit_linear_symbol(symbol: str) -> str:
    clean_symbol = symbol.split(":")[0].strip()
    if not clean_symbol.endswith("USDT") and "/" not in clean_symbol:
        clean_symbol = f"{clean_symbol}/USDT"
    elif clean_symbol.endswith("USDT") and "/" not in clean_symbol:
        clean_symbol = f"{clean_symbol[:-4]}/USDT"
    return f"{clean_symbol}:USDT"


def fetch_klines(symbol: str, interval: str = EXECUTION_TIMEFRAME, limit: int = 300) -> pd.DataFrame:
    """
    Fetches OHLCV klines from Bybit Linear Futures with bar-boundary-aware TTL caching
    and automatic cooldown on Bybit retCode 10006 rate-limit responses.
    """
    global _RATE_LIMIT_UNTIL
    clean_symbol = _to_bybit_linear_symbol(symbol)
    bar_sec = _interval_seconds(interval)
    now = time.time()
    current_bar_bucket = int((now - 5) // bar_sec)
    cache_key = (clean_symbol, interval, limit)

    with _kline_cache_lock:
        cached = _KLINE_CACHE.get(cache_key)
        if cached is not None:
            cached_at, cached_bucket, cached_df = cached
            if cached_bucket == current_bar_bucket and (now - cached_at) < KLINE_CACHE_TTL_SECONDS:
                return cached_df.copy()

        if now < _RATE_LIMIT_UNTIL:
            if cached is not None:
                return cached[2].copy()
            logger.warning(
                f"[{symbol}] Skipping kline REST call during active Bybit 10006 cooldown "
                f"({int(_RATE_LIMIT_UNTIL - now)}s remaining)."
            )
            return pd.DataFrame()

    try:
        exchange = _get_public_bybit()
        ohlcv = exchange.fetch_ohlcv(clean_symbol, timeframe=interval, limit=limit)
        if not ohlcv:
            return cached[2].copy() if cached is not None else pd.DataFrame()

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        with _kline_cache_lock:
            _KLINE_CACHE[cache_key] = (time.time(), current_bar_bucket, df)

        return df.copy()
    except Exception as e:
        err_str = str(e)
        if "10006" in err_str or "Too many visits" in err_str or "Rate Limit" in err_str:
            with _kline_cache_lock:
                _RATE_LIMIT_UNTIL = time.time() + 60.0
            logger.error(
                f"[{symbol}] Bybit 10006 rate limit hit — pausing kline REST fetches for 60s: {e}"
            )
            if cached is not None:
                return cached[2].copy()
        else:
            logger.error(f"[{symbol}] Failed to fetch {interval} klines: {e}")
        return pd.DataFrame()


def fetch_top_volume_symbols(limit: int = 10, min_daily_volume: float = MIN_DAILY_QUOTE_VOLUME) -> List[str]:
    """
    Scans Bybit/Binance Linear Futures for top volume crypto symbols, filtering out synthetic
    equity/commodity perpetuals and enforcing a $20M daily quote volume floor.
    """
    try:
        exchange = _get_public_bybit()
        tickers = exchange.fetch_tickers()
        usdt_futures = []
        for symbol, data in tickers.items():
            if "USDT" not in symbol:
                continue
            clean_sym = symbol.split(":")[0]
            if not clean_sym.endswith("USDT") and "/" not in clean_sym:
                clean_sym = f"{clean_sym}/USDT"
            elif clean_sym.endswith("USDT") and "/" not in clean_sym:
                clean_sym = f"{clean_sym[:-4]}/USDT"
            base = clean_sym.split("/")[0].upper()

            if base.startswith(EXCLUDED_SYNTHETIC_PREFIXES):
                continue

            quote_volume = float(data.get("quoteVolume", 0) or 0)
            if quote_volume < min_daily_volume:
                continue

            usdt_futures.append((clean_sym, quote_volume))

        usdt_futures.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        unique_symbols = []
        for sym, _ in usdt_futures:
            if sym not in seen:
                seen.add(sym)
                unique_symbols.append(sym)

        return unique_symbols[:limit]
    except Exception as e:
        logger.error(f"Failed to scan top volume symbols from Bybit: {e}")
        try:
            exchange_binance = ccxt.binanceusdm({"enableRateLimit": True})
            tickers = exchange_binance.fetch_tickers()
            usdt_futures = []
            for symbol, data in tickers.items():
                if "/USDT:USDT" in symbol or (symbol.endswith("USDT") and ":" not in symbol):
                    clean_sym = symbol.split(":")[0]
                    if not clean_sym.endswith("USDT"):
                        clean_sym = f"{clean_sym}/USDT"
                    base = clean_sym.split("/")[0].upper()
                    if base.startswith(EXCLUDED_SYNTHETIC_PREFIXES):
                        continue
                    quote_volume = float(data.get("quoteVolume", 0) or 0)
                    if quote_volume < min_daily_volume:
                        continue
                    usdt_futures.append((clean_sym, quote_volume))
            usdt_futures.sort(key=lambda x: x[1], reverse=True)
            seen = set()
            unique_symbols = []
            for sym, _ in usdt_futures:
                if sym not in seen:
                    seen.add(sym)
                    unique_symbols.append(sym)
            return unique_symbols[:limit]
        except Exception as ex_binance:
            logger.error(f"Fallback Binance scan also failed: {ex_binance}")
            return [
                "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
                "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT"
            ][:limit]


# ---------------------------------------------------------------------------
# TECHNICAL INDICATORS (WILDER-ACCURATE)
# ---------------------------------------------------------------------------

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.astype(float).ewm(span=period, adjust=False).mean()


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    if df.empty or len(df) < period + 1:
        return pd.Series(0.0, index=df.index)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Wilder's Directional Movement Index (ADX).
    Fixes the sign bug on -DM (prev_low - current_low) and applies Wilder EWM smoothing.
    """
    if df.empty or len(df) < period + 1:
        return pd.Series(0.0, index=df.index)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    atr_smooth = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth.replace(0.0, np.nan))

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    return dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)


def precompute_indicators(
    df: pd.DataFrame,
    df_1h: Optional[pd.DataFrame] = None,
    donchian_period: int = DONCHIAN_PERIOD,
    donchian_exit_period: int = DONCHIAN_EXIT_PERIOD,
    ema_period: int = EMA_TREND_PERIOD,
) -> pd.DataFrame:
    """Precomputes Donchian entry/exit channels, Wilder ATR & ADX, squeeze expansion, and anti-climax filters."""
    df = df.copy()
    df["ema_200"] = calculate_ema(df["close"], ema_period)
    df["vol_sma20"] = df["volume"].astype(float).rolling(VOLUME_SMA_PERIOD).mean()
    df["adx"] = calculate_adx(df, ADX_PERIOD)
    df["adx_rising"] = df["adx"] > df["adx"].shift(3)
    df["atr"] = calculate_atr(df, period=ATR_PERIOD)
    df["atr_sma20"] = df["atr"].rolling(20).mean()

    df["donchian_high"] = df["high"].astype(float).rolling(donchian_period).max().shift(1)
    df["donchian_low"] = df["low"].astype(float).rolling(donchian_period).min().shift(1)

    df["donchian_exit_low"] = df["low"].astype(float).rolling(donchian_exit_period).min().shift(1)
    df["donchian_exit_high"] = df["high"].astype(float).rolling(donchian_exit_period).max().shift(1)

    df["regime_valid"] = (df["adx"] >= MIN_ADX_THRESHOLD) | (
        (df["adx"] >= ADX_SQUEEZE_FLOOR) & df["adx_rising"]
    )
    df["vol_breakout"] = df["volume"].astype(float) >= df["vol_sma20"]

    bar_range = df["high"].astype(float) - df["low"].astype(float)
    df["not_overextended"] = (df["atr"] <= 0) | (bar_range <= (df["atr"] * MAX_BREAKOUT_BAR_ATR_MULT))

    df["bull_breakout"] = (df["close"] > df["donchian_high"]) & (df["close"] > df["open"])
    df["bear_breakout"] = (df["close"] < df["donchian_low"]) & (df["close"] < df["open"])

    return df


def compute_macro_regime(df_btc: pd.DataFrame) -> Optional[str]:
    """Determines macro crypto regime ('BULL' or 'BEAR') from BTC 4H 200 EMA."""
    if df_btc is None or df_btc.empty or len(df_btc) < EMA_TREND_PERIOD + 2:
        return None
    ema = calculate_ema(df_btc["close"], EMA_TREND_PERIOD)
    last_close = float(df_btc["close"].iloc[-1])
    last_ema = float(ema.iloc[-1])
    if last_close <= 0 or last_ema <= 0:
        return None
    return "BULL" if last_close >= last_ema else "BEAR"


# ---------------------------------------------------------------------------
# LIVE SIGNAL EVALUATION ENGINE
# ---------------------------------------------------------------------------

def evaluate_breakout_signals(
    df: pd.DataFrame,
    symbol: str,
    account_balance: float = 100.0,
    risk_pct: float = 1.0,
    use_ema_200_filter: bool = True,
    custom_atr_mult: Optional[float] = None,
    btc_regime: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    no_signal = {
        "action": "HOLD", "symbol": symbol, "direction": "NONE",
        "entry_price": 0.0, "stop_loss": 0.0, "take_profit": 0.0,
        "reason": "No condition met"
    }

    if df is None or df.empty or len(df) < EMA_TREND_PERIOD + 10:
        no_signal["reason"] = "Insufficient kline data for 200 EMA and Donchian indicators"
        return no_signal

    atr_mult = custom_atr_mult if custom_atr_mult is not None else ATR_SL_MULTIPLIER
    df_ind = precompute_indicators(df)
    last_row = df_ind.iloc[-1]

    current_price = float(last_row["close"])
    ema_200 = float(last_row["ema_200"])
    current_adx = float(last_row["adx"])
    current_atr = float(last_row["atr"])

    if current_price <= 0 or current_atr <= 0:
        no_signal["reason"] = "Invalid price or ATR value"
        return no_signal

    if not bool(last_row["regime_valid"]):
        no_signal["reason"] = (
            f"Regime Gate: ADX ({current_adx:.1f}) below threshold ({MIN_ADX_THRESHOLD}) and not expanding"
        )
        return no_signal

    if not bool(last_row["vol_breakout"]):
        no_signal["reason"] = "Volume Gate: Breakout volume below 20-SMA"
        return no_signal

    if not bool(last_row["not_overextended"]):
        bar_rng_atr = (float(last_row["high"]) - float(last_row["low"])) / current_atr
        no_signal["reason"] = (
            f"Climax Gate: Candle range ({bar_rng_atr:.2f}x ATR) > {MAX_BREAKOUT_BAR_ATR_MULT}x ATR cap"
        )
        return no_signal

    leverage = float(kwargs.get("leverage", DEFAULT_LEVERAGE) or DEFAULT_LEVERAGE)
    atr_pct = current_atr / current_price
    if atr_pct > MAX_ATR_PCT_OF_PRICE:
        no_signal["reason"] = (
            f"Volatility Gate: ATR/Price ({atr_pct * 100:.2f}%) > {MAX_ATR_PCT_OF_PRICE * 100:.1f}%"
        )
        return no_signal

    def _sl_exceeds_liq_safe_zone(entry_px: float, sl_px: float, lev: float) -> tuple[bool, float, float]:
        if entry_px <= 0 or sl_px <= 0 or lev <= 0:
            return True, 0.0, 0.0
        sl_dist_pct = abs(entry_px - sl_px) / entry_px
        max_safe_sl_pct = MAX_SL_TO_LIQ_RATIO / lev
        return (sl_dist_pct > max_safe_sl_pct), sl_dist_pct, max_safe_sl_pct

    is_btc = symbol.upper().startswith("BTC")
    btc_oracle_only = bool(kwargs.get("btc_oracle_only", BTC_ORACLE_ONLY_DEFAULT))
    long_only = bool(kwargs.get("long_only", LONG_ONLY_DEFAULT))
    if is_btc and btc_oracle_only:
        no_signal["reason"] = "BTC Oracle Gate: BTC/USDT reserved strictly as 200 EMA macro regime filter"
        return no_signal

    use_btc_filter = bool(kwargs.get("use_btc_regime_filter", True)) and not is_btc

    # LONG BREAKOUT SETUP
    trend_long_ok = (not use_ema_200_filter) or (current_price > ema_200)
    if bool(last_row["bull_breakout"]) and trend_long_ok:
        if use_btc_filter and btc_regime == "BEAR":
            no_signal["reason"] = "BTC Macro Gate: Blocking altcoin LONG while BTC < 200 EMA"
            return no_signal

        entry_price = current_price
        stop_loss = entry_price - (current_atr * atr_mult)
        too_wide, sl_pct, max_safe_pct = _sl_exceeds_liq_safe_zone(entry_price, stop_loss, leverage)
        if too_wide:
            no_signal["reason"] = (
                f"Liquidation Guard: Long SL distance ({sl_pct * 100:.1f}%) exceeds "
                f"safe {leverage:.0f}x cap ({max_safe_pct * 100:.1f}%)"
            )
            return no_signal
        sl_distance = entry_price - stop_loss
        risk_amt = float(account_balance) * (risk_pct / 100.0)
        position_size = round(risk_amt / sl_distance, 6) if sl_distance > 0 else 0.0

        return {
            "action": "BUY", "order_type": "MARKET", "symbol": symbol, "direction": "LONG",
            "regime": "4H_DONCHIAN_VOLATILITY_BREAKOUT",
            "entry_price": format_price(entry_price),
            "stop_loss": format_price(stop_loss),
            "take_profit": 0.0,
            "donchian_exit_level": format_price(float(last_row.get("donchian_exit_low", 0.0) or 0.0)),
            "trailing_atr_mult": float(ATR_TRAIL_MULTIPLIER),
            "trail_activation_r": float(TRAIL_ACTIVATION_R),
            "position_size": float(position_size),
            "reason": f"4H Donchian-{DONCHIAN_PERIOD} High Breakout + Vol + ADX {current_adx:.1f}"
        }

    # SHORT BREAKOUT SETUP
    trend_short_ok = (not use_ema_200_filter) or (current_price < ema_200)
    if bool(last_row["bear_breakout"]) and trend_short_ok:
        if long_only:
            no_signal["reason"] = "Long-Only Gate: 4H short breakdowns disabled (sitting in cash)"
            return no_signal
        if use_btc_filter and btc_regime == "BULL":
            no_signal["reason"] = "BTC Macro Gate: Blocking altcoin SHORT while BTC >= 200 EMA"
            return no_signal

        entry_price = current_price
        stop_loss = entry_price + (current_atr * atr_mult)
        too_wide, sl_pct, max_safe_pct = _sl_exceeds_liq_safe_zone(entry_price, stop_loss, leverage)
        if too_wide:
            no_signal["reason"] = (
                f"Liquidation Guard: Short SL distance ({sl_pct * 100:.1f}%) exceeds "
                f"safe {leverage:.0f}x cap ({max_safe_pct * 100:.1f}%)"
            )
            return no_signal
        sl_distance = stop_loss - entry_price
        risk_amt = float(account_balance) * (risk_pct / 100.0)
        position_size = round(risk_amt / sl_distance, 6) if sl_distance > 0 else 0.0

        return {
            "action": "SELL", "order_type": "MARKET", "symbol": symbol, "direction": "SHORT",
            "regime": "4H_DONCHIAN_VOLATILITY_BREAKOUT",
            "entry_price": format_price(entry_price),
            "stop_loss": format_price(stop_loss),
            "take_profit": 0.0,
            "donchian_exit_level": format_price(float(last_row.get("donchian_exit_high", 0.0) or 0.0)),
            "trailing_atr_mult": float(ATR_TRAIL_MULTIPLIER),
            "trail_activation_r": float(TRAIL_ACTIVATION_R),
            "position_size": float(position_size),
            "reason": f"4H Donchian-{DONCHIAN_PERIOD} Low Breakdown + Vol + ADX {current_adx:.1f}"
        }

    no_signal["reason"] = "No valid Donchian breakout matching macro trend rules"
    return no_signal


evaluate_signals = evaluate_breakout_signals
load_symbol_config = get_symbol_overrides