import os
import sys
import json
import time
import logging
import psycopg2
from psycopg2 import pool
import requests
from dotenv import load_dotenv

base_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(base_dir, ".env")
load_dotenv(dotenv_path=env_path)

_cfg_path = os.path.join(base_dir, "config.json")
try:
    with open(_cfg_path, "r", encoding="utf-8") as _f:
        STRATEGY_CONFIG = json.load(_f)
except Exception:
    STRATEGY_CONFIG = {}

DEFAULT_COOLDOWN_HOURS = int(STRATEGY_CONFIG.get("alert_cooldown_hours", 4))

logger = logging.getLogger("trading_agent")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

DB_URL = os.getenv("DATABASE_URL") or os.getenv("DB_URL")
if DB_URL:
    DB_URL = DB_URL.strip('"').strip("'")

DB_HOST = os.getenv("DB_HOST", "")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS")
DB_SSLMODE = os.getenv("DB_SSLMODE", "require")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

_db_pool = None


def init_db_pool():
    """Idempotent database connection pool initialization guard."""
    global _db_pool
    if _db_pool is not None:
        return
    try:
        if DB_URL:
            _db_pool = pool.ThreadedConnectionPool(1, 10, DB_URL)
        elif DB_HOST and DB_PASS:
            _db_pool = pool.ThreadedConnectionPool(
                minconn=1, maxconn=10,
                host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
                user=DB_USER, password=DB_PASS, sslmode=DB_SSLMODE,
                keepalives=1, keepalives_idle=30,
                keepalives_interval=10, keepalives_count=5
            )
        else:
            raise ValueError(
                "Database configuration missing: set DATABASE_URL/DB_URL or both DB_HOST and DB_PASS in .env"
            )
        logger.info("Database connection pool initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize DB connection pool: {e}")
        raise e


def get_db_pool():
    global _db_pool
    if _db_pool is None:
        init_db_pool()
    return _db_pool


class PooledConnectionWrapper:
    def __init__(self, conn, db_pool):
        self._conn = conn
        self._pool = db_pool

    def close(self):
        if self._conn and self._pool:
            try:
                self._pool.putconn(self._conn)
            except Exception:
                try:
                    self._conn.close()
                except Exception:
                    pass
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            try:
                self._conn.rollback()
            except Exception:
                pass
        self.close()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def get_db_connection():
    try:
        p = get_db_pool()
        conn = p.getconn()
        return PooledConnectionWrapper(conn, p)
    except Exception as e:
        logger.error(f"Unable to acquire database connection: {e}")
        return None


def normalize_symbol(symbol: str) -> str:
    if not symbol:
        return ""
    base = symbol.split(":")[0].strip()
    cleaned = base.replace("/", "").replace("_", "").replace("-", "").strip().upper()
    if cleaned.endswith("USDTUSDT"):
        cleaned = cleaned[:-4]
    return cleaned


def to_standard_pair(symbol: str) -> str:
    """Converts any symbol variant ('SOL/USDT:USDT', 'SOLUSDT', 'sol/usdt') into 'SOL/USDT'."""
    norm = normalize_symbol(symbol)
    if not norm:
        return symbol
    if norm.endswith("USDT") and len(norm) > 4:
        return f"{norm[:-4]}/USDT"
    if norm.endswith("USDC") and len(norm) > 4:
        return f"{norm[:-4]}/USDC"
    return norm


def persist_executed_trade_with_retry(
    symbol: str,
    direction: str,
    fill_price: float,
    stop_loss: float,
    executed_qty: float,
    account_balance: float,
    risk_pct_value: float,
    max_attempts: int = 3,
    base_delay_sec: float = 0.5,
):
    """
    Persists an already-filled exchange trade into trade_setups with retries.
    Uses explicit row-locked lookup by normalized pair so it never fails due to
    pair format variations ('SOL/USDT' vs 'SOL/USDT:USDT') or index constraints.
    """
    last_err = None
    norm_sym = normalize_symbol(symbol)
    std_pair = to_standard_pair(symbol)
    dir_clean = str(direction or "").upper().strip()

    for attempt in range(1, max_attempts + 1):
        conn_db = get_db_connection()
        if not conn_db:
            last_err = RuntimeError(
                f"[{symbol}] DB connection unavailable (pool returned None) on attempt {attempt}/{max_attempts}"
            )
            logger.error(str(last_err))
        else:
            try:
                with conn_db.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, stop_loss, initial_stop_loss
                        FROM trade_setups
                        WHERE UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')) = %s
                          AND trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                        ORDER BY id DESC
                        LIMIT 1
                        FOR UPDATE;
                        """,
                        (norm_sym,),
                    )
                    existing = cur.fetchone()

                    if existing:
                        trade_id = int(existing[0])
                        cur.execute(
                            """
                            UPDATE trade_setups
                            SET pair = %s,
                                direction = %s,
                                entry_price = %s,
                                stop_loss = COALESCE(NULLIF(%s, 0.0), stop_loss),
                                initial_stop_loss = COALESCE(NULLIF(%s, 0.0), initial_stop_loss),
                                take_profit = 0.0,
                                highest_price = %s,
                                lowest_price = %s,
                                position_size = %s,
                                account_balance = %s,
                                risk_pct = %s,
                                status = 'EXECUTED',
                                updated_at = NOW()
                            WHERE id = %s
                            RETURNING id;
                            """,
                            (
                                std_pair, dir_clean, fill_price, stop_loss, stop_loss,
                                fill_price, fill_price, executed_qty, account_balance,
                                risk_pct_value, trade_id,
                            ),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO trade_setups
                            (pair, direction, entry_price, stop_loss, initial_stop_loss, take_profit,
                             highest_price, lowest_price, position_size, account_balance, risk_pct,
                             status, trade_state, updated_at)
                            VALUES (%s, %s, %s, %s, %s, 0.0, %s, %s, %s, %s, %s, 'EXECUTED', 'OPEN', NOW())
                            RETURNING id;
                            """,
                            (
                                std_pair, dir_clean, fill_price, stop_loss, stop_loss,
                                fill_price, fill_price, executed_qty, account_balance, risk_pct_value,
                            ),
                        )

                    row = cur.fetchone()
                    conn_db.commit()
                    if row and row[0] is not None:
                        return int(row[0])
                    last_err = RuntimeError(
                        f"[{symbol}] Upsert returned no trade_id on attempt {attempt}/{max_attempts}"
                    )
                    logger.error(str(last_err))
            except Exception as db_err:
                try:
                    conn_db.rollback()
                except Exception:
                    pass
                last_err = RuntimeError(
                    f"[{symbol}] DB upsert failed on attempt {attempt}/{max_attempts}: {db_err}"
                )
                logger.error(str(last_err), exc_info=True)
            finally:
                release_db_connection(conn_db)

        if attempt < max_attempts:
            time.sleep(base_delay_sec * attempt)

    raise last_err or RuntimeError(f"[{symbol}] Failed to persist executed trade after {max_attempts} attempts")


def release_db_connection(conn):
    global _db_pool
    if conn:
        if isinstance(conn, PooledConnectionWrapper):
            conn.close()
        elif _db_pool:
            try:
                _db_pool.putconn(conn)
            except Exception:
                pass


def finalize_trade_in_db(
    trade_id: int,
    exit_price: float,
    pnl_usd: float,
    pnl_pct: float,
    outcome: str,
    fee_usd: float = 0.0
):
    """Centralized database update wrapper to record trade state upon closure."""
    conn = get_db_connection()
    if not conn:
        return
    try:
        pair = None
        with conn.cursor() as cur:
            cur.execute("SELECT pair FROM trade_setups WHERE id = %s;", (trade_id,))
            row = cur.fetchone()
            if row:
                pair = row[0]

            cur.execute("""
                UPDATE trade_setups 
                SET trade_state = 'CLOSED', 
                    status = 'CLOSED', 
                    exit_price = %s, 
                    pnl_usd = %s, 
                    pnl_pct = %s, 
                    fee_usd = %s,
                    outcome = %s, 
                    closed_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s;
            """, (round(exit_price, 8), round(pnl_usd, 4), round(pnl_pct, 4), round(fee_usd, 4), outcome, trade_id))
            conn.commit()
            logger.info(
                f"Database Record #{trade_id} finalized as CLOSED "
                f"(PnL: ${pnl_usd:.2f}, Fees: ${fee_usd:.2f}, Outcome: {outcome})."
            )

        if pair and outcome in ["WIN", "LOSS", "BREAKEVEN"]:
            set_asset_cooldown(pair, hours=DEFAULT_COOLDOWN_HOURS)
        else:
            logger.info(f"[{pair}] Cooldown skipped for outcome '{outcome}' on Trade #{trade_id}.")
    except Exception as e:
        logger.error(f"Failed to finalize trade record #{trade_id} in database: {e}")
    finally:
        release_db_connection(conn)


def check_asset_cooldown(symbol: str) -> bool:
    conn = get_db_connection()
    if not conn:
        return False
    try:
        clean_symbol = normalize_symbol(symbol)
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 1 FROM strategy_parameters 
                WHERE UPPER(REPLACE(REPLACE(REPLACE(symbol, '/', ''), ':', ''), '_', '')) = %s
                  AND cooldown_until > CURRENT_TIMESTAMP
                LIMIT 1;
            """, (clean_symbol,))
            return cursor.fetchone() is not None
    except Exception as e:
        logger.error(f"[{symbol}] Error checking asset cooldown: {e}")
        return False
    finally:
        release_db_connection(conn)


def set_asset_cooldown(symbol: str, hours: int = DEFAULT_COOLDOWN_HOURS):
    conn = get_db_connection()
    if not conn:
        return
    try:
        clean_symbol = normalize_symbol(symbol)
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO strategy_parameters (symbol, cooldown_until, updated_at)
                VALUES (%s, CURRENT_TIMESTAMP + (%s || ' hours')::INTERVAL, CURRENT_TIMESTAMP)
                ON CONFLICT (symbol) DO UPDATE SET
                    cooldown_until = CURRENT_TIMESTAMP + (%s || ' hours')::INTERVAL,
                    updated_at = CURRENT_TIMESTAMP;
            """, (clean_symbol, hours, hours))
            conn.commit()
            logger.info(f"[{symbol}] Cooldown set/updated for {hours} hour(s).")
    except Exception as e:
        logger.error(f"[{symbol}] Error setting asset cooldown: {e}")
    finally:
        release_db_connection(conn)


def clear_asset_cooldown(symbol: str):
    clean_symbol = normalize_symbol(symbol)
    if hasattr(sys.modules[__name__], "COOLDOWN_CACHE"):
        getattr(sys.modules[__name__], "COOLDOWN_CACHE").pop(clean_symbol, None)

    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    UPDATE strategy_parameters 
                    SET cooldown_until = NULL, updated_at = CURRENT_TIMESTAMP 
                    WHERE UPPER(REPLACE(REPLACE(REPLACE(symbol, '/', ''), ':', ''), '_', '')) = %s;
                """, (clean_symbol,))
                conn.commit()
                logger.info(f"Cleared cooldown for {clean_symbol} in DB.")
        except Exception as e:
            logger.error(f"Failed to clear cooldown in DB for {clean_symbol}: {e}")
        finally:
            release_db_connection(conn)


def clear_all_asset_cooldowns():
    if hasattr(sys.modules[__name__], "COOLDOWN_CACHE"):
        getattr(sys.modules[__name__], "COOLDOWN_CACHE").clear()

    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    UPDATE strategy_parameters 
                    SET cooldown_until = NULL, updated_at = CURRENT_TIMESTAMP;
                """)
                conn.commit()
                logger.info("Cleared ALL asset cooldowns in DB.")
        except Exception as e:
            logger.error(f"Failed to clear all cooldowns in DB: {e}")
        finally:
            release_db_connection(conn)


def verify_base_schema():
    """Ensures trade_setups and strategy_parameters exist with normalized deduplication and unique index."""
    conn = get_db_connection()
    if not conn:
        logger.error("Database connection unavailable for schema check.")
        return

    try:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_setups (
                id SERIAL PRIMARY KEY,
                pair VARCHAR(32) NOT NULL,
                direction VARCHAR(10) NOT NULL,
                entry_price NUMERIC(18, 8) NOT NULL,
                stop_loss NUMERIC(18, 8),
                initial_stop_loss NUMERIC(18, 8),
                take_profit NUMERIC(18, 8),
                risk_reward_ratio NUMERIC(18, 2),
                account_balance NUMERIC(18, 8),
                risk_pct NUMERIC(18, 2) DEFAULT 1.0,
                position_size NUMERIC(18, 8) NOT NULL,
                status VARCHAR(20) DEFAULT 'EXECUTED',
                trade_state VARCHAR(20) DEFAULT 'OPEN',
                exit_price NUMERIC(18, 8),
                pnl_usd NUMERIC(18, 8),
                pnl_pct NUMERIC(18, 8),
                fee_usd NUMERIC(18, 8) DEFAULT 0.0,
                outcome VARCHAR(20),
                highest_price NUMERIC(18, 8),
                lowest_price NUMERIC(18, 8),
                trailing_stop_price NUMERIC(18, 8),
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                closed_at TIMESTAMP WITH TIME ZONE
            );
        """)

        trade_columns = [
            "stop_loss NUMERIC(18, 8)",
            "initial_stop_loss NUMERIC(18, 8)",
            "take_profit NUMERIC(18, 8)",
            "risk_reward_ratio NUMERIC(18, 2)",
            "risk_pct NUMERIC(18, 2) DEFAULT 1.0",
            "trade_state VARCHAR(20) DEFAULT 'OPEN'",
            "exit_price NUMERIC(18, 8)",
            "pnl_usd NUMERIC(18, 8)",
            "pnl_pct NUMERIC(18, 8)",
            "fee_usd NUMERIC(18, 8) DEFAULT 0.0",
            "outcome VARCHAR(20)",
            "highest_price NUMERIC(18, 8)",
            "lowest_price NUMERIC(18, 8)",
            "trailing_stop_price NUMERIC(18, 8)",
            "updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP",
            "closed_at TIMESTAMP WITH TIME ZONE"
        ]
        for col in trade_columns:
            cursor.execute(f"ALTER TABLE trade_setups ADD COLUMN IF NOT EXISTS {col};")

        cursor.execute("""
            UPDATE trade_setups 
            SET initial_stop_loss = stop_loss 
            WHERE initial_stop_loss IS NULL AND stop_loss IS NOT NULL;
        """)

        # Deduplicate active rows by normalized symbol before creating the partial unique index
        cursor.execute("""
            UPDATE trade_setups t
            SET trade_state = 'CLOSED',
                status = 'CLOSED',
                outcome = COALESCE(outcome, 'DEDUP_CLOSED'),
                closed_at = COALESCE(closed_at, CURRENT_TIMESTAMP),
                updated_at = CURRENT_TIMESTAMP
            WHERE trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
              AND id NOT IN (
                  SELECT MAX(id)
                  FROM trade_setups
                  WHERE trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL')
                  GROUP BY UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', ''))
              );
        """)

        cursor.execute("DROP INDEX IF EXISTS uq_trade_setups_active_pair;")
        cursor.execute("""
            CREATE UNIQUE INDEX uq_trade_setups_active_pair
            ON trade_setups (UPPER(REPLACE(REPLACE(REPLACE(pair, '/', ''), ':', ''), '_', '')))
            WHERE trade_state IN ('OPEN', 'EXECUTED', 'BE_LOCKED', 'TRAILING', 'STRUCTURAL_TRAIL');
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS strategy_parameters (
                id SERIAL PRIMARY KEY,
                symbol VARCHAR(32) UNIQUE NOT NULL,
                adx_period INT DEFAULT 14,
                adx_threshold FLOAT DEFAULT 16.0,
                use_adx_filter BOOLEAN DEFAULT TRUE,
                risk_pct NUMERIC NOT NULL DEFAULT 1.0,
                atr_period INT DEFAULT 14,
                atr_mult FLOAT DEFAULT 2.5,
                cooldown_until TIMESTAMP WITH TIME ZONE,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
            );
        """)

        cursor.execute("ALTER TABLE strategy_parameters ADD COLUMN IF NOT EXISTS cooldown_until TIMESTAMP WITH TIME ZONE;")
        cursor.execute("ALTER TABLE strategy_parameters ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP;")

        conn.commit()
        cursor.close()
        logger.info("Database base schema and partial unique index verified successfully.")
    except Exception as e:
        conn.rollback()
        logger.error(f"Schema auto-update error: {e}")
    finally:
        release_db_connection(conn)


def calculate_pnl(
    direction: str,
    entry_price: float,
    current_price: float,
    quantity: float,
    account_balance: float = 100.0,
    total_fees: float = 0.0,
    exchange_closed_pnl: float = None
) -> tuple:
    """
    Calculates net PnL in USD, return % on account equity, and trade outcome.
    Note: Bybit V5 closedPnl is ALREADY net of open fees, close fees, and funding;
    do NOT subtract fees again when exchange_closed_pnl is provided.
    """
    dir_clean = str(direction).strip().upper()
    if exchange_closed_pnl is not None:
        pnl_usd = float(exchange_closed_pnl)
    else:
        if dir_clean in ["BUY", "LONG"]:
            gross_pnl = (current_price - entry_price) * quantity
        elif dir_clean in ["SELL", "SHORT"]:
            gross_pnl = (entry_price - current_price) * quantity
        else:
            gross_pnl = 0.0

        if total_fees is not None and abs(total_fees) > 0:
            net_fees = abs(float(total_fees))
        else:
            net_fees = (entry_price + current_price) * quantity * 0.00055
        pnl_usd = gross_pnl - net_fees

    pnl_pct = (pnl_usd / account_balance) * 100.0 if account_balance > 0 else 0.0
    outcome = "WIN" if pnl_usd > 0 else ("LOSS" if pnl_usd < 0 else "BREAKEVEN")
    return round(pnl_usd, 4), round(pnl_pct, 4), outcome


def send_telegram_notification(message: str) -> bool:
    bot_token = TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message, "parse_mode": "HTML"}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        return resp.status_code == 200
    except Exception:
        return False


def close_trade_manually(trade_id: int, exit_price: float, reason: str = "MANUAL_CLOSE") -> bool:
    conn = get_db_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT direction, entry_price, position_size, account_balance, pair 
            FROM trade_setups WHERE id = %s AND status IN ('EXECUTED', 'PENDING');
        """, (trade_id,))
        row = cursor.fetchone()
        if not row:
            cursor.close()
            return False
        direction, entry_price, position_size, account_balance, pair = row
        cursor.close()

        est_fee = (float(entry_price) + float(exit_price)) * float(position_size) * 0.00055
        pnl_usd, pnl_pct, outcome = calculate_pnl(
            direction,
            float(entry_price),
            float(exit_price),
            float(position_size),
            float(account_balance or 100.0),
            total_fees=est_fee,
        )
        finalize_trade_in_db(trade_id, exit_price, pnl_usd, pnl_pct, outcome, fee_usd=est_fee)
        emoji = "🔴" if pnl_usd < 0 else "🟢"
        send_telegram_notification(
            f"{emoji} MANUAL TRADE CLOSED ({reason})\n\n"
            f"Trade ID: #{trade_id}\n"
            f"Pair: {pair}\n"
            f"Exit Price: ${exit_price:.5f}\n"
            f"PnL: ${pnl_usd:,.2f} ({pnl_pct:.2f}%)"
        )
        return True
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"[Manual Close Error]: {e}")
        return False
    finally:
        release_db_connection(conn)


def check_daily_circuit_breaker(max_loss_pct: float = 3.0, account_balance: float = 100.0) -> bool:
    conn = get_db_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT SUM(pnl_usd) FROM trade_setups 
            WHERE status = 'CLOSED' 
              AND closed_at >= CURRENT_DATE 
              AND outcome IN ('WIN', 'LOSS', 'BREAKEVEN');
        """)
        row = cursor.fetchone()
        cursor.close()
        daily_pnl = float(row[0]) if row and row[0] is not None else 0.0
        max_loss_usd = -1.0 * abs(account_balance * (max_loss_pct / 100.0))
        if daily_pnl <= max_loss_usd:
            logger.warning(
                f"Daily Circuit Breaker Active! Verified Daily PnL (${daily_pnl:.2f}) <= Max Loss (${max_loss_usd:.2f})"
            )
            return True
        return False
    except Exception as e:
        logger.error(f"[Circuit Breaker Error]: {e}")
        return False
    finally:
        release_db_connection(conn)


def ensure_schema_updated():
    """Ensures database tables, tracking columns, and partial unique index are up to date."""
    verify_base_schema()