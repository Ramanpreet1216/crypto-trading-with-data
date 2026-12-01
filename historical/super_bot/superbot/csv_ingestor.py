"""Incremental, memory-safe CSV metadata auditor and bulk MariaDB/MySQL ingestor."""
import os
import glob
import csv
import time
from datetime import datetime, timezone
from collections import defaultdict
import pandas as pd

from superbot.settings import HISTORICAL_DIR, EXCLUDED_SYMBOLS
from superbot.db import get_raw_connection, init_schema

TF_EXPECTED_MS = {
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}

TIMEFRAME_ORDER = ["15m", "1h", "4h", "1d", "1w", "1M"]


def _inspect_csv_fast(filepath: str, timeframe: str) -> dict:
    """Inspect a single CSV without holding multiple files in RAM."""
    df = pd.read_csv(filepath, usecols=["timestamp", "datetime", "open", "high", "low", "close", "volume"])
    n = len(df)
    if n == 0:
        return {"rows": 0, "gaps": 0, "first_ts": None, "last_ts": None}
    gaps = 0
    if timeframe in TF_EXPECTED_MS and n > 1:
        diffs = df["timestamp"].diff().dropna()
        gaps = int((diffs > TF_EXPECTED_MS[timeframe] * 1.5).sum())
    return {
        "rows": int(n),
        "gaps": gaps,
        "first_ts": int(df["timestamp"].iloc[0]),
        "first_dt": str(df["datetime"].iloc[0]),
        "last_ts": int(df["timestamp"].iloc[-1]),
        "last_dt": str(df["datetime"].iloc[-1]),
    }


def _classify_coin(symbol: str, timeframes: set, total_rows: int) -> tuple[bool, str | None]:
    if symbol in EXCLUDED_SYMBOLS:
        return False, "Stablecoin/pegged asset excluded from directional futures"
    if not symbol.isascii() or not symbol.isalnum():
        return False, "Non-ASCII or malformed symbol"
    if "1h" not in timeframes and "15m" not in timeframes:
        return False, "Missing intraday execution timeframes (15m/1h)"
    if total_rows < 200:
        return False, "Insufficient historical candles"
    return True, None


def register_coins_from_csvs(data_dir: str = HISTORICAL_DIR) -> dict:
    """Scan all CSV headers/bounds and populate the centralized `coins` table."""
    init_schema()
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    coin_info = defaultdict(dict)

    for f in files:
        bn = os.path.basename(f)
        parts = bn[:-4].rsplit("_", 1)
        if len(parts) != 2:
            continue
        symbol, tf = parts
        meta = _inspect_csv_fast(f, tf)
        if meta["rows"] > 0:
            coin_info[symbol][tf] = meta

    conn = get_raw_connection()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    registered = 0
    eligible_count = 0

    try:
        with conn.cursor() as cur:
            for symbol, tfs in sorted(coin_info.items()):
                tf_list = sorted(
                    tfs.keys(),
                    key=lambda x: TIMEFRAME_ORDER.index(x) if x in TIMEFRAME_ORDER else 99,
                )
                first_ts = min(v["first_ts"] for v in tfs.values())
                last_ts = max(v["last_ts"] for v in tfs.values())
                first_dt = datetime.fromtimestamp(first_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                last_dt = datetime.fromtimestamp(last_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                total_candles = sum(v["rows"] for v in tfs.values())
                gap_count = sum(v["gaps"] for v in tfs.values())
                has_all_tfs = len(set(tf_list) & set(TIMEFRAME_ORDER)) == 6
                base_asset = symbol[:-4] if symbol.endswith("USDT") else symbol
                quote_asset = "USDT" if symbol.endswith("USDT") else "USD"
                is_eligible, excl_reason = _classify_coin(symbol, set(tf_list), total_candles)

                cur.execute(
                    """
                    INSERT INTO coins (
                        symbol, base_asset, quote_asset, listing_ts_ms, listing_dt,
                        last_ts_ms, last_dt, timeframes_csv, has_all_tfs,
                        total_candles, gap_count, is_eligible, exclusion_reason, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        listing_ts_ms = VALUES(listing_ts_ms),
                        listing_dt = VALUES(listing_dt),
                        last_ts_ms = VALUES(last_ts_ms),
                        last_dt = VALUES(last_dt),
                        timeframes_csv = VALUES(timeframes_csv),
                        has_all_tfs = VALUES(has_all_tfs),
                        total_candles = VALUES(total_candles),
                        gap_count = VALUES(gap_count),
                        is_eligible = VALUES(is_eligible),
                        exclusion_reason = VALUES(exclusion_reason),
                        updated_at = VALUES(updated_at)
                    """,
                    (
                        symbol, base_asset, quote_asset, first_ts, first_dt,
                        last_ts, last_dt, ",".join(tf_list), int(has_all_tfs),
                        total_candles, gap_count, int(is_eligible), excl_reason, now_str,
                    ),
                )
                registered += 1
                if is_eligible:
                    eligible_count += 1
        conn.commit()
    finally:
        conn.close()

    return {
        "files_scanned": len(files),
        "coins_registered": registered,
        "eligible_coins": eligible_count,
        "excluded_coins": registered - eligible_count,
    }


def _count_csv_rows(filepath: str) -> int:
    with open(filepath, "rb") as f:
        return max(0, sum(1 for _ in f) - 1)


def _ingest_single_csv(conn, coin_id: int, timeframe: str, filepath: str) -> int:
    """Use LOAD DATA LOCAL INFILE when allowed; fall back to chunked executemany."""
    norm_path = filepath.replace("\\", "/")
    sql_load = (
        f"LOAD DATA LOCAL INFILE '{norm_path}' "
        "IGNORE INTO TABLE historical_candles "
        "FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '\"' "
        "LINES TERMINATED BY '\\n' "
        "IGNORE 1 LINES "
        "(timestamp_ms, @dt_str, open, high, low, close, volume) "
        "SET coin_id = %s, timeframe = %s, "
        "candle_dt = STR_TO_DATE(TRIM(@dt_str), '%%Y-%%m-%%d %%H:%%i:%%s')"
    )
    try:
        with conn.cursor() as cur:
            cur.execute(sql_load, (coin_id, timeframe))
        conn.commit()
        return _count_csv_rows(filepath)
    except Exception:
        conn.rollback()

    # Fallback: chunked streaming insert (20,000 rows per batch, low RAM)
    total = 0
    insert_sql = (
        "INSERT IGNORE INTO historical_candles "
        "(coin_id, timeframe, timestamp_ms, candle_dt, open, high, low, close, volume) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
    )
    for chunk in pd.read_csv(filepath, chunksize=20000):
        rows = [
            (
                coin_id,
                timeframe,
                int(r.timestamp),
                str(r.datetime),
                float(r.open),
                float(r.high),
                float(r.low),
                float(r.close),
                float(r.volume),
            )
            for r in chunk.itertuples(index=False)
        ]
        with conn.cursor() as cur:
            cur.executemany(insert_sql, rows)
        conn.commit()
        total += len(rows)
    return total


def ingest_all_csvs(
    data_dir: str = HISTORICAL_DIR,
    only_symbols: list[str] | None = None,
    only_timeframes: list[str] | None = None,
    job_id: str | None = None,
) -> dict:
    """Incrementally ingest CSV datasets into MariaDB with resume support."""
    meta_summary = register_coins_from_csvs(data_dir)
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if only_symbols:
        sym_set = {s.upper() for s in only_symbols}
        files = [f for f in files if os.path.basename(f).rsplit("_", 1)[0] in sym_set]
    if only_timeframes:
        tf_set = set(only_timeframes)
        files = [f for f in files if os.path.basename(f)[:-4].rsplit("_", 1)[1] in tf_set]

    conn = get_raw_connection()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    job_key = job_id or f"csv_ingest_{int(time.time())}"
    processed = 0
    skipped = 0
    rows_ingested = 0

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol, coin_id FROM coins")
            coin_map = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute(
                """
                INSERT INTO background_jobs (job_id, job_type, status, total_items, processed_items, pause_requested, started_at, updated_at)
                VALUES (%s, 'CSV_INGESTION', 'RUNNING', %s, 0, 0, %s, %s)
                ON DUPLICATE KEY UPDATE status='RUNNING', total_items=%s, updated_at=%s
                """,
                (job_key, len(files), now_str, now_str, len(files), now_str),
            )
        conn.commit()

        for idx, f in enumerate(files, 1):
            bn = os.path.basename(f)
            symbol, tf = bn[:-4].rsplit("_", 1)
            coin_id = coin_map.get(symbol)
            if coin_id is None:
                continue

            # Check pause flag
            with conn.cursor() as cur:
                cur.execute("SELECT pause_requested FROM background_jobs WHERE job_id=%s", (job_key,))
                p_row = cur.fetchone()
                if p_row and p_row[0]:
                    cur.execute("UPDATE background_jobs SET status='PAUSED', updated_at=%s WHERE job_id=%s", (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key))
                    conn.commit()
                    return {"status": "PAUSED", "processed": processed, "skipped": skipped, "rows_ingested": rows_ingested}

                cur.execute(
                    "SELECT COUNT(*) FROM historical_candles WHERE coin_id=%s AND timeframe=%s",
                    (coin_id, tf),
                )
                existing_cnt = cur.fetchone()[0]

            expected_cnt = _count_csv_rows(f)
            if existing_cnt >= expected_cnt and expected_cnt > 0:
                skipped += 1
            else:
                rows_ingested += _ingest_single_csv(conn, coin_id, tf, f)
                processed += 1

            if idx % 20 == 0 or idx == len(files):
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE background_jobs SET processed_items=%s, last_checkpoint=%s, updated_at=%s WHERE job_id=%s",
                        (idx, bn, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
                    )
                conn.commit()
                print(f"[CSV Ingestor] {idx}/{len(files)} files ({bn}) | ingested={processed}, skipped={skipped}", flush=True)

        with conn.cursor() as cur:
            cur.execute(
                "UPDATE background_jobs SET status='COMPLETED', processed_items=%s, updated_at=%s WHERE job_id=%s",
                (len(files), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "status": "COMPLETED",
        "meta": meta_summary,
        "files_total": len(files),
        "files_ingested": processed,
        "files_skipped": skipped,
        "rows_ingested": rows_ingested,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Super Bot CSV Metadata & Ingestion Tool")
    parser.add_argument("--meta-only", action="store_true", help="Only sync coins metadata table")
    parser.add_argument("--timeframes", nargs="*", default=None, help="Filter timeframes e.g. 1d 4h 1h")
    parser.add_argument("--coins", nargs="*", default=None, help="Filter coins e.g. BTCUSDT ETHUSDT")
    args = parser.parse_args()

    if args.meta_only:
        print("Metadata sync:", register_coins_from_csvs())
    else:
        print("Ingestion result:", ingest_all_csvs(only_symbols=args.coins, only_timeframes=args.timeframes))
