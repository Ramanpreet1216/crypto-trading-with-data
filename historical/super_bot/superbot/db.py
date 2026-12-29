"""Centralized MySQL/MariaDB database layer for Super Bot."""
import os
import json
import subprocess
from datetime import datetime, timezone
import pymysql
from sqlalchemy import (
    create_engine, MetaData, Table, Column, Integer, BigInteger, String,
    Float, Boolean, Text, DateTime, Date, Index, text
)
from sqlalchemy.pool import QueuePool

from superbot.settings import DB_CONFIG, BACKUP_DIR

metadata = MetaData()

# 1. Coins Registry
coins_table = Table(
    "coins", metadata,
    Column("coin_id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(32), unique=True, nullable=False),
    Column("base_asset", String(24), nullable=False),
    Column("quote_asset", String(12), nullable=False, default="USDT"),
    Column("listing_ts_ms", BigInteger, nullable=True),
    Column("listing_dt", DateTime, nullable=True),
    Column("last_ts_ms", BigInteger, nullable=True),
    Column("last_dt", DateTime, nullable=True),
    Column("timeframes_csv", String(64), nullable=False, default=""),
    Column("has_all_tfs", Boolean, nullable=False, default=False),
    Column("total_candles", BigInteger, nullable=False, default=0),
    Column("gap_count", Integer, nullable=False, default=0),
    Column("avg_daily_vol_usdt", Float, nullable=False, default=0.0),
    Column("btc_correlation", Float, nullable=False, default=0.0),
    Column("fake_wick_rate_pct", Float, nullable=False, default=0.0),
    Column("is_eligible", Boolean, nullable=False, default=True),
    Column("exclusion_reason", String(255), nullable=True),
    Column("updated_at", DateTime, nullable=False),
)

# 2. Historical Candles (Clustered PK avoids redundant secondary index overhead across ~26M rows)
historical_candles_table = Table(
    "historical_candles", metadata,
    Column("coin_id", Integer, nullable=False, primary_key=True),
    Column("timeframe", String(8), nullable=False, primary_key=True),
    Column("timestamp_ms", BigInteger, nullable=False, primary_key=True),
    Column("candle_dt", DateTime, nullable=False),
    Column("open", Float, nullable=False),
    Column("high", Float, nullable=False),
    Column("low", Float, nullable=False),
    Column("close", Float, nullable=False),
    Column("volume", Float, nullable=False),
)

# 3. Strategies & Versions
strategies_table = Table(
    "strategies", metadata,
    Column("strategy_id", String(64), primary_key=True),
    Column("name", String(128), nullable=False),
    Column("family", String(64), nullable=False),
    Column("version", Integer, nullable=False, default=1),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("timeframe", String(8), nullable=False),
    Column("status", String(24), nullable=False, default="CANDIDATE"),  # CANDIDATE, VALIDATED, PAPER_ACTIVE, SUSPENDED, RETIRED
    Column("description", Text, nullable=True),
    Column("created_at", DateTime, nullable=False),
)

strategy_parameters_table = Table(
    "strategy_parameters", metadata,
    Column("param_id", Integer, primary_key=True, autoincrement=True),
    Column("strategy_id", String(64), unique=True, nullable=False),
    Column("param_hash", String(64), nullable=False, index=True),
    Column("params_json", Text, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

strategy_versions_table = Table(
    "strategy_versions", metadata,
    Column("version_id", Integer, primary_key=True, autoincrement=True),
    Column("strategy_id", String(64), nullable=False, index=True),
    Column("version_num", Integer, nullable=False),
    Column("params_json", Text, nullable=False),
    Column("change_reason", Text, nullable=True),
    Column("parent_version", Integer, nullable=True),
    Column("out_of_sample_score", Float, nullable=True),
    Column("is_active", Boolean, nullable=False, default=False),
    Column("created_at", DateTime, nullable=False),
)

# 4. Optimization Experiments
optimization_experiments_table = Table(
    "optimization_experiments", metadata,
    Column("experiment_id", Integer, primary_key=True, autoincrement=True),
    Column("batch_id", String(64), nullable=False, index=True),
    Column("strategy_id", String(64), nullable=False, index=True),
    Column("param_hash", String(64), nullable=False),
    Column("coin_symbol", String(32), nullable=False),
    Column("timeframe", String(8), nullable=False),
    Column("split_type", String(24), nullable=False),  # IN_SAMPLE, OUT_OF_SAMPLE, WALK_FORWARD
    Column("status", String(24), nullable=False, default="COMPLETED"),
    Column("composite_score", Float, nullable=False, default=0.0),
    Column("expectancy_inr", Float, nullable=False, default=0.0),
    Column("profit_factor", Float, nullable=False, default=0.0),
    Column("sharpe_ratio", Float, nullable=False, default=0.0),
    Column("sortino_ratio", Float, nullable=False, default=0.0),
    Column("max_drawdown_pct", Float, nullable=False, default=0.0),
    Column("recovery_factor", Float, nullable=False, default=0.0),
    Column("win_rate_pct", Float, nullable=False, default=0.0),
    Column("total_trades", Integer, nullable=False, default=0),
    Column("avg_win_inr", Float, nullable=False, default=0.0),
    Column("avg_loss_inr", Float, nullable=False, default=0.0),
    Column("net_profit_inr", Float, nullable=False, default=0.0),
    Column("walk_forward_pass", Boolean, nullable=False, default=False),
    Column("created_at", DateTime, nullable=False),
    Index("idx_opt_unique_run", "coin_symbol", "timeframe", "param_hash", "split_type", unique=True),
)

# 5. Backtest Runs & Trades
backtest_runs_table = Table(
    "backtest_runs", metadata,
    Column("run_id", String(64), primary_key=True),
    Column("strategy_id", String(64), nullable=False, index=True),
    Column("run_label", String(128), nullable=False),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("timeframe", String(8), nullable=False),
    Column("start_dt", DateTime, nullable=True),
    Column("end_dt", DateTime, nullable=True),
    Column("initial_capital_inr", Float, nullable=False),
    Column("tax_model", String(32), nullable=False),
    Column("total_trades", Integer, nullable=False, default=0),
    Column("wins", Integer, nullable=False, default=0),
    Column("losses", Integer, nullable=False, default=0),
    Column("breakevens", Integer, nullable=False, default=0),
    Column("win_rate_pct", Float, nullable=False, default=0.0),
    Column("profit_factor", Float, nullable=False, default=0.0),
    Column("expectancy_inr", Float, nullable=False, default=0.0),
    Column("sharpe_ratio", Float, nullable=False, default=0.0),
    Column("sortino_ratio", Float, nullable=False, default=0.0),
    Column("max_drawdown_inr", Float, nullable=False, default=0.0),
    Column("max_drawdown_pct", Float, nullable=False, default=0.0),
    Column("recovery_factor", Float, nullable=False, default=0.0),
    Column("gross_profit_inr", Float, nullable=False, default=0.0),
    Column("gross_loss_inr", Float, nullable=False, default=0.0),
    Column("total_fees_inr", Float, nullable=False, default=0.0),
    Column("total_gst_inr", Float, nullable=False, default=0.0),
    Column("total_funding_inr", Float, nullable=False, default=0.0),
    Column("total_slippage_inr", Float, nullable=False, default=0.0),
    Column("total_tds_withheld_inr", Float, nullable=False, default=0.0),
    Column("estimated_tax_inr", Float, nullable=False, default=0.0),
    Column("final_net_profit_inr", Float, nullable=False, default=0.0),
    Column("ending_wallet_inr", Float, nullable=False, default=0.0),
    Column("target_10k_achievable", Boolean, nullable=False, default=False),
    Column("feasibility_notes", Text, nullable=True),
    Column("created_at", DateTime, nullable=False),
)

backtest_trades_table = Table(
    "backtest_trades", metadata,
    Column("trade_id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("trading_pair", String(32), nullable=False),
    Column("strategy_id", String(64), nullable=False, index=True),
    Column("strategy_version", Integer, nullable=False, default=1),
    Column("timeframe", String(8), nullable=False),
    Column("signal_candle_ts", BigInteger, nullable=False),
    Column("entry_ts", BigInteger, nullable=False, index=True),
    Column("entry_dt", DateTime, nullable=False),
    Column("exit_ts", BigInteger, nullable=False),
    Column("exit_dt", DateTime, nullable=False),
    Column("side", String(8), nullable=False),
    Column("margin_inr", Float, nullable=False),
    Column("leverage", Float, nullable=False),
    Column("position_size_inr", Float, nullable=False),
    Column("qty", Float, nullable=False),
    Column("entry_price", Float, nullable=False),
    Column("exit_price", Float, nullable=False),
    Column("stop_loss", Float, nullable=False),
    Column("take_profit", Float, nullable=False),
    Column("mfe_pct", Float, nullable=False, default=0.0),
    Column("mae_pct", Float, nullable=False, default=0.0),
    Column("ltf_resolved", Boolean, nullable=False, default=False),
    Column("is_ambiguous", Boolean, nullable=False, default=False),
    Column("exit_reason", String(64), nullable=False),
    Column("gross_pnl_inr", Float, nullable=False),
    Column("fee_inr", Float, nullable=False),
    Column("gst_inr", Float, nullable=False),
    Column("funding_inr", Float, nullable=False),
    Column("slippage_inr", Float, nullable=False),
    Column("tds_withheld_inr", Float, nullable=False),
    Column("tax_estimate_inr", Float, nullable=False),
    Column("net_pnl_inr", Float, nullable=False),
    Column("indicators_json", Text, nullable=True),
    Column("is_simulated", Boolean, nullable=False, default=True),
)

# 6. Wick Forensics
wick_forensics_table = Table(
    "wick_forensics", metadata,
    Column("forensic_id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("trade_id", Integer, nullable=True),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("timeframe", String(8), nullable=False),
    Column("side", String(8), nullable=False),
    Column("entry_dt", DateTime, nullable=False),
    Column("exit_dt", DateTime, nullable=False),
    Column("upper_wick_pct", Float, nullable=False),
    Column("lower_wick_pct", Float, nullable=False),
    Column("body_pct", Float, nullable=False),
    Column("volume_spike_ratio", Float, nullable=False),
    Column("pre_atr_pct", Float, nullable=False),
    Column("pre_rsi", Float, nullable=False),
    Column("ema_distance_pct", Float, nullable=False),
    Column("sl_distance_pct", Float, nullable=False),
    Column("reversed_after_wick", Boolean, nullable=False, default=False),
    Column("ltf_would_prevent", Boolean, nullable=False, default=False),
    Column("wick_classification", String(48), nullable=False),
    Column("net_pnl_inr", Float, nullable=False),
)

# 7. Paper & Live Trades + Active Positions
paper_trades_table = Table(
    "paper_trades", metadata,
    Column("trade_id", Integer, primary_key=True, autoincrement=True),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("trading_pair", String(32), nullable=False),
    Column("strategy_id", String(64), nullable=False),
    Column("strategy_version", Integer, nullable=False, default=1),
    Column("timeframe", String(8), nullable=False),
    Column("side", String(8), nullable=False),
    Column("margin_inr", Float, nullable=False),
    Column("leverage", Float, nullable=False),
    Column("qty", Float, nullable=False),
    Column("entry_price", Float, nullable=False),
    Column("exit_price", Float, nullable=False),
    Column("stop_loss", Float, nullable=False),
    Column("take_profit", Float, nullable=False),
    Column("mfe_pct", Float, nullable=False, default=0.0),
    Column("mae_pct", Float, nullable=False, default=0.0),
    Column("exit_reason", String(128), nullable=False),
    Column("gross_pnl_inr", Float, nullable=False),
    Column("fee_inr", Float, nullable=False),
    Column("gst_inr", Float, nullable=False),
    Column("funding_inr", Float, nullable=False),
    Column("slippage_inr", Float, nullable=False),
    Column("tds_withheld_inr", Float, nullable=False),
    Column("tax_estimate_inr", Float, nullable=False),
    Column("net_pnl_inr", Float, nullable=False),
    Column("wallet_after_inr", Float, nullable=False),
    Column("entry_dt", DateTime, nullable=False),
    Column("exit_dt", DateTime, nullable=False),
    Column("is_simulated", Boolean, nullable=False, default=True),
)

live_trades_table = Table(
    "live_trades", metadata,
    Column("trade_id", Integer, primary_key=True, autoincrement=True),
    Column("exchange_order_id", String(64), nullable=True),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("trading_pair", String(32), nullable=False),
    Column("strategy_id", String(64), nullable=False),
    Column("strategy_version", Integer, nullable=False, default=1),
    Column("timeframe", String(8), nullable=False),
    Column("side", String(8), nullable=False),
    Column("margin_inr", Float, nullable=False),
    Column("leverage", Float, nullable=False),
    Column("qty", Float, nullable=False),
    Column("entry_price", Float, nullable=False),
    Column("exit_price", Float, nullable=False),
    Column("stop_loss", Float, nullable=False),
    Column("take_profit", Float, nullable=False),
    Column("exit_reason", String(128), nullable=False),
    Column("gross_pnl_inr", Float, nullable=False),
    Column("fee_inr", Float, nullable=False),
    Column("gst_inr", Float, nullable=False),
    Column("funding_inr", Float, nullable=False),
    Column("tds_withheld_inr", Float, nullable=False),
    Column("tax_estimate_inr", Float, nullable=False),
    Column("net_pnl_inr", Float, nullable=False),
    Column("entry_dt", DateTime, nullable=False),
    Column("exit_dt", DateTime, nullable=False),
)

active_positions_table = Table(
    "active_positions", metadata,
    Column("position_id", String(64), primary_key=True),
    Column("mode", String(16), nullable=False, default="PAPER"),
    Column("coin_symbol", String(32), nullable=False, index=True),
    Column("trading_pair", String(32), nullable=False),
    Column("strategy_id", String(64), nullable=False),
    Column("strategy_version", Integer, nullable=False, default=1),
    Column("timeframe", String(8), nullable=False),
    Column("side", String(8), nullable=False),
    Column("margin_inr", Float, nullable=False),
    Column("leverage", Float, nullable=False),
    Column("qty", Float, nullable=False),
    Column("entry_price", Float, nullable=False),
    Column("current_price", Float, nullable=False),
    Column("stop_loss", Float, nullable=False),
    Column("initial_stop_loss", Float, nullable=True),
    Column("take_profit", Float, nullable=False),
    Column("trailing_stop", Float, nullable=True),
    Column("be_trigger_r", Float, nullable=False, default=1.0),
    Column("breakeven_locked", Boolean, nullable=False, default=False),
    Column("be_locked_at", DateTime, nullable=True),
    Column("stage3_locked", Boolean, nullable=False, default=False),
    Column("stage3_locked_at", DateTime, nullable=True),
    Column("peak_price", Float, nullable=False),
    Column("valley_price", Float, nullable=False),
    Column("unrealized_gross_inr", Float, nullable=False, default=0.0),
    Column("unrealized_net_inr", Float, nullable=False, default=0.0),
    Column("status", String(24), nullable=False, default="OPEN"),
    Column("exchange_order_id", String(64), nullable=True),
    Column("opened_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# 8. Daily, Monthly, Yearly Metrics & Fees/Taxes Ledger
daily_metrics_table = Table(
    "daily_metrics", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("mode", String(16), nullable=False),
    Column("metric_date", Date, nullable=False, index=True),
    Column("trades_count", Integer, nullable=False, default=0),
    Column("wins", Integer, nullable=False, default=0),
    Column("losses", Integer, nullable=False, default=0),
    Column("tp_hits", Integer, nullable=False, default=0),
    Column("sl_hits", Integer, nullable=False, default=0),
    Column("gross_pnl_inr", Float, nullable=False, default=0.0),
    Column("fees_and_charges_inr", Float, nullable=False, default=0.0),
    Column("tds_withheld_inr", Float, nullable=False, default=0.0),
    Column("net_pnl_inr", Float, nullable=False, default=0.0),
    Column("ending_balance_inr", Float, nullable=False, default=0.0),
)

monthly_metrics_table = Table(
    "monthly_metrics", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("mode", String(16), nullable=False),
    Column("month_key", String(7), nullable=False, index=True),
    Column("year", Integer, nullable=False),
    Column("month", Integer, nullable=False),
    Column("total_trades", Integer, nullable=False, default=0),
    Column("long_trades", Integer, nullable=False, default=0),
    Column("short_trades", Integer, nullable=False, default=0),
    Column("wins", Integer, nullable=False, default=0),
    Column("losses", Integer, nullable=False, default=0),
    Column("win_rate_pct", Float, nullable=False, default=0.0),
    Column("gross_pnl_inr", Float, nullable=False, default=0.0),
    Column("total_expenses_inr", Float, nullable=False, default=0.0),
    Column("tds_withheld_inr", Float, nullable=False, default=0.0),
    Column("tax_estimate_inr", Float, nullable=False, default=0.0),
    Column("net_pnl_inr", Float, nullable=False, default=0.0),
    Column("monthly_roi_pct", Float, nullable=False, default=0.0),
    Column("max_drawdown_pct", Float, nullable=False, default=0.0),
)

yearly_metrics_table = Table(
    "yearly_metrics", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("mode", String(16), nullable=False),
    Column("year", Integer, nullable=False, index=True),
    Column("total_trades", Integer, nullable=False, default=0),
    Column("wins", Integer, nullable=False, default=0),
    Column("losses", Integer, nullable=False, default=0),
    Column("breakevens", Integer, nullable=False, default=0),
    Column("tp_hits", Integer, nullable=False, default=0),
    Column("sl_hits", Integer, nullable=False, default=0),
    Column("gross_profit_inr", Float, nullable=False, default=0.0),
    Column("gross_loss_inr", Float, nullable=False, default=0.0),
    Column("total_fees_inr", Float, nullable=False, default=0.0),
    Column("total_funding_inr", Float, nullable=False, default=0.0),
    Column("total_tds_inr", Float, nullable=False, default=0.0),
    Column("estimated_tax_inr", Float, nullable=False, default=0.0),
    Column("net_profit_inr", Float, nullable=False, default=0.0),
    Column("max_drawdown_pct", Float, nullable=False, default=0.0),
    Column("monthly_avg_inr", Float, nullable=False, default=0.0),
    Column("annual_roi_pct", Float, nullable=False, default=0.0),
)

fees_and_taxes_table = Table(
    "fees_and_taxes", metadata,
    Column("ledger_id", Integer, primary_key=True, autoincrement=True),
    Column("mode", String(16), nullable=False, index=True),
    Column("run_id", String(64), nullable=True, index=True),
    Column("ref_trade_id", String(64), nullable=True),
    Column("fiscal_year", String(9), nullable=False, index=True),
    Column("event_dt", DateTime, nullable=False),
    Column("coin_symbol", String(32), nullable=False),
    Column("side", String(8), nullable=False),
    Column("notional_inr", Float, nullable=False),
    Column("gross_pnl_inr", Float, nullable=False),
    Column("exchange_fee_inr", Float, nullable=False),
    Column("gst_inr", Float, nullable=False),
    Column("funding_inr", Float, nullable=False),
    Column("slippage_inr", Float, nullable=False),
    Column("tds_credit_inr", Float, nullable=False),
    Column("tax_model", String(32), nullable=False),
    Column("taxable_gain_inr", Float, nullable=False),
    Column("estimated_tax_inr", Float, nullable=False),
    Column("notes", String(255), nullable=True),
)

# 9. Risk, Execution, Health, Settings, Background Jobs
risk_events_table = Table(
    "risk_events", metadata,
    Column("event_id", Integer, primary_key=True, autoincrement=True),
    Column("mode", String(16), nullable=False),
    Column("severity", String(16), nullable=False),
    Column("engine_source", String(32), nullable=False),
    Column("coin_symbol", String(32), nullable=True),
    Column("event_type", String(64), nullable=False),
    Column("message", Text, nullable=False),
    Column("details_json", Text, nullable=True),
    Column("created_at", DateTime, nullable=False, index=True),
)

execution_logs_table = Table(
    "execution_logs", metadata,
    Column("log_id", Integer, primary_key=True, autoincrement=True),
    Column("mode", String(16), nullable=False),
    Column("coin_symbol", String(32), nullable=False),
    Column("action", String(32), nullable=False),
    Column("order_status", String(32), nullable=False),
    Column("order_id", String(64), nullable=True),
    Column("message", Text, nullable=False),
    Column("details_json", Text, nullable=True),
    Column("created_at", DateTime, nullable=False, index=True),
)

bot_health_table = Table(
    "bot_health", metadata,
    Column("component", String(48), primary_key=True),
    Column("status", String(24), nullable=False),
    Column("cpu_pct", Float, nullable=False, default=0.0),
    Column("ram_mb", Float, nullable=False, default=0.0),
    Column("queue_depth", Integer, nullable=False, default=0),
    Column("last_heartbeat", DateTime, nullable=False),
    Column("details_json", Text, nullable=True),
)

system_settings_table = Table(
    "system_settings", metadata,
    Column("setting_key", String(64), primary_key=True),
    Column("setting_value", Text, nullable=False),
    Column("description", String(255), nullable=True),
    Column("updated_at", DateTime, nullable=False),
)

background_jobs_table = Table(
    "background_jobs", metadata,
    Column("job_id", String(64), primary_key=True),
    Column("job_type", String(32), nullable=False),
    Column("status", String(24), nullable=False),  # PENDING, RUNNING, PAUSED, COMPLETED, FAILED
    Column("total_items", Integer, nullable=False, default=0),
    Column("processed_items", Integer, nullable=False, default=0),
    Column("last_checkpoint", String(128), nullable=True),
    Column("pause_requested", Boolean, nullable=False, default=False),
    Column("error_msg", Text, nullable=True),
    Column("started_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)


_ENGINE = None


def ensure_database_exists() -> None:
    conn = pymysql.connect(
        host=DB_CONFIG.host,
        port=DB_CONFIG.port,
        user=DB_CONFIG.user,
        password=DB_CONFIG.password,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DB_CONFIG.name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        conn.commit()
    finally:
        conn.close()


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        ensure_database_exists()
        _ENGINE = create_engine(
            DB_CONFIG.sqlalchemy_url,
            poolclass=QueuePool,
            pool_size=8,
            max_overflow=16,
            pool_pre_ping=True,
            pool_recycle=1800,
        )
    return _ENGINE


def get_raw_connection():
    """Return a PyMySQL connection to superbot_db for high-speed bulk operations."""
    return pymysql.connect(
        host=DB_CONFIG.host,
        port=DB_CONFIG.port,
        user=DB_CONFIG.user,
        password=DB_CONFIG.password,
        database=DB_CONFIG.name,
        charset="utf8mb4",
        autocommit=False,
        local_infile=True,
    )



def init_schema() -> dict:
    engine = get_engine()
    metadata.create_all(engine)

    now = datetime.now(timezone.utc).replace(tzinfo=None)

    defaults = [
        ("DRY_RUN", "True", "Paper trading default; live execution disabled"),
        ("LIVE_TRADING_ENABLED", "False", "Requires explicit user approval"),
        ("TAX_MODEL", "DERIVATIVES_BUSINESS_43_5",
         "DERIVATIVES_BUSINESS_43_5 or VDA_115BBH"),
        ("STARTING_CAPITAL_INR", "30000.0",
         "Initial paper/live allocation"),
        ("MONTHLY_TARGET_INR", "10000.0",
         "Target net monthly profit (capital preservation takes priority)"),
    ]

    with engine.begin() as conn:

        # Check existing columns in active_positions.
        existing_columns = {
            row[0]
            for row in conn.execute(
                text("SHOW COLUMNS FROM active_positions")
            ).fetchall()
        }

        # Add only columns that are missing.
        columns_to_add = {
            "initial_stop_loss": "DOUBLE NULL",
            "be_trigger_r": "DOUBLE NOT NULL DEFAULT 1.0",
            "be_locked_at": "DATETIME NULL",
            "stage3_locked": "TINYINT(1) NOT NULL DEFAULT 0",
            "stage3_locked_at": "DATETIME NULL",
        }

        for column_name, column_definition in columns_to_add.items():

            if column_name not in existing_columns:

                conn.execute(
                    text(
                        f"ALTER TABLE active_positions "
                        f"ADD COLUMN `{column_name}` {column_definition}"
                    )
                )

                print(f"[DB] Added column: {column_name}")

        # Initialize missing initial stop-loss values.
        conn.execute(
            text(
                "UPDATE active_positions "
                "SET initial_stop_loss = stop_loss "
                "WHERE initial_stop_loss IS NULL"
            )
        )

        # Non-destructive migration: allow reused param_hash across different coins/TFs
        # so optimizer.py INSERT IGNORE never silently orphans strategies.
        sp_indexes = conn.execute(text("SHOW INDEX FROM strategy_parameters")).fetchall()
        unique_ph_idx = {r[2] for r in sp_indexes if r[4] == "param_hash" and int(r[1]) == 0}
        for idx_name in unique_ph_idx:
            conn.execute(text(f"ALTER TABLE strategy_parameters DROP INDEX `{idx_name}`"))
            conn.execute(text("ALTER TABLE strategy_parameters ADD INDEX idx_param_hash (param_hash)"))
            print(f"[DB] Converted unique strategy_parameters.{idx_name} to non-unique index.")
        unique_sid_idx = {r[2] for r in sp_indexes if r[4] == "strategy_id" and int(r[1]) == 0}
        if not unique_sid_idx:
            dup_sids = conn.execute(
                text("SELECT COUNT(*) FROM (SELECT strategy_id FROM strategy_parameters GROUP BY strategy_id HAVING COUNT(*) > 1) d")
            ).scalar()
            if int(dup_sids or 0) == 0:
                conn.execute(text("ALTER TABLE strategy_parameters ADD UNIQUE INDEX uq_strategy_id (strategy_id)"))
                print("[DB] Added unique index uq_strategy_id on strategy_parameters.strategy_id.")

        # Insert default system settings without overwriting existing values.
        for k, v, desc in defaults:

            conn.execute(
                text(
                    "INSERT IGNORE INTO system_settings "
                    "(setting_key, setting_value, description, updated_at) "
                    "VALUES (:k, :v, :d, :u)"
                ),
                {
                    "k": k,
                    "v": v,
                    "d": desc,
                    "u": now,
                },
            )

        # Collect database tables.
        tables = [
            row[0]
            for row in conn.execute(
                text("SHOW TABLES")
            ).fetchall()
        ]

    return {
        "database": DB_CONFIG.name,
        "port": DB_CONFIG.port,
        "tables": tables,
    }



def backup_database(output_file: str = None) -> str:
    """Create a compressed SQL dump using WampServer mysqldump if available, else JSON metadata dump."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_file is None:
        output_file = os.path.join(BACKUP_DIR, f"superbot_db_{ts}.sql")
    mysqldump_candidates = [
        r"C:\wamp64\bin\mariadb\mariadb11.4.9\bin\mysqldump.exe",
        r"C:\wamp64\bin\mysql\mysql8.4.7\bin\mysqldump.exe",
        "mysqldump",
    ]
    exe = next((p for p in mysqldump_candidates if p == "mysqldump" or os.path.exists(p)), None)
    if exe:
        cmd = [
            exe, f"--host={DB_CONFIG.host}", f"--port={DB_CONFIG.port}",
            f"--user={DB_CONFIG.user}", "--single-transaction",
            "--ignore-table=" + f"{DB_CONFIG.name}.historical_candles",
            DB_CONFIG.name,
        ]
        if DB_CONFIG.password:
            cmd.append(f"--password={DB_CONFIG.password}")
        with open(output_file, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, stdout=fh, check=True)
        return output_file
    raise RuntimeError("mysqldump binary not found")


if __name__ == "__main__":
    res = init_schema()
    print(f"Schema initialized in {res['database']} (port {res['port']}): {len(res['tables'])} tables")
    for t in res["tables"]:
        print(" -", t)
