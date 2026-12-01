"""Portable configuration for Super Bot inside data/historical/super_bot."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Parent folder is D:\raman\Trading-final\Trading\data\historical where the 600 CSVs live
HISTORICAL_DIR = os.getenv("HISTORICAL_DIR", os.path.dirname(BASE_DIR))
DATA_DIR = os.path.join(BASE_DIR, "runtime_data")
BACKUP_DIR = os.path.join(BASE_DIR, "backups")
WEB_DIR = os.path.join(BASE_DIR, "web")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs(WEB_DIR, exist_ok=True)


@dataclass(frozen=True)
class DatabaseConfig:
    host: str = os.getenv("DB_HOST", "127.0.0.1")
    port: int = int(os.getenv("DB_PORT", "3307"))
    user: str = os.getenv("DB_USER", "root")
    password: str = os.getenv("DB_PASSWORD", "")
    name: str = os.getenv("DB_NAME", "superbot_db")

    @property
    def sqlalchemy_url(self) -> str:
        from urllib.parse import quote_plus
        pwd = quote_plus(self.password) if self.password else ""
        auth = f"{self.user}:{pwd}" if pwd else self.user
        return f"mysql+pymysql://{auth}@{self.host}:{self.port}/{self.name}?charset=utf8mb4"


@dataclass(frozen=True)
class AccountingConfig:
    """
    Configurable Indian Crypto Futures Financial & Tax Model.
    Supports:
    - DERIVATIVES_BUSINESS_43_5: Taxed at slab rate on net profit after expenses & loss set-off.
    - VDA_115BBH: Flat 30% + 4% cess (31.2%) on positive gains without loss set-off.
    Note: 1% TDS (Sec 194S) is tracked as tax withholding/credit separately from trading fees.
    """
    starting_capital_inr: float = float(os.getenv("STARTING_CAPITAL_INR", "30000.0"))
    monthly_target_net_inr: float = float(os.getenv("MONTHLY_TARGET_INR", "10000.0"))
    fee_mode: str = os.getenv("FEE_MODE", "COINDCX_TAKER")
    maker_fee_rate: float = float(os.getenv("MAKER_FEE_RATE", "0.0002"))
    taker_fee_rate: float = float(os.getenv("TAKER_FEE_RATE", "0.0005"))
    gst_on_fee_rate: float = float(os.getenv("GST_ON_FEE_RATE", "0.18"))
    slippage_rate_per_side: float = float(os.getenv("SLIPPAGE_RATE", "0.0003"))
    funding_rate_8h: float = float(os.getenv("FUNDING_RATE_8H", "0.0001"))
    tds_rate_on_futures: float = float(os.getenv("TDS_RATE_FUTURES", "0.0"))
    tax_model: str = os.getenv("TAX_MODEL", "DERIVATIVES_BUSINESS_43_5")
    effective_slab_rate: float = float(os.getenv("EFFECTIVE_TAX_SLAB", "0.312"))
    usd_inr_rate: float = float(os.getenv("USD_INR_RATE", "88.0"))


@dataclass(frozen=True)
class RiskConfig:
    dry_run: bool = os.getenv("DRY_RUN", "True").strip().lower() in ("1", "true", "yes")
    live_trading_explicit_approval: bool = False
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "3"))
    max_same_direction: int = int(os.getenv("MAX_SAME_DIRECTION", "3"))
    max_entries_per_cycle: int = int(os.getenv("MAX_ENTRIES_PER_CYCLE", "2"))
    max_portfolio_exposure_pct: float = float(os.getenv("MAX_EXPOSURE_PCT", "1.0"))
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.30"))
    default_leverage: float = float(os.getenv("DEFAULT_LEVERAGE", "12.0"))
    max_leverage_cap: float = float(os.getenv("MAX_LEVERAGE_CAP", "12.0"))
    paper_starting_capital_inr: float = float(os.getenv("PAPER_STARTING_CAPITAL_INR", "80000.0"))
    base_margin_inr: float = float(os.getenv("BASE_MARGIN_INR", "25000.0"))
    max_margin_cap_inr: float = float(os.getenv("MAX_MARGIN_CAP_INR", "25000.0"))
    min_risk_reward: float = float(os.getenv("MIN_RISK_REWARD", "1.5"))
    max_risk_per_trade_pct: float = float(os.getenv("MAX_RISK_PER_TRADE_PCT", "0.30"))


DB_CONFIG = DatabaseConfig()
ACCOUNTING_CONFIG = AccountingConfig()
RISK_CONFIG = RiskConfig()

EXCLUDED_SYMBOLS = {
    "USDTUSDT", "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "DAIUSDT",
    "USDPUSDT", "AEURUSDT", "EURUSDT", "USDEUSDT", "BFUSDUSDT", "RWUSDUSDT",
    "USD1USDT", "RLUSDUSDT", "XAUTUSDT", "PAXGUSDT", "XUSDUSDT"
}

# Coin Eligibility / Blacklist Thresholds (High Volume + BTC-Aligned + Clean Wicks -> 20 Elite Coins)
MIN_DAILY_VOL_USDT = float(os.getenv("MIN_DAILY_VOL_USDT", "6500000.0"))   # $6.5M+ daily volume
MIN_BTC_CORRELATION = float(os.getenv("MIN_BTC_CORRELATION", "0.55"))      # Must follow BTC trend
MAX_FAKE_WICK_RATE_PCT = float(os.getenv("MAX_FAKE_WICK_RATE_PCT", "1.90")) # Reject chronic stop-hunt wick coins
MIN_1H_CANDLES = int(os.getenv("MIN_1H_CANDLES", "10000"))                 # Require >= 10k 1h candles (~14+ months)
