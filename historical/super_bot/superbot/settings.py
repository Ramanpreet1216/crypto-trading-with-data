"""Portable configuration for Super Bot inside data/historical/super_bot."""
import os
from dataclasses import dataclass


def _load_dotenv() -> None:
    """Load key=value pairs from super_bot/.env into os.environ if not already set."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fp:
            for raw in fp:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


_load_dotenv()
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
    live_trading_explicit_approval: bool = os.getenv("LIVE_TRADING_APPROVED", "False").strip().lower() in ("1", "true", "yes")
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "4"))
    max_same_direction: int = int(os.getenv("MAX_SAME_DIRECTION", "4"))
    max_entries_per_cycle: int = int(os.getenv("MAX_ENTRIES_PER_CYCLE", "2"))
    max_portfolio_exposure_pct: float = float(os.getenv("MAX_EXPOSURE_PCT", "1.0"))
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.30"))
    default_leverage: float = float(os.getenv("DEFAULT_LEVERAGE", "10.0"))
    max_leverage_cap: float = float(os.getenv("MAX_LEVERAGE_CAP", "10.0"))
    paper_starting_capital_inr: float = float(os.getenv("PAPER_STARTING_CAPITAL_INR", "80000.0"))
    base_margin_inr: float = float(os.getenv("BASE_MARGIN_INR", "25000.0"))
    max_margin_cap_inr: float = float(os.getenv("MAX_MARGIN_CAP_INR", "25000.0"))
    live_max_open_positions: int = int(os.getenv("LIVE_MAX_OPEN_POSITIONS", "3"))
    live_max_same_direction: int = int(os.getenv("LIVE_MAX_SAME_DIRECTION", "3"))
    live_max_leverage_cap: float = float(os.getenv("LIVE_MAX_LEVERAGE_CAP", "10.0"))
    sizing_mode: str = os.getenv("SIZING_MODE", "CONST_RISK").strip().upper()
    risk_per_trade_pct: float = float(os.getenv("RISK_PER_TRADE_PCT", "0.05"))
    const_risk_margin_cap_pct: float = float(os.getenv("CONST_RISK_MARGIN_CAP_PCT", "0.30"))
    compound_pct: float = float(os.getenv("COMPOUND_PCT", "0.20"))
    reserve_pct: float = float(os.getenv("RESERVE_PCT", "0.30"))
    be_min_profit_pct: float = float(os.getenv("BE_MIN_PROFIT_PCT", "0.0040"))
    use_maker_tp: bool = os.getenv("USE_MAKER_TP", "False").strip().lower() in ("1", "true", "yes")
    enable_shield3_filter: bool = os.getenv("ENABLE_SHIELD3_FILTER", "False").strip().lower() in ("1", "true", "yes")
    enforce_htf_ema21_veto: bool = os.getenv("ENFORCE_HTF_EMA21_VETO", "False").strip().lower() in ("1", "true", "yes")
    auto_optimize_champion_dna: bool = os.getenv("AUTO_OPTIMIZE_CHAMPION_DNA", "False").strip().lower() in ("1", "true", "yes")
    scanner_lookback_bars: int = int(os.getenv("SCANNER_LOOKBACK_BARS", "600"))
    live_start_date: str = os.getenv("LIVE_START_DATE", "2026-01-01").strip()
    sl_cap_pct: float = float(os.getenv("SL_CAP_PCT", "0.06"))
    rr_boost: float = float(os.getenv("RR_BOOST", "1.45"))
    adx_max_cap: float = float(os.getenv("ADX_MAX_CAP", "32.5"))
    rsi_short_floor: float = float(os.getenv("RSI_SHORT_FLOOR", "33.0"))
    rsi_long_ceil: float = float(os.getenv("RSI_LONG_CEIL", "64.0"))
    stage3_tp_trig: float = float(os.getenv("STAGE3_TP_TRIG", "0.70"))
    stage3_tp_lock: float = float(os.getenv("STAGE3_TP_LOCK", "0.40"))
    min_risk_reward: float = float(os.getenv("MIN_RISK_REWARD", "1.5"))
    max_risk_per_trade_pct: float = float(os.getenv("MAX_RISK_PER_TRADE_PCT", "0.30"))


DB_CONFIG = DatabaseConfig()
ACCOUNTING_CONFIG = AccountingConfig()
RISK_CONFIG = RiskConfig()

COINDCX_API_KEY = os.getenv("COINDCX_API_KEY", "").strip()
COINDCX_API_SECRET = os.getenv("COINDCX_API_SECRET", "").strip()

LIVE_10COIN_WHITELIST = tuple(
    s.strip().upper()
    for s in os.getenv(
        "LIVE_COIN_WHITELIST",
        "BTCUSDT,ETHUSDT,SOLUSDT,TAOUSDT,ADAUSDT,DOGEUSDT,AAVEUSDT,FETUSDT,LTCUSDT",
    ).split(",")
    if s.strip()
)

def get_live_max_leverage_cap() -> float:
    """Return dynamic live max leverage cap (allows auto-switch from 10x to 12x on clear macro trend)."""
    return float(os.getenv("LIVE_MAX_LEVERAGE_CAP", str(RISK_CONFIG.live_max_leverage_cap)))


# Verified live via CoinDCX Derivatives Instrument API (INR Futures).
# SOL/TAO cap at 5x and AAVE/DOGE/FET/ADA cap at 10x; ETH/BTC/UNI allow 20x and LTC allows 25x.
COINDCX_MAX_LEVERAGE_BY_COIN = {
    "BTCUSDT": 20.0,
    "ETHUSDT": 20.0,
    "UNIUSDT": 20.0,
    "LTCUSDT": 25.0,
    "AAVEUSDT": 10.0,
    "DOGEUSDT": 10.0,
    "FETUSDT": 10.0,
    "ADAUSDT": 10.0,
    "SOLUSDT": 5.0,
    "TAOUSDT": 5.0,
}


def get_coindcx_safe_leverage(symbol: str, requested_lev: float) -> float:
    """Clamp requested leverage to CoinDCX INR Futures per-coin max limit."""
    coin_cap = COINDCX_MAX_LEVERAGE_BY_COIN.get(str(symbol or "").upper(), 10.0)
    return float(min(float(requested_lev), float(coin_cap)))


def get_live_tiered_leverage(symbol: str, margin_inr: float, requested_lev: float) -> float:
    """
    Monotonic safe live leverage:
    - Under CONST_RISK sizing (default), SOL/TAO stay at flat safe CoinDCX 5x (no ₹50K/₹1L notional cliff!).
      With 7% risk and 4.5% SOL SL, CONST_RISK automatically sizes ~31.1% margin at 5x (<= 35% cap).
    - Legacy FIXED_PCT mode retains the 9x/7x/5x margin tiers if explicitly enabled via SIZING_MODE=FIXED_PCT.
    """
    sym = str(symbol or "").upper()
    if str(RISK_CONFIG.sizing_mode).upper() == "CONST_RISK":
        return get_coindcx_safe_leverage(sym, requested_lev)
    if sym in ("SOLUSDT", "TAOUSDT"):
        if margin_inr < 50000.0:
            tier_cap = 9.0
        elif margin_inr < 100000.0:
            tier_cap = 7.0
        else:
            tier_cap = 5.0
        return float(min(float(requested_lev), tier_cap))
    return get_coindcx_safe_leverage(sym, requested_lev)


# Per-coin minimum SL cushion to prevent fake-wick stop-outs on spiky pairs (e.g. SOLUSDT 4.5%)
COIN_MIN_SL_PCT = {
    "SOLUSDT": float(os.getenv("SOL_MIN_SL_PCT", "0.045")),
}


def get_coin_min_sl_pct(symbol: str) -> float:
    """Return minimum SL percentage floor for coins prone to normal wicks."""
    return float(COIN_MIN_SL_PCT.get(str(symbol or "").upper(), 0.0))


# Verified live via CoinDCX Derivatives Instrument API (funding settlement frequency in hours).
COIN_FUNDING_INTERVAL_HOURS = {
    "TAOUSDT": 4.0,
    "BTCUSDT": 8.0,
    "ETHUSDT": 8.0,
    "SOLUSDT": 8.0,
    "ADAUSDT": 8.0,
    "DOGEUSDT": 8.0,
    "AAVEUSDT": 8.0,
    "FETUSDT": 8.0,
    "LTCUSDT": 8.0,
    "UNIUSDT": 8.0,
}


def get_funding_interval_hours(symbol: str) -> float:
    """Return per-coin futures funding interval in hours (4h on TAO, 8h default on other core pairs)."""
    return float(COIN_FUNDING_INTERVAL_HOURS.get(str(symbol or "").upper(), 8.0))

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
