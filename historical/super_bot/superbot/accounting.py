"""Configurable Indian Crypto Futures Financial & Tax Accounting Engine."""
from datetime import datetime
from typing import Dict, Any, List
from superbot.settings import ACCOUNTING_CONFIG, AccountingConfig, get_funding_interval_hours


def get_indian_fiscal_year(dt: datetime) -> str:
    """Return Indian FY string (Apr 1 - Mar 31), e.g., '2025-2026'."""
    y = dt.year
    if dt.month >= 4:
        return f"{y}-{y + 1}"
    return f"{y - 1}-{y}"


def compute_trade_costs(
    side: str,
    entry_price: float,
    exit_price: float,
    margin_inr: float,
    leverage: float,
    holding_hours: float,
    cfg: AccountingConfig = ACCOUNTING_CONFIG,
    use_maker: bool = False,
    coin_symbol: str = "",
    funding_interval_hours: float = 0.0,
) -> Dict[str, float]:
    """
    Compute exact per-trade gross PnL, exchange fees, 18% GST on fees,
    funding cost, slippage, and separate TDS withholding.
    """
    notional_inr = float(margin_inr) * float(leverage)
    if side.upper() in ("LONG", "BUY"):
        pct_move = (exit_price - entry_price) / max(1e-12, entry_price)
    else:
        pct_move = (entry_price - exit_price) / max(1e-12, entry_price)

    raw_gross_pnl = notional_inr * pct_move
    slippage_inr = notional_inr * (cfg.slippage_rate_per_side * 2.0)

    fee_rate = cfg.maker_fee_rate if use_maker else cfg.taker_fee_rate
    exchange_fee_inr = notional_inr * (fee_rate * 2.0)
    gst_inr = exchange_fee_inr * cfg.gst_on_fee_rate

    f_interval = float(funding_interval_hours) if funding_interval_hours > 0 else get_funding_interval_hours(coin_symbol)
    funding_periods = max(0, int(holding_hours // f_interval))
    # cfg.funding_rate_8h is the 8h equivalent rate; scale proportionally for 4h/1h settlement coins.
    funding_inr = notional_inr * cfg.funding_rate_8h * (f_interval / 8.0) * funding_periods

    # Cash profit/loss before annual income tax estimate
    cash_pnl_before_tax = raw_gross_pnl - slippage_inr - exchange_fee_inr - gst_inr - funding_inr

    # TDS withholding (tracked as tax credit, NOT permanent trading expense)
    # Applied only if configured > 0 and only on positive settlement/turnover per rule
    tds_withheld_inr = 0.0
    if cfg.tds_rate_on_futures > 0:
        exit_notional = max(0.0, notional_inr + raw_gross_pnl)
        tds_withheld_inr = exit_notional * cfg.tds_rate_on_futures

    return {
        "notional_inr": round(notional_inr, 2),
        "raw_gross_pnl_inr": round(raw_gross_pnl, 2),
        "slippage_inr": round(slippage_inr, 2),
        "fee_inr": round(exchange_fee_inr, 2),
        "gst_inr": round(gst_inr, 2),
        "funding_inr": round(funding_inr, 2),
        "total_trading_expenses_inr": round(slippage_inr + exchange_fee_inr + gst_inr + funding_inr, 2),
        "cash_pnl_before_tax_inr": round(cash_pnl_before_tax, 2),
        "tds_withheld_inr": round(tds_withheld_inr, 2),
    }


def compute_period_tax_liability(
    trades: List[Dict[str, Any]],
    cfg: AccountingConfig = ACCOUNTING_CONFIG,
) -> Dict[str, Any]:
    """
    Compute fiscal-year-aware tax liability under either:
    1) DERIVATIVES_BUSINESS_43_5: Expenses & losses offset gains within the fiscal year; taxed at slab rate.
    2) VDA_115BBH: Flat 31.2% on aggregate positive trade gains with zero loss offset & zero fee deduction.
    """
    by_fy: Dict[str, List[Dict[str, Any]]] = {}
    for t in trades:
        dt = t["exit_dt"] if isinstance(t["exit_dt"], datetime) else datetime.fromisoformat(str(t["exit_dt"]))
        fy = get_indian_fiscal_year(dt)
        by_fy.setdefault(fy, []).append(t)

    total_tax = 0.0
    total_tds_credit = 0.0
    fy_breakdown = {}

    for fy, fy_trades in sorted(by_fy.items()):
        gross_wins = sum(t["gross_pnl_inr"] for t in fy_trades if t["gross_pnl_inr"] > 0)
        gross_losses = sum(t["gross_pnl_inr"] for t in fy_trades if t["gross_pnl_inr"] < 0)
        expenses = sum(
            t["fee_inr"] + t["gst_inr"] + t["funding_inr"] + t["slippage_inr"]
            for t in fy_trades
        )
        tds_credit = sum(t.get("tds_withheld_inr", 0.0) for t in fy_trades)

        if cfg.tax_model == "VDA_115BBH":
            # Strict Section 115BBH: 31.2% on winning trades, no loss/expense deduction
            taxable_income = max(0.0, gross_wins)
            est_tax = taxable_income * 0.312
        else:
            # Section 43(5) / Derivatives Business Income: Net profit after losses and trading expenses
            taxable_income = max(0.0, (gross_wins + gross_losses) - expenses)
            est_tax = taxable_income * cfg.effective_slab_rate

        net_tax_payable = max(0.0, est_tax - tds_credit)
        tds_refund_credit = max(0.0, tds_credit - est_tax)

        total_tax += est_tax
        total_tds_credit += tds_credit
        fy_breakdown[fy] = {
            "fiscal_year": fy,
            "trades": len(fy_trades),
            "gross_wins_inr": round(gross_wins, 2),
            "gross_losses_inr": round(gross_losses, 2),
            "trading_expenses_inr": round(expenses, 2),
            "taxable_income_inr": round(taxable_income, 2),
            "estimated_tax_inr": round(est_tax, 2),
            "tds_credit_inr": round(tds_credit, 2),
            "net_tax_payable_after_tds_inr": round(net_tax_payable, 2),
            "tds_refundable_inr": round(tds_refund_credit, 2),
        }

    return {
        "tax_model": cfg.tax_model,
        "total_estimated_tax_inr": round(total_tax, 2),
        "total_tds_credit_inr": round(total_tds_credit, 2),
        "net_tax_payable_inr": round(max(0.0, total_tax - total_tds_credit), 2),
        "fiscal_years": fy_breakdown,
    }


def evaluate_target_feasibility(
    initial_capital_inr: float,
    monthly_target_inr: float,
    actual_monthly_net_avg_inr: float,
    max_drawdown_pct: float,
) -> Dict[str, Any]:
    """Explicitly report whether the ₹10,000/month net target is realistically achievable."""
    required_monthly_pct = (monthly_target_inr / max(1.0, initial_capital_inr)) * 100.0
    actual_monthly_pct = (actual_monthly_net_avg_inr / max(1.0, initial_capital_inr)) * 100.0
    achievable = actual_monthly_net_avg_inr >= monthly_target_inr and max_drawdown_pct < 35.0
    if achievable:
        note = (
            f"Achieved avg ₹{actual_monthly_net_avg_inr:,.2f}/mo ({actual_monthly_pct:.1f}%/mo) "
            f"vs ₹{monthly_target_inr:,.0f}/mo target ({required_monthly_pct:.2f}%/mo) with {max_drawdown_pct:.1f}% max DD."
        )
    else:
        note = (
            f"TARGET NOT MET under current risk limits: Avg ₹{actual_monthly_net_avg_inr:,.2f}/mo "
            f"({actual_monthly_pct:.2f}%/mo) vs required ₹{monthly_target_inr:,.0f}/mo ({required_monthly_pct:.2f}%/mo). "
            f"Capital preservation enforced; leverage/risk will NOT be forced higher."
        )
    return {
        "required_monthly_return_pct": round(required_monthly_pct, 2),
        "actual_monthly_return_pct": round(actual_monthly_pct, 2),
        "target_achievable": achievable,
        "notes": note,
    }
