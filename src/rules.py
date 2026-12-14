"""Module 4: logical rules and risk limits. Only BUY trades, to keep it simple."""
import math


def check_trade(prob_up, ma_gap, volatility, min_confidence, max_volatility):
    """Return (accepted, reason). ALL rules must pass."""
    if any(math.isnan(x) for x in [prob_up, ma_gap, volatility]):
        return False, "Rejected: incomplete signal"
    failed = []
    if prob_up < min_confidence:
        failed.append("low confidence")
    if ma_gap <= 0:
        failed.append("no uptrend")
    if volatility > max_volatility:
        failed.append("volatility too high")
    if failed:
        return False, "Rejected: " + ", ".join(failed)
    return True, "Accepted: all rules passed"


def position_size(capital, price, risk_percent=1.0, stop_percent=1.0):
    """Ounces to buy so that hitting the stop loses about risk_percent.
    The trade can never be bigger than the capital (no borrowing)."""
    if capital <= 0 or price <= 0 or stop_percent <= 0:
        return 0.0
    ounces = (capital * risk_percent / 100) / (price * stop_percent / 100)
    return min(ounces, capital / price)
