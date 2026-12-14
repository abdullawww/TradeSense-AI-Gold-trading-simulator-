"""Module 5: paper trading. No broker, no real money."""
import pandas as pd
from src.rules import position_size


def run_simulation(data, signals, capital=10000.0, risk_percent=1.0,
                   stop_percent=1.0, cost_percent=0.02):
    """signals: list of (date, accepted).
    Decide after a candle closes, BUY at the NEXT open, sell at that candle's
    close, or earlier at the stop price. Cost is charged on buying and selling.
    """
    position = {date: i for i, date in enumerate(data["date"])}
    money = capital
    trades, curve = [], []
    for date, accepted in signals:
        i = position[date] + 1
        if i >= len(data):
            break                      # no next candle to trade on
        candle = data.iloc[i]
        if accepted and money > 0:
            entry = candle["open"]
            stop = entry * (1 - stop_percent / 100)
            exit_price = stop if candle["low"] <= stop else candle["close"]
            ounces = position_size(money, entry, risk_percent, stop_percent)
            cost = ounces * (entry + exit_price) * cost_percent / 100
            profit = ounces * (exit_price - entry) - cost
            money += profit
            trades.append({"date": candle["date"], "entry": entry,
                           "exit": exit_price, "ounces": ounces,
                           "cost": cost, "profit": profit})
        curve.append({"date": candle["date"], "equity": money})

    trades = pd.DataFrame(trades, columns=["date", "entry", "exit", "ounces",
                                           "cost", "profit"])
    curve = pd.DataFrame(curve, columns=["date", "equity"])
    peak = curve["equity"].cummax().clip(lower=capital)  # highest value so far
    curve["drawdown_%"] = (curve["equity"] / peak - 1) * 100
    stats = {
        "trades": len(trades),
        "win_rate_%": (trades["profit"] > 0).mean() * 100 if len(trades) else 0.0,
        "net_profit": money - capital,
        "return_%": (money / capital - 1) * 100,
        "max_drawdown_%": -curve["drawdown_%"].min() if len(curve) else 0.0,
    }
    return trades, curve, stats
