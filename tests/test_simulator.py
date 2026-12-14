"""Run from the project folder:  python -m tests.test_simulator"""
import pandas as pd
from src.simulator import run_simulation


def one_trade(low, cost):
    data = pd.DataFrame({"date": [1, 2], "open": [100, 100],
                         "low": [100, low], "close": [100, 101]})
    return run_simulation(data, [(1, True)], cost_percent=cost)[2]


assert round(one_trade(99.5, 0)["net_profit"], 2) == 100    # normal exit
assert round(one_trade(98, 0)["net_profit"], 2) == -100     # stop was hit
assert round(one_trade(99.5, 0.1)["net_profit"], 2) == 79.9  # with costs
assert round(one_trade(98, 0)["max_drawdown_%"], 2) == 1.0
data = pd.DataFrame({"date": [1, 2], "open": [1, 1], "low": [1, 1], "close": [1, 1]})
assert run_simulation(data, [(1, False)])[2]["trades"] == 0
print("All simulator tests passed")
