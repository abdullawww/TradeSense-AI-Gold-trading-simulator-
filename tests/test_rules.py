"""Run from the project folder:  python -m tests.test_rules"""
from src.rules import check_trade, position_size

assert check_trade(0.60, 0.01, 0.005, 0.52, 0.01)[0]
assert "low confidence" in check_trade(0.50, 0.01, 0.005, 0.52, 0.01)[1]
assert "no uptrend" in check_trade(0.60, -0.01, 0.005, 0.52, 0.01)[1]
assert "volatility" in check_trade(0.60, 0.01, 0.02, 0.52, 0.01)[1]
assert not check_trade(float("nan"), 0.01, 0.005, 0.52, 0.01)[0]
assert position_size(10000, 2000, 1, 2) == 2.5     # risk $100, $40 per ounce
assert position_size(10000, 2000, 5, 1) == 5.0     # capped by capital
assert position_size(0, 2000) == 0.0
print("All rule tests passed")
