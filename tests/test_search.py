"""Run from the project folder:  python -m tests.test_search"""
from src.search import hill_climb, score_result

# A simple "hill" whose top is known: confidence 0.55, stop 2.0
history = hill_climb(lambda c, s: -abs(c - 0.55) - abs(s - 2.0))
assert history[-1][:2] == (0.55, 2.0)
assert all(a[2] < b[2] for a, b in zip(history, history[1:]))   # only uphill
assert score_result({"trades": 3, "return_%": 9, "max_drawdown_%": 1}) < -900
print("All search tests passed")
