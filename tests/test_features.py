"""Run from the project folder:  python -m tests.test_features"""
from src.data_loader import load_data, validate_data
from src.features import FEATURES, add_features

data, _ = validate_data(load_data("data/sample_xauusd.csv"))
full = add_features(data)

assert len(full) == len(data) - 20          # 19 warm-up rows + 1 last row
assert not full[FEATURES].isna().any().any()

# Leakage test: hiding the future must not change past features
past = add_features(data.iloc[:500])
assert past[FEATURES].equals(full[FEATURES].iloc[:len(past)])

# Target check: compare with the real next close
next_close = data["close"].iloc[20]
assert full["target"].iloc[0] == int(next_close > full["close"].iloc[0])
print("All feature tests passed")
