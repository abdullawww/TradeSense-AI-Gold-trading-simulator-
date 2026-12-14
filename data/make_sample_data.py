"""Creates SYNTHETIC (fake) gold-like daily candles, only for testing the code."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed: same data every time
dates = pd.bdate_range("2020-01-01", periods=1500)
close = 1800 * np.exp(np.cumsum(rng.normal(0, 0.009, len(dates))))
open_ = np.r_[1800, close[:-1]] * (1 + rng.normal(0, 0.001, len(dates)))
high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.006, len(dates)))
low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.006, len(dates)))
volume = rng.integers(1000, 5000, len(dates))

df = pd.DataFrame({"date": dates, "open": open_, "high": high,
                   "low": low, "close": close, "volume": volume})
df.to_csv(Path(__file__).parent / "sample_xauusd.csv", index=False, float_format="%.2f")
