"""Run from the project folder:  python -m tests.test_data_loader"""
import io
from src.data_loader import load_data, validate_data

bad = io.StringIO("""date,open,high,low,close
2024-01-03,10,12,9,11
2024-01-02,10,12,9,11
2024-01-02,10,12,9,11
2024-01-04,10,8,9,11
2024-01-05,10,12,9,abc
""")
clean, messages = validate_data(load_data(bad))
assert len(clean) == 2 and clean["date"].is_monotonic_increasing

mt5 = io.StringIO("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\n"
                  "2024.01.02\t00:00:00\t10\t12\t9\t11\t100\t0\n")
clean, _ = validate_data(load_data(mt5))
assert len(clean) == 1 and clean["volume"].iloc[0] == 100

sample, _ = validate_data(load_data("data/sample_xauusd.csv"))
assert len(sample) == 1500
print("All data loader tests passed")
