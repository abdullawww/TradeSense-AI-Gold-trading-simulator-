"""Module 1: load a CSV file and check that the data is usable."""
import pandas as pd

PRICES = ["open", "high", "low", "close"]


def load_data(file):
    """Read the CSV and give the columns standard names."""
    df = pd.read_csv(file, sep=None, engine="python")   # detects comma or tab
    df.columns = [c.strip().strip("<>").lower() for c in df.columns]
    if "date" in df.columns and "time" in df.columns:   # MetaTrader 5 style
        df["date"] = df["date"].astype(str) + " " + df.pop("time").astype(str)
    if "tickvol" in df.columns:
        df = df.drop(columns="volume", errors="ignore")
        df = df.rename(columns={"tickvol": "volume"})
    return df


def validate_data(df):
    """Return (clean data, list of messages). Bad rows are removed, never filled."""
    missing = [c for c in ["date"] + PRICES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    messages = []
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in PRICES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def remove(bad_rows, reason):
        if bad_rows.sum() > 0:
            messages.append(f"Removed {bad_rows.sum()} rows: {reason}")
        return df[~bad_rows]

    df = remove(df[["date"] + PRICES].isna().any(axis=1), "missing or invalid values")
    df = remove(df["date"].duplicated(), "duplicate timestamps")
    impossible = ((df[PRICES] <= 0).any(axis=1)
                  | (df["high"] < df[["open", "close", "low"]].max(axis=1))
                  | (df["low"] > df[["open", "close", "high"]].min(axis=1)))
    df = remove(impossible, "impossible prices")

    if not df["date"].is_monotonic_increasing:
        messages.append("Rows were not in time order, so they were sorted")
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) < 500:
        messages.append("Warning: fewer than 500 rows is too little to trust a model")
    return df, messages
