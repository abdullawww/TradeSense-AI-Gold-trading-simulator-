"""Module 2: create inputs (features) for the model and the answer (target)."""

FEATURES = ["return_1", "return_5", "ma_gap", "volatility_10", "candle_range"]


def add_features(df):
    """Every feature uses only the current candle and earlier ones."""
    df = df.copy()
    df["return_1"] = df["close"].pct_change(1)     # change over 1 candle
    df["return_5"] = df["close"].pct_change(5)     # change over 5 candles
    df["ma_5"] = df["close"].rolling(5).mean()     # short-term average
    df["ma_20"] = df["close"].rolling(20).mean()   # longer-term average
    df["ma_gap"] = df["ma_5"] / df["ma_20"] - 1    # positive = short above long
    df["volatility_10"] = df["return_1"].rolling(10).std()
    df["candle_range"] = (df["high"] - df["low"]) / df["close"]

    # Target: 1 if the NEXT close is higher, otherwise 0.
    # This is the answer the model learns. It is never used as a feature.
    next_close = df["close"].shift(-1)
    df["target"] = (next_close > df["close"]).astype(int)

    # Drop the first rows (not enough history) and the last row (no next candle)
    df = df[next_close.notna()].dropna(subset=FEATURES)
    return df.reset_index(drop=True)
