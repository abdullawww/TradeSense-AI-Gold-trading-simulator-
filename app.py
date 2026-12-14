import pandas as pd
import streamlit as st
from src.data_loader import load_data, validate_data
from src.features import FEATURES, add_features
from src.model import split_data, train_model, evaluate
from src.rules import check_trade
from src.simulator import run_simulation
from src.search import hill_climb, score_result

st.set_page_config(page_title="TradeSense AI", layout="wide")
st.title("TradeSense AI")
st.caption("Educational simulator. Historical data only. Not financial advice.")

uploaded = st.sidebar.file_uploader("Upload XAUUSD CSV", type=["csv", "txt"])
if uploaded is None:
    st.info("No file uploaded: showing SYNTHETIC sample data, not real gold prices.")

try:
    raw = load_data(uploaded or "data/sample_xauusd.csv")
    data, messages = validate_data(raw)
except Exception as error:
    st.error(f"Could not use this file. {error}")
    st.stop()

if data.empty:
    st.error("No valid rows were found.")
    st.stop()

st.header("1. Data loading and validation")
a, b, c = st.columns(3)
a.metric("Valid rows", len(data))
b.metric("From", str(data["date"].iloc[0].date()))
c.metric("To", str(data["date"].iloc[-1].date()))
for message in messages:
    st.warning(message)
if not messages:
    st.success("All checks passed.")
st.line_chart(data.set_index("date")["close"])
st.dataframe(data.tail(10))

st.header("2. Feature engineering")
table = add_features(data)
if table.empty:
    st.error("Not enough rows to create features.")
    st.stop()
st.write(f"{len(table)} rows are ready for the model.")
st.line_chart(table.set_index("date")[["close", "ma_5", "ma_20"]])
st.subheader("Volatility (10 candles)")
st.line_chart(table.set_index("date")["volatility_10"])
st.dataframe(table[["date", "close"] + FEATURES + ["target"]].tail(10))

st.header("3. Random Forest prediction")
if len(table) < 200:
    st.error("At least 200 feature rows are needed to train the model.")
    st.stop()
train, validation, test = split_data(table)
model = train_model(train, validation)

final = st.checkbox("Show FINAL TEST results (only after the design is fixed)")
name, part = ("Test", test) if final else ("Validation", validation)
scores, matrix, predicted = evaluate(model, train, part)
st.write(f"{name} period: {part['date'].iloc[0].date()} "
         f"to {part['date'].iloc[-1].date()}")
for column, (label, value) in zip(st.columns(5), scores.items()):
    column.metric(label.title(), f"{value:.1%}")
st.subheader("Confusion matrix")
st.dataframe(matrix)
st.subheader("Latest predictions")
results = part[["date", "close"]].copy()
results["predicted"] = ["Up" if p == 1 else "Down" for p in predicted]
results["actual"] = ["Up" if t == 1 else "Down" for t in part["target"]]
st.dataframe(results.tail(10))

st.header("4. Rule and risk engine")
min_confidence = st.sidebar.slider("Minimum confidence", 0.50, 0.70, 0.52, 0.01)
# The volatility limit comes from TRAINING data only (no future information)
max_volatility = train["volatility_10"].quantile(0.75)
probabilities = model.predict_proba(part[FEATURES])[:, 1]
decisions = [check_trade(p, gap, vol, min_confidence, max_volatility)
             for p, gap, vol in zip(probabilities, part["ma_gap"],
                                    part["volatility_10"])]
checked = part[["date", "close"]].copy()
checked["prob_up"] = probabilities.round(3)
checked["decision"] = [reason for accepted, reason in decisions]
st.metric("Accepted signals", f"{sum(a for a, _ in decisions)} of {len(part)}")
st.dataframe(checked.tail(20))

st.header("5. Paper-trading simulation")
capital = st.sidebar.number_input("Starting paper money ($)", 1000, 1000000, 10000)
risk = st.sidebar.slider("Risk per trade (%)", 0.5, 3.0, 1.0, 0.5)
stop = st.sidebar.slider("Stop loss (%)", 0.5, 3.0, 1.0, 0.5)
cost = st.sidebar.slider("Cost per side (%)", 0.0, 0.10, 0.02, 0.01)

signals = [(d, a) for d, (a, _) in zip(part["date"], decisions)]
every = [(d, True) for d in part["date"]]       # baseline: buy every candle
trades, curve, stats = run_simulation(data, signals, capital, risk, stop, cost)
_, base_curve, base = run_simulation(data, every, capital, risk, stop, cost)

c = st.columns(5)
c[0].metric("Trades", stats["trades"])
c[1].metric("Win rate", f"{stats['win_rate_%']:.1f}%")
c[2].metric("Net profit/loss", f"${stats['net_profit']:,.2f}")
c[3].metric("Return", f"{stats['return_%']:.2f}%")
c[4].metric("Max drawdown", f"{stats['max_drawdown_%']:.2f}%")
st.write(f"Baseline (buy every candle): {base['trades']} trades, "
         f"return {base['return_%']:.2f}%, "
         f"max drawdown {base['max_drawdown_%']:.2f}%")
st.subheader("Equity curve")
st.line_chart(pd.DataFrame({"Strategy": curve["equity"].values,
                            "Baseline": base_curve["equity"].values},
                           index=curve["date"]))
st.subheader("Drawdown (%)")
st.area_chart(curve.set_index("date")["drawdown_%"])
st.subheader("Trade log (simulated)")
st.dataframe(trades)
st.download_button("Download trade log", trades.to_csv(index=False), "trades.csv")

st.header("6. Hill Climbing search (validation data only)")
val_prob = model.predict_proba(validation[FEATURES])[:, 1]


def try_settings(confidence, stop_value):
    accepted = [check_trade(p, gap, vol, confidence, max_volatility)[0]
                for p, gap, vol in zip(val_prob, validation["ma_gap"],
                                       validation["volatility_10"])]
    result = run_simulation(data, list(zip(validation["date"], accepted)),
                            capital, risk, stop_value, cost)[2]
    return score_result(result)


history = hill_climb(try_settings)
st.dataframe(pd.DataFrame(history, columns=["confidence", "stop_%", "score"]))
best_confidence, best_stop, best_score = history[-1]
if best_score < -900:
    st.warning("No settings with at least 20 trades were found.")
else:
    st.success(f"Best found: confidence {best_confidence}, stop {best_stop}%. "
               "Set these on the sidebar, then run the final test once.")
