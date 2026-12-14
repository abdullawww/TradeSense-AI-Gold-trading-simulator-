"""Run from the project folder:  python -m tests.test_model"""
from src.data_loader import load_data, validate_data
from src.features import add_features
from src.model import split_data, train_model, evaluate

data, _ = validate_data(load_data("data/sample_xauusd.csv"))
train, validation, test = split_data(add_features(data))
assert train["date"].max() < validation["date"].min()
assert validation["date"].max() < test["date"].min()

model = train_model(train, validation)
for name, part in [("validation", validation), ("test", test)]:
    scores, matrix, predicted = evaluate(model, train, part)
    assert len(predicted) == len(part) == matrix.values.sum()
    print(name, {k: round(float(v), 3) for k, v in scores.items()})
print("All model tests passed")
