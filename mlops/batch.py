import argparse
import math

import pandas as pd

from mlops.core import load_model


def score_batch(model, data, id_column, positive_class=1):
    if id_column not in data:
        raise ValueError(f"Missing identifier: {id_column}")
    if data[id_column].isna().any() or data[id_column].duplicated().any():
        raise ValueError("Identifiers must be unique and non-null")
    classes = list(model.classes_)
    if positive_class not in classes:
        raise ValueError(f"Positive class {positive_class!r} absent from {classes}")
    features = list(model.feature_names_in_)
    missing = set(features) - set(data.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    result = pd.DataFrame({
        id_column: data[id_column].to_numpy(),
        "risk": model.predict_proba(data[features])[:, classes.index(positive_class)]
    })
    order = result.sort_values("risk", ascending=False, kind="stable").index
    result["top_20pct"] = False
    result.loc[order[:math.ceil(len(result) * 0.2)], "top_20pct"] = True
    return result


def predict_prices(model, data, id_column):
    if id_column not in data:
        raise ValueError(f"Missing identifier: {id_column}")
    features = list(model.feature_names_in_)
    missing = set(features) - set(data.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    return pd.DataFrame({id_column: data[id_column].to_numpy(),
                         "prediction": model.predict(data[features])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="artifacts/model.pkl")
    parser.add_argument("--id", required=True)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--positive-class", default="1")
    args = parser.parse_args()
    model = load_model(args.model)
    data = pd.read_csv(args.input)
    if args.task == "regression":
        result = predict_prices(model, data, args.id)
    else:
        positive = next((c for c in model.classes_ if str(c) == args.positive_class), None)
        if positive is None:
            parser.error("Positive class is absent from model")
        result = score_batch(model, data, args.id, positive)
    result.to_csv(args.output, index=False)
