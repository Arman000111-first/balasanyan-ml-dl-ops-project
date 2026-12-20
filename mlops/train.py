import json
import os

from mlops.core import prepare, make_model, evaluate, save_model


def train():
    task = os.getenv("TASK", "classification")
    X_train, X_test, y_train, y_test = prepare()
    model = make_model(X_train, task)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test, task)
    save_model(model, os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    print(json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    train()
