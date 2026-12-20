import os

import mlflow
import mlflow.sklearn

from mlops.core import prepare, make_model, evaluate


def compare_runs():
    task = os.getenv("TASK", "classification")
    X_train, X_test, y_train, y_test = prepare()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("mlops-project")
    run_ids = []
    for depth in (3, None):
        with mlflow.start_run() as run:
            run_ids.append(run.info.run_id)
            model = make_model(X_train, task, trees=100, depth=depth)
            model.fit(X_train, y_train)
            mlflow.log_params({"task": task, "trees": 100, "max_depth": str(depth),
                               "seed": 42, "train_rows": len(X_train)})
            mlflow.log_metrics(evaluate(model, X_test, y_test, task))
            mlflow.sklearn.log_model(model, artifact_path="pipeline")
    runs = mlflow.search_runs(experiment_names=["mlops-project"])
    return runs[runs["run_id"].isin(run_ids)].reset_index(drop=True)
