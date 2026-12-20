import io
import os
import pickle
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_dotenv()


def read_s3_csv(bucket, key):
    import boto3

    client = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL") or None)
    body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pd.read_csv(io.BytesIO(body))


def read_data(local_path=None, *, bucket=None, key=None):
    local = os.getenv("LOCAL_CSV")
    if local:
        return pd.read_csv(local)
    from botocore.exceptions import (
        ClientError, NoCredentialsError, PartialCredentialsError,
        EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError,
        ConnectionClosedError,
    )

    bucket = bucket or os.environ["S3_BUCKET"]
    key = key or os.environ["S3_KEY"]
    try:
        return read_s3_csv(bucket, key)
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
        code = error.response.get("Error", {}).get("Code", "")
        if not local_path or not (status in (403, 404) or status >= 500 or
                                  code in ("NoSuchKey", "AccessDenied", "NoSuchBucket")):
            raise
    except (NoCredentialsError, PartialCredentialsError, EndpointConnectionError,
            ConnectTimeoutError, ReadTimeoutError, ConnectionClosedError):
        if not local_path:
            raise
    print(f"Не удалось прочитать S3, открываю {local_path}")
    return pd.read_csv(local_path)


def split_data(df, target, time_column="", id_columns=(), task="classification"):
    if target not in df:
        raise ValueError(f"Target {target!r} absent. Available columns: {list(df.columns)}")
    if df[target].isna().any():
        raise ValueError("Target contains missing values")
    drop = [target, *id_columns]
    if time_column:
        if time_column not in df:
            raise ValueError(f"Missing time column: {time_column}")
        dates = pd.to_datetime(df[time_column], errors="raise")
        if dates.isna().any():
            raise ValueError("Time column contains missing values")
        df = df.assign(**{time_column: dates}).sort_values(time_column)
        drop.append(time_column)
        unique = df[time_column].drop_duplicates()
        if len(unique) < 2:
            raise ValueError("Need at least two distinct timestamps")
        cutoff = unique.iloc[min(len(unique)-1, max(1, int(len(unique)*0.8)))]
        train, test = df[df[time_column] < cutoff], df[df[time_column] >= cutoff]
        return train.drop(columns=drop), test.drop(columns=drop), train[target], test[target]
    X, y = df.drop(columns=drop), df[target]
    stratify = y if task == "classification" else None
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def make_model(X, task="classification", trees=100, depth=None):
    numeric = list(X.select_dtypes(include="number").columns)
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    if task not in ("classification", "regression"):
        raise ValueError("TASK must be classification or regression")
    cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
    return Pipeline([("preprocess", prep), ("model", cls(n_estimators=trees,
                     max_depth=depth, random_state=42, n_jobs=1))])


def prepare():
    return split_data(read_data(), os.getenv("TARGET_COLUMN", "target"),
                      os.getenv("TIME_COLUMN", ""),
                      tuple(c.strip() for c in os.getenv("ID_COLUMNS", "").split(",") if c.strip()),
                      os.getenv("TASK", "classification"))


def evaluate(model, X, y, task):
    pred = model.predict(X)
    if task == "classification":
        return {"accuracy": float(accuracy_score(y, pred))}
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def save_model(model, path="artifacts/model.pkl"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(model, stream)


def load_model(path="artifacts/model.pkl"):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)
