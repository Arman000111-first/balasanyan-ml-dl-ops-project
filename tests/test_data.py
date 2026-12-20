import io

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from mlops import core


def missing_object():
    return ClientError(
        {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
        "GetObject",
    )


def test_s3_csv(monkeypatch):
    class Client:
        def get_object(self, Bucket, Key):
            assert (Bucket, Key) == ("bucket", "file.csv")
            return {"Body": io.BytesIO(b"price\n12\n")}

    monkeypatch.setattr("boto3.client", lambda *args, **kwargs: Client())
    assert core.read_s3_csv("bucket", "file.csv")["price"].tolist() == [12]


def test_missing_s3_uses_local_file(tmp_path, monkeypatch, capsys):
    path = tmp_path / "train.csv"
    pd.DataFrame({"price": [25]}).to_csv(path, index=False)
    monkeypatch.delenv("LOCAL_CSV", raising=False)

    def fail(*args):
        raise missing_object()

    monkeypatch.setattr(core, "read_s3_csv", fail)
    result = core.read_data(path, bucket="bucket", key="missing.csv")
    assert result["price"].tolist() == [25]
    assert str(path) in capsys.readouterr().out


def test_s3_error_without_local_file(monkeypatch):
    monkeypatch.delenv("LOCAL_CSV", raising=False)

    def fail(*args):
        raise missing_object()

    monkeypatch.setattr(core, "read_s3_csv", fail)
    with pytest.raises(ClientError):
        core.read_data(bucket="bucket", key="missing.csv")


def test_bad_csv_does_not_trigger_fallback(tmp_path, monkeypatch):
    path = tmp_path / "train.csv"
    path.write_text("price\n25\n", encoding="utf-8")
    monkeypatch.delenv("LOCAL_CSV", raising=False)

    def fail(*args):
        raise ValueError("Invalid CSV")

    monkeypatch.setattr(core, "read_s3_csv", fail)
    with pytest.raises(ValueError, match="Invalid CSV"):
        core.read_data(path, bucket="bucket", key="file.csv")
