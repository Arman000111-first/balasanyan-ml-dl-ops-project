import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from mlops.core import load_model


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    yield


app = FastAPI(lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: dict


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        result = app.state.model.predict(pd.DataFrame([request.features]))[0]
        return {"prediction": result.item() if hasattr(result, "item") else result}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
