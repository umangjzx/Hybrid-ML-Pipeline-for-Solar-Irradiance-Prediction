"""FastAPI: POST /forecast with recent 15-minute readings -> 15 min / 1 h / 3 h forecasts with 80% ranges."""
from __future__ import annotations

import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .brief import Briefer
from .data import regularize
from .model import Forecaster

app = FastAPI(title="Solar Irradiance Forecast API", version="2.0.0")
MODEL_PATH = os.environ.get("SOLAR_MODEL", "solar_model.joblib")
briefer = Briefer()
_model: Forecaster | None = None


def get_model() -> Forecaster:
    global _model
    if _model is None:
        try:
            _model = Forecaster.load(MODEL_PATH)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, f"model not available ({type(exc).__name__}); run python -m solarcast.train") from exc
    return _model


class Reading(BaseModel):
    time: str
    ambient_temperature: float = Field(ge=-60, le=80)
    module_temperature: float = Field(ge=-60, le=150)
    irradiation: float = Field(ge=0, le=2.0)   # kW/m2


class Req(BaseModel):
    readings: list[Reading] = Field(min_length=9, max_length=2000)   # oldest first, 15-minute cadence


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "llm": briefer.llm.model if briefer.llm else None}


@app.post("/forecast")
def forecast(req: Req):
    try:
        df = pd.DataFrame([r.model_dump() for r in req.readings])
        df.index = pd.to_datetime(df.pop("time"), format="ISO8601")
        df = regularize(df.rename(columns={"ambient_temperature": "amb", "module_temperature": "mod", "irradiation": "irr"}))
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, f"bad readings: {exc}") from exc
    if df[["irr", "amb", "mod"]].iloc[-1].isna().any():
        raise HTTPException(422, "the latest reading is missing values")
    fc = get_model().predict(df)
    return {**fc, "brief": briefer.write(fc), "units": "kW/m2"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("solarcast.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
