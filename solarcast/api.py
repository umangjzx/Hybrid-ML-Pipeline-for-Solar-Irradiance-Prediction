"""FastAPI: POST /forecast with recent 15-minute readings -> 15 min / 1 h / 3 h forecasts with 80% ranges."""
from __future__ import annotations

import os

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .brief import Briefer
from .data import regularize
from .live import CAVEAT, get_live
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


@app.get("/forecast/live")
def forecast_live(lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180)):
    """Forecast from live Open-Meteo data for a location. See `caveat` before relying on the numbers."""
    try:
        live = get_live(lat, lon)
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise HTTPException(502, f"live data unavailable ({type(exc).__name__})") from exc
    fc = get_model().predict(regularize(live["past"]))
    ref = {int((t - live["past"].index[-1]).total_seconds() // 60): round(float(v), 4)
           for t, v in live["future"]["irr"].items()}
    return {**fc, "brief": briefer.write(fc), "units": "kW/m2", "source": "open-meteo",
            "cache": live["cache"], "fetched_at": live["fetched_at"], "caveat": CAVEAT,
            "provider_forecast_kw_m2": {k: v for k, v in ref.items() if k in (15, 60, 180)}}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("solarcast.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
