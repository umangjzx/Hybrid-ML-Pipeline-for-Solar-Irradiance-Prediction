"""Live inputs from Open-Meteo (free, no API key): recent 15-minute irradiance and air temperature for any lat/lon.

Honest limits, repeated in every API response:
* Open-Meteo gives global horizontal radiation modelled from satellite/weather data. The model was trained on a
  plant's own plane-of-array sensor, so absolute levels can differ. Treat live output as a demonstration, not a
  calibrated plant forecast.
* Module temperature is not available, so it is ESTIMATED from air temperature and irradiance (NOCT model).
"""
from __future__ import annotations

import threading
import time

import pandas as pd
import requests

URL = "https://api.open-meteo.com/v1/forecast"
NOCT = 45.0            # nominal operating cell temperature, degC
PAST_STEPS = 104       # 26 h of history so the 'same time yesterday' feature exists
FUTURE_STEPS = 12      # 3 h of the provider's own forecast, for comparison only
TTL_S = 600
CAVEAT = ("Inputs are modelled global horizontal radiation from Open-Meteo, not this plant's sensor; module temperature is estimated. "
          "Levels may differ from the training plant.")

_cache: dict[tuple, tuple[float, dict]] = {}
_lock = threading.Lock()


def estimate_module_temp(amb: pd.Series, irr_kw: pd.Series) -> pd.Series:
    """NOCT approximation: T_mod = T_amb + (NOCT - 20)/0.8 * G, G in kW/m2."""
    return amb + (NOCT - 20.0) / 0.8 * irr_kw


def _fetch(lat: float, lon: float, timeout: float) -> dict:
    r = requests.get(URL, timeout=timeout, params={
        "latitude": lat, "longitude": lon, "timezone": "auto",
        "minutely_15": "shortwave_radiation,temperature_2m",
        "past_minutely_15": PAST_STEPS, "forecast_minutely_15": FUTURE_STEPS})
    r.raise_for_status()
    return r.json()


def parse(payload: dict, now: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (past readings with columns amb, mod, irr [kW/m2], provider forecast with column irr)."""
    m = payload.get("minutely_15")
    if not m or not m.get("time"):
        raise ValueError("provider returned no 15-minute data")
    df = pd.DataFrame({"irr": m["shortwave_radiation"], "amb": m["temperature_2m"]},
                      index=pd.to_datetime(m["time"], format="ISO8601"))
    df["irr"] = pd.to_numeric(df["irr"], errors="coerce") / 1000.0      # W/m2 -> kW/m2
    df["amb"] = pd.to_numeric(df["amb"], errors="coerce")
    if now is None:
        off = int(payload.get("utc_offset_seconds", 0))
        now = pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(seconds=off)
    now = now.floor("15min")
    past, future = df[df.index <= now].copy(), df[df.index > now][["irr"]]
    if len(past) < 9 or past[["irr", "amb"]].iloc[-1].isna().any():
        raise ValueError("not enough recent provider data")
    past["mod"] = estimate_module_temp(past["amb"], past["irr"])
    return past[["amb", "mod", "irr"]], future


def get_live(lat: float, lon: float, timeout: float = 15.0, now: pd.Timestamp | None = None) -> dict:
    """Cached (10 min). If the provider is down, serve the last good copy marked stale rather than failing."""
    key = (round(lat, 2), round(lon, 2))
    t = time.time()
    with _lock:
        hit = _cache.get(key)
    if hit and t - hit[0] < TTL_S:
        return {**hit[1], "cache": "hit"}
    try:
        past, future = parse(_fetch(lat, lon, timeout), now)
        out = {"past": past, "future": future, "fetched_at": pd.Timestamp.now("UTC").isoformat(), "cache": "miss"}
    except (requests.RequestException, ValueError, KeyError) as exc:
        if hit:
            return {**hit[1], "cache": "stale", "error": type(exc).__name__}
        raise
    with _lock:
        _cache[key] = (t, out)
    return out
