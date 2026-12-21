import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from solarcast import api, live
from solarcast.model import Forecaster
from tests.test_solarcast import plant

NOW = pd.Timestamp("2026-06-10 12:07")


def payload(n_past=104, n_future=12, now=NOW, ghi=600.0):
    idx = pd.date_range(now.floor("15min") - pd.Timedelta(minutes=15 * (n_past - 1)), periods=n_past + n_future, freq="15min")
    return {"utc_offset_seconds": 0, "minutely_15": {
        "time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx],
        "shortwave_radiation": [ghi] * len(idx), "temperature_2m": [30.0] * len(idx)}}


def test_parse_converts_units_and_splits_past_future():
    past, future = live.parse(payload(), NOW)
    assert past.index[-1] == NOW.floor("15min") and len(future) == 12
    assert abs(past["irr"].iloc[-1] - 0.6) < 1e-9                      # W/m2 -> kW/m2
    assert abs(past["mod"].iloc[-1] - (30 + 31.25 * 0.6)) < 1e-6       # NOCT estimate


def test_parse_rejects_empty_or_short_data():
    with pytest.raises(ValueError):
        live.parse({"minutely_15": {}}, NOW)
    with pytest.raises(ValueError):
        live.parse(payload(n_past=5), NOW)


def test_cache_hit_then_stale_on_outage(monkeypatch):
    live._cache.clear()
    calls = {"n": 0}

    def fake(lat, lon, timeout):
        calls["n"] += 1
        if calls["n"] > 1:
            raise requests.ConnectionError("down")
        return payload()

    monkeypatch.setattr(live, "_fetch", fake)
    a = live.get_live(14.9, 78.2, now=NOW)
    assert a["cache"] == "miss"
    assert live.get_live(14.9, 78.2, now=NOW)["cache"] == "hit" and calls["n"] == 1
    live._cache[(14.9, 78.2)] = (0.0, live._cache[(14.9, 78.2)][1])    # expire
    b = live.get_live(14.9, 78.2, now=NOW)
    assert b["cache"] == "stale" and b["error"] == "ConnectionError"
    live._cache.clear()
    with pytest.raises(requests.ConnectionError):
        live.get_live(1.0, 1.0, now=NOW)


def test_live_endpoint(monkeypatch, tmp_path):
    api._model = Forecaster().fit(plant(14))
    live._cache.clear()
    monkeypatch.setattr(live, "_fetch", lambda lat, lon, timeout: payload())
    orig = live.parse
    monkeypatch.setattr(live, "parse", lambda p, now=None: orig(p, NOW))
    c = TestClient(api.app)
    r = c.get("/forecast/live", params={"lat": 14.9, "lon": 78.2})
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "open-meteo" and "estimated" in j["caveat"] and set(j["horizons_min"]) == {"15", "60", "180"}
    assert set(j["provider_forecast_kw_m2"]) == {"15", "60", "180"}
    assert c.get("/forecast/live", params={"lat": 99, "lon": 0}).status_code == 422
    live._cache.clear()
    monkeypatch.setattr(live, "_fetch", lambda *a: (_ for _ in ()).throw(requests.Timeout()))
    assert c.get("/forecast/live", params={"lat": 14.9, "lon": 78.2}).status_code == 502
    api._model = None
