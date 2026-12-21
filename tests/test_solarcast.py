import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from solarcast import data, features, model
from solarcast.brief import Briefer, rule_text
from solarcast.llm import LLMConfig


def plant(days=14, seed=0, cloud=0.3):
    """Synthetic plant: clear-sky bell curve x random cloud factor that persists for a few hours."""
    r = np.random.default_rng(seed)
    idx = pd.date_range("2020-05-01", periods=days * 96, freq="15min")
    hr = idx.hour + idx.minute / 60
    clear = np.clip(np.sin(np.pi * (hr - 6) / 12), 0, None) * 1.0
    c = np.ones(len(idx))
    for i in range(1, len(c)):
        c[i] = np.clip(0.97 * c[i - 1] + 0.03 * 1 + r.normal(0, cloud * 0.08), 0.2, 1.0)
    irr = clear * c
    amb = 22 + 8 * clear + r.normal(0, .3, len(idx))
    return pd.DataFrame({"amb": amb, "mod": amb + 22 * irr + r.normal(0, .3, len(idx)), "irr": irr}, index=idx)


def test_iso_dates_are_not_parsed_day_first():
    s = pd.Series(["2020-06-05 10:15:00", "2020-06-17 00:00:00"])
    assert list(data.parse_times(s).dt.month) == [6, 6] and data.parse_times(s)[0].day == 5
    assert data.parse_times(pd.Series(["05-06-2020 10:15"]))[0].month == 6      # dd-mm-yyyy files still work
    # (the original's format='mixed', dayfirst=True swapped month and day on some pandas versions; newer ones no longer do,
    #  so that contrast is not asserted here)


def test_regularize_keeps_gaps_as_nan():
    df = plant(2)
    gap = df.drop(df.index[100:110])
    out = data.regularize(gap)
    assert len(out) == len(df) and out["irr"].iloc[100:110].isna().sum() >= 6   # only <=2 steps interpolated


def test_features_use_only_the_past():
    df = plant(5)
    f = features.build(df, 4)
    t = 300
    tampered = df.copy()
    tampered.iloc[t + 1:, :] = 999
    f2 = features.build(tampered, 4)
    pd.testing.assert_series_equal(f.iloc[t][features.FEATURES], f2.iloc[t][features.FEATURES])
    assert f["target"].iloc[t] == df["irr"].iloc[t + 4]


def test_model_beats_persistence_at_long_horizon_daytime():
    r = model.evaluate(plant(16, seed=1))
    h = r["horizons"][180]
    assert h["skill_vs_best_baseline_daytime"] > 0 and h["n_daytime"] > 100
    assert r["train_days"] >= 10 and r["test_days"] >= 2


def test_intervals_are_ordered_and_nonnegative():
    df = plant(10)
    fc = model.Forecaster().fit(df).predict(df)
    for v in fc["horizons_min"].values():
        assert 0 <= v["p10"] <= v["median"] <= v["p90"]


def test_night_forecast_is_near_zero():
    df = plant(10)
    night = df[df.index < "2020-05-09 02:00"]
    fc = model.Forecaster().fit(df).predict(night)
    assert fc["horizons_min"][15]["median"] < 0.05


def test_save_load_integrity(tmp_path):
    df = plant(8)
    p = str(tmp_path / "m.joblib")
    model.Forecaster().fit(df).save(p)
    assert model.Forecaster.load(p).predict(df)["horizons_min"]
    with open(p, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError):
        model.Forecaster.load(p)


def test_briefer_llm_cannot_change_numbers():
    fc = {"origin": "2020-05-09 10:00:00", "horizons_min": {15: {"p10": .5, "median": .6, "p90": .7}, 60: {"p10": .4, "median": .55, "p90": .7}}}
    bad = Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "Expect 0.9 kW/m2 soon."}'}).write(fc)
    assert bad["mode"] == "rules"
    ok = Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "%s"}' % rule_text(fc)}).write(fc)
    assert ok["mode"] == "llm:m"


def test_api(tmp_path, monkeypatch):
    df = plant(10)
    p = str(tmp_path / "m.joblib")
    model.Forecaster().fit(df).save(p)
    from solarcast import api
    monkeypatch.setattr(api, "MODEL_PATH", p)
    monkeypatch.setattr(api, "_model", None)
    c = TestClient(api.app)
    tail = df.iloc[-40:]
    body = {"readings": [{"time": str(t), "ambient_temperature": float(r.amb), "module_temperature": float(r["mod"]), "irradiation": float(r.irr)}
                         for t, r in tail.iterrows()]}
    r = c.post("/forecast", json=body)
    assert r.status_code == 200 and set(r.json()["horizons_min"]) == {"15", "60", "180"} and r.json()["brief"]["text"]
    assert c.post("/forecast", json={"readings": body["readings"][:3]}).status_code == 422
    bad = {"readings": [{**x, "irradiation": -1} for x in body["readings"]]}
    assert c.post("/forecast", json=bad).status_code == 422


def test_api_503_without_model(tmp_path, monkeypatch):
    from solarcast import api
    monkeypatch.setattr(api, "MODEL_PATH", str(tmp_path / "none.joblib"))
    monkeypatch.setattr(api, "_model", None)
    rd = [{"time": f"2020-05-01 10:{i:02d}:00", "ambient_temperature": 25, "module_temperature": 40, "irradiation": .5} for i in range(10)]
    assert TestClient(api.app).post("/forecast", json={"readings": rd}).status_code == 503
