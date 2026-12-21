"""Per-horizon quantile models, baselines and evaluation."""
from __future__ import annotations

import hashlib
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import DAY, FEATURES, build

HORIZONS = (1, 4, 12)        # 15 min, 1 h, 3 h
QUANTILES = (0.1, 0.5, 0.9)
DAY_THRESHOLD = 0.02         # kW/m2: actual irradiation above this counts as daytime


def _gbm(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=4, learning_rate=0.06, max_iter=200,
                                         l2_regularization=1.0, random_state=0)


class Forecaster:
    def __init__(self, models: dict | None = None):
        self.models = models or {}

    def fit(self, df: pd.DataFrame) -> "Forecaster":
        for h in HORIZONS:
            f = build(df, h).dropna(subset=["target"])
            f = f.dropna(subset=["irr_lag0", "amb", "mod"])         # other lags may be NaN: trees handle it
            self.models[h] = {q: _gbm(q).fit(f[FEATURES], f["target"]) for q in QUANTILES}
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        """Forecast from the LAST row of df. Needs recent history (lags) but not a full day."""
        x = build(df).iloc[[-1]][FEATURES]
        out = {}
        for h, ms in self.models.items():
            lo, mid, hi = (float(np.clip(ms[q].predict(x)[0], 0, None)) for q in QUANTILES)
            lo, hi = min(lo, mid), max(hi, mid)
            out[h * 15] = {"p10": round(lo, 4), "median": round(mid, 4), "p90": round(hi, 4)}
        return {"origin": str(df.index[-1]), "horizons_min": out}

    def save(self, path: str) -> None:
        joblib.dump(self.models, path)
        open(path + ".sha256", "w").write(_sha(path))

    @classmethod
    def load(cls, path: str) -> "Forecaster":
        side = path + ".sha256"
        if not os.path.exists(side) or open(side).read().strip() != _sha(path):
            raise ValueError("model file missing its .sha256 or does not match; refusing to load")
        return cls(joblib.load(path))


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _m(y, p) -> dict:
    e = np.asarray(p) - np.asarray(y)
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2)))}


def evaluate(df: pd.DataFrame, test_frac: float = 0.2) -> dict:
    """Chronological split by whole days. Scores all hours AND daytime only (night zeros flatter R2/MAE)."""
    days = np.array(sorted(set(df.index.normalize())))
    cut_day = days[int(len(days) * (1 - test_frac))]
    train, test_idx = df[df.index < cut_day], df.index >= cut_day
    fc = Forecaster().fit(train)
    res = {"train_days": int((days < cut_day).sum()), "test_days": int((days >= cut_day).sum()), "horizons": {}}
    for h in HORIZONS:
        f = build(df, h)
        te = f[test_idx].dropna(subset=["target", "irr_lag0", "amb", "mod"])
        if len(te) < 50:
            continue
        pred = {q: fc.models[h][q].predict(te[FEATURES]) for q in QUANTILES}
        med = np.clip(pred[0.5], 0, None)
        lo, hi = np.clip(pred[0.1], 0, None), np.clip(pred[0.9], 0, None)
        y = te["target"].to_numpy()
        persist = te["irr_lag0"].to_numpy()
        # "same clock time yesterday" for the TARGET time = value DAY-h steps before origin
        yday_t = df["irr"].shift(DAY - h).reindex(te.index).to_numpy()
        day = y > DAY_THRESHOLD
        row = {"n": int(len(te)), "n_daytime": int(day.sum())}
        for name, p in (("model", med), ("persistence", persist), ("yesterday", yday_t)):
            ok = ~np.isnan(p)
            row[name] = {"all": _m(y[ok], p[ok]), "daytime": _m(y[ok & day], p[ok & day])}
        best_base = min(row["persistence"]["daytime"]["mae"], row["yesterday"]["daytime"]["mae"])
        row["skill_vs_best_baseline_daytime"] = round(1 - row["model"]["daytime"]["mae"] / best_base, 3)
        row["interval_80_coverage_daytime"] = round(float(np.mean((y[day] >= lo[day]) & (y[day] <= hi[day]))), 3)
        res["horizons"][h * 15] = row
    return res
