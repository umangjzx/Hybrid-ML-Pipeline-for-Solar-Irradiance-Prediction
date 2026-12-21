"""Features known at forecast origin t only. Target: irradiation `h` steps (15 min each) later."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 4, 8)
FEATURES = [f"irr_lag{l}" for l in LAGS] + ["irr_mean4", "irr_yday_same_time", "amb", "mod", "mod_minus_amb", "tod_sin", "tod_cos"]
DAY = 96   # steps per day


def build(df: pd.DataFrame, h: int | None = None) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for l in LAGS:
        f[f"irr_lag{l}"] = df["irr"].shift(l)
    f["irr_mean4"] = df["irr"].rolling(4, min_periods=3).mean()
    f["irr_yday_same_time"] = df["irr"].shift(DAY)
    f["amb"], f["mod"] = df["amb"], df["mod"]
    f["mod_minus_amb"] = df["mod"] - df["amb"]
    tod = (df.index.hour * 60 + df.index.minute) / 1440
    f["tod_sin"], f["tod_cos"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)
    if h is not None:
        f["target"] = df["irr"].shift(-h)
    return f
