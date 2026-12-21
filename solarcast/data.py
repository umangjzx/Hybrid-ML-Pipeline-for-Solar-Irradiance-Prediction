"""Plant weather-sensor CSV -> regular 15-minute frame. Gaps stay NaN (short ones are interpolated), so row shifts are real time shifts."""
from __future__ import annotations

import pandas as pd

STEP_MIN = 15
COLS = {"AMBIENT_TEMPERATURE": "amb", "MODULE_TEMPERATURE": "mod", "IRRADIATION": "irr"}


def regularize(df: pd.DataFrame, max_gap_steps: int = 2) -> pd.DataFrame:
    """Expects columns amb, mod, irr on a DatetimeIndex."""
    df = df[["amb", "mod", "irr"]].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated()].sort_index().asfreq(f"{STEP_MIN}min")
    return df.interpolate(limit=max_gap_steps, limit_area="inside")


def parse_times(s: pd.Series) -> pd.Series:
    """ISO strings (2020-06-05 ...) must NOT be parsed day-first: that swaps month and day for any day <= 12.
    The original app used format='mixed', dayfirst=True and silently scrambled 1,055 of 3,182 timestamps."""
    s = s.astype(str).str.strip()
    if s.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(s, format="ISO8601")
    return pd.to_datetime(s, format="%d-%m-%Y %H:%M")


def load_csv(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw["DATE_TIME"] = parse_times(raw["DATE_TIME"])
    if "SOURCE_KEY" in raw and raw["SOURCE_KEY"].nunique() > 1:      # several sensors: average per timestamp
        raw = raw.groupby("DATE_TIME", as_index=False).mean(numeric_only=True)
    raw = raw.set_index("DATE_TIME").rename(columns=COLS)
    return regularize(raw)
