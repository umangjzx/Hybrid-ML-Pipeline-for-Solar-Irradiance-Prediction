"""python -m solarcast.train --csv Plant_1_Weather_Sensor_Data.csv  -> evaluation, then fit on all data and save."""
from __future__ import annotations

import argparse
import json
import os

from . import data
from .model import Forecaster, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.environ.get("SOLAR_CSV", "Plant_1_Weather_Sensor_Data.csv"))
    ap.add_argument("--out", default=os.environ.get("SOLAR_MODEL", "solar_model.joblib"))
    a = ap.parse_args()
    df = data.load_csv(a.csv)
    print(f"{len(df)} steps, {df.index.min()} to {df.index.max()}")
    print(json.dumps(evaluate(df), indent=2))
    Forecaster().fit(df).save(a.out)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
