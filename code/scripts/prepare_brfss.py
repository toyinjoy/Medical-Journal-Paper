#!/usr/bin/env python3
"""Build the BRFSS 2023 analytic extracts for the external replication
(experiments/protocol/BRFSS_REPLICATION_PROTOCOL.md).

Input: LLCP2023.XPT from the CDC (https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip).
Output (next to the input): brfss2023_obesity.parquet, brfss2023_smoking.parquet.

Codes for "don't know", "refused" and "not asked" become missing; binary
indicators are coded 0/1. Rows with a missing outcome are dropped. Survey
weights are not used (as for Vigitel).

    python -I code/scripts/prepare_brfss.py /path/to/BRFSS_2023/LLCP2023.XPT
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = ["_AGE80", "_SEX", "_SMOKER3", "_RFSMOK3", "_TOTINDA", "_PAINDX3", "_PASTRNG", "DIABETE4", "_RFHYPE6", "_RFCHOL3",
       "_EDUCAG", "_INCOMG1", "MARITAL", "RENTHOM1", "EMPLOY1", "NUMADULT", "HHADULT", "_RFBING6", "_RFDRHV8", "_RFHLTH",
       "_HLTHPL1", "_BMI5CAT"]


def yes_no(series, yes, no):
    """Map the 'yes' code(s) to 1, the 'no' code(s) to 0, anything else to missing."""
    yes = np.atleast_1d(yes); no = np.atleast_1d(no)
    return pd.Series(np.where(series.isin(yes), 1.0, np.where(series.isin(no), 0.0, np.nan)), index=series.index)


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = raw.round(6)
    f = pd.DataFrame(index=r.index)
    f["age"] = r["_AGE80"]
    f["female"] = yes_no(r["_SEX"], 2, 1)
    f["current_smoker"] = yes_no(r["_SMOKER3"], [1, 2], [3, 4])
    f["former_smoker"] = yes_no(r["_SMOKER3"], 3, [1, 2, 4])
    f["no_leisure_activity"] = yes_no(r["_TOTINDA"], 2, 1)
    f["meets_aerobic_guideline"] = yes_no(r["_PAINDX3"], 1, 2)
    f["meets_strength_guideline"] = yes_no(r["_PASTRNG"], 1, 2)
    f["diabetes"] = yes_no(r["DIABETE4"], 1, [2, 3, 4])
    f["hypertension"] = yes_no(r["_RFHYPE6"], 2, 1)
    f["high_cholesterol"] = yes_no(r["_RFCHOL3"], 2, 1)
    f["education"] = r["_EDUCAG"].where(r["_EDUCAG"].between(1, 4))
    f["income"] = r["_INCOMG1"].where(r["_INCOMG1"].between(1, 7))
    f["marital"] = r["MARITAL"].where(r["MARITAL"].between(1, 6))
    f["home_tenure"] = r["RENTHOM1"].where(r["RENTHOM1"].between(1, 3))
    f["employment"] = r["EMPLOY1"].where(r["EMPLOY1"].between(1, 8))
    adults = r["NUMADULT"].where(r["NUMADULT"].between(1, 76)).fillna(r["HHADULT"].where(r["HHADULT"].between(1, 76)))
    f["adults_in_household"] = adults.clip(upper=10)
    f["binge_drinking"] = yes_no(r["_RFBING6"], 2, 1)
    f["heavy_drinking"] = yes_no(r["_RFDRHV8"], 2, 1)
    f["fair_poor_health"] = yes_no(r["_RFHLTH"], 2, 1)
    f["health_insurance"] = yes_no(r["_HLTHPL1"], 1, 2)

    obesity_features = ["age", "female", "current_smoker", "former_smoker", "no_leisure_activity", "meets_aerobic_guideline",
                        "meets_strength_guideline", "diabetes", "hypertension", "high_cholesterol", "education"]
    smoking_features = ["age", "female", "marital", "education", "income", "home_tenure", "employment", "adults_in_household",
                        "binge_drinking", "heavy_drinking", "no_leisure_activity", "meets_aerobic_guideline", "diabetes",
                        "hypertension", "fair_poor_health", "health_insurance"]
    obesity = f[obesity_features].copy()
    obesity["obese"] = yes_no(r["_BMI5CAT"], 4, [1, 2, 3])
    smoking = f[smoking_features].copy()
    smoking["current_smoker"] = yes_no(r["_RFSMOK3"], 2, 1)
    obesity = obesity.dropna(subset=["obese"]).reset_index(drop=True)
    smoking = smoking.dropna(subset=["current_smoker"]).reset_index(drop=True)
    obesity["obese"] = obesity["obese"].astype(int); smoking["current_smoker"] = smoking["current_smoker"].astype(int)
    return obesity, smoking


def main() -> None:
    path = Path(sys.argv[1])
    parts = [chunk[RAW] for chunk in pd.read_sas(path, format="xport", chunksize=50000)]
    raw = pd.concat(parts, ignore_index=True)
    obesity, smoking = build(raw)
    obesity.to_parquet(path.parent / "brfss2023_obesity.parquet", index=False)
    smoking.to_parquet(path.parent / "brfss2023_smoking.parquet", index=False)
    print(f"respondents {len(raw)}; obesity rows {len(obesity)} ({obesity.shape[1] - 1} predictors); "
          f"smoking rows {len(smoking)} ({smoking.shape[1] - 1} predictors)")


if __name__ == "__main__":
    main()
