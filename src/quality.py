from __future__ import annotations

import pandas as pd


def check_data_quality(reference, current, config: dict) -> dict:
    settings = config["data_quality"]
    age_column = config["dataset"]["age_column"]
    age_min = float(settings["age_min"])
    age_max = float(settings["age_max"])

    missing_share = float(current.isna().mean().mean()) if current.size else 1.0
    duplicate_share = float(current.duplicated().mean()) if len(current) else 1.0
    schema_ok = tuple(current.columns) == tuple(reference.columns)

    if age_column in current.columns:
        ages = pd.to_numeric(current[age_column], errors="coerce")
        age_out_of_range = int(((ages < age_min) | (ages > age_max) | ages.isna()).sum())
    else:
        age_out_of_range = int(len(current))

    checks = {
        "schema": schema_ok,
        "min_rows": len(current) >= int(settings["min_rows"]),
        "missing_share": missing_share <= float(settings["max_missing_share"]),
        "duplicate_share": duplicate_share <= float(settings["max_duplicate_share"]),
        "age_range": age_out_of_range == 0,
    }
    violations = [name for name, passed in checks.items() if not passed]

    return {
        "rows": int(len(current)),
        "missing_share": missing_share,
        "duplicate_share": duplicate_share,
        "age_out_of_range": age_out_of_range,
        "quality_ok": int(not violations),
        "violations": violations,
    }
