import pandas as pd

from src.config import load_config
from src.drift import make_current

REAL_CONFIG = load_config()

CONFIG = {
    "dataset": {"age_column": "Age at enrollment"},
    "drift": {
        "age_shift_years": REAL_CONFIG["drift"]["age_shift_years"],
        "target_positive_rate": REAL_CONFIG["drift"]["target_positive_rate"],
        "grades_columns": REAL_CONFIG["drift"]["grades_columns"],
        "grades_missing_value": REAL_CONFIG["drift"]["grades_missing_value"],
    },
}


def test_age_shift():
    frame = pd.DataFrame(
        {
            "Age at enrollment": [20, 30, 40],
            "dropout": [0, 1, 0],
        }
    )

    result = make_current(frame, "age_shift", CONFIG)

    assert result["Age at enrollment"].tolist() == [25, 35, 45]
    assert result["dropout"].tolist() == [0, 1, 0]


def test_prior_shift():
    frame = pd.DataFrame(
        {
            "Age at enrollment": [20] * 50 + [30] * 50,
            "dropout": [0] * 50 + [1] * 50,
        }
    )

    result = make_current(frame, "prior_shift", CONFIG)

    assert len(result) == len(frame)
    assert abs(result["dropout"].mean() - CONFIG["drift"]["target_positive_rate"]) < 0.02


def test_grades_missing():
    frame = pd.DataFrame(
        {
            "Age at enrollment": [20, 30],
            "Curricular units 1st sem (approved)": [3, 5],
            "Curricular units 2nd sem (approved)": [4, 6],
            "dropout": [0, 1],
        }
    )

    result = make_current(frame, "grades_missing", CONFIG)

    assert result["Curricular units 1st sem (approved)"].tolist() == [0, 0]
    assert result["Curricular units 2nd sem (approved)"].tolist() == [0, 0]


def test_combined_shift():
    frame = pd.DataFrame(
        {
            "Age at enrollment": [20] * 50 + [30] * 50,
            "dropout": [0] * 50 + [1] * 50,
        }
    )

    result = make_current(frame, "combined", CONFIG)

    assert result["Age at enrollment"].min() == 25
    assert abs(result["dropout"].mean() - CONFIG["drift"]["target_positive_rate"]) < 0.02
