import pandas as pd

from src.config import load_config
from src.quality import check_data_quality

CONFIG = load_config()


def _frame(rows: int = 120) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age at enrollment": [20] * rows,
            "dropout": [0, 1] * (rows // 2),
            "value": range(rows),
        }
    )


def test_check_data_quality_passes_clean_batch():
    frame = _frame()

    result = check_data_quality(frame, frame, CONFIG)

    assert result["quality_ok"] == 1
    assert result["violations"] == []
    assert result["missing_share"] == 0.0
    assert result["duplicate_share"] == 0.0
    assert result["age_out_of_range"] == 0


def test_check_data_quality_detects_missing_and_duplicates():
    reference = _frame()
    current = _frame()
    current.loc[:9, "value"] = None
    current = pd.concat([current, current.iloc[:40]], ignore_index=True)

    result = check_data_quality(reference, current, CONFIG)

    assert result["quality_ok"] == 0
    assert "missing_share" in result["violations"]
    assert "duplicate_share" in result["violations"]
    assert result["duplicate_share"] > CONFIG["data_quality"]["max_duplicate_share"]


def test_check_data_quality_detects_schema_and_age_range():
    reference = _frame()
    current = _frame()
    current.loc[0, "Age at enrollment"] = 95
    current = current.rename(columns={"value": "renamed"})

    result = check_data_quality(reference, current, CONFIG)

    assert result["quality_ok"] == 0
    assert "schema" in result["violations"]
    assert "age_range" in result["violations"]
    assert result["age_out_of_range"] == 1


def test_check_data_quality_detects_low_volume():
    frame = _frame(rows=10)

    result = check_data_quality(frame, frame, CONFIG)

    assert result["quality_ok"] == 0
    assert result["violations"] == ["min_rows"]
    assert result["rows"] == 10
