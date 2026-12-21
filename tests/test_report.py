import pandas as pd
import pytest
from evidently.presets import ClassificationPreset

from src.report import _prepare, build_report, parse_report


class FakeResult:
    def __init__(self, metrics):
        self._metrics = metrics

    def dict(self):
        return {"metrics": self._metrics}


def test_parse_report_extracts_drift_share_and_flags():
    result = FakeResult(
        [
            {
                "metric_name": "DriftedColumnsCount(drift_share=0.5)",
                "value": {"count": 1, "share": 0.25},
            },
            {
                "metric_name": (
                    "ValueDrift(column=Age at enrollment,"
                    "method=Jensen-Shannon distance,threshold=0.1)"
                ),
                "value": 0.2,
                "config": {
                    "column": "Age at enrollment",
                    "method": "Jensen-Shannon distance",
                    "threshold": 0.1,
                },
            },
            {
                "metric_name": (
                    "ValueDrift(column=target,method=Jensen-Shannon distance,threshold=0.1)"
                ),
                "value": 0.05,
                "config": {
                    "column": "target",
                    "method": "Jensen-Shannon distance",
                    "threshold": 0.1,
                },
            },
        ]
    )

    parsed = parse_report(result)

    assert parsed["drift_share"] == 0.25
    assert parsed["column_drift"]["Age at enrollment"] == 1
    assert parsed["target_drift"] == 0


def test_parse_report_handles_p_value_and_name_fallback():
    result = FakeResult(
        [
            {
                "metric_name": (
                    "ValueDrift(column=Age at enrollment,method=K-S p_value,threshold=0.05)"
                ),
                "value": 0.01,
                "config": {"method": "K-S p_value", "threshold": 0.05},
            }
        ]
    )

    parsed = parse_report(result)

    assert parsed["column_drift"]["Age at enrollment"] == 1


def test_prepare_drops_sensitive_and_raw_target_columns():
    frame = pd.DataFrame(
        {
            "Target": ["Dropout"],
            "Gender": [0],
            "sex": ["female"],
            "dropout": [1],
            "Age at enrollment": [20],
        }
    )

    prepared = _prepare(frame)

    assert "Target" not in prepared.columns
    assert "Gender" not in prepared.columns
    assert "sex" not in prepared.columns
    assert "dropout" not in prepared.columns
    assert "target" in prepared.columns


def test_build_report_warns_when_classification_preset_fails(monkeypatch):
    class FakeReport:
        def __init__(self, metrics):
            self._metrics = metrics

        def run(self, current_data, reference_data):
            if any(isinstance(metric, ClassificationPreset) for metric in self._metrics):
                raise RuntimeError("classification failed")

            return "fallback-report"

    monkeypatch.setattr("src.report.Report", FakeReport)
    frame = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "prediction": [0, 1, 1, 0],
            "probability": [0.1, 0.9, 0.6, 0.2],
            "Age at enrollment": [20, 21, 22, 23],
        }
    )

    with pytest.warns(RuntimeWarning, match="ClassificationPreset failed"):
        result = build_report(frame, frame)

    assert result == "fallback-report"
