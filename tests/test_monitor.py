import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import monitor

FEATURES = [
    "x",
    "Age at enrollment",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
]


class FakeModel:
    def predict_proba(self, frame):
        values = np.asarray(frame["x"])
        probability = np.where(values % 3 == 0, 0.8, 0.2)
        return np.column_stack([1.0 - probability, probability])


class FakeReport:
    def save_html(self, path):
        Path(path).write_text("<html>report</html>", encoding="utf-8")

    def dict(self):
        return {"metrics": []}


def _frame() -> pd.DataFrame:
    rows = []
    for index in range(24):
        rows.append(
            {
                "x": index,
                "Age at enrollment": 20 + index % 6,
                "Curricular units 1st sem (approved)": 2 + index % 3,
                "Curricular units 2nd sem (approved)": 2 + index % 3,
                "dropout": int(index % 3 == 0),
                "sex": "female" if index % 2 == 0 else "male",
            }
        )
    return pd.DataFrame(rows)


def _config(tmp_path: Path) -> dict:
    return {
        "dataset": {"age_column": "Age at enrollment"},
        "model": {"decision_threshold": 0.5},
        "drift": {
            "age_shift_years": 5,
            "target_positive_rate": 0.6,
            "grades_columns": [
                "Curricular units 1st sem (approved)",
                "Curricular units 2nd sem (approved)",
            ],
            "grades_missing_value": 0,
            "scenarios": ["none", "grades_missing"],
        },
        "data_quality": {
            "min_rows": 10,
            "max_missing_share": 0.5,
            "max_duplicate_share": 0.5,
            "age_min": 10,
            "age_max": 90,
        },
        "fairness": {
            "dp_gap_warn": 0.20,
            "di_ratio_warn": 0.80,
            "bootstrap_samples": 30,
            "bootstrap_confidence": 0.95,
            "bootstrap_seed": 42,
        },
        "monitoring": {
            "drift_share_threshold": 0.20,
            "f1_warn": 0.65,
            "reports_dir": str(tmp_path / "reports"),
            "models_dir": str(tmp_path / "models"),
            "job_name": "test_job",
            "pushgateway_url": "http://localhost:9091",
        },
    }


def _patch_report(monkeypatch):
    monkeypatch.setattr(monitor, "build_report", lambda reference, current: FakeReport())
    monkeypatch.setattr(
        monitor,
        "parse_report",
        lambda result: {
            "drift_share": 0.1,
            "target_drift": 0,
            "column_drift": {"Age at enrollment": 0},
        },
    )


def test_run_scenario_writes_payload_and_reports(tmp_path, monkeypatch):
    _patch_report(monkeypatch)
    config = _config(tmp_path)
    frame = _frame()

    result = monitor.run_scenario(
        FakeModel(),
        frame,
        frame,
        FEATURES,
        [],
        "none",
        config,
        push=False,
    )

    report_dir = tmp_path / "reports"
    assert result["scenario"] == "none"
    assert result["n"] == len(frame)
    assert result["threshold"] == 0.5
    assert result["data_quality"]["quality_ok"] == 1
    assert result["fairness"]["dp_gap_ci_low"] <= result["fairness"]["dp_gap_ci_high"]
    assert (report_dir / "evidently_none.html").exists()

    saved = json.loads((report_dir / "metrics_none.json").read_text(encoding="utf-8"))
    assert saved["f1"] == result["f1"]
    assert saved["brier_score"] == result["brier_score"]
    assert saved["fairness"]["dp_gap_ci_low"] == result["fairness"]["dp_gap_ci_low"]


def test_main_runs_all_scenarios(tmp_path, monkeypatch, capsys):
    _patch_report(monkeypatch)
    config = _config(tmp_path)
    frame = _frame()
    published = []

    monkeypatch.setattr(monitor, "load_config", lambda path=None: config)
    monkeypatch.setattr(monitor, "load_model", lambda config: (FakeModel(), FEATURES, []))
    monkeypatch.setattr(monitor, "load_dataset", lambda config: frame)
    monkeypatch.setattr(monitor, "split_data", lambda frame, config: (frame, frame, frame))

    def fake_publish(scenario, payload, config, push=True):
        published.append((scenario, push))

    monkeypatch.setattr(monitor, "publish", fake_publish)
    monkeypatch.setattr(sys, "argv", ["monitor", "--scenario", "all", "--no-push"])

    monitor.main()

    output = capsys.readouterr().out
    report_dir = tmp_path / "reports"
    assert "scenario" in output
    assert "brier" in output
    assert "quality" in output
    assert "none" in output
    assert "grades_missing" in output
    assert published == [("none", False), ("grades_missing", False)]
    assert (report_dir / "evidently_none.html").exists()
    assert (report_dir / "evidently_grades_missing.html").exists()
    assert (report_dir / "metrics_none.json").exists()
    assert (report_dir / "metrics_grades_missing.json").exists()
