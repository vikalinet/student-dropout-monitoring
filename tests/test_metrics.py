import pytest
from prometheus_client import generate_latest

from src import metrics
from src.metrics import build_registry, publish


def sample_payload() -> dict:
    return {
        "n": 10,
        "positive_rate": 0.5,
        "accuracy": 0.8,
        "precision": 0.7,
        "recall": 0.6,
        "f1": 0.65,
        "roc_auc": 0.9,
        "brier_score": 0.12,
        "drift_share": 0.2,
        "dataset_drift": 1,
        "target_drift": 0,
        "column_drift": {"Age at enrollment": 1},
        "data_quality": {
            "rows": 10,
            "missing_share": 0.0,
            "duplicate_share": 0.25,
            "age_out_of_range": 0,
            "quality_ok": 1,
            "violations": [],
        },
        "fairness": {
            "dp_gap": 0.1,
            "eo_gap": 0.2,
            "fpr_gap": 0.3,
            "di_ratio": 0.8,
            "dp_gap_ci_low": 0.05,
            "dp_gap_ci_high": 0.15,
            "eo_gap_ci_low": 0.1,
            "eo_gap_ci_high": 0.3,
            "fpr_gap_ci_low": 0.2,
            "fpr_gap_ci_high": 0.4,
            "di_ratio_ci_low": 0.7,
            "di_ratio_ci_high": 0.9,
            "groups": [
                {
                    "sex": "female",
                    "selection_rate": 0.4,
                    "tpr": 0.5,
                    "fpr": 0.1,
                    "precision": 0.6,
                    "f1": 0.55,
                    "n": 5,
                }
            ],
        },
    }


def test_build_registry_exports_model_drift_and_fairness_metrics():
    registry = build_registry("none", sample_payload())

    text = generate_latest(registry).decode("utf-8")

    assert 'student_dropout_model_f1{scenario="none"} 0.65' in text
    assert 'student_dropout_model_brier_score{scenario="none"} 0.12' in text
    assert 'student_dropout_dataset_drift{scenario="none"} 1.0' in text
    assert 'student_dropout_data_duplicate_share{scenario="none"} 0.25' in text
    assert 'student_dropout_data_quality_ok{scenario="none"} 1.0' in text
    assert 'student_dropout_fairness_di_ratio{scenario="none"} 0.8' in text
    assert 'student_dropout_fairness_dp_gap_ci_low{scenario="none"} 0.05' in text
    assert 'student_dropout_fairness_dp_gap_ci_high{scenario="none"} 0.15' in text
    assert 'student_dropout_fairness_di_ratio_ci_low{scenario="none"} 0.7' in text
    assert 'student_dropout_fairness_di_ratio_ci_high{scenario="none"} 0.9' in text
    assert 'student_dropout_column_drift{column="Age at enrollment",scenario="none"} 1.0' in text
    assert 'student_dropout_group_selection_rate{scenario="none",sex="female"} 0.4' in text


def test_publish_raises_and_writes_stderr_on_push_failure(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(metrics, "push_to_gateway", fail)
    config = {
        "monitoring": {
            "pushgateway_url": "http://localhost:9091",
            "job_name": "student_dropout_monitor",
        }
    }

    with pytest.raises(RuntimeError, match="boom"):
        publish("none", sample_payload(), config)

    assert "pushgateway unavailable: boom" in capsys.readouterr().err


def test_publish_without_push_does_not_call_gateway(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("push_to_gateway should not be called")

    monkeypatch.setattr(metrics, "push_to_gateway", fail)

    publish("none", sample_payload(), {"monitoring": {}}, push=False)
