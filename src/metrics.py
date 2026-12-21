from __future__ import annotations

import math
import sys

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

MODEL_METRICS = {
    "f1": ("student_dropout_model_f1", "F1 score"),
    "precision": ("student_dropout_model_precision", "Precision"),
    "recall": ("student_dropout_model_recall", "Recall"),
    "roc_auc": ("student_dropout_model_roc_auc", "ROC AUC"),
    "brier_score": ("student_dropout_model_brier_score", "Brier score"),
    "accuracy": ("student_dropout_model_accuracy", "Accuracy"),
}

BATCH_METRICS = {
    "n": ("student_dropout_rows", "Rows in current batch"),
    "positive_rate": ("student_dropout_positive_rate", "Positive rate in current batch"),
}

DRIFT_METRICS = {
    "drift_share": ("student_dropout_drift_share", "Share of drifted columns"),
    "dataset_drift": ("student_dropout_dataset_drift", "Dataset drift flag"),
    "target_drift": ("student_dropout_target_drift", "Target drift flag"),
}

DATA_QUALITY_METRICS = {
    "missing_share": ("student_dropout_data_missing_share", "Missing values share"),
    "duplicate_share": ("student_dropout_data_duplicate_share", "Duplicate rows share"),
    "age_out_of_range": (
        "student_dropout_data_age_out_of_range",
        "Rows with age outside allowed range",
    ),
    "quality_ok": ("student_dropout_data_quality_ok", "Data quality check flag"),
}

FAIRNESS_METRICS = {
    "dp_gap": ("student_dropout_fairness_dp_gap", "Demographic parity gap"),
    "eo_gap": ("student_dropout_fairness_eo_gap", "Equal opportunity gap"),
    "fpr_gap": ("student_dropout_fairness_fpr_gap", "FPR gap"),
    "di_ratio": ("student_dropout_fairness_di_ratio", "Disparate impact ratio"),
}

FAIRNESS_CI_METRICS = {
    "dp_gap_ci_low": (
        "student_dropout_fairness_dp_gap_ci_low",
        "Demographic parity gap CI lower bound",
    ),
    "dp_gap_ci_high": (
        "student_dropout_fairness_dp_gap_ci_high",
        "Demographic parity gap CI upper bound",
    ),
    "eo_gap_ci_low": (
        "student_dropout_fairness_eo_gap_ci_low",
        "Equal opportunity gap CI lower bound",
    ),
    "eo_gap_ci_high": (
        "student_dropout_fairness_eo_gap_ci_high",
        "Equal opportunity gap CI upper bound",
    ),
    "fpr_gap_ci_low": (
        "student_dropout_fairness_fpr_gap_ci_low",
        "FPR gap CI lower bound",
    ),
    "fpr_gap_ci_high": (
        "student_dropout_fairness_fpr_gap_ci_high",
        "FPR gap CI upper bound",
    ),
    "di_ratio_ci_low": (
        "student_dropout_fairness_di_ratio_ci_low",
        "Disparate impact ratio CI lower bound",
    ),
    "di_ratio_ci_high": (
        "student_dropout_fairness_di_ratio_ci_high",
        "Disparate impact ratio CI upper bound",
    ),
}

GROUP_METRICS = {
    "selection_rate": ("student_dropout_group_selection_rate", "Selection rate by sex"),
    "tpr": ("student_dropout_group_tpr", "TPR by sex"),
    "fpr": ("student_dropout_group_fpr", "FPR by sex"),
    "precision": ("student_dropout_group_precision", "Precision by sex"),
    "f1": ("student_dropout_group_f1", "F1 by sex"),
    "n": ("student_dropout_group_n", "Rows by sex"),
}


def _set(gauge: Gauge, value, **labels) -> None:
    if value is None:
        return

    number = float(value)
    # Пропускаем NaN/inf, чтобы не ломать экспорт метрик.
    if not math.isfinite(number):
        return

    gauge.labels(**labels).set(number)


def _make_gauges(
    registry: CollectorRegistry,
    specs: dict[str, tuple[str, str]],
    labels: list[str],
) -> dict[str, Gauge]:
    return {
        key: Gauge(name, description, labels, registry=registry)
        for key, (name, description) in specs.items()
    }


def build_registry(scenario: str, payload: dict) -> CollectorRegistry:
    registry = CollectorRegistry()
    model_gauges = _make_gauges(registry, MODEL_METRICS, ["scenario"])
    batch_gauges = _make_gauges(registry, BATCH_METRICS, ["scenario"])
    drift_gauges = _make_gauges(registry, DRIFT_METRICS, ["scenario"])
    quality_gauges = _make_gauges(registry, DATA_QUALITY_METRICS, ["scenario"])
    fairness_gauges = _make_gauges(registry, FAIRNESS_METRICS, ["scenario"])
    fairness_ci_gauges = _make_gauges(registry, FAIRNESS_CI_METRICS, ["scenario"])
    column_drift = Gauge(
        "student_dropout_column_drift",
        "Column drift flag",
        ["scenario", "column"],
        registry=registry,
    )
    group_gauges = _make_gauges(registry, GROUP_METRICS, ["scenario", "sex"])

    for key, gauge in model_gauges.items():
        _set(gauge, payload[key], scenario=scenario)

    for key, gauge in batch_gauges.items():
        _set(gauge, payload[key], scenario=scenario)

    for key, gauge in drift_gauges.items():
        _set(gauge, payload[key], scenario=scenario)

    quality = payload["data_quality"]

    for key, gauge in quality_gauges.items():
        _set(gauge, quality[key], scenario=scenario)

    fairness = payload["fairness"]

    for key, gauge in fairness_gauges.items():
        _set(gauge, fairness[key], scenario=scenario)

    for key, gauge in fairness_ci_gauges.items():
        _set(gauge, fairness.get(key), scenario=scenario)

    for column, value in payload["column_drift"].items():
        _set(column_drift, value, scenario=scenario, column=column)

    for group in fairness["groups"]:
        for key, gauge in group_gauges.items():
            _set(gauge, group[key], scenario=scenario, sex=group["sex"])

    return registry


def publish(scenario: str, payload: dict, config: dict, push: bool = True) -> None:
    registry = build_registry(scenario, payload)

    if not push:
        return

    try:
        push_to_gateway(
            config["monitoring"]["pushgateway_url"],
            job=config["monitoring"]["job_name"],
            registry=registry,
            grouping_key={"scenario": scenario},
        )
    except Exception as error:
        print(f"pushgateway unavailable: {error}", file=sys.stderr)
        raise
