from __future__ import annotations

import warnings

from evidently import Report
from evidently.core.datasets import (
    BinaryClassification,
    DataDefinition,
    PandasDataset,
)
from evidently.presets import ClassificationPreset, DataDriftPreset

DRIFTED_COLUMNS_METRIC = "DriftedColumnsCount"
VALUE_DRIFT_PREFIX = "ValueDrift(column="
DEFAULT_DRIFT_THRESHOLD = 0.05


def _prepare(frame):
    # Evidently ожидает target; сырой таргет, Gender и sex в отчёт не попадают.
    data = frame.copy()
    data = data.drop(columns=[c for c in ("Target", "Gender", "sex") if c in data.columns])

    if "dropout" in data.columns:
        data = data.rename(columns={"dropout": "target"})

    return data


def _definition() -> DataDefinition:
    return DataDefinition(
        classification=[
            BinaryClassification(
                target="target",
                prediction_labels="prediction",
                prediction_probas="probability",
                pos_label=1,
            )
        ]
    )


def build_report(reference, current):
    # Для ClassificationPreset нужен DataDefinition с бинарной классификацией.
    reference_data = PandasDataset(_prepare(reference), data_definition=_definition())
    current_data = PandasDataset(_prepare(current), data_definition=_definition())

    try:
        return Report(metrics=[DataDriftPreset(), ClassificationPreset()]).run(
            current_data=current_data,
            reference_data=reference_data,
        )
    except Exception as error:
        warnings.warn(
            f"ClassificationPreset failed, falling back to DataDriftPreset: {error}",
            RuntimeWarning,
            stacklevel=2,
        )

        return Report(metrics=[DataDriftPreset()]).run(
            current_data=current_data,
            reference_data=reference_data,
        )


def parse_report(result, target_column: str = "target") -> dict:
    data = result.dict()
    drift_share = 0.0
    column_drift: dict[str, int] = {}
    target_drift = 0

    for item in data.get("metrics", []):
        metric_name = item.get("metric_name", "")
        value = item.get("value")

        # Evidently 0.7 хранит имя метрики в metric_name, а не в metric_id.
        if metric_name.startswith(DRIFTED_COLUMNS_METRIC) and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))

        if metric_name.startswith(VALUE_DRIFT_PREFIX):
            config = item.get("config", {})
            column = config.get("column")

            if not column:
                column = metric_name.split("column=", 1)[1].split(",", 1)[0]

            if isinstance(value, (int, float)):
                method = str(config.get("method", ""))
                threshold = float(config.get("threshold", DEFAULT_DRIFT_THRESHOLD))

                # Для p-value дрифт при значении ниже порога, для расстояний — выше.
                if "p_value" in method or "p-value" in method:
                    drifted = int(float(value) < threshold)
                else:
                    drifted = int(float(value) >= threshold)

                column_drift[column] = drifted

                if column == target_column:
                    target_drift = drifted

    return {
        "drift_share": drift_share,
        "column_drift": column_drift,
        "target_drift": target_drift,
    }
