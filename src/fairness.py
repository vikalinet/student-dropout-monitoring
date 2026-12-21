from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def _gap(values) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.max() - array.min()) if len(array) > 1 else 0.0


def group_metrics(
    y_true,
    y_pred,
    groups,
) -> pd.DataFrame:
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    group_array = np.asarray(groups)

    rows = []
    # Метрики считаются отдельно по каждой группе.
    for group in sorted(pd.Series(group_array).dropna().unique()):
        mask = group_array == group
        true_values = y_true_array[mask]
        predicted_values = y_pred_array[mask]

        true_positive = int(((true_values == 1) & (predicted_values == 1)).sum())
        false_negative = int(((true_values == 1) & (predicted_values == 0)).sum())
        false_positive = int(((true_values == 0) & (predicted_values == 1)).sum())
        true_negative = int(((true_values == 0) & (predicted_values == 0)).sum())

        rows.append(
            {
                "sex": group,
                "n": int(mask.sum()),
                "positives": int((true_values == 1).sum()),
                "selection_rate": float(predicted_values.mean())
                if len(predicted_values)
                else float("nan"),
                "tpr": _safe_div(true_positive, true_positive + false_negative),
                "fpr": _safe_div(false_positive, false_positive + true_negative),
                "precision": _safe_div(true_positive, true_positive + false_positive),
                "f1": float(f1_score(true_values, predicted_values, zero_division=0)),
            }
        )

    return pd.DataFrame(rows)


def _bootstrap_intervals(
    y_true,
    y_pred,
    groups,
    group_names: list,
    samples: int,
    confidence: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    group_array = np.asarray(groups)
    indices = [np.flatnonzero(group_array == group) for group in group_names]
    indices = [index for index in indices if len(index)]
    collected = {key: [] for key in ("dp_gap", "eo_gap", "fpr_gap", "di_ratio")}

    for _ in range(samples):
        selection_rates = []
        tprs = []
        fprs = []

        for index in indices:
            sample = rng.choice(index, size=len(index), replace=True)
            true_values = y_true_array[sample]
            predicted_values = y_pred_array[sample]
            positives = true_values == 1
            negatives = true_values == 0

            selection_rates.append(float(predicted_values.mean()))
            tprs.append(
                _safe_div(
                    int((positives & (predicted_values == 1)).sum()),
                    int(positives.sum()),
                )
            )
            fprs.append(
                _safe_div(
                    int((negatives & (predicted_values == 1)).sum()),
                    int(negatives.sum()),
                )
            )

        collected["dp_gap"].append(_gap(selection_rates))
        collected["eo_gap"].append(_gap(tprs))
        collected["fpr_gap"].append(_gap(fprs))

        finite_rates = np.asarray(selection_rates, dtype=float)
        finite_rates = finite_rates[np.isfinite(finite_rates)]
        if len(finite_rates) > 1 and finite_rates.max() > 0:
            collected["di_ratio"].append(float(finite_rates.min() / finite_rates.max()))
        else:
            collected["di_ratio"].append(np.nan)

    alpha = (1.0 - confidence) / 2.0
    result = {}

    for key, values in collected.items():
        array = np.asarray(values, dtype=float)
        array = array[np.isfinite(array)]

        if len(array) == 0:
            result[f"{key}_ci_low"] = None
            result[f"{key}_ci_high"] = None
            continue

        low, high = np.quantile(array, [alpha, 1.0 - alpha])
        result[f"{key}_ci_low"] = float(low)
        result[f"{key}_ci_high"] = float(high)

    return result


def compute_fairness(
    y_true,
    y_pred,
    groups,
    bootstrap_samples: int = 0,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    table = group_metrics(y_true, y_pred, groups)

    # Разрывы считаются между группами по доступным значениям метрик.
    rates = table["selection_rate"].dropna()
    true_positive_rates = table["tpr"].dropna()
    false_positive_rates = table["fpr"].dropna()

    demographic_parity_gap = float(rates.max() - rates.min()) if len(rates) > 1 else 0.0
    equal_opportunity_gap = (
        float(true_positive_rates.max() - true_positive_rates.min())
        if len(true_positive_rates) > 1
        else 0.0
    )
    false_positive_rate_gap = (
        float(false_positive_rates.max() - false_positive_rates.min())
        if len(false_positive_rates) > 1
        else 0.0
    )
    disparate_impact_ratio = (
        float(rates.min() / rates.max()) if len(rates) > 1 and rates.max() > 0 else float("nan")
    )

    result = {
        "groups": table.to_dict(orient="records"),
        "dp_gap": demographic_parity_gap,
        "eo_gap": equal_opportunity_gap,
        "fpr_gap": false_positive_rate_gap,
        "di_ratio": disparate_impact_ratio,
    }

    if bootstrap_samples > 0:
        result.update(
            _bootstrap_intervals(
                y_true,
                y_pred,
                groups,
                table["sex"].tolist(),
                bootstrap_samples,
                confidence,
                seed,
            )
        )

    return result
