from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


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


def compute_fairness(y_true, y_pred, groups) -> dict:
    table = group_metrics(y_true, y_pred, groups)

    # Разрывы считаются как максимум минус минимум по группам.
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

    return {
        "groups": table.to_dict(orient="records"),
        "dp_gap": demographic_parity_gap,
        "eo_gap": equal_opportunity_gap,
        "fpr_gap": false_positive_rate_gap,
        "di_ratio": disparate_impact_ratio,
    }
