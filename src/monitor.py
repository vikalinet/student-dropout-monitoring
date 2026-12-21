from __future__ import annotations

import argparse
import json

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import load_config, resolve
from .data import load_dataset, prepare_features, split_data
from .drift import make_current
from .fairness import compute_fairness
from .metrics import publish
from .quality import check_data_quality
from .report import build_report, parse_report


def load_model(config: dict) -> tuple[CatBoostClassifier, list[str], list[str]]:
    models_dir = resolve(config, config["monitoring"]["models_dir"])
    model = CatBoostClassifier()
    model.load_model(str(models_dir / "catboost.cbm"))

    features = json.loads((models_dir / "features.json").read_text(encoding="utf-8"))
    categorical = json.loads((models_dir / "categorical.json").read_text(encoding="utf-8"))

    return model, features, categorical


def run_scenario(
    model: CatBoostClassifier,
    reference_frame,
    test_frame,
    features: list[str],
    categorical: list[str],
    scenario: str,
    config: dict,
    push: bool = True,
) -> dict:
    threshold = float(config["model"]["decision_threshold"])
    # Reference — валидационная выборка, current — сдвинутый тест.
    reference = reference_frame.copy()
    current = make_current(test_frame, scenario, config)
    data_quality = check_data_quality(reference, current, config)

    reference_probability = model.predict_proba(prepare_features(reference, features, categorical))[
        :, 1
    ]
    current_probability = model.predict_proba(prepare_features(current, features, categorical))[
        :, 1
    ]

    reference["probability"] = reference_probability
    reference["prediction"] = (reference_probability >= threshold).astype(int)
    current["probability"] = current_probability
    current["prediction"] = (current_probability >= threshold).astype(int)

    result = build_report(reference, current)
    report_dir = resolve(config, config["monitoring"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    result.save_html(str(report_dir / f"evidently_{scenario}.html"))

    (report_dir / f"evidently_{scenario}.json").write_text(
        json.dumps(result.dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    drift = parse_report(result)

    fairness = compute_fairness(
        current["dropout"],
        current["prediction"],
        current["sex"],
        bootstrap_samples=int(config["fairness"].get("bootstrap_samples", 0)),
        confidence=float(config["fairness"].get("bootstrap_confidence", 0.95)),
        seed=int(config["fairness"].get("bootstrap_seed", 42)),
    )

    payload = {
        "scenario": scenario,
        "n": int(len(current)),
        "positive_rate": float(current["dropout"].mean()),
        "accuracy": float(accuracy_score(current["dropout"], current["prediction"])),
        "precision": float(
            precision_score(current["dropout"], current["prediction"], zero_division=0)
        ),
        "recall": float(recall_score(current["dropout"], current["prediction"], zero_division=0)),
        "f1": float(f1_score(current["dropout"], current["prediction"], zero_division=0)),
        "roc_auc": float(roc_auc_score(current["dropout"], current["probability"]))
        if current["dropout"].nunique() > 1
        else float("nan"),
        "brier_score": float(brier_score_loss(current["dropout"], current["probability"])),
        "drift_share": float(drift["drift_share"]),
        "dataset_drift": int(
            drift["drift_share"] >= float(config["monitoring"]["drift_share_threshold"])
        ),
        "target_drift": int(drift["target_drift"]),
        "column_drift": drift["column_drift"],
        "data_quality": data_quality,
        "fairness": fairness,
        "threshold": threshold,
    }

    (report_dir / f"metrics_{scenario}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # Публикуем метрики в Prometheus через Pushgateway.
    publish(scenario, payload, config, push=push)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--scenario", default="all")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    model, features, categorical = load_model(config)
    frame = load_dataset(config)
    _, validation_frame, test_frame = split_data(frame, config)
    scenarios = config["drift"]["scenarios"] if args.scenario == "all" else [args.scenario]

    results = []

    for scenario in scenarios:
        results.append(
            run_scenario(
                model,
                validation_frame,
                test_frame,
                features,
                categorical,
                scenario,
                config,
                push=not args.no_push,
            )
        )

    print(
        f"{'scenario':12} {'f1':>6} {'brier':>6} {'drift':>6} {'target':>6} "
        f"{'dp_gap':>7} {'age':>4} {'quality':>7}"
    )

    for result in results:
        age_drift = result["column_drift"].get(config["dataset"]["age_column"], 0)

        print(
            f"{result['scenario']:12} "
            f"{result['f1']:6.3f} "
            f"{result['brier_score']:6.3f} "
            f"{result['drift_share']:6.2f} "
            f"{result['target_drift']:6d} "
            f"{result['fairness']['dp_gap']:7.3f} "
            f"{age_drift:4d} "
            f"{result['data_quality']['quality_ok']:7d}"
        )


if __name__ == "__main__":
    main()
