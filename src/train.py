from __future__ import annotations

import json

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import load_config, resolve
from .data import feature_columns, load_dataset, prepare_features, split_data


def train(config: dict | None = None) -> dict:
    config = config or load_config()
    frame = load_dataset(config)
    train_frame, validation_frame, test_frame = split_data(frame, config)
    features = feature_columns(config, frame)
    categorical = [
        column for column in config["dataset"]["categorical_columns"] if column in features
    ]

    train_features = prepare_features(train_frame, features, categorical)
    validation_features = prepare_features(validation_frame, features, categorical)
    test_features = prepare_features(test_frame, features, categorical)
    train_target = train_frame["dropout"]
    validation_target = validation_frame["dropout"]
    test_target = test_frame["dropout"]

    params = dict(config["model"])
    threshold = float(params.pop("decision_threshold"))
    params["cat_features"] = categorical
    model = CatBoostClassifier(**params)
    model.fit(
        train_features,
        train_target,
        eval_set=(validation_features, validation_target),
        use_best_model=True,
    )

    probability = model.predict_proba(test_features)[:, 1]
    # Порог из конфига фиксирует решение модели на тесте.
    prediction = (probability >= threshold).astype(int)

    metrics = {
        "n_train": int(len(train_frame)),
        "n_validation": int(len(validation_frame)),
        "n_test": int(len(test_frame)),
        "positive_rate_train": float(train_target.mean()),
        "positive_rate_validation": float(validation_target.mean()),
        "positive_rate_test": float(test_target.mean()),
        "threshold": threshold,
        "accuracy": float(accuracy_score(test_target, prediction)),
        "precision": float(precision_score(test_target, prediction, zero_division=0)),
        "recall": float(recall_score(test_target, prediction, zero_division=0)),
        "f1": float(f1_score(test_target, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_target, probability)),
        "brier_score": float(brier_score_loss(test_target, probability)),
        "confusion_matrix": confusion_matrix(test_target, prediction).tolist(),
    }

    # Сохраняем модель и список признаков для мониторинга.
    models_dir = resolve(config, config["monitoring"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(models_dir / "catboost.cbm"))

    (models_dir / "features.json").write_text(
        json.dumps(features, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (models_dir / "categorical.json").write_text(
        json.dumps(categorical, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (models_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    return metrics


if __name__ == "__main__":
    train()
