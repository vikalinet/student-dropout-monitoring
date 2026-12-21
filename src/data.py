from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config, resolve


def download_dataset(config: dict | None = None) -> Path:
    config = config or load_config()
    path = resolve(config, config["dataset"]["raw_path"])

    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        config["dataset"]["url"],
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urllib.request.urlopen(request) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        data = archive.read("data.csv")

    path.write_bytes(data)

    return path


def load_dataset(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    path = download_dataset(config)
    frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    frame.columns = [column.strip() for column in frame.columns]

    target_column = config["dataset"]["target_column"]
    positive_label = config["dataset"]["positive_label"]
    # Бинаризация таргета: 1 — отчисление.
    frame["dropout"] = (frame[target_column] == positive_label).astype(int)

    sensitive_column = config["dataset"]["sensitive_column"]
    labels = {int(key): value for key, value in config["dataset"]["sensitive_labels"].items()}
    # Пол в числовом виде только для fairness-аудита.
    frame["sex"] = frame[sensitive_column].map(labels)

    if frame["sex"].isna().any():
        raise ValueError("Unmapped sensitive attribute values")

    return frame


def feature_columns(config: dict, frame: pd.DataFrame) -> list[str]:
    excluded = set(config["dataset"].get("exclude_from_features", []))
    excluded.update({config["dataset"]["target_column"], "dropout", "sex"})

    return [column for column in frame.columns if column not in excluded]


def prepare_features(
    frame: pd.DataFrame,
    features: list[str],
    categorical: list[str],
) -> pd.DataFrame:
    features_frame = frame[features].copy()

    for column in categorical:
        if column in features_frame.columns:
            features_frame[column] = features_frame[column].astype(str)

    return features_frame


def split_data(
    frame: pd.DataFrame,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = config or load_config()
    test_size = float(config["dataset"]["test_size"])
    validation_size = float(config["dataset"]["validation_size"])
    holdout_size = test_size + validation_size

    if not 0 < holdout_size < 1:
        raise ValueError("test_size + validation_size must be between 0 and 1")

    train_frame, holdout_frame = train_test_split(
        frame,
        test_size=holdout_size,
        stratify=frame["dropout"],
        random_state=config["dataset"]["random_state"],
    )
    test_fraction = test_size / holdout_size
    validation_frame, test_frame = train_test_split(
        holdout_frame,
        test_size=test_fraction,
        stratify=holdout_frame["dropout"],
        random_state=config["dataset"]["random_state"],
    )

    return (
        train_frame.reset_index(drop=True),
        validation_frame.reset_index(drop=True),
        test_frame.reset_index(drop=True),
    )


if __name__ == "__main__":
    print(download_dataset())
