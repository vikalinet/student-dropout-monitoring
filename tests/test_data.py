import pandas as pd

from src.data import feature_columns, prepare_features, split_data

CONFIG = {
    "dataset": {
        "target_column": "Target",
        "exclude_from_features": ["Gender"],
        "test_size": 0.3,
        "validation_size": 0.15,
        "random_state": 42,
    }
}


def test_feature_columns_excludes_target_and_sensitive_columns():
    frame = pd.DataFrame(
        {
            "Target": ["Dropout"],
            "dropout": [1],
            "sex": ["female"],
            "Gender": [0],
            "Age at enrollment": [20],
        }
    )

    features = feature_columns(CONFIG, frame)

    assert features == ["Age at enrollment"]


def test_prepare_features_casts_categorical_columns_to_str():
    frame = pd.DataFrame({"Age at enrollment": [20, 30], "Course": [1, 2]})

    prepared = prepare_features(frame, ["Age at enrollment", "Course"], ["Course"])

    assert prepared["Course"].tolist() == ["1", "2"]


def test_split_data_returns_train_validation_test():
    frame = pd.DataFrame(
        {
            "dropout": [0, 1] * 100,
            "value": range(200),
        }
    )

    train_frame, validation_frame, test_frame = split_data(frame, CONFIG)

    assert len(train_frame) == 110
    assert len(validation_frame) in {29, 30}
    assert len(test_frame) in {60, 61}
    assert set(train_frame["dropout"]) == {0, 1}
    assert set(validation_frame["dropout"]) == {0, 1}
    assert set(test_frame["dropout"]) == {0, 1}
