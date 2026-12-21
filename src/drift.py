from __future__ import annotations

import pandas as pd


def _resample_prior(
    frame: pd.DataFrame,
    target_column: str,
    positive_rate: float,
    seed: int,
) -> pd.DataFrame:
    # Семплируем классы с возвратом под заданную долю позитивов.
    positives = frame[frame[target_column] == 1]
    negatives = frame[frame[target_column] == 0]
    total = len(frame)
    positive_count = int(round(total * positive_rate))
    negative_count = total - positive_count

    positive_sample = positives.sample(
        n=positive_count,
        replace=positive_count > len(positives),
        random_state=seed,
    )
    negative_sample = negatives.sample(
        n=negative_count,
        replace=negative_count > len(negatives),
        random_state=seed,
    )

    result = pd.concat([positive_sample, negative_sample])
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return result


def make_current(
    frame: pd.DataFrame,
    scenario: str,
    config: dict,
    seed: int = 42,
) -> pd.DataFrame:
    age_column = config["dataset"]["age_column"]
    target_column = "dropout"
    current = frame.copy()

    # Сценарии могут комбинироваться: возраст, оценки, доля классов.
    if scenario in {"age_shift", "combined"}:
        current[age_column] = current[age_column] + config["drift"]["age_shift_years"]

    if scenario == "grade_deflation":
        column = config["drift"]["grade_deflation_column"]
        current[column] = current[column] * float(config["drift"]["grade_deflation_factor"])

    if scenario in {"prior_shift", "combined"}:
        current = _resample_prior(
            current,
            target_column,
            float(config["drift"]["target_positive_rate"]),
            seed,
        )

    return current.reset_index(drop=True)
