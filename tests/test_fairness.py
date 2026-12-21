from src.fairness import compute_fairness


def test_fairness_gaps():
    y_true = [1, 1, 0, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 1, 0, 1, 1, 0, 0]
    groups = ["female"] * 4 + ["male"] * 4

    result = compute_fairness(y_true, y_pred, groups)

    assert result["dp_gap"] == 0.0
    assert result["eo_gap"] == 0.5
    assert result["fpr_gap"] == 0.5
    assert result["di_ratio"] == 1.0


def test_group_table():
    y_true = [1, 0, 1, 0]
    y_pred = [1, 0, 0, 1]
    groups = ["female", "female", "male", "male"]

    result = compute_fairness(y_true, y_pred, groups)

    by_group = {row["sex"]: row for row in result["groups"]}
    assert by_group["female"]["n"] == 2
    assert by_group["female"]["tpr"] == 1.0
    assert by_group["male"]["tpr"] == 0.0


def test_bootstrap_intervals_are_reproducible():
    y_true = [1, 1, 0, 0, 1, 0, 1, 0] * 4
    y_pred = [1, 0, 1, 0, 0, 0, 1, 1] * 4
    groups = ["female"] * 16 + ["male"] * 16

    first = compute_fairness(y_true, y_pred, groups, bootstrap_samples=60, seed=7)
    second = compute_fairness(y_true, y_pred, groups, bootstrap_samples=60, seed=7)

    for key in (
        "dp_gap_ci_low",
        "dp_gap_ci_high",
        "eo_gap_ci_low",
        "eo_gap_ci_high",
        "fpr_gap_ci_low",
        "fpr_gap_ci_high",
        "di_ratio_ci_low",
        "di_ratio_ci_high",
    ):
        assert key in first
        assert first[key] is not None
        assert first[key] == second[key]

    assert first["dp_gap_ci_low"] <= first["dp_gap_ci_high"]
    assert first["di_ratio_ci_low"] <= first["di_ratio_ci_high"]
