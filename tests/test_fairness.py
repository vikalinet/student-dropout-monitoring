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
