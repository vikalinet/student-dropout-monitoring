import yaml

from src.alert_rules import OUTPUT_PATH, render_alert_rules
from src.config import ROOT, load_config


def _alert_expressions() -> dict[str, str]:
    alerts = yaml.safe_load(
        (ROOT / "infra" / "prometheus" / "alerts.yml").read_text(encoding="utf-8")
    )

    return {rule["alert"]: rule["expr"] for group in alerts["groups"] for rule in group["rules"]}


def test_alert_thresholds_match_config():
    config = load_config()
    expressions = _alert_expressions()

    f1_expression = expressions["StudentDropoutModelF1Low"]
    brier_expression = expressions["StudentDropoutBrierHigh"]
    dp_expression = expressions["StudentDropoutFairnessGap"]
    di_expression = expressions["StudentDropoutFairnessDIRatio"]
    volume_expression = expressions["StudentDropoutLowVolume"]

    assert f1_expression.startswith("student_dropout_model_f1 < ")
    assert brier_expression.startswith("student_dropout_model_brier_score > ")
    assert dp_expression.startswith("student_dropout_fairness_dp_gap > ")
    assert di_expression.startswith("student_dropout_fairness_di_ratio < ")
    assert expressions["StudentDropoutDataQuality"] == "student_dropout_data_quality_ok == 0"

    assert float(f1_expression.split()[-1]) == config["monitoring"]["f1_warn"]
    assert float(brier_expression.split()[-1]) == config["monitoring"]["brier_warn"]
    assert float(dp_expression.split()[-1]) == config["fairness"]["dp_gap_warn"]
    assert float(di_expression.split()[-1]) == config["fairness"]["di_ratio_warn"]
    assert float(volume_expression.split()[-1]) == config["data_quality"]["min_rows"]


def test_alert_rules_file_is_rendered_from_config():
    assert OUTPUT_PATH.read_text(encoding="utf-8") == render_alert_rules(load_config())
