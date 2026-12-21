from __future__ import annotations

from pathlib import Path

from .config import ROOT, load_config

TEMPLATE_PATH = ROOT / "infra" / "prometheus" / "alerts.template.yml"
OUTPUT_PATH = ROOT / "infra" / "prometheus" / "alerts.yml"


def _format_float(value: float) -> str:
    return f"{float(value):.2f}"


def render_alert_rules(config: dict) -> str:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")

    return (
        template.replace("@@F1_WARN@@", _format_float(config["monitoring"]["f1_warn"]))
        .replace("@@BRIER_WARN@@", _format_float(config["monitoring"]["brier_warn"]))
        .replace("@@DP_GAP_WARN@@", _format_float(config["fairness"]["dp_gap_warn"]))
        .replace("@@DI_RATIO_WARN@@", _format_float(config["fairness"]["di_ratio_warn"]))
        .replace("@@MIN_ROWS@@", str(int(config["data_quality"]["min_rows"])))
    )


def write_alert_rules(config: dict | None = None, path: Path = OUTPUT_PATH) -> None:
    config = config or load_config()
    path.write_text(render_alert_rules(config), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_alert_rules()
