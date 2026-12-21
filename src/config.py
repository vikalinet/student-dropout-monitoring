from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else ROOT / "config" / "config.yaml"

    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["_root"] = ROOT

    return config


def resolve(config: dict, value: str | Path) -> Path:
    path = Path(value)

    return path if path.is_absolute() else config["_root"] / path
