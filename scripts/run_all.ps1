$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

poetry install
poetry run python -m src.train
docker compose up -d
poetry run python -m src.monitor --scenario all
