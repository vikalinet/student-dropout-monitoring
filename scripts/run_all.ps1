$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

poetry install
poetry run python -m src.train
poetry run python -m src.alert_rules
docker compose up -d
docker compose restart prometheus

$deadline = (Get-Date).AddMinutes(2)
$ready = $false
while ((Get-Date) -lt $deadline) {
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "http://localhost:9091/-/ready" -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $ready) {
    throw "Pushgateway is not ready: http://localhost:9091/-/ready"
}

poetry run python -m src.monitor --scenario all
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
