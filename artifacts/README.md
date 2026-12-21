# Артефакты запуска

Каталог собран из локального прогона `docker compose up -d` +
`poetry run python -m src.monitor --scenario all`.

## Скриншоты

- `screenshots/grafana_dashboard.png` — дашборд Grafana: F1, drift share,
  DP gap и selection rate по сценариям; пороги 0.65 и 0.20 подсвечены.
- `screenshots/prometheus_alerts.png` — шесть правил алертов и их состояние
  после прогона.
- `screenshots/alertmanager_alerts.png` — сгруппированные алерты у receiver
  `webhook`.
- `screenshots/evidently_report.png` — начало HTML-отчёта Evidently для
  `prior_shift` (dataset drift 50%, 19 из 38 колонок).

## Примеры отчётов и метрик

- `sample_report/evidently_prior_shift.html` — полный HTML-отчёт Evidently;
- `sample_report/evidently_prior_shift.json` — тот же отчёт в JSON;
- `sample_report/baseline_metrics.json` — метрики обученной модели на test;
- `sample_report/metrics_<scenario>.json` — метрики модели, дрифта и fairness
  по всем пяти сценариям;
- `alert_sink_delivery.log` — пример реально доставленных Alertmanager
  webhook-сообщений в `alert-sink`.

## Как воспроизвести

```powershell
poetry install
poetry run python -m src.train
docker compose up -d
poetry run python -m src.monitor --scenario all
```

Смотреть доставку алертов:

```powershell
docker compose logs -f alert-sink
```
