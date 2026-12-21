# Артефакты запуска

Каталог собран из локального прогона `docker compose up -d` +
`poetry run python -m src.monitor --scenario all`.

## Скриншоты

- `screenshots/grafana_dashboard.png` — дашборд Grafana: F1, drift share,
  DP gap, selection rate, Brier score, доля дубликатов, таблица колонок с
  дрифтом, размер батча и positive rate по сценариям; 95% CI fairness — в
  `sample_report/metrics_*.json` и метриках Prometheus.
- `screenshots/prometheus_alerts.png` — девять правил алертов и их состояние
  после прогона.
- `screenshots/alertmanager_alerts.png` — сгруппированные алерты у receiver
  `webhook`.
- `screenshots/evidently_report.png` — начало HTML-отчёта Evidently для
  `prior_shift` (dataset drift 50%, 19 из 38 колонок).
- `screenshots/evidently_age_shift.png` — отчёт Evidently для `age_shift`:
  5 из 38 колонок с дрифтом, в том числе `Age at enrollment`.

## Примеры отчётов и метрик

- `sample_report/evidently_prior_shift.html` — полный HTML-отчёт Evidently;
- `sample_report/evidently_prior_shift.json` — тот же отчёт в JSON;
- `sample_report/baseline_metrics.json` — метрики обученной модели на test,
  включая Brier score;
- `sample_report/metrics_<scenario>.json` — метрики модели, дрифта, качества
  данных, fairness и бутстрэп-интервалы по всем пяти сценариям;
- `alert_sink_delivery.log` — пример реально доставленных Alertmanager
  webhook-сообщений в `alert-sink`.

## Как воспроизвести

```powershell
poetry install
poetry run python -m src.train
poetry run python -m src.alert_rules
docker compose up -d
poetry run python -m src.monitor --scenario all
```

Смотреть доставку алертов:

```powershell
docker compose logs -f alert-sink
```
