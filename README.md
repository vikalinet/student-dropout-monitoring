# Student Dropout Monitoring

Система мониторинга ML-модели, которая прогнозирует отчисление студента.
Датасет — UCI «Predict Students' Dropout and Academic Success» (4 424 записи,
36 признаков; в модели 35 — `Gender` исключён). Чувствительный признак — `Gender`
(в данных маппится в `sex`), возраст — `Age at enrollment`, целевая переменная —
бинарный `dropout` (`Target == "Dropout"`).

## Что закрывает задание

| Пункт | Реализация |
|---|---|
| 01. Датасет | UCI 697, загрузка в `data/raw/student_dropout.csv` |
| 02. Модель | CatBoostClassifier, бинарная классификация |
| 03. Дрифт | `age + 5 лет`, сдвиг доли целевого класса до 60%, дефляция оценок, комбинированный сценарий |
| 04. Evidently | HTML- и JSON-отчёты в `reports/` |
| 05. Fairness | demographic parity, equal opportunity, FPR gap, disparate impact по полу |
| 06. Prometheus | Pushgateway, метрики F1/дрифта/fairness, правила алертов, Alertmanager |

## Структура

```
student-dropout-monitoring/
├── config/config.yaml
├── src/
│   ├── config.py        загрузка конфига и путей
│   ├── data.py          загрузка, бинаризация таргета, сплит
│   ├── train.py         CatBoost + baseline-метрики
│   ├── drift.py         сценарии дрифта
│   ├── fairness.py      метрики по полу
│   ├── report.py        Evidently
│   ├── metrics.py       Prometheus/Pushgateway
│   └── monitor.py       полный цикл мониторинга
├── scripts/run_all.ps1  обучение + стек + мониторинг одной командой
├── infra/
│   ├── prometheus/      scrape + alert rules
│   ├── alertmanager/
│   └── grafana/         datasource + dashboard
├── tests/
├── pyproject.toml       зависимости, Poetry и Ruff
├── poetry.lock
├── poetry.toml          .venv внутри проекта
├── .pre-commit-config.yaml
└── docker-compose.yml
```

## Быстрый старт

Нужны Python 3.12 и Poetry 2.x: Evidently 0.7.x не импортируется на Python 3.13.
Версия Python зафиксирована в `pyproject.toml` (`requires-python = ">=3.12,<3.13"`).

```powershell
poetry install
```

Poetry создаёт и использует `.venv` внутри проекта (`poetry.toml`), поэтому
отдельно активировать окружение не нужно — команды запускаются через `poetry run`.

Обучение и инфраструктура:

```powershell
poetry run python -m src.train
docker compose up -d
poetry run python -m src.monitor --scenario all
```

Открыть:

- Prometheus: http://localhost:9090
- Alerts: http://localhost:9090/alerts
- Alertmanager: http://localhost:9093
- Grafana: http://localhost:3000 (`admin` / `admin`)
- Pushgateway: http://localhost:9091

Если инфраструктура ещё не поднята, отчёты и JSON-метрики можно собрать без отправки:

```powershell
poetry run python -m src.monitor --scenario all --no-push
```

## Сценарии дрифта

| Сценарий | Что меняется |
|---|---|
| `none` | контрольный батч без изменений |
| `age_shift` | `Age at enrollment += 5` |
| `prior_shift` | доля `dropout` меняется с ~32% до 60% |
| `grade_deflation` | `Curricular units 2nd sem (approved) *= 0` |
| `combined` | возраст + сдвиг доли классов |

Отчёты Evidently: `reports/evidently_<scenario>.html` и `.json`.
Сводные метрики: `reports/metrics_<scenario>.json`.

## Метрики Prometheus

| Метрика | Смысл |
|---|---|
| `student_dropout_model_f1` | F1 на текущем батче |
| `student_dropout_model_precision` | precision |
| `student_dropout_model_recall` | recall |
| `student_dropout_model_accuracy` | accuracy |
| `student_dropout_model_roc_auc` | ROC AUC |
| `student_dropout_rows` | размер батча |
| `student_dropout_positive_rate` | доля `dropout = 1` в батче |
| `student_dropout_drift_share` | доля дрифтнувших колонок |
| `student_dropout_dataset_drift` | флаг дрифта датасета |
| `student_dropout_target_drift` | флаг дрифта таргета |
| `student_dropout_column_drift{column=...}` | флаг по колонке |
| `student_dropout_fairness_dp_gap` | demographic parity gap |
| `student_dropout_fairness_eo_gap` | equal opportunity gap |
| `student_dropout_fairness_fpr_gap` | FPR gap |
| `student_dropout_fairness_di_ratio` | disparate impact ratio |
| `student_dropout_group_selection_rate{sex=...}` | доля положительных решений по полу |
| `student_dropout_group_tpr{sex=...}` | TPR по полу |
| `student_dropout_group_fpr{sex=...}` | FPR по полу |
| `student_dropout_group_precision{sex=...}` | precision по полу |
| `student_dropout_group_f1{sex=...}` | F1 по полу |
| `student_dropout_group_n{sex=...}` | размер группы |

## Алерты

| Алерт | Условие |
|---|---|
| `StudentDropoutModelF1Low` | `student_dropout_model_f1 < 0.65` |
| `StudentDropoutAgeDrift` | дрифт по `Age at enrollment` |
| `StudentDropoutTargetDrift` | дрифт таргета |
| `StudentDropoutFairnessGap` | `student_dropout_fairness_dp_gap > 0.20` |
| `StudentDropoutDatasetDrift` | `student_dropout_dataset_drift == 1` |

Правила — `infra/prometheus/alerts.yml`, маршрутизация — `infra/alertmanager/alertmanager.yml`.

## Fairness

Для каждой группы (`female`, `male`) считаются:

- `selection_rate = P(prediction = 1)`;
- `TPR = P(prediction = 1 | dropout = 1)`;
- `FPR = P(prediction = 1 | dropout = 0)`;
- `precision`, `F1`.

Разрывы:

```
dp_gap = max(selection_rate) - min(selection_rate)
eo_gap = max(TPR) - min(TPR)
fpr_gap = max(FPR) - min(FPR)
di_ratio = min(selection_rate) / max(selection_rate)
```

`Gender` исключён из признаков модели: пол используется только для аудита,
чтобы fairness-метрики не были тривиальными.

## Тесты

```powershell
poetry run pytest -q
```

## Линтеры и форматтеры

```powershell
poetry run ruff check src tests
poetry run ruff format src tests
poetry run pre-commit install
```

Конфигурация Ruff — в `pyproject.toml`, хуки — в `.pre-commit-config.yaml`.

## Результаты

Результат прогона `poetry run python -m src.monitor --scenario all`:

| Сценарий | F1 | Drift share | Target drift | DP gap |
|---|---:|---:|---:|---:|
| none | 0.813 | 0.00 | 0 | 0.187 |
| age_shift | 0.818 | 0.03 | 0 | 0.202 |
| prior_shift | 0.851 | 0.28 | 1 | 0.209 |
| grade_deflation | 0.590 | 0.08 | 0 | 0.125 |
| combined | 0.875 | 0.28 | 1 | 0.210 |

`grade_deflation` роняет F1 ниже порога 0.65 и запускает `StudentDropoutModelF1Low`.
`prior_shift` и `combined` дают `drift_share = 0.28 >= 0.20` и запускают алерты
`StudentDropoutTargetDrift` и `StudentDropoutDatasetDrift`. `age_shift` запускает
`StudentDropoutAgeDrift`. DP gap в `age_shift`, `prior_shift` и `combined`
(0.202–0.210) перешагивает порог 0.20 и запускает `StudentDropoutFairnessGap`.
Базовый DP gap 0.187 — модель уже несправедлива по полу; порог 0.20 выбран так,
чтобы отделить ухудшение от исходного уровня, но в реальном проекте этот разрыв
нужно исследовать отдельно.

## Данные и лицензия

Источник: UCI Machine Learning Repository, датасет № 697
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
([прямая ссылка на ZIP](https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip),
указана в `config/config.yaml` → `dataset.url`).

Realinho, V., Vieira, P., Neto, C., et al. *Predict Students' Dropout and
Academic Success*. UCI Machine Learning Repository, 2021.
DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), лицензия CC BY 4.0.

