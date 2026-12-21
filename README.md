# Student Dropout Monitoring

Система мониторинга ML-модели, которая прогнозирует отчисление студента.
Датасет — UCI «Predict Students' Dropout and Academic Success» (4 424 записи,
36 признаков; в модели 35 — `Gender` исключён). Чувствительный признак — `Gender`
(в данных маппится в `sex`), возраст — `Age at enrollment`.

Таргет: в исходном CSV колонка `Target` содержит три значения — `Dropout`,
`Enrolled`, `Graduate`. Бинарный таргет `dropout = 1` только для `Target == "Dropout"`;
`Enrolled` и `Graduate` объединены в `dropout = 0` («не отчислен»). Модель и метрики
оценивают именно факт отчисления, а не различие между `Enrolled` и `Graduate`.

## Что закрывает задание

| Пункт | Реализация |
|---|---|
| 01. Датасет | UCI 697, загрузка в `data/raw/student_dropout.csv` |
| 02. Модель | CatBoostClassifier, бинарная классификация; train/validation/test 55/15/30 |
| 03. Дрифт | `age + 5 лет`, сдвиг доли целевого класса до 60%, обнуление оценок, комбинированный сценарий |
| 04. Evidently | HTML- и JSON-отчёты в `reports/`; reference — validation, current — сдвинутый test |
| 05. Fairness | demographic parity, equal opportunity, FPR gap, disparate impact по полу |
| 06. Prometheus | Pushgateway, метрики F1/дрифта/fairness, 6 правил алертов, Alertmanager → webhook |

## Структура

```
student-dropout-monitoring/
├── config/config.yaml
├── src/
│   ├── config.py        загрузка конфига и путей
│   ├── data.py          загрузка, бинаризация таргета, train/validation/test
│   ├── train.py         CatBoost, early stopping на validation, метрики на test
│   ├── drift.py         сценарии дрифта
│   ├── fairness.py      метрики по полу
│   ├── report.py        Evidently, разбор отчёта
│   ├── metrics.py       Prometheus/Pushgateway
│   └── monitor.py       полный цикл мониторинга
├── scripts/run_all.ps1  обучение + стек + ожидание Pushgateway + мониторинг
├── infra/
│   ├── prometheus/      scrape + alert rules
│   ├── alertmanager/    маршрутизация алертов
│   ├── alert-sink/      локальный webhook-приёмник
│   └── grafana/         datasource + dashboard
├── artifacts/           скриншоты, примеры отчётов и метрик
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

Одной командой то же самое делает `scripts/run_all.ps1`: он обучает модель,
поднимает стек, ждёт готовности Pushgateway (`http://localhost:9091/-/ready`,
до 2 минут) и запускает мониторинг. Ошибка push или недоступность Pushgateway
приводит к ненулевому коду возврата.

Открыть:

- Prometheus: http://localhost:9090
- Alerts: http://localhost:9090/alerts
- Alertmanager: http://localhost:9093
- Grafana: http://localhost:3000 (`admin` / `admin`)
- Pushgateway: http://localhost:9091
- Webhook-приёмник алертов: http://localhost:8080

Логин `admin` / `admin` задан в `docker-compose.yml` только для локального
демо-стенда; в реальном окружении пароль и TLS должны быть настроены отдельно.

Если инфраструктура ещё не поднята, отчёты и JSON-метрики можно собрать без отправки:

```powershell
poetry run python -m src.monitor --scenario all --no-push
```

## Сплит train/validation/test и модель

В `config/config.yaml` заданы `test_size: 0.3` и `validation_size: 0.15`.
`split_data` сначала отделяет holdout (`0.3 + 0.15 = 0.45`), затем делит его
на validation и test пропорционально `test_size / holdout_size`. Итог для 4 424 строк:

- train — 2 433 строки (55%);
- validation — 663 строки (15%);
- test — 1 328 строк (30%).

Почему так:

- early stopping (`eval_set` и `use_best_model=True`) идёт по validation;
- test не участвует в обучении и выборе лучшей итерации, на нём считаются только
  финальные метрики (`models/baseline_metrics.json`);
- reference для Evidently — validation, current — test после сценария дрифта;
- порог классификации вынесен в `model.decision_threshold: 0.5` и вынимается из
  параметров перед созданием `CatBoostClassifier`.

Доли 55/15/30 выбраны осознанно: при 70/15/15 тест содержит 664 строки, и базовый
DP gap на `none` равен `0.217` — выше порога fairness-алерта `0.20`, то есть алерт
срабатывал бы на контрольном сценарии. При 55/15/30 тест из 1 328 строк даёт
базовый DP gap `0.179`, а validation из 663 строк достаточно для early stopping.

## Сценарии дрифта

| Сценарий | Что меняется |
|---|---|
| `none` | контрольный батч без изменений |
| `age_shift` | `Age at enrollment += 5` |
| `prior_shift` | доля `dropout = 1` меняется с ~32% до 60% ресемплингом |
| `grades_missing` | `Curricular units 2nd sem (approved) = 0` |
| `combined` | `age_shift` + `prior_shift` |

`grade_deflation` переименован в `grades_missing`: сценарий не «дефлирует» оценки
коэффициентом, а обнуляет их.

Как работает `prior_shift`: `_resample_prior` приводит долю положительного класса
к `drift.target_positive_rate: 0.6` при сохранении общего числа строк. На тесте из
1 328 строк было 427 положительных и 901 отрицательная; после сценария — 797 и 531.
Положительные семплируются с возвратом (`replace=True`), поэтому дублируются,
отрицательные — без возврата. В `prior_shift` из 1 328 строк остаётся 886 уникальных,
то есть 442 строки — дубликаты.

**Рост F1 в `prior_shift` (0.799 → 0.847) — артефакт сценария, а не улучшение модели.**
Доля позитивов растёт с 32% до 60%, positives дублируются, а порог классификации
остаётся `0.5`. Precision увеличивается с 0.840 до 0.950 при почти том же recall
(~0.76), поэтому F1 растёт. В реальном мониторинге такой prior shift требует
перекалибровки порога или переобучения, а дубликаты строк завышают уверенность
в оценке.

Reference для Evidently — validation, current — тест после применения сценария.
Из Evidently-отчёта исключаются `Target`, `Gender` и `sex`, а `dropout` переименовывается
в `target`: пол не должен влиять на `drift_share`, но остаётся для fairness-аудита.
Если `ClassificationPreset` не отрабатывает, `src/report.py` выводит `RuntimeWarning`
с причиной и откатывается на `DataDriftPreset`.

Отдельной ручной поправки `target_drift` больше нет: флаг приходит из Evidently
(`ValueDrift(column=target)`), поэтому `prior_shift` и `combined` дают `target_drift = 1`
честным путём.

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
| `student_dropout_drift_share` | доля колонок с дрифтом |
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

При ошибке `push_to_gateway` сообщение пишется в `stderr`, исключение пробрасывается,
а процесс завершается с ненулевым кодом.

## Алерты и доставка

| Алерт | Условие | Источник порога |
|---|---|---|
| `StudentDropoutModelF1Low` | `student_dropout_model_f1 < 0.65` | `monitoring.f1_warn` |
| `StudentDropoutAgeDrift` | `student_dropout_column_drift{column="Age at enrollment"} == 1` | Evidently |
| `StudentDropoutTargetDrift` | `student_dropout_target_drift == 1` | Evidently |
| `StudentDropoutFairnessGap` | `student_dropout_fairness_dp_gap > 0.20` | `fairness.dp_gap_warn` |
| `StudentDropoutFairnessDIRatio` | `student_dropout_fairness_di_ratio < 0.80` | `fairness.di_ratio_warn` |
| `StudentDropoutDatasetDrift` | `student_dropout_dataset_drift == 1` | `monitoring.drift_share_threshold` |

Правила — `infra/prometheus/alerts.yml`. `tests/test_alerts.py` сверяет выражения
с порогами из `config.yaml`, чтобы значения не расходились.

Alertmanager (`infra/alertmanager/alertmanager.yml`) отправляет уведомления receiver'у
`webhook` на `http://alert-sink:8080/alerts`. `alert-sink` — простой HTTP-сервер на
стандартной библиотеке Python (`infra/alert-sink/server.py`), который печатает тело
алерта в лог контейнера и отвечает `200`. Доставку можно смотреть так:

```powershell
docker compose logs -f alert-sink
```

Проверка доставки реальная: в логах `alert-sink` видны `POST /alerts` с группами
`StudentDropoutAgeDrift`, `StudentDropoutDatasetDrift`, `StudentDropoutModelF1Low`,
`StudentDropoutFairnessDIRatio` и другими; пример — `artifacts/alert_sink_delivery.log`.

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

Пороги fairness-алертов — `fairness.dp_gap_warn: 0.20` и `fairness.di_ratio_warn: 0.80`
в `config.yaml` (правило «четырёх пятых» EEOC). Модель уже несправедлива по полу
на контрольном сценарии: `dp_gap = 0.179`, `di_ratio = 0.561`. После сплита
55/15/30 DP gap по всем сценариям лежит в диапазоне `0.153–0.185`, поэтому
`StudentDropoutFairnessGap` не срабатывает; DI ratio лежит в `0.555–0.780`, то есть
`StudentDropoutFairnessDIRatio` активен даже на `none`. Это честный сигнал о
базовом смещении модели, который нужно исследовать отдельно (порог 0.80 не стоит
подгонять под демо).

## Grafana

Дашборд `infra/grafana/dashboards/student_dropout.json` показывает 4 столбчатые
панели по сценариям (сценарии подписаны на оси, данные — instant-запросы):

- **F1 score by scenario** — линия порога `0.65`, значения ниже красные;
- **Drift share by scenario** — линия порога `0.20`, значения выше красные;
- **Demographic parity gap by scenario** — линия порога `0.20`, значения выше красные;
- **Selection rate by sex and scenario** — столбцы `female / <scenario>` и
  `male / <scenario>`.

## Тесты

```powershell
poetry run pytest -q
```

Покрыты:

- `tests/test_data.py` — признаки, категориальные признаки, сплит train/validation/test;
- `tests/test_drift.py` — все сценарии дрифта, включая `prior_shift` с реальной
  долей `0.6` из конфига и `grades_missing`;
- `tests/test_fairness.py` — расчёт групповых метрик и разрывов;
- `tests/test_report.py` — парсер Evidently, исключение `Target`/`Gender`/`sex`,
  предупреждение при fallback `ClassificationPreset`;
- `tests/test_metrics.py` — экспорт метрик в Prometheus, ошибка push в `stderr`
  и ненулевой код, режим `push=False`;
- `tests/test_alerts.py` — соответствие выражений алертов порогам `config.yaml`.

## Линтеры и форматтеры

```powershell
poetry run ruff check src tests
poetry run ruff format src tests
poetry run pre-commit install
```

Конфигурация Ruff — в `pyproject.toml`, хуки — в `.pre-commit-config.yaml`.

## Результаты

Обучение (`models/baseline_metrics.json`): `n_train = 2433`, `n_validation = 663`,
`n_test = 1328`; на тесте accuracy `0.877`, precision `0.840`, recall `0.761`,
F1 `0.799`, ROC AUC `0.913`.

Результат прогона `poetry run python -m src.monitor --scenario all`:

| Сценарий | F1 | Drift share | Target drift | Age drift | DP gap | DI ratio |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.799 | 0.11 | 0 | 0 | 0.179 | 0.561 |
| age_shift | 0.797 | 0.13 | 0 | 1 | 0.184 | 0.555 |
| prior_shift | 0.847 | 0.50 | 1 | 1 | 0.183 | 0.689 |
| grades_missing | 0.637 | 0.18 | 0 | 0 | 0.153 | 0.780 |
| combined | 0.847 | 0.50 | 1 | 1 | 0.185 | 0.687 |

Что видно:

- `grades_missing` роняет F1 до `0.637` (ниже `0.65`) и запускает
  `StudentDropoutModelF1Low`;
- `prior_shift` и `combined` дают `drift_share = 0.50 >= 0.20` и запускают
  `StudentDropoutTargetDrift` и `StudentDropoutDatasetDrift`;
- `age_shift`, `prior_shift` и `combined` дают дрифт по `Age at enrollment` и
  запускают `StudentDropoutAgeDrift` (в `prior_shift`/`combined` дрифт возраста —
  побочный эффект ресемплинга);
- `none` имеет `drift_share = 0.11` из-за конечных размеров validation/test,
  но ниже порога `0.20`, поэтому `StudentDropoutDatasetDrift` не срабатывает;
- `StudentDropoutFairnessGap` не срабатывает ни в одном сценарии (DP gap ≤ 0.185);
- `StudentDropoutFairnessDIRatio` срабатывает во всех сценариях, включая `none`
  (DI ratio ≤ 0.780), — это отражает уже существующее смещение модели по полу.

## Артефакты запуска

- `artifacts/screenshots/grafana_dashboard.png` — дашборд Grafana с порогами и
  подписями сценариев;
- `artifacts/screenshots/prometheus_alerts.png` — 6 правил алертов и их состояние;
- `artifacts/screenshots/alertmanager_alerts.png` — сгруппированные алерты у receiver
  `webhook`;
- `artifacts/screenshots/evidently_report.png` — пример HTML-отчёта Evidently;
- `artifacts/sample_report/evidently_prior_shift.html` и `.json` — полный пример
  отчёта Evidently для `prior_shift`;
- `artifacts/sample_report/metrics_*.json` — JSON-метрики по всем сценариям;
- `artifacts/alert_sink_delivery.log` — пример реально доставленных webhook-алертов.

## Данные и лицензия

Источник: UCI Machine Learning Repository, датасет № 697
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
([прямая ссылка на ZIP](https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip),
указана в `config/config.yaml` → `dataset.url`).

Realinho, V., Vieira, P., Neto, C., et al. *Predict Students' Dropout and
Academic Success*. UCI Machine Learning Repository, 2021.
DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), лицензия CC BY 4.0.
9), лицензия CC BY 4.0.
�ия CC BY 4.0.
