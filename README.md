# Student Dropout Monitoring

Система мониторинга ML-модели, которая прогнозирует отчисление студента.
Датасет — UCI «Predict Students' Dropout and Academic Success» (4 424 записи,
36 признаков; в модели 35 — `Gender` исключён). Чувствительный признак — `Gender`
(в данных маппится в `sex`), возраст — `Age at enrollment`.

Таргет: в исходном CSV колонка `Target` содержит три значения — `Dropout`,
`Enrolled`, `Graduate`. Бинарный таргет `dropout = 1` только для `Target == "Dropout"`;
`Enrolled` и `Graduate` объединены в `dropout = 0` («не отчислен»). Модель и метрики
оценивают именно факт отчисления, а не различие между `Enrolled` и `Graduate`.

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
│   ├── quality.py       проверки качества батча до расчёта дрифта
│   ├── alert_rules.py   генерация правил Prometheus из шаблона и конфига
│   ├── metrics.py       Prometheus/Pushgateway
│   └── monitor.py       полный цикл мониторинга
├── scripts/run_all.ps1  обучение + правила + стек + ожидание Pushgateway + мониторинг
├── docs/
│   ├── model_card.md            паспорт модели
│   ├── monitoring_registry.md   реестр сигналов, метрик и порогов
│   └── runbook.md               порядок реакции на алерты
├── infra/
│   ├── prometheus/      scrape + шаблон и сгенерированные alert rules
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
poetry run python -m src.alert_rules
docker compose up -d
poetry run python -m src.monitor --scenario all
```

`python -m src.alert_rules` подставляет пороги из `config.yaml` в
`infra/prometheus/alerts.yml` по шаблону `alerts.template.yml`. После изменения
правил или конфига перезапустите Prometheus (`docker compose restart prometheus`).

Одной командой то же самое делает `scripts/run_all.ps1`: он обучает модель,
генерирует правила, поднимает стек, перезапускает Prometheus, ждёт готовности
Pushgateway (`http://localhost:9091/-/ready`, до 2 минут) и запускает мониторинг.
Ошибка push или недоступность Pushgateway приводит к ненулевому коду возврата.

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

Доли 55/15/30 дают validation из 663 строк для early stopping и test из 1 328
строк для более устойчивых оценок метрик и fairness. Базовый DP gap на `none`
равен `0.179` и находится близко к порогу `0.20`: на сплите 70/15/15 с тестом из
664 строк он составляет `0.217`. Поэтому точечная fairness-оценка на одном тесте
зависит от размера выборки, и разбиение не следует подгонять под порог — выводы о
смещении нужно подкреплять доверительными интервалами или несколькими сплитами.

## Сценарии дрифта

| Сценарий | Что меняется |
|---|---|
| `none` | контрольный батч без изменений |
| `age_shift` | `Age at enrollment += 5` |
| `prior_shift` | доля `dropout = 1` меняется с ~32% до 60% ресемплингом |
| `grades_missing` | `Curricular units 1st sem (approved) = 0` и `Curricular units 2nd sem (approved) = 0` |
| `combined` | `age_shift` + `prior_shift` |

`grades_missing` обнуляет обе колонки approved: `Curricular units 1st sem (approved)`
и `Curricular units 2nd sem (approved) = 0`.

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

Флаг `target_drift` формирует Evidently (`ValueDrift(column=target)`), поэтому
`prior_shift` и `combined` дают `target_drift = 1`.

Отчёты Evidently: `reports/evidently_<scenario>.html` и `.json`.
Сводные метрики: `reports/metrics_<scenario>.json`.

## Проверка качества данных

До расчёта дрифта `src/quality.py::check_data_quality` проверяет текущий батч
относительно reference и `data_quality` из конфига:

| Проверка | Условие | Порог в конфиге |
|---|---|---|
| `schema` | Порядок и состав колонок совпадают с reference | — |
| `min_rows` | Размер батча не меньше минимума | `data_quality.min_rows: 100` |
| `missing_share` | Доля пропусков не выше порога | `data_quality.max_missing_share: 0.01` |
| `duplicate_share` | Доля полных дубликатов строк не выше порога | `data_quality.max_duplicate_share: 0.20` |
| `age_range` | Возраст в диапазоне и приводится к числу | `data_quality.age_min: 15`, `age_max: 80` |

Результат (`quality_ok`, `violations`, `rows`, `missing_share`,
`duplicate_share`, `age_out_of_range`) пишется в `metrics_<scenario>.json` и
экспортируется в Prometheus. В `prior_shift` и `combined` positives
ресемплируются с возвратом, поэтому `duplicate_share = 0.333` и
`quality_ok = 0` — это ожидаемое поведение синтетического сценария, но в реальном
потоке такой батч должен быть отклонён или исправлен источник.

## Метрики Prometheus

| Метрика | Смысл |
|---|---|
| `student_dropout_model_f1` | F1 на текущем батче |
| `student_dropout_model_precision` | precision |
| `student_dropout_model_recall` | recall |
| `student_dropout_model_accuracy` | accuracy |
| `student_dropout_model_roc_auc` | ROC AUC |
| `student_dropout_model_brier_score` | Brier score (калибровка вероятностей) |
| `student_dropout_rows` | размер батча |
| `student_dropout_positive_rate` | доля `dropout = 1` в батче |
| `student_dropout_data_missing_share` | доля пропусков в батче |
| `student_dropout_data_duplicate_share` | доля полных дубликатов строк |
| `student_dropout_data_age_out_of_range` | строк с возрастом вне диапазона |
| `student_dropout_data_quality_ok` | флаг прохождения проверок качества данных |
| `student_dropout_drift_share` | доля колонок с дрифтом |
| `student_dropout_dataset_drift` | флаг дрифта датасета |
| `student_dropout_target_drift` | флаг дрифта таргета |
| `student_dropout_column_drift{column=...}` | флаг по колонке |
| `student_dropout_fairness_dp_gap` | demographic parity gap |
| `student_dropout_fairness_eo_gap` | equal opportunity gap |
| `student_dropout_fairness_fpr_gap` | FPR gap |
| `student_dropout_fairness_di_ratio` | disparate impact ratio |
| `student_dropout_fairness_dp_gap_ci_low`, `_ci_high` | 95% бутстрэп-интервал DP gap |
| `student_dropout_fairness_eo_gap_ci_low`, `_ci_high` | 95% бутстрэп-интервал EO gap |
| `student_dropout_fairness_fpr_gap_ci_low`, `_ci_high` | 95% бутстрэп-интервал FPR gap |
| `student_dropout_fairness_di_ratio_ci_low`, `_ci_high` | 95% бутстрэп-интервал DI ratio |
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
| `StudentDropoutBrierHigh` | `student_dropout_model_brier_score > 0.20` | `monitoring.brier_warn` |
| `StudentDropoutAgeDrift` | `student_dropout_column_drift{column="Age at enrollment"} == 1` | Evidently |
| `StudentDropoutTargetDrift` | `student_dropout_target_drift == 1` | Evidently |
| `StudentDropoutFairnessGap` | `student_dropout_fairness_dp_gap > 0.20` | `fairness.dp_gap_warn` |
| `StudentDropoutFairnessDIRatio` | `student_dropout_fairness_di_ratio < 0.80` | `fairness.di_ratio_warn` |
| `StudentDropoutDatasetDrift` | `student_dropout_dataset_drift == 1` | `monitoring.drift_share_threshold` |
| `StudentDropoutLowVolume` | `student_dropout_rows < 100` | `data_quality.min_rows` |
| `StudentDropoutDataQuality` | `student_dropout_data_quality_ok == 0` | `data_quality` |

Правила — `infra/prometheus/alerts.yml` (9 правил), сгенерированный из
`alerts.template.yml` и порогов `config.yaml` командой
`poetry run python -m src.alert_rules`. `tests/test_alerts.py` проверяет, что файл
совпадает с результатом генерации, а выражения — с порогами из конфига.

Alertmanager (`infra/alertmanager/alertmanager.yml`) отправляет уведомления receiver'у
`webhook` на `http://alert-sink:8080/alerts`. `alert-sink` — простой HTTP-сервер на
стандартной библиотеке Python (`infra/alert-sink/server.py`), который печатает тело
алерта в лог контейнера и отвечает `200`. Доставку можно смотреть так:

```powershell
docker compose logs -f alert-sink
```

В логах `alert-sink` видны `POST /alerts` с группами `StudentDropoutAgeDrift`,
`StudentDropoutDatasetDrift`, `StudentDropoutModelF1Low`,
`StudentDropoutFairnessDIRatio`, `StudentDropoutDataQuality` и другими; пример —
`artifacts/alert_sink_delivery.log`.

## Документация мониторинга

- `docs/model_card.md` — паспорт модели: назначение, границы применимости,
  данные, таргет, сплит, baseline-метрики, эталон, fairness и ограничения;
- `docs/monitoring_registry.md` — реестр сигналов: метрика, порог, `for`,
  минимальный объём, действие и владелец;
- `docs/runbook.md` — порядок реакции на алерт: подтвердить → понять причину →
  оценить последствия → назначить меру → проверить результат.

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

Для оценки неопределённости считается стратифицированный бутстрэп по группам
пола (`fairness.bootstrap_samples: 500`, `bootstrap_confidence: 0.95`,
`bootstrap_seed: 42`); 95% интервалы пишутся в JSON и Prometheus. На `none`:
`dp_gap = 0.179` (95% CI `0.128–0.232`), `di_ratio = 0.561` (95% CI
`0.475–0.662`). Интервал DP gap включает порог `0.20`, поэтому точечную оценку
ниже порога нельзя считать устойчивым отсутствием разрыва.

Пороги fairness-алертов — `fairness.dp_gap_warn: 0.20` и `fairness.di_ratio_warn: 0.80`
в `config.yaml` (правило «четырёх пятых» EEOC). На тесте из 1 328 строк DP gap
по сценариям лежит в диапазоне `0.011–0.185`, поэтому `StudentDropoutFairnessGap`
не срабатывает; при этом у основных сценариев 95% CI включает `0.20`
(`none` — `0.128–0.232`, `age_shift` — `0.136–0.240`). DI ratio лежит в
`0.555–0.988`: `StudentDropoutFairnessDIRatio` активен на `none`, `age_shift`,
`prior_shift` и `combined`, а на `grades_missing` (`0.988`) не срабатывает.
Это честный сигнал о базовом смещении модели, который нужно исследовать отдельно
(порог 0.80 не стоит подгонять под демо).

## Grafana

Дашборд `infra/grafana/dashboards/student_dropout.json` показывает 9 панелей по
сценариям (сценарии подписаны на оси, данные — instant-запросы):

- **F1 score by scenario** — линия порога `0.65`, значения ниже красные;
- **Drift share by scenario** — линия порога `0.20`, значения выше красные;
- **Demographic parity gap by scenario** — линия порога `0.20`, значения выше красные;
- **Selection rate by sex and scenario** — столбцы `female / <scenario>` и
  `male / <scenario>`;
- **Brier score by scenario** — линия порога `0.20`, значения выше красные;
- **Duplicate rows share by scenario** — линия порога `0.20`, значения выше красные;
- **Drifted columns by scenario** — таблица колонок с `student_dropout_column_drift == 1`;
- **Batch size by scenario** — линия порога `100` (алерт `StudentDropoutLowVolume`);
- **Positive rate by scenario** — доля `dropout = 1` в батче.

## Тесты

```powershell
poetry run pytest -q
```

Сейчас в наборе 25 тестов.

Покрыты:

- `tests/test_data.py` — признаки, категориальные признаки, сплит train/validation/test;
- `tests/test_drift.py` — все сценарии дрифта, включая `prior_shift` с реальной
  долей `0.6` из конфига и `grades_missing`;
- `tests/test_fairness.py` — расчёт групповых метрик и разрывов, воспроизводимость
  бутстрэп-интервалов;
- `tests/test_report.py` — парсер Evidently, исключение `Target`/`Gender`/`sex`,
  предупреждение при fallback `ClassificationPreset`;
- `tests/test_metrics.py` — экспорт метрик в Prometheus (включая Brier и качество
  данных), ошибка push в `stderr` и ненулевой код, режим `push=False`;
- `tests/test_quality.py` — проверки схемы, объёма, пропусков, дубликатов,
  возрастного диапазона и минимального размера батча;
- `tests/test_alerts.py` — соответствие сгенерированного `alerts.yml` шаблону и
  порогам `config.yaml` (включая `StudentDropoutBrierHigh`,
  `StudentDropoutLowVolume` и `StudentDropoutDataQuality`);
- `tests/test_monitor.py` — `run_scenario` и полный цикл `main`: отчёты,
  JSON-метрики, режим `--no-push`.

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
F1 `0.799`, ROC AUC `0.913`, Brier score `0.128`.

Результат прогона `poetry run python -m src.monitor --scenario all`:

| Сценарий | F1 | Brier | Drift share | Target drift | Age drift | DP gap (95% CI) | DI ratio (95% CI) | Duplicate share | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| none | 0.799 | 0.128 | 0.11 | 0 | 0 | 0.179 (0.128–0.232) | 0.561 (0.475–0.662) | 0.00 | OK |
| age_shift | 0.797 | 0.128 | 0.13 | 0 | 1 | 0.184 (0.136–0.240) | 0.555 (0.472–0.651) | 0.00 | OK |
| prior_shift | 0.847 | 0.153 | 0.50 | 1 | 1 | 0.183 (0.133–0.235) | 0.689 (0.623–0.766) | 0.33 | FAIL |
| grades_missing | 0.492 | 0.249 | 0.21 | 0 | 0 | 0.011 (0.001–0.032) | 0.988 (0.968–0.999) | 0.00 | OK |
| combined | 0.847 | 0.152 | 0.50 | 1 | 1 | 0.185 (0.135–0.235) | 0.687 (0.623–0.766) | 0.33 | FAIL |

Что видно:

- `grades_missing` (обе колонки approved обнулены) роняет F1 до `0.492` — на
  `0.158` ниже порога `0.65`, Brier растёт до `0.249` (выше порога `0.20`),
  drift share `0.21 >= 0.20`; срабатывают `StudentDropoutModelF1Low`,
  `StudentDropoutBrierHigh` и `StudentDropoutDatasetDrift`;
- `prior_shift` и `combined` дают `drift_share = 0.50 >= 0.20` и запускают
  `StudentDropoutTargetDrift` и `StudentDropoutDatasetDrift`;
- `prior_shift` и `combined` из-за дубликатов ресемплинга дают
  `duplicate_share = 0.33 > 0.20` и запускают `StudentDropoutDataQuality`;
- `age_shift`, `prior_shift` и `combined` дают дрифт по `Age at enrollment` и
  запускают `StudentDropoutAgeDrift` (в `prior_shift`/`combined` дрифт возраста —
  побочный эффект ресемплинга);
- `none` имеет `drift_share = 0.11` из-за конечных размеров validation/test,
  но ниже порога `0.20`, поэтому `StudentDropoutDatasetDrift` не срабатывает;
- `StudentDropoutLowVolume` не срабатывает: во всех сценариях 1 328 строк ≥ 100;
- `StudentDropoutFairnessGap` не срабатывает ни в одном сценарии (DP gap ≤ 0.185),
  но 95% CI для `none` (`0.128–0.232`) включает порог `0.20`, поэтому нулевая
  гипотеза о превышении не отклоняется;
- `StudentDropoutFairnessDIRatio` срабатывает на `none`, `age_shift`, `prior_shift`,
  `combined` (DI ratio `0.555–0.689`) и не срабатывает на `grades_missing` (`0.988`).

## Артефакты запуска

- `artifacts/screenshots/grafana_dashboard.png` — дашборд Grafana с порогами и
  подписями сценариев;
- `artifacts/screenshots/prometheus_alerts.png` — 9 правил алертов и их состояния;
- `artifacts/screenshots/alertmanager_alerts.png` — сгруппированные алерты у receiver
  `webhook`;
- `artifacts/screenshots/evidently_report.png` — пример HTML-отчёта Evidently;
- `artifacts/sample_report/evidently_prior_shift.html` и `.json` — полный пример
  отчёта Evidently для `prior_shift`;
- `artifacts/sample_report/baseline_metrics.json` — метрики baseline на test,
  включая Brier score;
- `artifacts/sample_report/metrics_*.json` — JSON-метрики по всем сценариям,
  включая Brier, качество данных, fairness и бутстрэп-интервалы;
- `artifacts/alert_sink_delivery.log` — пример реально доставленных webhook-алертов.

## Данные и лицензия

Источник: UCI Machine Learning Repository, датасет № 697
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
([прямая ссылка на ZIP](https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip),
указана в `config/config.yaml` → `dataset.url`).

Realinho, V., Vieira, P., Neto, C., et al. *Predict Students' Dropout and
Academic Success*. UCI Machine Learning Repository, 2021.
DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), лицензия CC BY 4.0.
