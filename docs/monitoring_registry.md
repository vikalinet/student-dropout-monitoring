# Реестр мониторинга

Все пороги заданы в `config/config.yaml`; `infra/prometheus/alerts.yml`
генерируется из `alerts.template.yml` и конфига командой
`poetry run python -m src.alert_rules`. `tests/test_alerts.py` проверяет
совпадение сгенерированного файла с шаблоном и порогами из конфига. Значения
`for: 1m` и пороги `0.20`/`0.80` — учебная демонстрационная политика, а не
отраслевой стандарт. Бутстрэп fairness: `bootstrap_samples: 500`,
`bootstrap_confidence: 0.95`, `bootstrap_seed: 42`.

## Сигналы и действия

| Сигнал | Метрика и условие | `for` | Мин. объём | Действие | Владелец |
|---|---|---:|---:|---|---|
| `StudentDropoutModelF1Low` | `student_dropout_model_f1 < 0.65` (`monitoring.f1_warn`) | 1m | 100 строк | Проверить качество данных и Evidently-отчёт; сравнить precision/recall и Brier; решить вопрос переобучения или калибровки | ML-инженер |
| `StudentDropoutBrierHigh` | `student_dropout_model_brier_score > 0.20` (`monitoring.brier_warn`) | 1m | 100 строк | Проверить калибровку вероятностей и качество данных; при устойчивом превышении — перекалибровка или переобучение | ML-инженер |
| `StudentDropoutAgeDrift` | `student_dropout_column_drift{column="Age at enrollment"} == 1` | 1m | 100 строк | Проверить источник возраста и сдвиг распределения; учесть возможный побочный эффект ресемплинга в `prior_shift`/`combined` | ML-инженер |
| `StudentDropoutTargetDrift` | `student_dropout_target_drift == 1` | 1m | 100 строк | Проверить доставку и разметку таргета, задержку созревания исходов; оценить сдвиг доли классов | ML-инженер |
| `StudentDropoutDatasetDrift` | `student_dropout_dataset_drift == 1`, т.е. `drift_share >= 0.20` | 1m | 100 строк | Открыть Evidently-отчёт, найти доминирующие колонки, проверить причину (источник, сезонность, сценарий) | ML-инженер |
| `StudentDropoutFairnessGap` | `student_dropout_fairness_dp_gap > 0.20` (`fairness.dp_gap_warn`) | 1m | 100 строк | Проверить `selection_rate` по полу и размеры групп; зафиксировать инцидент, не скрывать порогом | ML-инженер + владелец продукта |
| `StudentDropoutFairnessDIRatio` | `student_dropout_fairness_di_ratio < 0.80` (`fairness.di_ratio_warn`) | 1m | 100 строк | Проанализировать базовое смещение и группы риска; инициировать отдельное исследование fairness | ML-инженер + владелец продукта |
| `StudentDropoutDataQuality` | `student_dropout_data_quality_ok == 0` | 1m | 100 строк | Проверить `violations`: схема, пропуски, дубли, диапазон возраста, объём; при проблеме источника отклонить батч | ML-инженер / on-call |
| `StudentDropoutLowVolume` | `student_dropout_rows < 100` (`data_quality.min_rows`) | 1m | — | Не делать выводов по маленькому батчу; дождаться накопления данных | ML-инженер / on-call |

После усиления сценария `grades_missing` (обнуляются обе колонки approved) F1
`0.492` ниже `0.65` на `0.158`, Brier `0.249` выше `0.20`; пороги остаются
демонстрационными.

## Наблюдаемые метрики без алертов

| Метрика | Зачем наблюдать |
|---|---|
| `student_dropout_model_precision`, `_recall`, `_accuracy` | Диагностика причины падения F1 |
| `student_dropout_model_roc_auc`, `_brier_score` | Качество ранжирования и калибровка вероятностей |
| `student_dropout_positive_rate` | Сдвиг доли положительного класса (prior shift) |
| `student_dropout_rows` | Размер батча и минимальный объём |
| `student_dropout_data_missing_share`, `_duplicate_share`, `_age_out_of_range` | Детализация проверки качества данных |
| `student_dropout_drift_share`, `student_dropout_dataset_drift`, `student_dropout_target_drift` | Сводка по дрифту |
| `student_dropout_column_drift{column=...}` | Дрифт по конкретной колонке (таблица в Grafana) |
| `student_dropout_fairness_dp_gap`, `_eo_gap`, `_fpr_gap`, `_di_ratio` | Сводка по fairness |
| `student_dropout_fairness_*_ci_low`, `_ci_high` | 95% бутстрэп-интервалы для fairness-разрывов |
| `student_dropout_group_selection_rate{sex=...}`, `_tpr`, `_fpr`, `_precision`, `_f1`, `_n` | Детализация по полу и размеры групп |

## Проверка качества данных

`src/quality.py::check_data_quality` выполняется до расчёта дрифта и возвращает
`quality_ok` и список `violations`:

| Проверка | Условие | Порог в конфиге |
|---|---|---|
| `schema` | Порядок и состав колонок совпадают с reference | — |
| `min_rows` | Размер батча не меньше минимума | `data_quality.min_rows: 100` |
| `missing_share` | Доля пропусков не выше порога | `data_quality.max_missing_share: 0.01` |
| `duplicate_share` | Доля полных дубликатов строк не выше порога | `data_quality.max_duplicate_share: 0.20` |
| `age_range` | Возраст в диапазоне и приводится к числу | `data_quality.age_min: 15`, `age_max: 80` |

Ожидаемое поведение на демо-сценариях: `prior_shift` и `combined` дают
`duplicate_share = 0.333`, поэтому `quality_ok = 0` и срабатывает
`StudentDropoutDataQuality`. Для синтетического сценария это ожидаемо; в реальном
потоке такой батч нужно отклонить или исправить источник.

## Ограничения автоматизации

- Мониторинг запускается вручную (`python -m src.monitor` или
  `scripts/run_all.ps1`), расписания нет.
- «Текущий батч» — отложенный test с синтетическими сценариями дрифта, а не
  реальный поток; эталон — validation из того же датасета.
- Нет автоматического переобучения и версионирования моделей/данных во внешнем
  реестре; бутстрэп-интервалы fairness не учитывают множественные проверки.
- Бутстрэп 95% CI для DP gap на `none` — `0.128–0.232` (включает порог `0.20`),
  на `age_shift` — `0.136–0.240`; точечная оценка на одном тесте нестабильна.
- `positive_rate` наблюдается без отдельного алерта: для продакшна нужен
  обоснованный порог.
