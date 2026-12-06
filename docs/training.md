# Запуск на обучающей машине

## Windows

В PowerShell установите `uv`, если его ещё нет, и откройте новое окно терминала. Для клонирования проекта также нужен Git. [Установка uv](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
winget install --id=astral-sh.uv -e
git clone --branch codex/ranking-pipeline --single-branch https://github.com/Voidqwe/avito-ml-cup.git
Set-Location avito-ml-cup
```

Для уже скачанного проекта откройте PowerShell в его корне. Распакуйте данные так, чтобы каталог `data\competition` содержал `train`, `val`, `test` и `sample_submission.parquet`. Каждый пресет использует этот путь и автоматически создаёт каталоги кэша и результатов. `uv run --frozen` подготавливает `.venv` с Python 3.11 и зависимостями из lockfile.

```powershell
# CPU
uv run --frozen avito-rank run --config configs/history_cpu.yaml

# NVIDIA GPU
uv run --frozen avito-rank run --config configs/history_gpu.yaml
```

Результаты находятся в `runs\history-cpu` или `runs\history-gpu`. Для новой попытки после завершённого запуска задайте другой `--run-dir`, например `--run-dir runs/history-cpu-02`. Для проверки конфигурации и путей добавьте `--dry-run`.

При синтетической проверке рабочий каталог создаётся во временной папке Windows. Данные соревнования в этом режиме не требуются.

```powershell
$smoke = Join-Path $env:TEMP "avito-smoke-$([guid]::NewGuid().ToString('N'))"
uv run --frozen avito-rank smoke --work-dir $smoke --config configs/smoke.yaml
```

Для отдельного предсказания из bundle, лежащего в проекте, укажите путь к выбранной модели.

```powershell
uv run --frozen avito-rank predict --model-dir runs/history-cpu/model --output runs/history-cpu/submission-new.parquet
uv run --frozen avito-rank validate-submission --submission runs/history-cpu/submission-new.parquet --sample data/competition/sample_submission.parquet
```

Для сборок Windows x64 при ошибке импорта DLL установите Microsoft Visual C++ Redistributable x64. Обучению на NVIDIA GPU нужен поддерживаемый драйвер. [Документация PyArrow](https://arrow.apache.org/docs/python/install.html), [требования CatBoost](https://catboost.ai/docs/en/concepts/python-installation)

## Быстрый прогон на реальных данных

```powershell
# NVIDIA GPU
uv run --frozen avito-rank quick --device GPU

# CPU
uv run --frozen avito-rank quick
```

Для быстрого прогона достаточно `train` и `val` в `data\competition`. Используются до 512 лент train и до 128 лент val, глубина 4 и 10 итераций CatBoost. Читаются первые Parquet-части, нужные для префикса каждой выборки, а отпечаток memmap проверяется по размеру и mtime. В кэше прогона отмечается ограниченный отбор.

В консоли появятся NDCG, NDCG@10 и NDCG@30. В `runs\quick-gpu` или `runs\quick-cpu` сохраняются модель, `metrics.json` и `validation_predictions.parquet`. Для повтора выберите новый каталог, например `--run-dir runs/quick-gpu-02`. Прогон рассчитан на короткую проверку после установки зависимостей. Время зависит от диска и устройства.

Полное обучение запускается отдельной командой `avito-rank run` с полным пресетом. Для оценки качества используйте метрики полного val.

## Linux

```bash
git clone --branch codex/ranking-pipeline --single-branch https://github.com/Voidqwe/avito-ml-cup.git
cd avito-ml-cup
uv sync --frozen
```

Поддерживается Python 3.11. Для стандартных Linux x86-64 колёс достаточно обычной среды Linux с glibc, libstdc++ и системным OpenMP (`libgomp1` в Debian/Ubuntu при отсутствии `libgomp.so.1`). Для GPU нужен видимый CatBoost CUDA-совместимый NVIDIA GPU и подходящий драйвер, минимум 450.80.02 по документации версии 1.2.10. CUDA-библиотеки входят в готовый wheel CatBoost. Предсказание из сохранённой модели выполняется на CPU. [Требования CatBoost к установке](https://catboost.ai/docs/en/concepts/python-installation)

## Данные и preflight

Распакуйте исходные данные, например в `/data/competition`.

```text
competition/
├── sample_submission.parquet
├── train/
│   ├── impressions/part-*.parquet
│   └── item_embeddings/{data.meta,data.memmap}
├── val/
│   ├── impressions/part-*.parquet
│   └── item_embeddings/{data.meta,data.memmap}
└── test/
    ├── impressions/part-*.parquet
    └── item_embeddings/{data.meta,data.memmap}
```

Одна строка входа содержит полную ленту с согласованными массивами кандидатов и истории. Метаданные memmap содержат `dtype: int8`, `shape: [N, 128]`, `order: C`. Индекс −1 означает отсутствие вектора, 0 — первую строку таблицы. Пользовательские векторы содержат 128 конечных чисел. Timestamp хранится целыми секундами Unix. `target` обязателен для train/val, `pos` — для train.

```bash
uv run avito-rank inspect --config configs/history_cpu.yaml --data-dir /data/competition
uv run avito-rank inspect --config configs/history_gpu.yaml --data-dir /data/competition
uv run avito-rank run --config configs/history_gpu.yaml --data-dir /data/competition \
  --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-gpu --dry-run
```

Preflight читает метаданные и ограниченный пример. Точные размеры выбранных выборок после подготовки доступны через `inspect --cache-manifest <manifest.json>`. Готовый manifest переносится вместе со всеми shard-файлами из того же каталога. Подробнее о месте на диске и памяти для обучения см. [архитектуру](architecture.md#память-и-дисковая-нагрузка).

## Полный запуск

CPU, расширенные признаки.

```bash
uv run avito-rank run --config configs/history_cpu.yaml --data-dir /data/competition \
  --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-cpu
```

GPU, расширенные признаки.

```bash
uv run avito-rank run --config configs/history_gpu.yaml --data-dir /data/competition \
  --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-gpu
```

Для исходных девяти признаков выберите `configs/baseline_cpu.yaml` и свой `--run-dir`. Обычный YetiRank (Classic) поддерживает оба устройства. GPU-вычисления могут различаться между запусками и с CPU. [Ranking objectives CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-ranking)

## Отдельные стадии

Пример для оболочки Bash. Пути к кэшам берутся из JSON команды `prepare`.

```bash
prepared=$(uv run avito-rank prepare --config configs/history_cpu.yaml \
  --data-dir /data/competition --cache-dir /data/avito-cache --split train --split val)
train_manifest=$(printf '%s\n' "$prepared" | uv run python -c 'import json,sys; print(json.load(sys.stdin)["train"])')
val_manifest=$(printf '%s\n' "$prepared" | uv run python -c 'import json,sys; print(json.load(sys.stdin)["val"])')

uv run avito-rank train --config configs/history_cpu.yaml \
  --train-manifest "$train_manifest" --val-manifest "$val_manifest" --run-dir /data/avito-runs/fit-only
uv run avito-rank evaluate --model-dir /data/avito-runs/fit-only/model \
  --val-manifest "$val_manifest" --run-dir /data/avito-runs/eval-only
```

`train` также создаёт отчёт на val. Параметр `--state-manifest "$train_manifest"` позволяет подготовить отдельно val/test. Для той же задачи можно передать `--model-dir` с полным bundle. При совместной подготовке сырого train, val и test программа проверяет непересечение feed ID между всеми тремя split. Для `train` и `evaluate` из перенесённых кэшей доступны проверки сохранённых manifest и Parquet.

## Возобновление обучения

В полных пресетах включён snapshot CatBoost. Его путь — `<run-dir>/catboost/training.snapshot`. При прерывании `run` или `train` повторите исходную команду с тем же `--run-dir` и флагом `--resume`.

```bash
uv run avito-rank run --resume --config configs/history_gpu.yaml --data-dir /data/competition \
  --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-gpu
```

Возобновление требует сохранённый snapshot и совпадение версии CatBoost, backend и устройства, параметров, порядка shards обучающей и валидационной выборок и схемы признаков. Оно рассчитано на прерванное обучение в том же окружении. После завершённого fit можно запустить отдельный `predict` из готового bundle. Период сохранения по умолчанию — 600 секунд. [Snapshots CatBoost](https://catboost.ai/docs/en/features/snapshots)

## Перенос модели и предсказание

Скопируйте целиком каталог `model/`. Для предсказания укажите новый путь к `competition/` с test и шаблоном. `predict` восстанавливает признаки и словари из bundle. `--threads` и пути можно задать для новой машины.

```bash
uv run avito-rank predict --model-dir /data/avito-runs/run-gpu/model \
  --data-dir /data/competition --cache-dir /data/avito-cache --output /data/submission.parquet
uv run avito-rank validate-submission --submission /data/submission.parquet \
  --sample /data/competition/sample_submission.parquet
```

Если перенесён готовый test-кэш, используйте `--test-manifest` и `--sample`.

```bash
uv run avito-rank predict --model-dir /data/models/ranker \
  --test-manifest /data/transferred-test/manifest.json --sample /data/sample_submission.parquet \
  --cache-dir /data/avito-cache --output /data/submission-from-cache.parquet
```

На выходе три колонки в порядке `feed_id:int32`, `item_id:int32`, `score:float32`. Шаблон используется как источник обязательных пар. Порядок пар в шаблоне произволен. Файл становится доступен по итоговому пути после точного сравнения ключей.

## Настройки

Приоритет по возрастанию — значения по умолчанию, переменные среды `AVITO_RANKER_…`, YAML, явно переданные CLI-опции. Для вложенных переменных используется двойное подчёркивание, например `AVITO_RANKER_RESOURCES__THREADS`. Пути в YAML разрешаются от файла настроек. Остальные относительные пути разрешаются от текущего каталога. Неизвестные параметры YAML отвергаются.

| Поля | Значение по умолчанию |
|---|---|
| `data_dir`, `cache_dir`, `run_dir` | `data/competition`, `cache`, `runs/default`. Пресеты задают свои выходные каталоги. |
| `features.groups` | Все блоки. Для baseline используется `[base]`. |
| `features.short_window`, `recent_window`, `half_life_events` | 10 событий, 30 событий, 20 событий. |
| `resources.threads`, `read_batch_feeds` | 8 потоков CatBoost, 64 ленты на входной пакет. |
| `resources.shard_feeds`, `shard_rows`, `similarity_rows` | 1024 ленты, 65 536 строк, 1024 кандидата на блок векторных вычислений. |
| `resources.validation_batch_rows`, `inspect_sample_feeds` | 32 768 строк на пакет проверки ключей, пример до 16 лент каждого split. |
| `seed`, `fingerprint_mode`, `limits.{train,val,test}` | 666, `content` (SHA-256), полный объём для каждого split. Положительный лимит берёт префикс целых лент. |
| `model.device`, `devices`, `gpu_ram_part` | CPU. При GPU без списка выбираются все видимые устройства. GPU-пресет выбирает `[0]` и долю VRAM 0.8. |
| `model.loss_function`, `primary_metric` | `YetiRank`, `ndcg`. Допустимы `ndcg_at_10` и `ndcg_at_30`. Все три сохраняются в отчёт. |
| `model.iterations`, `learning_rate`, `depth`, `l2_leaf_reg` | 2000, 0.05, 6, 5. |
| `model.early_stopping_rounds`, `use_best_model`, `log_period` | 100, true, 100. |
| `model.snapshots.enabled`, `interval_seconds` | false, 600. Полные пресеты включают snapshots. |

Изменение основного NDCG меняет early stopping и заголовок отчёта. В `metadata.json` сохраняются версии пакетов, режим устройства, seed и идентичность входов. В `training_config.json` сохраняется разрешённая конфигурация. Подробности метрик и ограничений памяти есть в [архитектуре](architecture.md#оценка).

## Типичные ошибки

| Сообщение | Что проверить |
|---|---|
| `Missing competition inputs` | Корень распаковки и перечисленные пути. Для одного `prepare --split train` достаточно файлов train. |
| `GPU requested` или неверный индекс GPU | Драйвер NVIDIA, `CUDA_VISIBLE_DEVICES` и список `model.devices` через `inspect`. |
| `incompatible feature configuration` или неверный checksum | Выбранный manifest, комплект файлов bundle/кэша, схема и контрольные суммы. |
| `run directory is not empty` | Новый run-dir или точное возобновление прерванного обучения. |
| `debug test cache cannot produce a full submission` | Пересоберите test без `limits.test`. |
| `key mismatch` | Версия шаблона и исходных test impressions. Отчёт показывает пример лишней или пропущенной пары. |
