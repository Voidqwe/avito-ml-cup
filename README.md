# Avito ML Cup Ranker

Пакет `avito_ranker` подготавливает признаки, обучает CatBoostRanker и собирает проверенный Parquet для соревнования. Больший `score` поднимает объявление внутри его ленты. Конфигурация `baseline_cpu.yaml` воспроизводит исходный набор из 9 признаков. Конфигурации `history_*.yaml` добавляют взаимодействия кандидата с историей и признаки всей ленты.

- 🏃 [Установка на другой машине, отдельные стадии и возобновление](docs/training.md)
- [Контракты, кэши, артефакты и потребление памяти](docs/architecture.md)
- [Словарь признаков и формулы](docs/features.md)

## Запуск на Windows из корня проекта

Положите распакованный датасет в `data\competition`. В PowerShell из корня проекта выполните команду для CPU. При первом запуске `uv` установит Python 3.11 и зависимости из `uv.lock`.

```powershell
uv run --frozen avito-rank run --config configs/history_cpu.yaml
```

Для обучения на NVIDIA GPU используйте GPU-пресет.

```powershell
uv run --frozen avito-rank run --config configs/history_gpu.yaml
```

Кэш появится в `cache`, а submission — в `runs\history-cpu\submission.parquet` или `runs\history-gpu\submission.parquet`. Установка `uv`, проверка на синтетических данных и перенос модели описаны в [инструкции для Windows](docs/training.md#windows).

## Быстрый прогон на реальных данных

```powershell
uv run --frozen avito-rank quick --device GPU
```

Команда читает префикс из `data/competition`, обучает до 10 деревьев на 512 лентах train и считает NDCG на 128 лентах val. Модель и метрики сохраняются в `runs/quick-gpu`. Без указания устройства используется CPU и каталог `runs/quick-cpu`. Подробности в [инструкции по быстрому прогону](docs/training.md#быстрый-прогон-на-реальных-данных).

## Установка и быстрый тест

Поддерживаются Windows x64 и Linux x64, Python 3.11 и uv 0.12.15 или новее. Ниже приведены команды для Bash из корня репозитория.

```bash
uv sync --frozen
uv run --no-sync avito-rank smoke --work-dir "$(mktemp -d)" --config configs/smoke.yaml
```

`smoke` генерирует данные, запускает все стадии на CPU и в новом процессе сравнивает предсказания из перенесённого bundle. Синтетические метрики служат проверкой работы кода. Вход `python -m avito_ranker` эквивалентен `avito-rank`.

## Полный запуск

`--data-dir` указывает на корень распакованного `competition/`. В каждом из `train/`, `val/` и `test/` ожидаются `impressions/part-*.parquet`, `item_embeddings/data.meta` и `item_embeddings/data.memmap`. В корне нужен `sample_submission.parquet`.

```bash
uv run avito-rank run --config configs/history_cpu.yaml \
  --data-dir /data/competition --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-cpu
uv run avito-rank run --config configs/history_gpu.yaml \
  --data-dir /data/competition --cache-dir /data/avito-cache --run-dir /data/avito-runs/run-gpu
```

Добавьте `--dry-run`, чтобы проверить входы, доступные ресурсы и план стадий. GPU-конфиг проверяет доступность CUDA-устройств в CatBoost до подготовки данных.

## Команды и результаты

| Команда | Вход и результат |
|---|---|
| `inspect` | Читает метаданные и пример входа. С `--cache-manifest` показывает точные размеры готовых кэшей. |
| `prepare` | Готовит Parquet по лентам и печатает пути к manifest. |
| `train` | Читает train/val по `--train-manifest` и `--val-manifest`, сохраняет bundle и метрики. |
| `evaluate` | Из bundle и val-кэша строит отчёт NDCG и сохраняет validation predictions. |
| `predict` | Из bundle и test или test-кэша строит проверенный submission. |
| `validate-submission` | Сверяет готовый Parquet с шаблоном по точному множеству ключей. |
| `run` | Выполняет все стадии до валидного submission. |
| `quick` | Обучает модель на маленькой выборке и показывает NDCG на val. |

В `--run-dir` сохраняются `model/`, `metrics.json`, `validation_predictions.parquet`, `submission.parquet`, `run.json` и `run.log`. При включённых snapshots рядом создаётся `catboost/`. Кэш каждого split находится в `<cache-dir>/<split>/<cache-key>/`. Для обучения из перенесённых кэшей достаточно указать их manifest.

## Проверки разработки

```bash
uv sync --frozen --extra dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

Вместо прежних заглушек `src/features.py` и `src/train.py` используйте `avito-rank`. Справочные реализации сохранены в [data/baseline](data/baseline/README.md).
