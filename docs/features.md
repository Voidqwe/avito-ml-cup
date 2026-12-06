# Словарь признаков

Схема v1 формируется по `features.groups` и сохранённому словарю train. Формат всех числовых выходов — `float32`, включая счётчики и флаги. Категориальные выходы отмечены в таблицах. Индексы событий начинаются с нуля, история идёт от новых событий к старым.

Обозначения. `M` — число кандидатов, `H` — длина истории, `L` — фактическая длина окна, `j` — индекс события, `c` — категория кандидата, `i` — ID кандидата. `s` и `r` — `short_window` и `recent_window`, по умолчанию 10 и 30. Суффикс `all` обозначает всю историю. Окно берётся до маскирования пропусков. Категории и ID известны при значении больше 0. При пустом знаменателе доля равна 0.

## Базовые признаки и качество эмбеддингов

| Группа | Колонки | Источник, формула и пропуски |
|---|---|---|
| `base` | `f1`, `f2`, `f3`, `f4`, `f5` | Входные бины. Null и NaN сохраняются как NaN. Inf запрещён. |
| `base` | `category_id` | Целочисленная категория кандидата (`int64`, categorical), 0 для неизвестной. |
| `base` | `embedding_dot` | Скалярное произведение user и item после преобразования в `float32`. Для missing item используется нулевой вектор. |
| `base` | `embedding_cosine` | Cosine нормализованных user и item. При пропуске или норме ≤ 10⁻¹² результат равен 0. |
| `base` | `embedding_missing` | Индекс эмбеддинга кандидата равен −1. |
| `quality` | `f1_missing` … `f5_missing` | Флаг NaN соответствующего бина. |
| `quality` | `user_embedding_norm`, `item_embedding_norm` | L2-нормы исходных векторов. Missing item даёт 0. |
| `quality` | `user_embedding_zero_norm`, `item_embedding_zero_norm` | Норма ≤ 10⁻¹². Для отсутствующего item `item_embedding_zero_norm=0`. |
| `quality` | `embedding_cosine_available` | Оба эмбеддинга валидны для cosine. |

## Категория кандидата и история

Группа `category_history`. Для неизвестной категории матчи отсутствуют. Флаги доступности отражают наличие знаменателей в ленте.

| Колонки | Источник, формула и пропуски |
|---|---|
| `candidate_category_known` | `c > 0`. |
| `history_category_count_{s,r,all}` | Количество событий категории `c` в окне, включая повторы. |
| `history_category_share_{s,r,all}` | Соответствующее количество, делённое на `L` со всеми событиями. |
| `history_category_weighted_share_{s,r,all}` | Сумма весов совпавших событий / сумма весов всех событий в окне. `wⱼ = 2^(−j / half_life_events)`. События с неизвестной категорией входят в знаменатель. |
| `history_category_available_{s,r,all}` | `L > 0`. |
| `history_category_unique_count` | Число различных известных item ID среди событий категории `c` по всей истории. |
| `history_category_unique_share` | Соответствующее число, делённое на число различных известных item ID всей истории. |
| `history_category_unique_available` | В истории есть хотя бы один известный item ID. |
| `history_category_seen` | В истории есть событие категории `c`. |
| `history_category_first_index` | Индекс самого нового совпадения, −1 при отсутствии. |
| `history_category_latest_match` | Категория кандидата совпадает с категорией события с индексом 0. |
| `history_category_share_trend` | `history_category_share_s − history_category_share_all`. |

## Товар кандидата и коды событий

Группы `item_history` и `events`. Словари типов и источников содержат отсортированные положительные коды из выбранных лент train. Для любого кода 0 используется `MISSING`, для положительного кода вне словаря используется `UNSEEN`. Известный код сохраняется десятичной строкой.

| Группа | Колонки | Источник, формула и пропуски |
|---|---|---|
| `item_history` | `history_item_seen`, `history_item_count` | Флаг и число событий с item ID `i > 0`. |
| `item_history` | `history_item_first_index` | Индекс самого нового совпавшего события, −1 при отсутствии. |
| `item_history` | `history_item_last_event_type`, `history_item_last_event_source` | Категориальные строки из самого нового совпавшего события. При отсутствии совпадения используется `NO_MATCH`. |
| `item_history` | `history_item_unique_type_count` | Число различных положительных исходных типов у товара, включая коды вне словаря. |
| `events` | `history_type_{bucket}_count_{r,all}`, `history_type_{bucket}_share_{r,all}` | События категории `c` и нужного bucket типа. Доля делится на `L` со всеми событиями окна. |
| `events` | `history_source_{bucket}_count_all`, `history_source_{bucket}_share_all` | Аналогично по источнику, делитель доли — `H`. |

В названиях колонок `{bucket}` есть по одному варианту для каждого кода из словаря и по одному для `missing` и `unseen`. Число и порядок признаков остаются фиксированными на val/test.

## Векторное сходство с историей

Группа `vector_history`. Окна `r` и `all`. Вектор валиден при существующем индексе и L2-норме > 10⁻¹². При отсутствии валидного кандидата или подходящей истории выход сходства равен 0, а соответствующий флаг — 0. Валидный cosine сохраняет знак.

| Колонки | Источник и формула |
|---|---|
| `history_cosine_profile_{r,all}` | Cosine кандидата со средним нормализованных валидных векторов событий. Нулевой профиль даёт 0. |
| `history_cosine_mean_{r,all}`, `history_cosine_max_{r,all}` | Среднее и максимум попарных cosine с валидными событиями. Повторы и валидные векторы при ID 0 участвуют. |
| `history_cosine_top3_{r,all}` | Среднее лучших `min(3, K)` cosine, где `K` — число различных известных item ID с валидным вектором. Для каждого item используется его самое новое валидное событие в окне. |
| `history_valid_events_{r,all}`, `history_valid_unique_items_{r,all}` | Число валидных событий и различных известных товаров с валидным вектором. |
| `history_cosine_pair_available_{r,all}` | Валидный кандидат и хотя бы одно валидное событие. |
| `history_cosine_profile_available_{r,all}` | Валидный кандидат и ненулевой средний профиль. |
| `history_cosine_top3_available_{r,all}` | Валидный кандидат и `K > 0`. |
| `history_cosine_weighted_all` | Cosine с профилем всей истории из нормализованных векторов. Вес по исходному индексу `wⱼ = 2^(−j / half_life_events)`, делитель — сумма весов валидных событий. |
| `history_cosine_weighted_available_all` | Валидный кандидат и ненулевой взвешенный профиль. |

## Относительные признаки

Группа `relative` требует `quality` и `vector_history`.

| Колонки | Источник, формула и пропуски |
|---|---|
| `{x}_percentile` | Для каждой из `f1`–`f5`, `embedding_cosine` и `history_cosine_max_all`. `(average_rank − 1) / (n_valid − 1)`, средние ранги ties, рост вместе с `x`. При `n_valid ≤ 1` результат равен 0. |
| `{x}_deviation` | Для тех же колонок. `x − mean(x_valid)`, с ограничением результата диапазоном `float32`. |
| `feed_category_count`, `feed_category_share` | Число кандидатов категории `c > 0` и доля от всех `M`. Для неизвестной категории оба выхода равны 0. |

При пропуске `x` percentile и deviation равны 0. Для бинов валидность берётся из признаков missing. Для cosine используется флаг соответствующего расчёта, поэтому валидный ортогональный вектор участвует в статистиках.

## Контекст

Группа `context`. Эти колонки одинаковы для всех кандидатов ленты.

| Колонки | Источник и формула |
|---|---|
| `history_length` | `H`. |
| `history_unique_items`, `history_unique_categories` | Числа различных положительных ID и категорий истории. |
| `history_repeat_share` | `(known_item_events − history_unique_items) / known_item_events`. |
| `history_unknown_category_share`, `history_unknown_item_share` | Числа событий с кодом 0, делённые на `H`. |
| `history_valid_embeddings`, `history_valid_embedding_share` | Число валидных векторов событий и его доля от `H`. |
| `history_empty` | `H = 0`. |
| `feed_candidates` | `M`. |

Используется история текущей строки. `feed_id`, `user_id`, `item_id`, позиции кандидатов, индексы memmap, timestamp и `target` отсутствуют в X. ID нужны для связывания строк и exact match, timestamp — для срезов оценки.
