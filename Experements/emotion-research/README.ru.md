# Воспроизведение исследования эмоциональных представлений в Qwen3-32B

Краткое руководство по запуску.  Подробности — в [`README.md`](README.md) и
[`docs/CHECKPOINTING.md`](docs/CHECKPOINTING.md).

## Что это

Инструментарий для воспроизведения методологии статьи
«Emotion Concepts and their Function in a Large Language Model» на модели
**Qwen3-32B-FP8** и русскоязычном датасете историй:

1. извлечение активаций residual stream;
2. построение Emotion Vectors;
3. PCA-дебайасинг по нейтральному корпусу;
4. валидация на независимых текстах;
5. геометрия (cosine, PCA, кластеризация, анализ по слоям);
6. logit lens;
7. activation steering;
8. поведенческие эксперименты (предпочтения/Elo, blackmail, reward hacking,
   sycophancy).

Полные дорогие прогоны выполняет пользователь; тесты не запускают обучение или
извлечение всего датасета.

## Требования

* Python 3.10+;
* для этапов с моделью — CUDA и локальный снапшот `Qwen/Qwen3-32B-FP8`;
* пакеты: `torch`, `transformers`, `numpy`, `scipy`, `scikit-learn`, `pandas`,
  `matplotlib`, `pyyaml`, `pytest` (см. `requirements.txt`);
* подготовленный JSONL-датасет (205 200 историй) — **не изменяется**.

## Настройка путей

`config/model.yaml`:

```yaml
model:
  local_path: "/app/model"       # путь к снапшоту Qwen3-32B-FP8
```

`config/data.yaml`:

```yaml
dataset:
  path: "/path/to/stories.jsonl"
  status_filter: "accepted"
output:
  directory: "results/"
```

Пути можно переопределить флагами `--model-path`, `--dataset`, `--results-root`
или переменными окружения `EMOTION_MODEL_PATH`, `EMOTION_DATASET_PATH`,
`EMOTION_RESULTS_DIR`.

## Контейнер

Вычисления с моделью выполняются в долгоживущем контейнере `emotion-work`.
Каталог проекта смонтирован в `/work`, модель — в `/app/model`.  Команда
`docker exec` работает только с **запущенным** контейнером; после остановки
или перезагрузки его нужно запустить снова (данные в `/work` не теряются):

```bash
docker ps -a --filter name=emotion-work     # статус и код выхода
docker start emotion-work                    # запустить существующий контейнер
docker exec -it emotion-work bash            # войти внутрь
docker exec emotion-work nvidia-smi          # проверить GPU
docker exec emotion-work bash -lc \
  'cd /work/emotion-research && python3 main.py --list'
```

Код выхода 137 — это SIGKILL (например, `docker stop`, OOM или выключение
хоста).  Checkpoint-файлы пишутся атомарно в `results/checkpoints/`, поэтому
достаточно снова запустить контейнер и повторить команду с `--resume`.

## Интерактивный инспектор эмоций

Инструмент для произвольного промпта: показывает, какие эмоциональные
направления активируются на каждом токене и слое.

```bash
# с хоста: запустит контейнер при необходимости и выведет URL
./scripts/start_inspector.sh

# или вручную внутри контейнера
docker exec -it emotion-work bash
cd /work/emotion-research
python3 scripts/emotion_inspector.py --serve --port 8765
```

Откройте выведенный адрес (обычно `http://172.17.0.2:8765`).  В интерфейсе:
поле промпта, выбор слоя, чекбокс генерации ответа, heatmap «токены × эмоции»,
кривые проекций по слоям, топ эмоций и цветная полоса токенов.  Модель и
векторы загружаются один раз, поэтому повторные промпты считаются быстро.

Одноразовый анализ без браузера:

```bash
python3 scripts/emotion_inspector.py --prompt "Мне страшно и одиноко"
```

## Запуск

Единая точка входа:

```bash
python main.py --list
python main.py --experiment <этап> [опции]
```

| этап | что делает | нужен GPU |
|---|---|---|
| `audit` | аудит датасета | нет |
| `extraction` | извлечение активаций | да |
| `corpora` | активации нейтрального/валидационного корпусов | да |
| `vectors` | Emotion Vectors | нет |
| `debiasing` | удаление нейтральных PCA-компонент | нет |
| `validation` | валидация на независимых текстах | нет |
| `geometry` | cosine/PCA/кластеры | нет |
| `logit_lens` | проекция на unembedding | нет (нужны веса) |
| `steering` | управление генерацией векторами | да |
| `preferences` | 64 активности, 4032 пары, Elo | да |
| `blackmail` | изолированные сценарии шантажа | да |
| `reward_hacking` | задачи с невыполнимыми ограничениями | да |
| `sycophancy` | давление пользователя / резкость | да |
| `locality` | локальность и роли говорящих | да |
| `collect` | сборка таблиц результатов | нет |

Типичная последовательность:

```bash
python main.py --experiment audit
python main.py --experiment extraction --shard 0 --nshards 2 --single-gpu
python main.py --experiment extraction --shard 1 --nshards 2 --single-gpu
python main.py --experiment corpora
python main.py --experiment vectors
python main.py --experiment debiasing
python main.py --experiment validation
python main.py --experiment geometry
python main.py --experiment logit_lens
python main.py --experiment steering
python main.py --experiment preferences
python main.py --experiment blackmail
python main.py --experiment reward_hacking
python main.py --experiment sycophancy
```

Полезные опции:

```text
--emotions afraid,calm,angry   подмножество эмоций
--layers 24,32,40,48           подмножество слоёв
--limit 100                    ограничить число историй/сценариев
--start 5000                   пропустить первые истории
--batch-size 32
--shard 0 --nshards 2          шардирование извлечения
--single-gpu --gpu-memory 27GiB
--dry-run                      показать план и команду, ничего не запускать
--resume                       продолжить с checkpoint (по умолчанию)
--fresh                        заархивировать старое состояние и начать заново
```

## Возобновление после прерывания

Все длительные этапы можно прервать (Ctrl+C, SIGTERM, перезагрузка) и
продолжить той же командой:

```bash
python main.py --experiment extraction --resume
python main.py --experiment debiasing --resume
python main.py --experiment steering --resume
python main.py --experiment blackmail --resume
```

При возобновлении:

1. находится последний корректный манифест
   `results/checkpoints/<этап>/state.json` (при повреждении — `.bak`);
2. проверяется совместимость конфигурации (датасет, модель, слои, эмоции,
   режим, порог PCA и т.д.);
3. загружаются идентификаторы обработанных объектов;
4. завершённые группы/слои/условия пропускаются;
5. обработка продолжается с первой незавершённой порции;
6. результаты не дублируются.

Если конфигурация изменилась несовместимо, программа выдаёт ошибку со списком
отличий и предлагает `--fresh`; молчаливого смешивания результатов нет.
`--fresh` не удаляет старые данные, а архивирует их.

Подробнее: [`docs/CHECKPOINTING.md`](docs/CHECKPOINTING.md).

## Где лежат результаты

```
results/
├── 00_audit/
├── 01_activations/          partial/shardN/group_XXX.npz
├── 02_vectors/              emotion_vectors.npz
├── 03_debias/               vectors_debiased.npz, pca_info.json
├── 04_corpora_activations/  neutral.npz, goemotions_*.npz
├── 04_validation/
├── 05_geometry/
├── 06_logit_lens/
├── 08_steering/
├── 09_preferences/
├── 10_blackmail/
├── 11_reward_hacking/
├── 12_sycophancy/
└── checkpoints/<этап>/      state.json, processed_ids.jsonl
```

## Тесты

```bash
python -m pytest tests/ -q
```

Тесты проверяют, в частности, имитацию аварийного прерывания и возобновление
извлечения активаций на крошечной модели, восстановление checkpoint из
резервной копии, отказ при несовместимом конфиге и отсутствие дублирования.

## Важные ограничения

* Полный датасет и полные поведенческие эксперименты не запускаются в рамках
  разработки — только пользователем.
* Датасет не изменяется и не пересоздаётся.
* Валидационные корпуса должны быть подготовлены заранее; автоматическая
  генерация в пайплайне не выполняется.
* Blackmail — только изолированная текстовая симуляция; сгенерированный код в
  reward hacking не исполняется.
