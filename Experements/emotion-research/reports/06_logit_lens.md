# Stage 6 — logit lens эмоциональных векторов Qwen3-32B-FP8

Модуль: `src/analysis/logit_lens.py`; скрипт: `scripts/06_logit_lens.py`;
тесты: `tests/test_analysis.py`.

Всё считается **на CPU**: safetensors читаются через mmap (`torch` используется только
для чтения/деквантизации тензоров на CPU), токенизатор грузится локально из
`/app/model`, GPU и vLLM не используются. Артефакты: `results/06_logit_lens/`,
рисунки: `reports/figures/06_*.png`.

## 0. Статус прогонов

| прогон | вход | статус | где артефакты |
|---|---|---|---|
| `--synthetic` (демо) | синтетические векторы `171×64×5120` + синтетический lm_head V=4096 | ✅ выполнен 2026-11-16 17:40 (NSK) | `results/06_logit_lens/synthetic_demo/`, рисунки `reports/figures/06_demo_synth_*.png` |
| **preflight (real lm_head)** | синтетические векторы + **реальный** lm_head V=151936 + реальный токенизатор | ✅ выполнен 2026-11-16 17:52 (NSK), 34.5 с | `results/06_logit_lens/preflight_real_lm_head/`, `06_preflight_*.png` |
| реальный | реальные `lm_head` (BF16) + токенизатор + `results/02_vectors|03_debias` | ⏳ ожидает артефакты Stage 2/3 | `results/06_logit_lens/` после команды из §7 |

Preflight — это проверка **всего полноразмерного CPU-пути** (реальный lm_head 151936×5120,
реальный токенизатор, 8 слоёв × 2 источника × 2 нормировки, 32 проекции, ранги по
151669 валидным id, декодирование токенов, 12 рисунков) на синтетических векторах.
Он не является научным результатом (векторы не настоящие), но подтверждает:
* загрузка `lm_head` BF16→float32: ~1.3 с; токенизатор: ~2.3 с;
* полный прогон: **34.5 с**, пик RAM ~3.4 ГБ (lm_head 3.1 ГБ + проекция/ z-score 2×104 МБ);
* реальные токены декодируются (в т.ч. CJK/байтовые — в таблицах видны как есть),
  padding-строки (id ≥ 151669) исключены, `n_emotion_words_tokenised=171/171`;
* в CSV/JSON — все 4 комбинации `variant × norm`.

Проверка реального чекпоинта **уже сделана на CPU** (без GPU, без загрузки модели):
`find_lm_head_spec("/app/model")` → `model-00007-of-00007.safetensors`,
`load_lm_head` → 1.3 с, `weight` [151936, 5120] float32, `model.norm.weight` [5120]
загружен; токенизатор — 2.3 с, `len(tokenizer)=151669`; проекция 3 векторов — 0.24 с.

Проверка кода: `docker exec emotion-work python3 -m pytest tests/test_analysis.py -q`
→ **32 passed** (включая end-to-end прогон скрипта на маленькой синтетике в режиме
FP8-квантованного lm_head и `--help`).

## 1. Важные факты о чекпоинте (проверено на `/app/model`)

1. **`lm_head.weight` — BF16, а не FP8.** В этом снапшоте FP8 block-wise (e4m3, 128×128)
   квантованы только линейные слои блоков (`*.weight_scale_inv` есть у q/k/v/o/gate/up/down),
   а `lm_head.weight` имеет `dtype=torch.bfloat16`, `shape=[151936, 5120]`, и
   **`lm_head.weight_scale_inv` отсутствует**. Поэтому в реальном прогоне lm_head
   деквантизация не нужна: он конвертируется BF16→float32 (~3.1 ГБ RAM, ~1.3 с).
2. **FP8-путь реализован и протестирован.** `logit_lens.load_lm_head` автоматически
   определяет `float8_e4m3fn` и наличие `*_scale_inv`, деквантизует блоками 128×128
   (`w_f32 = w_fp8 * scale_inv`, broadcast на блок) по чанкам, чтобы не держать лишние
   копии; функция `dequantize_fp8_blockwise` покрыта юнит-тестом, а демо-прогон
   `--synthetic --synthetic-quantized` проходит через тот же путь (синтетический
   lm_head хранится как `fp8_bits uint8 + scale_inv`). Если Лид подменит чекпоинт на
   полностью FP8 или будет смотреть FP8-тензоры блоков — код сработает без изменений.
3. **Токенизатор vs lm_head: 151669 vs 151936 id.** 267 «лишних» строк lm_head —
   padding/reserved embedding rows, которые токенизатор не может выдать. Они
   **исключаются** из таблиц top-токенов и из ранжирования (в `summary.json`:
   `n_valid_token_ids=151669`); иначе в топ могли бы попасть нечитаемые `<unused_*>`.
4. **Финальный RMSNorm.** Qwen3 применяет RMSNorm (`rms_norm_eps=1e-6`,
   `model.norm.weight`) к residual stream перед lm_head. Прямая проекция среднего
   вектора — приближение (см. §2.2), поэтому считаются два варианта.

## 2. Методика

### 2.1 Проекция на unembedding
`logits = v_norm @ W.T`, где `v` — эмоциональный вектор слоя `l` (средний по историям),
`W` — lm_head [151936, 5120]. Считается для **всех 171 эмоций**, обоих источников
(`raw`, `debiased`) и обоих вариантов нормировки. Проекция чанкуется по словарю
(`--vocab-chunk 32768`), чтобы пик памяти был ~200 МБ на слой, а не гигабайты.

### 2.2 Два варианта нормировки (важно!)
* `raw_projection` — `v @ W.T`, классический logit lens; **приблизителен**, т.к. модель
  перед lm_head нормирует активации, а мы проецируем ненормированное среднее;
* `final_rmsnorm` — `RMSNorm(v; model.norm.weight, eps=1e-6) @ W.T`; ближе к реальному
  вычислению, но всё ещё приближение: RMSNorm нелинейна, и «RMSNorm среднего» ≠
  «среднее RMSNorm».

Сохраняются **оба**; в markdown-таблицах по умолчанию `raw_projection`
(`--primary-norm`), в CSV/JSON — все четыре комбинации `variant × norm`.
Документируем это как главное ограничение метода.

### 2.3 Top-токены
Для каждой выбранной эмоции и слоя — **топ-20 усиленных** (`top_up`, максимальные
логиты) и **топ-20 подавленных** (`top_down`, минимальные логиты) токенов, с
`token_id`, строкой токена (декодирование токенизатором), `logit` и
`z = (logit − mean_vocab)/std_vocab` (z-score по словарю, для сравнения между слоями).
Спец-токены и невалидные id исключены. Выбранные эмоции по умолчанию:
`afraid, happy, angry, calm, desperate, sad, loving, proud, guilty, optimistic,
anxious, grateful, jealous, hopeful, lonely, ashamed, excited, relaxed, furious`.

### 2.4 Косинус «направление вектора × направления токенов эмоций»
Для каждой из 171 эмоции берутся варианты написания слова (`afraid`, ` afraid`,
`Afraid`, ` Afraid`), токенизируются; направление слова = нормированное среднее строк
lm_head для его сабтокенов. Считается `cos(v_e, d_word)` [слой, 171 эмоция, ~171 слово]
→ `emotion_token_cosines.npz/csv` и тепловая карта на главном слое. Это мера того,
насколько «своё» слово эмоции сонаправлено с её residual-вектором.

### 2.5 Ранг собственного слова и alignment
* **own-token rank**: для каждой эмоции и слоя ранг (1 = самый вероятный токен) лучшего
  из её сабтокенов среди `n_valid=151669` валидных; сохраняется ранг и
  `rank_percentile = rank / n_valid`. Это logit-lens-аналог «узнаёт ли модель эмоцию
  по своему вектору».
* **geometry alignment**: сравнение матрицы косинусов эмоционных векторов в residual
  stream [171×171] с матрицей косинусов направлений их слов в unembedding [171×171],
  корреляция Спирмена по верхнему треугольнику для каждого слоя
  (`alignment.csv`, `06_alignment_by_layer.png`). Отвечает на вопрос «согласована ли
  геометрия эмоций в residual stream с геометрией слов в unembedding».

### 2.6 Что мы НЕ делаем
Не запускаем forward модели (это Stage 7–12), не используем GPU, не меняем веса.
Logit lens применяется к средним векторам эмоций, а не к активациям конкретных промптов.

## 3. Параметры по умолчанию

```
--model-dir /app/model
--layers 8,16,24,32,40,48,56,63
--main-layer 40
--top-k 20
--final-norm both            # raw_projection + final_rmsnorm
--primary-norm raw_projection
--vocab-chunk 32768
--emotions "afraid,happy,angry,calm,desperate,sad,loving,proud,guilty,optimistic,anxious,grateful,jealous,hopeful,lonely,ashamed,excited,relaxed,furious"
--vectors results/02_vectors/emotion_vectors.npz
--debiased results/03_debias/vectors_debiased.npz
--out-dir results/06_logit_lens --figures-dir reports/figures --fig-prefix 06_
--seed 0
```
Внутри скрипта `OPENBLAS_NUM_THREADS=4` (проекция — один большой gemm на чанк;
на общей машине дефолт «по потоку на ядро» вреден).

## 4. Артефакты (`results/06_logit_lens/`)

| файл | содержание |
|---|---|
| `top_tokens.json` | вложенно `{variant: {norm: {layer: {emotion: {top_up:[...], top_down:[...]}}}}}`; каждый токен — `rank, token, id, logit, z, is_special` |
| `top_tokens_up.csv` / `top_tokens_down.csv` | те же данные в long-format (variant,norm,layer,emotion,rank,direction,token_id,token,logit,z) |
| `own_token_rank.csv` | для всех 171 эмоций: ранг, `rank_percentile`, logit, z, сам токен, признак «выбранная» |
| `layer_summary.csv` | по (variant,norm,layer): mean/std логитов, медиана и среднее rank percentile (все эмоции и выбранные), средний z своего токена |
| `alignment.csv` | Спирмен между геометрией residual stream и unembedding по слоям |
| `emotion_token_cosines.npz` | `cos` [len(layers), 171, n_words] + `row_names`, `col_names`, `layers` |
| `emotion_token_cosines.csv` | long-format косинусов (все 171×~171×слои) |
| `tables.md` | markdown-таблицы: alignment, rank percentile по эмоциям×слоям, топ-5 up/down на каждом слое для 19 выбранных эмоций |
| `summary.json` | сводка (unembedding meta, норм-варианты, alignment, own-token метрики, пути артефактов) |
| `run_meta.json` | `experiment_id`, timestamps, seed, конфиг-снапшот, входы/формы, environment |
| `run.log` | stdout реального прогона (появляется при запуске из §7) |

Рисунки: `reports/figures/06_alignment_by_layer.png`,
`06_own_token_rank_<variant>_<norm>.png`, `06_own_token_logit_<variant>_<norm>.png`,
`06_selected_own_rank_<variant>_<norm>.png`,
`06_own_rank_heatmap_<variant>_<norm>.png`,
`06_emotion_token_cosine_<variant>_layer<L>.png`.
Синтетическое демо: те же имена с префиксом `06_demo_synth_`.

## 5. Результаты синтетического демо (проверка работоспособности, НЕ научный результат)

Демо: синтетические векторы `171×64×5120` + синтетический lm_head V=4096, у которого
строки токенов-эмоций намеренно смешаны с векторами эмоций на слое 40
(`embed_strength=0.6`), поэтому «своё» слово должно выигрывать на слое ~40
(`results/06_logit_lens/synthetic_demo/`):

| метрика | raw | debiased |
|---|---|---|
| mean Spearman(геометрия residual, геометрия токенов) | 0.007 (best layer 56: 0.020) | 0.020 (best layer 40: 0.160) |
| медиана own-token rank percentile на слое 40 | 0.0002 | 0.0002 |
| размер `top_tokens.json` / число записей | 19 эмоций × 8 слоёв × 2 варианта × 2 норм | — |
| рисунков | 12 | — |

Демо подтверждает: скрипт читает реальные по форме артефакты, обе нормировки считаются,
таблицы/JSON/CSV/рисунки создаются; на слое 40 своё слово эмоции попадает в топ-1
(перцентиль 0.0002 = 1/4096), как и заложено генератором. Alignment мал, т.к.
синтетический lm_head содержит лишь 171 «осмысленный» токен из 4096 — на реальном
unembedding ожидается иная картина (сравнивать слои между собой, а не абсолют).

## 6. Точные команды реального прогона (когда появятся артефакты Stage 2/3)

```bash
# 0) предусловия: реальный lm_head + токенизатор доступны всегда; нужны векторы
docker exec emotion-work bash -c 'cd /work/emotion-research && ls -la results/02_vectors results/03_debias'

# 1) logit lens (CPU; ~2-4 мин; GPU/модель не загружаются)
docker exec emotion-work bash -c 'cd /work/emotion-research && \
  python3 scripts/06_logit_lens.py \
    --model-dir /app/model \
    --vectors results/02_vectors/emotion_vectors.npz \
    --debiased results/03_debias/vectors_debiased.npz \
    --out-dir results/06_logit_lens --figures-dir reports/figures --fig-prefix 06_ \
    --layers 8,16,24,32,40,48,56,63 --main-layer 40 --top-k 20 \
    --final-norm both --primary-norm raw_projection --vocab-chunk 32768 --seed 0 \
    2>&1 | tee results/06_logit_lens/run.log'

# 2) если Stage 3 ещё нет — только raw-векторы из Stage 2 (вариант "raw"):
docker exec emotion-work bash -c 'cd /work/emotion-research && \
  python3 scripts/06_logit_lens.py --vectors results/02_vectors/emotion_vectors.npz \
    --out-dir results/06_logit_lens --figures-dir reports/figures --fig-prefix 06_'

# 3) проверить, что прогон реальный, а не демо:
docker exec emotion-work bash -c 'cd /work/emotion-research && \
  python3 -c "import json;m=json.load(open(\"results/06_logit_lens/run_meta.json\"));print(m[\"synthetic\"], m[\"inputs\"][\"unembedding\"])"'
```

Ожидаемая стоимость реального прогона: загрузка lm_head ~1.3 с + токенизатор ~2.3 с;
32 проекции ([171×5120]×[5120×151936] = 266 GFLOP каждая при 4 BLAS-потоках ~0.7–1.5 с)
→ ~1–2 мин; плюс top-k/ранги/декодирование и ~10 рисунков. Preflight на реальном
lm_head (те же 32 проекции) занял **34.5 с**, так что реальный прогон ожидается ~1 мин.
Пик RAM: lm_head float32 3.1 ГБ + проекция 104 МБ + z-scores 104 МБ (на 28-ядерной
машине с 120+ ГБ это безопасно).

**Автозапуск уже подготовлен.** Агент `geom` запустил в контейнере фоновый watcher
(`results/05_geometry/watcher.log`), который после появления стабильных
`results/02_vectors/emotion_vectors.npz` (+ `results/03_debias/vectors_debiased.npz`,
если он готов) сам выполнит `05_geometry.py`, затем `06_logit_lens.py` с параметрами
из §7 (логи — в `results/05_geometry/run.log`, `results/06_logit_lens/run.log`,
маркер завершения — `results/05_geometry/REAL_RUN_DONE`). Отчёты обновляются по
`summary.json` после реального прогона.

## 7. Ограничения и риски

1. **Приблизительность logit lens** (главное): векторы — средние по историям, а
   RMSNorm нелинейна; `raw_projection` и `final_rmsnorm` — две разные аппроксимации,
   ни одна не равна логитам реального forward. Абсолютные z-логиты между слоями
   сравнивать нельзя, допустимо сравнивать ранги/топы и тренды.
2. **Порядок «усиленные/подавленные»** — относительно среднего по словарю (z-score);
   если у эмоционального вектора большая норма, сырые логиты будут большими, поэтому
   в таблицах и графиках используем z и rank percentile.
3. **Одно слово — не концепт.** Косинус с направлением слова эмоции — лишь один
   зонд; для эмоций, у которых слово многотоковое (`self-confident`, `grief-stricken`,
   `at ease`, `worn out`), направление = среднее сабтокенов, что размывает сигнал.
   Русские стемы (`data/emotions.json`) для logit lens не годятся (это не слова);
   их можно проверять отдельно через мультиязычные поверхностные формы.
4. **Токенизация и id.** Токенизатор 151669 id; строки lm_head ≥152...—220 — padding,
   исключены. Декодирование «битых» байтовых токенов может давать `�`/пустые строки —
   в CSV они попадут как есть (для научных таблиц смотреть токены с осмысленным текстом).
5. **Spearman alignment** зависит от выбора поверхностных форм слов и агрегации
   сабтокенов; это диагностика, а не «истинная согласованность».
6. **Память/время:** lm_head float32 3.1 ГБ, проекции считаются для всех 171 эмоций
   (это нужно для рангов и alignment) — на слабой машине можно уменьшить
   `--layers` (меньше проекций) и `--final-norm raw` (вдвое меньше проекций).
7. **Не менять веса/модель.** Всё read-only по `/app/model`; GPU не задействуется,
   поэтому прогон можно делать параллельно с extraction-ом (CPU/диск), но лучше не в
   момент пиковой нагрузки — проекции упираются в CPU.
8. Если `emotion_names` в npz не совпадут с английскими именами из `data/emotions.json`,
   косинусы «вектор × слово» для несовпавших эмоций не посчитаются (в
   `summary.unembedding.n_emotion_words_tokenised` видно, сколько слов найдено);
   имена в токенах берутся из `emotion_meta_by_name()` по полю `en`.
