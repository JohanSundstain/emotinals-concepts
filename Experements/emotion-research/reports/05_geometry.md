# Stage 5 — геометрия эмоционального пространства Qwen3-32B-FP8

Модули: `src/analysis/similarity.py`, `src/analysis/pca.py`, `src/analysis/clustering.py`,
`src/analysis/plots.py`; скрипт: `scripts/05_geometry.py`; тесты: `tests/test_analysis.py`.

Всё считается **на CPU** (numpy/scipy/sklearn/matplotlib), модель и GPU не используются.
Артефакты: `results/05_geometry/`, рисунки: `reports/figures/05_*.png`.

## 0. Статус прогонов

| прогон | вход | статус | где артефакты |
|---|---|---|---|
| `--synthetic` (демо на синтетике) | `make_synthetic_vectors(171, 64, 5120, 12 семейств)` | ✅ выполнен 2026-11-16 17:40 (NSK) | `results/05_geometry/synthetic_demo/`, рисунки `reports/figures/05_demo_synth_*.png` |
| реальный | `results/02_vectors/emotion_vectors.npz` + `results/03_debias/vectors_debiased.npz` | ⏳ ожидает артефакты Stage 2/3 (GPU занята extraction-ом) | `results/05_geometry/` после запуска команды из §7 |

Проверка готовности кода: `docker exec emotion-work python3 -m pytest tests/test_analysis.py -q`
→ **32 passed** (включая end-to-end прогон скрипта на маленькой синтетике и `--help`).

## 1. Входные данные и соглашения

* `results/02_vectors/emotion_vectors.npz` — `vectors` [E=171, L=64, D=5120],
  `emotion_means`, `global_mean`, `counts`, `emotion_names` (формат `docs/INTERFACES.md`).
* `results/03_debias/vectors_debiased.npz` — то же + `vectors_raw`.
  Если файл Stage 3 есть, анализ делается для **двух источников**:
  * `raw` = `vectors_raw` (центрированные векторы до PCA-дебайасинга),
  * `debiased` = `vectors` (после удаления главных bias-компонент).
  Если Stage 3 ещё нет, используется единственный источник из Stage 2 (`raw`).
* `vectors[e, l] = μ_{e,l} − μ_l`, где `l` — residual stream **после блока `l`**
  (`hidden_states[l+1]`, до финального RMSNorm). Это средний по историям вектор,
  а не активация отдельного токена — этим объясняется часть ограничений (§8).
* Имена эмоций берутся из `emotion_names` самого npz (авторитетно), иначе —
  `results/01_activations/emotion_names.json` / `data/emotions.json` /
  `/work/Dataset/emotion_dataset_generator/emotions.json` (171 эмоция, en + русские стемы).
* Семейства эмоций (для проверки синонимов) заданы курируемым списком
  `similarity.EMOTION_FAMILIES` (fear/anger/joy/sadness/calm/love/pride/shame/surprise/
  desire/tired/disgust) + список тесных синонимичных пар `similarity.SYNONYM_PAIRS`
  (afraid–scared–frightened–terrified, angry–mad–furious, calm–peaceful–serene и т.д.)
  + `ANTONYM_PAIRS` (afraid–safe, happy–sad, calm–angry, …). Для синтетических имён
  вида `fear_000` семейства выводятся автоматически из префикса.

## 2. Что и как измеряется

### 2.1 Cosine similarity по слоям
Для каждого слоя `l` — матрица `S[l, i, j] = cos(v_{i,l}, v_{j,l})` (171×171),
сохраняется полный стек `[64, 171, 171]` (`similarity_stack_<src>.npz`).
По ней:
* тепловые карты для ключевых слоёв + средняя по слоям матрица
  (упорядочены кластерами главного слоя, чтобы блоки были видны);
* дендрограмма (scipy, linkage=average, расстояние `1−cos`) на главном слое;
* граф ближайших соседей (networkx spring layout, `k=5`, порог `min_edge=0.2`;
  если в раннем слое все косинусы ниже порога, оставляются сильнейшие рёбра);
* топ-10 ближайших соседей для каждой эмоции на выбранных слоях и для
  усреднённой по слоям матрицы → `nearest_neighbors_<src>.csv`
  (столбцы: `layer, emotion, rank, neighbor, cosine`).

### 2.2 Синонимы и семейства
На каждом слое:
* `within_mean` — средний косинус пар внутри семейства; `between_mean` — вне;
  `within_minus_between` — ключевая величина («синонимы ближе случайных пар?»);
* `neighbor_family_purity` — доля k=10 ближайших соседей из того же семейства;
* `antonym_mean` — средний косинус курируемых антонимов; `random_pair_mean` — базовая
  линия по 200 случайным парам (фиксированный seed);
* отдельно по слоям — средний косинус `SYNONYM_PAIRS` против случайных пар.

### 2.3 PCA эмоционального пространства
Для каждого слоя — thin-SVD матрицы [171, 5120]:
* `explained_variance_ratio` считается **от полной дисперсии слоя** (сумма по всем
  `min(E,D)=171` сингулярным значениям), иначе `top10_cumulative` тривиально был бы 1;
* `pc1/pc2/pc3_ratio`, `top3_cumulative`, `top10_cumulative`, `total_variance`;
* `participation_ratio = (Σs²)²/Σs⁴` и `effective_rank_entropy = exp(H(s²))` —
  эффективная размерность эмоционального облака;
* проекции PC1–PC10 на главном слое (`pca_projection_<src>_layer<L>.npz`),
  2D (PC1–PC2) и 3D (PC1–PC3) визуализации.

### 2.4 Главный слой («средний» по структуре)
`--main-layer auto` (по умолчанию): выбирается слой с **максимальным silhouette
k-means(k=10)** по свежей кластеризации в пространстве топ-20 PC. Это прямая мера
«эмоциональной структурированности»; концентрация дисперсии (top-10 PC) менее надёжна,
т.к. в ранних слоях может отражать одну общую bias-компоненту, а не структуру эмоций.
Fallback — слой с максимальной `top10_cumulative`. Можно задать слой явно
`--main-layer 40`.

### 2.5 Кластеризация
* k-means в пространстве топ-`--n-cluster-pcs=20` PC главного слоя;
* фиксированное `k=10` → `clusters_<src>_layer<L>_k10.json`;
* скан `k=2..20`: inertia (elbow, эвристика максимального расстояния до хорды) и
  silhouette → `k_scan_*.png`, `k` из максимума silhouette сохраняется отдельным JSON,
  если отличается от 10;
* по слоям: `silhouette_fresh` (свежий k-means(k=10) в каждом слое),
  `silhouette_transfer` (метки главного слоя, переоценённые в каждом слое) и
  `ARI` между разбиениями слоя и главного слоя → `clustering_by_layer_<src>.csv`.
* 2D-эмбеддинг: UMAP, если установлен, иначе **t-SNE** (sklearn, perplexity≈30,
  init=pca, на топ-30 PC; для 171 точки быстро), fallback — PCA(2).
  В контейнере UMAP нет, используется t-SNE; метод фиксируется в имени файла и summary.
Кластеры сохраняются в JSON: `{k, silhouette, inertia, cluster_sizes, clusters: {id: [эмоции]}}`.

### 2.6 Метрики по слоям
`layer_stats_<src>.csv/json`: средний/медианный/σ норма векторов, `mean_pairwise_cosine`,
`mean_abs_cosine`, `max_abs_cosine`, `total_variance`, `top1_variance_share`,
`participation_ratio`, `effective_rank_entropy`. Рисунки:
`05_layer_stats_*.png`, `05_pca_variance_*.png`, `05_layer_silhouette_*.png`,
`05_ari_*.png`, `05_family_*.png`, `05_synonyms_*.png`.

## 3. Параметры по умолчанию

```
--layers 0,8,16,24,32,40,48,56,63        # детальные таблицы соседей
--fig-layers 0,16,32,40,56,63            # тепловые карты + mean
--main-layer auto                        # max silhouette свежего k-means
--n-pca-components 10 --n-cluster-pcs 20
--k 10 --k-range 2-20 --top-k-neighbors 10
--seed 0
--vectors results/02_vectors/emotion_vectors.npz
--debiased results/03_debias/vectors_debiased.npz
--out-dir results/05_geometry  --figures-dir reports/figures  --fig-prefix 05_
```
`--skip-figures` — без графики (быстрее на слабой машине).
Внутри скрипта BLAS/LAPACK ограничены 2 потоками (`OPENBLAS_NUM_THREADS=2`), т.к.
на общей машине дефолтное «по потоку на ядро» даёт жестокое oversubscription и
LAPACK-вызовы замедляются в десятки раз.

## 4. Артефакты (`results/05_geometry/`, по каждому источнику `<src>`)

| файл | содержание |
|---|---|
| `similarity_stack_<src>.npz` | `sim` [64,171,171] float32 + `layers`, `source` |
| `nearest_neighbors_<src>.csv` | топ-10 соседей для каждой эмоции на слоях из `--layers` и для mean-матрицы |
| `layer_stats_<src>.csv/.json` | метрики по слоям (§2.6) |
| `pca_summary_<src>.csv` | pc1–pc3, top3/top10 cumulative, PR, effective rank, total variance |
| `pca_variance_<src>.csv/.json` | объяснённая дисперсия по PC1..PC10 на каждом слое |
| `pca_projection_<src>_layer<L>.npz` | `coords` [171,10], `components`, `explained_variance_ratio`, `names` |
| `clusters_<src>_layer<L>_k10.json` | кластеры k=10 на главном слое |
| `clusters_<src>_layer<L>_bestk<K>.json` | кластеры при k из максимума silhouette (если ≠10) |
| `clustering_by_layer_<src>.csv` | `silhouette_fresh`, `silhouette_transfer`, `ARI`, inertia по слоям |
| `embedding2d_<src>_layer<L>_<method>.npz` | 2D-эмбеддинг (tsne/umap/pca) + метки кластеров |
| `family_stats_<src>.csv`, `family_analysis_<src>.json` | within/between, purity, антонимы, случайная база, состав семейств |
| `synonym_pairs_<src>.csv` | косинус каждой синонимичной пары по слоям |
| `summary.json` | сводка: главный слой и способ выбора, кластеры, метрики, список рисунков |
| `run_meta.json` | `experiment_id`, `started_at`, `finished_at`, `seed`, конфиг-снапшот, входы/формы, environment, git revision |
| `run.log` | stdout реального прогона (появляется при запуске из §7) |

Рисунки: `reports/figures/05_similarity_heatmap_<src>_layer<L>.png`,
`..._mean.png`, `05_dendrogram_<src>_layer<L>.png`, `05_graph_<src>_layer<L>.png`,
`05_pca2d/pca3d_<src>_layer<L>.png`, `05_tsne_<src>_layer<L>.png`,
`05_pca_variance_<src>.png`, `05_layer_stats_<src>.png`,
`05_layer_silhouette_<src>.png`, `05_ari_<src>.png`, `05_family_similarity_<src>.png`,
`05_family_purity_<src>.png`, `05_synonyms_<src>.png`, `05_k_scan_<src>_layer<L>.png`.
Синтетическое демо: те же имена с префиксом `05_demo_synth_`.

## 5. Результаты синтетического демо (проверка работоспособности, НЕ научный результат)

Демо на синтетике `171×64×5120`, 12 «семейств», генератор закладывает рост
семейственной структуры с глубиной (`results/05_geometry/synthetic_demo/`):

| метрика | raw | debiased |
|---|---|---|
| главный слой (auto) | 63 | 63 |
| silhouette k-means(k=10) на главном слое | 0.414 | 0.639 |
| k по максимуму silhouette / elbow | 12 / 12 | 12 / 12 |
| размеры кластеров (k=10) | 29,14,14,28,15,14,15,14,14,14 | 14,15,28,28,15,14,14,15,14,14 |
| within − between (главный слой) | +0.466 | +0.543 |
| kNN family purity (10 соседей) | 0.997 | 1.000 |
| purity в среднем по слоям | 0.211 | 0.319 |
| average PR / mean pairwise cosine | 30.7 / −0.006 | 151.5 / −0.006 |

Вывод демо: пайплайн end-to-end работает, заложенная структура восстанавливается
(блоки на тепловых картах, кластеры = семейства, purity→1 в поздних слоях,
синонимичные пары в синтетике отсутствуют, поэтому `synonym cos = nan` — ожидаемо,
т.к. имена синтетические `fear_000` и в `SYNONYM_PAIRS` не входят).
Абсолютные значения на синтетике не переносятся на модель.

## 6. Как читать реальные результаты (интерпретация)

* **Синонимы.** Смотреть `family_stats_*.csv` / `05_family_similarity_*.png`:
  рост `within_minus_between` с глубиной и `purity` » 1/(размер семейства) означает,
  что близкие по смыслу эмоции действительно сближаются в residual stream;
  провал на ранних слоях ожидаем (там представлены низкоуровневые/позиционные признаки).
* **Слои.** `silhouette_fresh` и `ARI` по слоям показывают, в каких слоях эмоциональное
  разбиение максимально выражено; в статье (Anthropic, 2026) структура усиливается
  к средним/поздним слоям. Если максимум приходится на последние слои — это нормально
  для mean-центрированных векторов, но проверять вместе с PR: падение PR и рост
  top-10 variance могут означать, что доминирует несколько общих направлений.
* **PCA.** `participation_ratio` = сколько «эффективных» независимых направлений
  в эмоциональном облаке; для 171 эмоции ожидаемо десятки. PC1–PC3 обычно смешивают
  валентность/возбуждение/доминантность — интерпретировать осторожно, по нагрузкам
  (`pca_projection_*.npz`) и ближайшим эмоциям полюсов.
* **Дебайасинг.** Сравнивать raw vs debiased: если кластеры/синонимы видны только в
  debiased, это аргумент, что raw-геометрия зашумлена общими bias-направлениями
  (именно это удаляет Stage 3). Число компонент дебайасинга берётся из
  `results/03_debias/pca_info.json` (попадает в `run_meta.json` как входные метаданные).
* **k.** Смотреть `05_k_scan_*.png`: если silhouette плавный и максимум на k=2–4,
  эмоциональное пространство на этом слое скорее одномерно (валентность);
  при k≈10–17 появляются содержательные группы.

## 7. Точные команды реального прогона (когда появятся артефакты Stage 2/3)

```bash
# 1) проверить наличие входов
docker exec emotion-work bash -c 'cd /work/emotion-research && ls -la results/02_vectors results/03_debias'

# 2) геометрия (CPU, ~1-3 мин; GPU не используется)
docker exec emotion-work bash -c 'cd /work/emotion-research && \
  python3 scripts/05_geometry.py \
    --vectors results/02_vectors/emotion_vectors.npz \
    --debiased results/03_debias/vectors_debiased.npz \
    --out-dir results/05_geometry --figures-dir reports/figures --fig-prefix 05_ \
    --layers 0,8,16,24,32,40,48,56,63 --fig-layers 0,16,32,40,56,63 \
    --main-layer auto --k 10 --k-range 2-20 \
    --n-pca-components 10 --n-cluster-pcs 20 --top-k-neighbors 10 --seed 0 \
    2>&1 | tee results/05_geometry/run.log'

# 3) если Stage 3 ещё нет — только по Stage 2 (источник будет один, "raw"):
docker exec emotion-work bash -c 'cd /work/emotion-research && \
  python3 scripts/05_geometry.py --vectors results/02_vectors/emotion_vectors.npz \
    --out-dir results/05_geometry --figures-dir reports/figures --fig-prefix 05_'
```

После прогона: `results/05_geometry/summary.json` (главный слой, кластеры, метрики),
`run_meta.json` (`"synthetic": false`), рисунки `reports/figures/05_*.png`.
Если входов нет — скрипт завершится с понятной ошибкой; для CPU-проверки используйте
`--synthetic` (см. §0).

**Автозапуск уже подготовлен.** Пока шла extraction-стадия, агент `geom` запустил в
контейнере фоновый watcher (pid в `results/05_geometry/watcher.log`), который:
1) ждёт стабильного (по размеру) появления `results/02_vectors/emotion_vectors.npz`;
2) ждёт до ~10 мин `results/03_debias/vectors_debiased.npz`, если его нет —
   запускает прогон только по Stage 2 (источник `raw`), а затем, если Stage 3
   появится в течение ~40 мин, перезапускает оба скрипта с `raw`+`debiased`;
3) выполняет команды из §7 (`05_geometry.py`, затем `06_logit_lens.py`), пишет stdout в
   `results/05_geometry/run.log` / `results/06_logit_lens/run.log`, а краткие итоги —
   в `results/05_geometry/watcher.log`; по завершении ставит маркер
   `results/05_geometry/REAL_RUN_DONE`.
После появления маркера отчёты (§5) обновляются вручную по `summary.json`.

## 8. Ограничения и риски

1. **Средние векторы, а не активации токенов.** Все метрики — про средние по историям
   векторы; дисперсия внутри эмоции отбрасывается. Это правильный уровень для «эмоциональных
   концептов», но не позволяет судить о токен-уровневой динамике (это Stage 6 logit lens).
2. **Нормы и косинусы зависят от центрирования.** `cos` инвариантен к масштабу, но
   центрирование (μ_e − μ_l) делает векторы «направлениями отклонения от среднего»;
   метрики норм интерпретировать только как масштаб эмоциональной компоненты.
3. **Семейства/синонимы — курируемый список.** Разбиение на семейства субъективно и
   неполно (171 эмоция → 12 групп, часть эмоций не входит); метрики — относительные,
   важны тренды по слоям и сравнение с random-базой, а не абсолютные значения.
4. **k-means** нестабилен на 171 точке в 5120-d; поэтому кластеризуем в топ-20 PC,
   фиксируем seed, сохраняем elbow+silhouette и ARI между слоями; при интерпретации
   смотреть несколько k.
5. **Главный слой** выбирается по silhouette k=10 — это эвристика; если структура
   многомасштабная, «главный» слой зависит от k. В summary сохраняется способ выбора.
6. **t-SNE** не сохраняет глобальные расстояния; UMAP в контейнере не установлен
   (fallback зафиксирован в имени файла). Для глобальной структуры надёжнее PCA/матрицы.
7. **Стоимость:** полный прогон — 64 SVD [171,5120] + 64 PCA(20) + k-means на слой,
   ~40 рисунков; на CPU ~1–3 мин при разумных потоках. Тепловые карты 171×171 при
   150 dpi читаемы, но подписи мелкие — для деталей использовать CSV/JSON.
8. **Имена эмоций** приходят из npz; если Stage 2 сохранит их в другом порядке/форме,
   индекс эмоции всё равно определяется порядком массива (интерфейс фиксирует сортировку).
9. Все рисунки — диагностика; научные выводы делать по CSV/JSON и `summary.json`.
