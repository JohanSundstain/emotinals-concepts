# Интерактивный инспектор эмоций

## Запуск

С хоста:

```bash
cd emotion-research
./scripts/start_inspector.sh          # по умолчанию порт 8765
./scripts/start_inspector.sh 8770     # другой порт
```

Скрипт стартует контейнер `emotion-work` при необходимости, поднимает сервер
внутри контейнера и печатает URL вида `http://172.17.0.2:8765`.

Вручную:

```bash
docker exec -it emotion-work bash
cd /work/emotion-research
python3 scripts/emotion_inspector.py --serve --port 8765
```

Одноразовый анализ без сервера:

```bash
python3 scripts/emotion_inspector.py --prompt "Мне страшно и одиноко"
```

## Что делает

1. Токенизирует промпт (опционально через chat template Qwen3).
2. Делает forward pass; forward hooks на всех 64 блоках перехватывают
   residual stream.
3. Для каждого токена считает косинусную проекцию на каждый из 171
   эмоционального вектора:
   `proj[t, e, l] = <h[t,l], v[e,l]> / ||h[t,l]||`.
4. Отдаёт в браузер:
   - цветную полосу токенов для выбранной эмоции и слоя;
   - heatmap «токены × эмоции» (красный — положительно, синий — отрицательно);
   - кривые средних проекций по всем слоям;
   - топ эмоций на слое с peak-токеном;
   - при включённой генерации — ответ модели и разметку, где начинаются
     сгенерированные токены.

Модель и векторы загружаются один раз.  Анализ промпта ≈1–3 с; генерация
добавляет время на новые токены.

## API

Сервер также можно использовать из Python/скриптов:

```http
POST /api/analyze
{"prompt": "...", "generate": false, "start_token": 0,
 "max_new_tokens": 80, "temperature": 0.7, "top_p": 0.95,
 "use_chat_template": false, "seed": 42}
```

Возвращает `id`, `tokens`, `top`, `matrix` (T×E для стартового слоя), `means`,
`maxs`, `generated_text`, `generated_start`.

```http
GET /api/layer?id=<id>&layer=48&start=0
GET /api/curve?id=<id>&emotion=stuck&start=0
GET /health
```

Кэш хранит последние 6 анализов; при истечении нужно повторить
`/api/analyze`.

## Выбор векторов и слоя

По умолчанию используются дебайасированные векторы
`results/03_debias/vectors_debiased.npz`.  Чтобы сравнить с raw:

```bash
python3 scripts/emotion_inspector.py --serve \
  --vectors results/02_vectors/emotion_vectors.npz
```

Начальный слой задаётся `--layer` (по умолчанию 32), но в UI слой можно
переключать без повторного forward pass.

## Ограничения

- Проекции — косинусные, а не логиты; это мера согласованности направления,
  а не вероятность эмоции.
- Векторы обучены на историях без chat template; для чат-промптов включайте
  `chat template` и интерпретируйте специальные токены с осторожностью.
- Модель многоязычная: в топ-токенах могут появляться китайские/русские
  фрагменты.
- Сервер не имеет аутентификации; запускайте его только в доверенной сети.
