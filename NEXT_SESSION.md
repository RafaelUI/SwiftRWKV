# NEXT_SESSION — SwiftRWKV

Рабочая записка по SwiftRWKV — переносу `rwkv-metal` (Python/MLX) в Swift и
работам над ним. Здесь только то, что действует сейчас: правила, что есть, что
доказано, что открыто. История сессий 03.08–25.10 целиком (дословно, как была
записка до чистки 25.10) — [docs/LOG-NEXT_SESSION-до-25.10.md](./docs/LOG-NEXT_SESSION-до-25.10.md);
пункты, на которые ниже ссылки «п. N», — там. Общая записка проекта —
`~/Develop/rwkv-quant/NEXT_SESSION.md`; статья — `rwkv-quant/docs/ARTICLE-1.md`
(раздел 15 — дообучение и state-tuning). Дизайн — [ARCHITECTURE.md](./ARCHITECTURE.md),
пользовательская документация — [docs/](./docs) (на английском, примеры
проверяются `Scripts/check_docs.sh`).

## Правила работы (Алексей)

- Не пушить без его слова. Коммиты — с атрибуцией, по одному смысловому
  изменению. В rwkv-metal — без `git commit -a`; два удалённых файла
  `runs/ru60m_curriculum/*` не трогать.
- Удалять навсегда — только Алексей; мы перемещаем в Корзину (`trash`).
- Не строить и не гонять тесты, пока идёт замер СКОРОСТИ или ПАМЯТИ. Замеры
  качества от этого не зависят.
- Гейт на каждую правку библиотеки: свойства + мутации (`Scripts/mutate.sh`,
  скрипты `Scripts/mutations_*.sh`); побитные отпечатки до и после там, где
  выход не должен меняться; равносильного мутанта — заменить осмысленным и
  записать почему; мутация, подстроки которой нет в коде (или она не
  единственна), — не «поймана», а сломана; перед `--skip-build` после
  `mutate.sh` — пересобрать.
- Эталон для любого изменения состава батча — автоград на ТОМ ЖЕ составе.
- Память: пик всего процесса и ДЕЛЬТА свопа за прогон; прогон под свопом
  недействителен. Скорость: плечи вперемежку (отдельные процессы, пауза).
  Качество: не меньше 3 сидов и парный бутстрэп.
- Данные — только в `~/Develop/swr_bench_keep/`, не в `/tmp`.
- Долгие задачи — `~/Develop/swr_bench_keep/w1014/bg.sh <метка> "<команда>"`;
  лог `bg_<метка>.log`, в конце `EXIT <код>`; после — `launchctl bootout
  gui/$(id -u)/com.swr.<метка>`.
- Клиент MCP рвёт вызов через ~4 минуты: в одной команде не больше `sleep 50`;
  долгое ждать по таймеру (send_later), не цепочкой sleep. Если MCP перестал
  отвечать — остановиться, сказать Алексею, действия не повторять; сначала
  проверить, применились ли они.
- Работать без отчётов, пока не нужно решение Алексея. Писать ему по-русски.
- Тесты паритета с Python и тесты точных тождеств путей выставляют
  `castWKVOutputToComputeDType = false` явно (эталоны сняты без приведения).
- `swift test` — debug; любой замер скорости — только `-c release`.

## 12.12 — что пришло из rwkv-metal 0.5.0 (перенос — следующая сессия)

Промт — [NEXT_SESSION_PROMPT.md](./NEXT_SESSION_PROMPT.md). Коротко:
- rwkv-metal 0.5.0 считает затухание w в fp32 внутри ядра (`W_IN_KERNEL`, умолчание): прежде w
  округлялся к типу модели, в bf16 ~40% значений — ровно 1.0. Здесь то же округление
  (`RWKVBlock.swift:210`, `X070Backbone.swift:1182`, `X070Generation.swift:283`) — переносить,
  решение Алексея: включать. До переноса эталоны паритета снимать с `RWKV_W_IN_KERNEL=0`.
- Замер для декода: после ReLU² в FFN ~84% нулей на токен (0.1B/0.4B/1.5B) — разреженная
  down-проекция.
- rwkv-metal теперь читает и пишет `.pth` RWKV-PEFT (`model/official_state.py`) в той же
  раскладке, что `PEFTStateFile` (без транспонирования); есть упаковка документов (`doc_start`),
  обратный проход кусками по T (`t_chunk`), веса лосса по токенам.

## 12.12 — разреженный FFN на декоде: замеры (задача 2 промта, начало)

- Доля нулей после ReLU на ПУТИ ДЕКОДА (`FFNSparsityDump`, 512 токенов docs/*.md): 0.1B
  плотная 0.848 (по слоям 0.77–0.97), 1.5B g1l `.rwkvq` 0.848 (0.70–0.98, p5 0.796), 2.9B g1l
  0.876 (0.70–0.99); «мёртвых» на 512 токенах 0.9–3.6 % (на коротком окне завышено).
- Обе g1l `.rwkvq` — sb6 (compression); `ffn.value` 4 бита (без qh), 144 Б на суперблок 256
  (коды 128, qs/qm 12, d/dm 4); все 144 проекции шага 1.5B идут ядром sb6-GEMV.
- Цена на декоде (абляция `decode-bench --skip-cmix-value|--skip-cmix-key`, release, плечи
  отдельными процессами, своп +0), мс/ток всё / без key / без value: 1.5B 13.39 / 10.48 / 7.72,
  2.9B 25.52 / 17.51 / 12.34. **«Без value» убирает и key** (ленивый граф: relu(key) больше
  не нужен) — проверено: «без value» = «без key и value» (1.5B 7.79 против 7.73…8.00, 2.9B
  12.41…12.53 против 12.32…12.42). Отсюда cmix целиком 5.67 / 13.18 мс, key 2.90 / 8.01,
  **value 2.77 / 5.17 мс (21 % / 20 % шага)** — как в записке rwkv-quant 19.09 (1.5B key
  2.97, value 2.85). 0.1B плотная: cmix целиком 17 % (5.36 → 4.47). Первоначальный вывод
  «value 42–49 %, ~3 мс вне ядра» — ошибка абляции.
- (NSG, RS) ядра sb6 на выход НЕ влияют (порядок сложения на строку тот же) — проверено
  побитно на всех формах и сквозным top-1. Декод целиком (2 раунда): (2,2) на всех формах кроме
  головы — 1.5B 13.36…13.68 → 12.63…12.68, 2.9B 24.2…25.5 → 22.9…23.1 (−5…−10 %); только value
  (4,2)/(2,2) — ~−1.5 %. Пока за `rwkvqSb6GEMVConfigOverride` / `--sb6-cfg`, умолчание прежнее.
- **(2, 2) — умолчание** sb6 и sym (кроме головы), коммит edc8cb5: декод 1.5B 13.29 → 12.53,
  2.9B 25.6 → 24.3, 7B 52.6 → 50.9, 0.1B sb6 2.68 → 2.61, 0.1B sym 2.99 → 2.91 мс/ток; голова
  на (2, 2) на 0.1B sb6 хуже (+3.6 %). Гейт побитной независимости — все тензоры обоих пресетов
  и фьюз r/k/v; `Scripts/mutations_gemv_config.sh` 11 из 11.
- Премисса разреженного value, синтетика (`decode-bench --sparse-value-bench 0.85`, нули
  независимы, 85 %; раскладка по каналам: коды [IN, OUT/8] uint32, масштабы [NB, OUT], d/dm
  [NSB, OUT]; simd_ballot по блоку 32, split-K, частичные суммы + sum; цепочкой, связка
  вычтена): 1.5B 2048×8192 плотное (2, 2) 102 мкс → разреженное 57 мкс (KS=32, NSG=1),
  2.9B 161 → 98 мкс. На токен −1.1 мс (1.5B, ~9 %) и −2.0 мс (2.9B, ~8 %). Отн. ошибка к
  плотному < 1e-5 (не побитно). Ядро не доведено (масштабы по 8 подряд на дорожку, d/dm на
  каждый блок; идеал по байтам ~37 мкс на 1.5B).
- Перекладка value по каналам (те же коды, без переквантования) при 85 % нулей читала бы
  ~24 % байтов value (масштабы блоков 32 нужны почти все). С постоянной зависимого запуска
  ~17 мкс (rwkv-quant 19.09) оценка: value 2.77 → ~1.0 мс на 1.5B (−1.8 мс, ~13 %), 5.17 →
  ~1.65 на 2.9B (−3.5 мс, ~14 %). Решение Алексея — дальше.

## 12.12 — затухание w в fp32 перенесено (задача 1 промта)

- `WKVDecay` (`WKVDecay.swift`): `.rounded` — прежнее (w в fp32, затем к типу модели),
  `.fp32` — операциями MLX без округления, `.inKernel` — **умолчание** (решение Алексея):
  числа те же, что `.fp32`, но в обучаемое ядро идёт СЫРОЕ значение, w = exp(−e^−½·σ) и
  dw/draw считает ядро (`wkv7TrainWithState(…, wRaw:)`, прямое и оба обратных; паддинг
  сырым `WKV7_W_RAW_PAD = −60` → w = 1.0 ровно). Остальные пути (замороженное ядро,
  развёрнутый шаг, декод) — w в fp32 операциями MLX, как в rwkv-metal. Свойство
  `X070Backbone.wkvDecay` (запись поднимает `stepVersion` — собранный шаг пересобирается) и
  `RWKVBlock.wkvDecay`; протокол контекста — с умолчанием `.inKernel`.
- Побитно (снимок `WDecayDump`, bf16/fp16/fp32, 135 тензоров: проход, маска, обучаемое ядро
  с градиентом LoRA, префилл и шаги, отдельный блок): `.rounded` = код до правки ровно;
  `.inKernel` = `.fp32` везде, кроме градиента по сырому значению (порядок умножений цепного
  правила, отн. ~1e-7); на fp32-модели `.fp32` = прежнее. Сигмоида в ядре — формула MLX с
  `precise::exp`; пользовательские ядра MLX собираются без fast-math (`metal::exp` там тот же).
- Гейты: `WKVDecayTests` (6), `Scripts/mutations_wkv_decay.sh` (32 из 32). Равносильный мутант
  «exp не precise» заменён наивной сигмоидой. Сырое ядро видно только счётчиком
  `wkv7TrainRawLaunches` (числа те же) — на нём мутация «сырое не идёт в ядро».
- Эталоны паритета пересобраны rwkv-metal 0.5.0 (`.venv-mlx0325`, `W_IN_KERNEL=1`):
  reference_0.1b, block_ref, embedding_ref, rwkvq_model_ref, rwkvq2_{reduction,compression}
  (_model и .json); старые — `swr_bench_keep/w1212/fixtures_old/`. MLX 0.31.2 → 0.32.5 эталон
  НЕ меняет (с `W_IN_KERNEL=0` — побитно старый); сдвиг от w: 0.1B bf16 отн. ~2e-3 по логитам,
  голова реранкера h2 до 7.8e-2 по скорам, `.rwkvq` 1e-4…1e-3. `rwkvq2_0p4b_*_logits` не
  пересобран: `0p4b_*.rwkvq` на диске нет (тест и так пропускается). Тесты паритета с
  `castWKVOutputToComputeDType = false` ставят и `wkvDecay = .inKernel` явно (X070Parity,
  EmbeddingParity, RwkvqBase).
- Замер (release, плечи отдельными процессами по кругу, пауза 20 с, 3 раунда, своп +0):
  0.1B bf16 — префилл 512 и декод одинаковы в шуме (внутри раунда ±2 %); пик GPU шага LoRA
  (T = 512, все слои, без чекпоинта) `inKernel` 1.565–1.570 ГБ, `fp32` 1.591–1.596, `rounded`
  1.583. 1.5B `.rwkvq` — префилл 660 мс, декод 13.5 мс/ток во всех плечах, top-1 одинаков.
  Режим `decode-bench --wdecay-bench <модель> --arm … [--wdecay-train]`, скрипт
  `swr_bench_keep/w1212/wdecay_ab.sh`.
- Полный прогон: 731 тест, 8 пропущено, 7 падений в 6 тестах — пять прежних порогов из ревью 11.11
  (RwkvqDownstream, RwkvqModel ×2, RwkvqQuantReference ×2) и НОВЫЙ
  `EmbeddingSequentialTests.testQueriesOnlyGradientsMatchAutograd` (сдвиг состояния слоя 0,
  куски по 16 и GradCache по 2: 2.1e-3 / 2.6e-4 при пороге 1e-5). При `.rounded` зелёный, при
  `.fp32` и `.inKernel` — те же числа; в fp32-модели при `.fp32` зелёный. Причина — шум bf16:
  матмулы на другом числе строк дают другое сырое значение в младшем бите, округление w его
  гасило. **Решение Алексея**, как чинить (пока красный).
- `swr_bench_keep/` не было, `w1014/bg.sh` нет — заведены `swr_bench_keep/w1212/` и `bg.sh`
  (копия `WKV-kvant/work_1115/bg.sh`).

## 07–08.12 — нарезка префилла, барьер по слоям, кэш снимков, режим малой памяти (выпуск 0.4.2)

- **Причина раздувания** (Synapse, 2.9B `.rwkvq`): `prefill` шёл одним
  параллельным проходом — пик ≈ 0.7 МБ/токен + ~0.42 ГБ постоянной части
  (T=4096: +3.7 ГБ), и всё это оставалось в кэше буферов MLX до
  `clearCache()` после ответа. Плюс Synapse каждый ход читал всю историю с
  нуля (`RWKVState(cfg:)` на каждый запрос). Постоянная часть — плотные
  копии квантованных матриц нескольких слоёв разом (граф уходит целиком).
- `prefillChunkTokens` (по умолчанию 0 — побитно прежнее): кусками, остаток
  последним; в режиме > 0 — барьер после каждого слоя
  (`bodyWithState(…, evalEachLayer:)`, internal) и без собранного префилла.
  Явного `eval` между кусками нет: граф и так считается кусок за куском
  (с ним и без — пик тот же, без него ~1% быстрее). Замеры (2.9B, T=2048,
  отдельные процессы, два круга, своп +0), пик сверх весов / скорость:
  целиком +2100 МБ / 400; кусками с барьером 512 — +657 / 369, 256 — +405 /
  346…361, 128 — +279 / 320; T=4096 кусками 256 — те же +405; промпт 16
  токенов +419 → +148…168 МБ, но 0.19 → 0.21 с (ожидание GPU на слой). Родной контейнер
  (`useNativeKernel`) хуже: веса +160 МБ, префилл −10%.
- Поведение модели нарезка не меняет: 2.9B fp16, реальный текст 2048
  токенов — логиты 3–4e-4 отн. от прохода целиком, KL ~1e-6, 200 жадных
  токенов совпадают при кусках 16…1024, от длины куска не растёт.
- `PrefixStateCache` + `resume(_:from:checkpoints:state:)`: самый длинный
  снимок, чьи ТОКЕНЫ — собственный префикс промпта (жадный токенизатор:
  строки не годятся), дочитывание до точек со снимками, LRU, чужая модель
  или другой `stepVersion` — не находятся и вычищаются при записи.
- `enableLowMemoryMode(chunkTokens:bufferCacheLimit:)` (`LowMemory.swift`):
  нарезка + потолок кэша буферов MLX (на весь процесс, 256 МБ по умолчанию;
  прежний возвращается). Замер (2.9B, 2048 + 64 шага декода, два круга,
  своп +0), память процесса после декода: целиком без потолка 4577 МБ,
  1 ГБ — 3258, 256 МБ — 2495, 0 — 2249; кусками 256 — 2751 / 2497 / 2249.
  Декод от потолка не зависит (37…39 ток/с), префилл — только при 0 (−4…6%).
- `PrefixStateCache` — класс под замком (`@unchecked Sendable`): поиск и
  запись сериализованы, префилл между точками — вне замка; снимки при записи
  вычисляются. Модель по-прежнему — одна генерация за раз.
- Гейты: `PrefillChunkTests` (13), `Scripts/mutations_prefill_chunk.sh` (26);
  в `mutations_prefill_continue.sh` две подстроки обновлены под новый код.
  Мутации: 26 из 26, `mutations_prefill_continue.sh` — 13 из 13. Гонку
  без замка тест ловит нагрузкой (4000 параллельных записей и поисков) —
  вероятностно (поймана 3 прогона из 3). Тест
  барьера — на 1.5B `.rwkvq` из `~/Develop/tests` (16 токенов: 403 → 108 МБ);
  на 0.1B разница 20…29 против 16…18 МБ и плавает — там ненадёжно. Полный
  прогон: 724 теста, 7 пропущено, 6 красных — те же шесть, `check_docs` зелёный.
  Данные и замерщик — `WKV-kvant/work_1207/` (`prefillmem/`).
- Synapse ещё не переведён на 0.4.2 (`enableLowMemoryMode`, `resume` с точкой
  снимка на `contextText(messages)`).
- **Открыто (MLX):** вышли MLX v0.32.5 (pip) и mlx-swift 0.33.0 (MLX 0.32.4);
  0.33.0, вероятно, ломает сборку SwiftRWKV (`compile` и `CustomFunction`
  требуют `@Sendable`), а `from: "0.31.4"` её пускает. Верхние границы
  (`upToNextMinor` здесь, `mlx<0.32` в rwkv-metal) Алексей отложил. Промпт
  разведки на rwkv-metal — `WKV-kvant/work_1207/PROMPT_mlx_0.32.5.md`.

## 14.11 — `prefill` продолжает состояние (ревью 11.11, п. 3.1)

- До 14.11 `prefill` ПЕРЕЗАПИСЫВАЛ `state`, и второй ход `generate` с
  состоянием первого считался с нуля (логиты побитно как с пустого
  состояния); пример снимка из `docs/Inference.md` не работал, тест снимка
  сравнивал путь сам с собой. Теперь `prefill` передаёт `state` в
  `bodyWithState(…, state:)`. Начало последовательности — по ЗНАЧЕНИЯМ
  (`isSequenceStart`): одни нули в любом типе либо ровно `startState()`
  при действующем подключённом; с них путь прежний — дамп 3448 массивов
  (логиты + состояние: крошечная модель fp32/bf16/fp16, 0.1B fp32/bf16,
  0.1B REDUCTION/COMPRESSION; с подключённым и без; собранный префилл;
  `generate` жадно и с температурой, с конвейером и без) побитно до = после.
  Почему нужно и второе условие: на `.rwkvq` явное продолжение со
  `startState()` расходится с прямым путём на 5e-4 в логитах (сдвиги в
  типе весов против fp32), под собранным префиллом — на 3.8e-6.
- Продолжение — обычным параллельным проходом (собранный — только с начала).
- Цена сверки «начало ли» — одно чтение с GPU: A/B prefill с нулевого
  состояния (отдельные процессы вперемежку, 4 раунда, медиана 9, своп +0)
  без подсказки дал +1.65 / +2.27 мс на 1.5B (T 16 / 512) и +2.87 / +2.27 мс
  на 2.9B COMPRESSION, знак один во всех раундах. Поэтому подсказка
  `RWKVState.knownZero`: ставится в `init(cfg:)`, снимается любой записью
  в `wkv` / `tmixPrev` / `cmixPrev` (didSet), решают по-прежнему значения.
  С ней: 0.1B +0.12 / −0.18, 1.5B −0.47 / +0.25, 2.9B −0.10 / −0.46 мс —
  шум. Сверку по-прежнему платят продолжение и `startState()` с
  подключённым состоянием (~2 мс на 1.5B–2.9B).
- Гейты: `PrefillContinuationTests` (7: против `step` по шагам — fp32
  1.9e-7, bf16 8.6e-5, fp16 3.9e-7 в логитах; старт с нуля дальше на
  1.6e-2…3.5e-2; начало побитно прежним путём; NaN — не начало; под
  `withoutInitialState` `startState()` продолжается явно; второй ход
  `generate` = ручной цикл), `testGenerateResumesFromSnapshot` — теперь
  против эталона по шагам (3.5e-7 против 7e-3 у старта с нуля, fp32).
  Мутации `Scripts/mutations_prefill_continue.sh` — 13 из 13 пойманы;
  `mutations_snapshot.sh` — 7 из 7.
- Полный прогон: 711 тестов (без временных дампов), 7 пропущено, 6 красных — те же шесть
  порогов под пересобранные фикстуры, что в ревью 11.11 (раздел 5;
  решение за Алексеем), новых красных нет.
- **Устаревшее в `mutations_decode.sh` (не трогал, до этой правки так же):**
  три мутации «Проекции» не применяются (подстрок в коде нет), «первая
  остаточная связь не нормируется» не ловится — она в `stepEager`, а тесты
  идут собранным шагом (`useCompiledStep = true` по умолчанию).
- Фикстура `.testdata/world_0.1b_x070.safetensors` пересобрана из `.pth`
  (sha256 исходника сошёлся; md5 файла = копии в Synapse/Models/rwkv7-0.1b).
- `swr_bench_keep/` на диске нет; данные этой сессии — `WKV-kvant/work_1114/`.

## Состояние на 25.10 (вечер)

**Тесты:** 694 (шесть пропускаются — ручные дампы и замеры: «Снимок
бэкбона», `PartialFinetuneDump`, `RwkvqLegacyDump`, `RwkvqLoadDump`,
`StateCastDump`, `PEFTStateCrossCheck`), все зелёные; `check_docs` — 51
пример собирается. Чистый клон собирается (`swift build --build-tests`).

**Тег `v0.4.0` поставлен и запушен 25.10** (по слову Алексея; заметки —
`swr_bench_keep/w1025/release_0.4.0.md`, они же в теге). Все три репозитория
запушены, незапушенного нет; резервные копии — `swr_bench_keep/backup/*.bundle`.
**CI зелёный** (`.github/workflows/build.yml`, macos-15, Xcode 26.3 / Swift
6.2.4): сборка библиотеки, исполняемых целей, тестов и `check_docs`; тесты на
раннере не гоняются (нет Metal). Версия Xcode — аннотацией-заметкой, ошибки
сборки — одной аннотацией: читаются через
`api.github.com/repos/RafaelUI/SwiftRWKV/check-runs/<job>/annotations` без входа.

**Сделано 25.10 после пуша** (подробно — коммиты и docs):
- отпечаток базы (`base_fingerprint`) в кэше пар и индексе реранкера, в
  головах реранкера и эмбеддера, в LoRA-адаптерах; `allowOtherBase`;
- приведение выхода WKV — умолчание на плотной базе (на норме `.rwkvq`
  выключено); тесты паритета и тождеств путей выставляют флаг явно false;
  обучение эмбеддера с ним качество не меняет (−0.003 [−0.009; +0.001]);
- `BPETokenizer` (tokenizer.json, побитно как `tokenizers`), протокол
  `RWKVTokenizer` во всех потребителях, `loadTokenizer`; плоское дерево
  `WorldTokenizer` — 126 МБ/с против 43.7;
- батчевый декод (опция): `generateBatch`, до ×3.4 при 8 строках;
- `RerankTraining`: кэш меньше пачки больше не роняет процесс;
- rwkv-metal: `rwkv_metal.stats.paired` (общий парный бутстрэп, CLI);
  мутационные гейты отличают сломанную мутацию от пойманной;
- docs: формулировка про `.pth` и fold-wkv (один сид), устаревшее о
  квантованном декоде, ARCHITECTURE «Where things stand», README (что меняет
  поведение после 0.3.0); CI — только сборка (у GitHub-машин нет Metal).

| модуль | что есть |
|---|---|
| `RWKVKernel` | WKV-7 forward + дифференцируемый checkpoint backward, граничное состояние |
| `RWKVGen` | бэкбон x070, параллельный и рекуррентный проходы, префилл, сэмплер (CPU и GPU), конвейерный декод, LoRA/QLoRA, партиал-файнтюн, претрейн, общий тренер, начальное состояние (ниже) |
| `RWKVQuant` | формат `.rwkvq` (sb6, sym), загрузка по частям, GEMV-ядра, свои VJP, выгрузка буферов для подкачки |
| `RWKVEmbedding` | пулинг, голова, контрастные лоссы, GradCache, curriculum, метрики, состояние только для запросов |
| `RWKVRerank` | голова над состоянием, кэш состояний (с отпечатком состояния), обучение с возобновлением, развёртка, выдача с индексом |
| `gen-run` | ответы чат-модели (системная строка в промпте / свёрнутая / состояние), `--distill` (обучение состояния вместо строки), `--eval-states`, `--state-bench`, перевод `.safetensors ↔ .pth` |
| `embed-run`, `rerank-run`, `decode-bench` | прогоны эмбеддера, реранкера, декода |

**Начальное состояние (state-tuning)** — `docs/state-tuning.md`:
- `StateTuning.run`: обучается матрица WKV (по выбору и сдвиги); по блокам по
  умолчанию (`sequentialBackward`), одним графом — опция. Типы на время
  обучения: `castWKVOutput = true` (умолчание с 25.10), `castProjectionInput`
  — по выбору. Отсечение 1.0, lr 3e-4 → 3e-5.
- Ранняя остановка: `evalEvery / patience / minDelta / restoreBest`,
  `run(heldOut:onEval:)`, `LoRATrainResult.heldOut`; оценка готового
  состояния — `StateTuning.heldOutLoss(_:state:batches:config:)`.
- Подкачка весов (опция): `X070Backbone.loadStreaming(safetensors:)` и
  `enableWeightStreaming(cache:)` для собранной модели (в том числе `.rwkvq`).
- Файлы: `StateFile` (fp32, контракт, отпечаток базы; снимок генерации);
  `.pth` RWKV-PEFT — `StateFile.exportPEFT / importPEFT` (сдвигов формат не
  хранит).
- Свёрнутые инструкции: `InstructionCache`; банк состояний на инструкцию —
  `StateBankTrainableSet` (только запросы поиска).

**rwkv-metal** (эталон обучения): `state_tune` с теми же приведениями
(`cast_wkv_output = True` по умолчанию), подкачка плотной модели
(`model/weight_stream.py`), `.pth` RWKV-PEFT (с 0.5.0, `model/official_state.py`). Нет: ранней
остановки, подкачки `.rwkvq`.

## Ключевые числа (действующие)

State-tuning, g1j 1.5B, T 320, батч 1, M4:
- шаг по блокам: без приведения 1.767 с, вход проекций 1.475, **выход WKV
  1.291** (одним графом 1.013 с при 5.1 ГБ; Preen, mlx-lm — 0.98); rwkv-metal
  1.720 / 1.442 / 1.270. `mx.compile` одним графом — ещё −5.5 %.
- ошибка градиента состояния к fp32 (16 окон, медиана): bf16 4.9 / 5.8 /
  10.5 % (без / вход / выход WKV, выход ×1.78 [1.58; 2.00]); fp16 0.6 / 1.3 /
  1.6 %; fp16 по скорости = bf16. Исход обучения от типа и приведения не
  зависит (0.4B Neuron, 3 сида: −0.007…+0.013 к fp32-обучению).
- подкачка: плотная bf16 3.84 → 0.95 ГБ (+8 %); `.rwkvq` REDUCTION 2.68 →
  **1.58 ГБ** (+10 %, файл-кэш 1.5 ГБ); rwkv-metal 3.8 → 0.95 ГБ (+9…18 %).

Neuron (системная строка «Ты — Neuron…» → состояние, 300 шагов,
`w1020/neuron`, `w1022/n15`):
- 0.4B: +0.063 [+0.020; +0.105] к модели без строки на 199 вопросах, но только
  на шаблонах из обучения (перенос на новые формулировки −0.008); отложенный
  лосс — минимум на шаге 50 (1.41 → 1.29), к 300 — 1.63, хуже, чем без
  состояния (1.54): переобучается.
- 1.5B REDUCTION: состояние 0.816 = без строки 0.799 (+0.017 н.з.), строка
  0.706; форма переносится (+0.102); личность 10/10; отложенный лосс — плато к
  шагу 200 (0.873), переобучения к 300 нет.
- `.pth`: состояние со старта свёрнутой строки держится на её сдвигах (без них
  личность 10/10 → 0/10); старт `--init fold-wkv` (свёртка без сдвигов) — то
  же качество (0.828 против 0.818, один сид) и 10/10 из `.pth`.

Прочее (подробности — в LOG и docs): реранкер 0.1B MRR 0.222 → 0.977;
середина стека бьёт последний слой (0.981 ± 0.006 против 0.854 ± 0.023);
декод 0.1B в release с приведением выхода WKV — 5.58 мс/ток (03.08);
параллельный префилл против рекуррентного на 1024 токенах — ×94 (debug);
сильный контроль банка: верхние слои бьют банк (−0.023 [−0.042; −0.004]).

Перепроверки 25.10 (`swr_bench_keep/w1025/`):
- кодирование против Python (`Scripts/bench_compare.sh`, 3 повтора, своп 0,
  release): Swift без округления длины 8.77 с против 9.40 у Python, префикс
  37.6 / 40.1 мс, хвост 7.17 / 7.04 мс, footprint 3.0 / 3.7 ГБ — прежних
  1.24× / 1.31× нет. Вход — `.testdata/reranker_slice.jsonl` (тексты ≤ 600
  символов): корпуса reranker-triples-multi на машине больше нет. Плечо
  «bucket 64» в скрипте не передаёт `--bench-min-t` и потому не равно
  умолчанию библиотеки (порог 4 × 64).
- вырожденные блоки sb6 (half(qs·d) = 0, зажим 1e-8; `degenerate_sb6*.py`):
  есть во всех COMPRESSION — 0.1B 144, 0.4B 1088, 1.5B 25 680, 2.9B 26 400
  (3…6e-4 блоков, в основном `ffn.key` средних слоёв); с ненулевыми кодами
  0 / 32 / 4436 / 12 083; ядра считают scale нулём, codec — 1e-8: разница не
  больше 3.1e-7 на вес. Запись 08.10 «на 0.1B таких нет» неверна: есть, но
  все коды нулевые. Побитная сверка деквантизации с codec идёт только на
  0.1B; на 0.4B+ эти блоки разошлись бы на ≤ 3e-7.

## Открыто (решения Алексея)

- Ранняя остановка по умолчанию для Neuron 0.4B (или меньше шагов).
- Neuron для экспорта в `.pth` — переобучить с `--init fold-wkv`, 3 сида.
- Neuro (приложение): файл и API состояния готовы; обучение 1.5B над
  REDUCTION с подкачкой — 1.58 ГБ, в бюджет телефона входит.
- 0.4B: формулировки в данных (не только виды вопросов).
- Банк состояний: MAIR — только ради локальности; файл банка; банк для sts и
  классификации.
- rwkv-metal: `.pth` RWKV-PEFT перенесён (0.5.0); раннюю остановку, подкачку `.rwkvq`?
- Neuro: замер подкачки весов и state-tuning на настоящем iPhone (решено —
  когда всё будет готово).
- Из старых записок (до 08.10; подробно — LOG «Пробелы» и «Открытые
  вопросы»), перепроверено против кода 25.10. Остаются:
  - 1а закрыт в SwiftRWKV (умолчание по пути базы, 25.10); rwkv-metal —
    эталон — остаётся без приведения (`CAST_WKV_OUTPUT = False`). При норме
    fp16 приведение не выверено (KL на 0.1B 3.7–4.8e-6 → 1.0e-5) — поэтому
    там оно и выключено.
  - вход родного ядра sb6 (`rwkvqNativeInputDType`, fp32 +27 % декода против
    fp16 +2.3e-6 KL) — после 11.10 касается только `useNativeKernel: true`.
  - батчевый декод без конвейера и GPU-сэмплера.
  - индекс документов не дополняется; при слиянии кэшей пачка строк целиком в
    MLX; «Пробел 4» — не делается намеренно.
  Закрыты (с чем): разрыв с Python на кодировании — нет (25.10, ниже);
  полный прогон 2.9B — декод 34.2 / 25.7 мс/ток REDUCTION / COMPRESSION
  (11.10), ppl COMPRESSION 2.9B — в rwkv-quant; компиляция с захваченным
  состоянием — собранный шаг и префилл (`CompiledStepTests`); «Пробел» 1 —
  GEMV sym (09.10) и sb6 (11.10); `.rwkvq` без плотной модели и Python,
  обучение над `.rwkvq`, emb строками сжатой таблицы; конвейерный декод и
  сэмплер на GPU; резервуар в `EmbeddingDataset`, `embed-run`, возобновление
  реранкера, партиал-файнтюн на общем `Trainer`.

## Где данные (`~/Develop/swr_bench_keep/`)

| папка | что |
|---|---|
| `w1014/` | `bg.sh`, словарь, `g1d_0.1b/0.4b.safetensors`, логи `bg_*.log` |
| `w1017/`, `w1018/`, `w1019/` | состояние вместо инструкции; Tool_Use / MAIR (`tool/part*.jsonl`); кэш свёрнутых инструкций |
| `w1020/` | банк состояний (`bank/`), Neuron 0.4B (`neuron/`: `checks.tsv`, `teacher4.json`, `c4_*.safetensors`, `paired2.py`, `transfer.*`) |
| `w1022/n15/` | Neuron 1.5B (`run15.sh`, `teacher15.json`, `s15_fold_s*.safetensors`, `paired15.py`) |
| `w1025/` | замер кодирования против Python (`enc/`), вырожденные блоки sb6, эмбеддер с приведением WKV и без (`castab/`), скорость токенизаторов (`tok/`), батчевый декод (`batch/`), заметки к 0.4.0 |
| `backup/` | `git bundle` трёх репозиториев на 25.10 (до пуша) |
| `fixtures/` | копии `.testdata`: срезы reranker / LitRetrieval, `tokenizer_ru16k.json`, `bpe_ru16k_ref.json` |
| `w1023/` | `models/g1j_1.5b.safetensors` (плотная bf16), `Preen/` (клон + uv: MLX, torch — для сверки `.pth`), `ab/` (замеры шага и памяти), `peft/`, `es/` (fold-wkv, кривая 1.5B), `dtype/` (ошибка градиента, серия типов 0.4B), `bin/` (собранные gen-run), `meas1024.sh` |

Модели: `~/Develop/WKV-kvant/` (`.pth` 0.1B/0.4B/1.5B/2.9B, `files_0110/` —
пресеты REDUCTION / COMPRESSION всех размеров).

## Как проверять

```bash
swift test                          # 669 тестов, 7–12 мин
./Scripts/check_docs.sh             # примеры из docs/*.md обязаны собираться
swift test -c release --filter …    # ЛЮБОЙ замер скорости — только release
```

`swift test` без `-c release` собирает без оптимизации и искажает числа
неодинаково для разных веток (замерено ×2.2 против ×5.0 на двух ветках
одного декода): из debug-замера нельзя сделать вывод даже о том, какая ветка
быстрее.

Мутационные наборы (`Scripts/mutations_*.sh`, каждый вносит намеренный
дефект через `mutate.sh` и требует, чтобы тесты его поймали) — по темам:
блок и веса (`block`), эмбеддинг (`embedding`, `embedding_serve`,
`curriculum`, `dedupe`, `downstream`, `loss_mask`, `train_long`), реранкер
(`rerank`, `rerank_data`, `rerank_sweep`, `rerank_serve`, `rerank_resume`),
декод и префилл (`decode`, `decode_speed`, `decode_kernels`, `pipeline`,
`prefill`, `sampling`), `.rwkvq` (`rwkvq`, `rwkvq_file`, `rwkvq_model`,
`rwkvq_gemv`, `rwkvq_backward`, `load`), обучение (`partial`), состояние
(`state`, `state_contract`, `state_scope`, `state_bank`, `snapshot`,
`instruction_cache`, `state_cast`, `weight_streaming`, `rwkvq_streaming`,
`peft_state`, `early_stopping`, `wkv_cast_default`), контракты (`base_contract`),
токенизаторы (`bpe`, `world_tokenizer`), батчевый декод (`batch_decode`).
`sampling` идёт ~15 минут.

rwkv-metal: гейты `tests/test_*.py` (запуск `python tests/<гейт>.py`,
мутации — `--mutations`), в том числе `test_state_cast.py`,
`test_weight_stream.py`, `test_state_tuning.py`, `test_sequential_backward.py`,
`test_paired_stats.py` (общий парный бутстрэп: `python -m rwkv_metal.stats.paired
--a 'w/s*_on.json' --b 'w/s*_off.json' --ranks` — сводка качества по сидам
вместо разовых скриптов).

Порядок надёжности, от слабого к сильному: структурные тесты → эталон из
Python → побитовое равенство → мутационная проверка самих тестов.

## Разбивка тестов

| набор | тестов | что покрывает |
|---|---|---|
| RerankSweepTests | 27 | срез кэша, развёртка, разброс, слияние кэшей, оценка без обучения |
| EmbeddingFinetuneTests | 23 | композиция множеств, голова при разной судьбе базы, GradCache, метрики |
| RerankInferenceTests | 20 | индекс против сплошного, контракт индекса, круг через диск, ничьи |
| SamplingTests | 24 | сэмплер на известном распределении: сид, температура, top-k/top-p и их пересечение, перенормировка, штрафы |
| RerankDataTests | 17 | шаблон, оба формата, резервуар, кандидаты, разбиение |
| PretrainTests | 17 | `.bin`-поток, OOV, сквозной претрейн, чекпоинты |
| EmbeddingTests | 17 | голова, лоссы против ручного расчёта, GradCache |
| StateCacheTests | 16 | укладка строк, mmap, кэш против сплошного, округление длины |
| EmbeddingDatasetTests | 16 | LitRetrieval, разбор кандидатов, батчеры |
| X070InitTests | 15 | инициализация x070, кривые, ортогональность |
| RerankLossTests | 13 | listwise/BCE/смесь против ручного расчёта, устойчивость |
| RerankMetricsTests | 12 | ничьи, отсечка nDCG, разложение на майненные и добранные |
| X070StateTests | 11 | состояние и паддинг на уровне модели |
| WKV7StateTests | 11 | состояние на уровне ядра, `dh_in` |
| RerankerHeadTests | 11 | стартовый лосс ln(C), zero-init, выбор слоёв, чекпоинт |
| EmbeddingSmokeTests | 10 | публичный API эмбеддингов на реальной 0.1B, чекпоинт, обрезка |
| RWKVBlockTests | 10 | блок против слоя базы бит-в-бит, сиблинг-семантика, правила v_lora |
| TrainerTests | 10 | расписания LR, возобновление, изоляция тренеров |
| PartialFinetuneCharacterizationTests | 10 | тождество разреза, дисковый кэш |
| RerankTrainingTests | 9 | голова учится, ln(C), детерминизм, keepBest, база нетронута |
| GenerateTests | 9 | границы UTF-8 и поиск стоп-строк на байтах, без модели |
| PrefillTests | 7 | параллельный prefill против рекуррентного: логиты, состояние послойно, продолжение, формы, границы чанка, мост батчевого состояния |
| GenerateSmokeTests | 13 | цикл генерации на реальной 0.1B: стоп-условия, поток, отмена, состояние после возврата |
| RwkvqBaseTests | 9 | проводка квантованной базы, память |
| LoRAFinetuneCharacterizationTests | 9 | поведение LoRA до/после рефакторинга |
| InferenceSmokeTests | 8 | декод, LoRA в декоде, квантованная база, сайдкар |
| WKV7StepTests | 8 | шаг против ядра и эталона, цепочка шагов, градиенты |
| QuantisedWeightAccessTests | 3 | доступ к весам на квантованной базе: allWeightKeys, деквантизация в weight(_:), полнота блока из fromBase |
| RwkvqTests | 8 | деквантизация бит-в-бит, манифест, имена |
| RwkvqFileTests | 8 | .rwkvq напрямую: манифест, деквант всех раскладок против codec, ядро sym против цепочки операций, интерлив против сайдкара, отказы |
| RwkvqModelTests | 12 | модель из .rwkvq против rwkv-metal: сборка и типы, плотная цель, логиты / блоки / состояние / декод, 0.4B, зажим scale, отказы |
| RwkvqSymGEMVTests | 7 | GEMV-ядро sym: побитно против rwkv-quant, против точного матмула, где включается, декод, фьюз r/k/v |
| RwkvqBackwardTests | 7 | обучение над .rwkvq: адаптеры на всех целях, свой VJP побитно по формуле, мелкие котангенты, чекпоинт, слияние |
| RwkvqSb6GEMVTests | 4 | GEMV-ядро sb6: побитно против rwkv-quant, против точного матмула, таблица раскладок, отказы |
| DecodeKernelTests | 6 | ядра шага и хвоста; в модели: счётчики, числа, K3 против родного контейнера |
| GeneratePipelineTests | 5 | конвейерный декод: токены, текст и состояние побитно равны синхронному при любой остановке; сэмплер на GPU в конвейере, история промпта |
| GPUSamplerTests | 4 | сэмплер на GPU: тот же выбор, что у CPU-сэмплера при том же равномерном числе, частоты, штрафы, ключ |
| RwkvqLoadTests | 8 | загрузка .rwkvq по частям: побитно та же модель, пик памяти равен рабочей, emb строками сжатой таблицы, чтение вперёд |
| WKV7SequenceTests | 4 | замороженный WKV одним запуском: побитно равен нарезке, состояние, выключатель, счётчик запусков |
| FrozenPassKernelTests | 6 | слитый счёт замороженного прохода: cmix побитно, хвост и нормировки в допуске, только норма и замороженные слои |
| RwkvqLoadDump | 1 | отпечаток модели из .rwkvq в норме для сверки до / после (пропускается) |
| CompiledStepTests | 6 | собранный шаг и префилл: числа, версия весов, запрет bf16, потолок кеша длин |
| WKV7KernelHazardTests | 2 | обратное ядро WKV на смешанных типах входов в одном графе |
| RwkvqLegacyDump | 1 | снимок прежнего пути квантованной базы для сверки до / после (пропускается) |
| PerplexityTests | 1 | перплексия под флагом приведения, A/B в одном процессе с контрольным повтором |
| WKVDTypeLeakTests | 5 | флаг приведения выхода WKV: умолчание, тип в обоих путях, состояние остаётся fp32, цена по точности, A/B замер |
| RwkvqDTypeTests | 6 | тип выхода деквантизации: bf16 == fp32→bf16 бит-в-бит, умолчание, течь fp32 в проходе |
| EmbeddingParityTests | 8 | паритет эмбеддинг-пути с Python на 0.1B |
| WorldTokenizerTests | 7 | таблица словаря целиком, комбинирующие знаки, escape |
| X070ParityTests | 6 | паритет с Python на реальной модели |
| RerankParityTests | 5 | паритет головы и лоссов с Python на двух конфигурациях |
| BlockParityTests | 4 | паритет шага, состояния пары, блока и правил копирования |
| WKV7KernelParityTests | 3 | исходный паритет ядра |
| MergeRealCacheTests | 1 | слияние на настоящем кэше 126 МБ |
| BlockRefactorDump | 1 | снимок путей бэкбона для сверки через `git stash` (пропускается) |
| PEFTStateFileTests | 16 | .pth RWKV-PEFT: круг побитно, файлы torch.save (смещения, страйды, bf16, Parameter, _metadata), сдвиги, отказы |
| StateEarlyStoppingTests | 8 | отложенный лосс = лосс шага, веса по токенам, проверки не трогают обучение, лучшее / последнее состояние, терпение, отмена, оценка готового состояния не меняет модель |
| RwkvqWeightStreamingTests | 4 | подкачка собранной модели (.rwkvq и плотной): числа побитно, после выгрузки в памяти только нормы, один блок в шаге, файл = модель, отказы |
| WeightStreamingTests | 5 | подкачка весов: числа = в памяти, один блок в памяти, запись с шагом, ранняя остановка, отказ |
| StateTuningCastTests | 4 | приведение входа проекций / выхода WKV в обучении состояния: формула, по блокам == автоград, флаги |
| StateCastDump | 1 | ошибка градиента состояния к fp32 при трёх способах типов (пропускается) |
| PEFTStateCrossCheck | 1 | раскладка .pth против mlx-lm на настоящей модели (пропускается) |

Полный прогон (25.10) — около 7–12 минут, 669 тестов.

Числа выборок в `SamplingTests` подобраны под допуски, а не наоборот: при
n = 2000 стандартное отклонение частоты около 0.011, и допуск 0.04 — это
примерно 3.5 сигмы. Уменьшать n без пересчёта допусков нельзя.

## Фикстуры и как их пересобрать

В репозиторий не кладутся (`.gitignore`), лежат в `.testdata/`. Тесты без них
**пропускаются**, а не падают.

```bash
# 0. эталон таблицы словаря (нужен только rwkv_vocab_v20230424.txt)
cd ~/Develop/SwiftRWKV
python3 Scripts/dump_vocab_reference.py \
    --vocab .testdata/rwkv_vocab_v20230424.txt \
    --out   .testdata/world_vocab_bytes.bin

# 0.0 срез reranker-triples-multi (parquet → jsonl, нужен pyarrow)
~/Develop/tests/venv/bin/python Scripts/convert_reranker_triples.py \
    --src ~/Develop/reranker-triples-multi/data \
    --out .testdata/reranker_slice.jsonl --per-language 6 --max-chars 600

# 0-. плотная 0.1B, на которой сняты все эталоны паритета. Источник:
#     huggingface.co/BlinkDL/rwkv-7-world,
#     RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth
#     (sha256 60c98129b9529963bff2c164b8ab4bd17c19332ae06dc2dcae32aa3a3739295a)
cd ~/Develop/SwiftRWKV/.testdata
curl -L -O https://huggingface.co/BlinkDL/rwkv-7-world/resolve/main/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth
cd /tmp && ~/Develop/rwkv-metal/.venv/bin/python -c "
from rwkv_metal.model.convert import save_converted
import os; d = os.path.expanduser('~/Develop/SwiftRWKV/.testdata/')
save_converted(d + 'RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth', d + 'world_0.1b_x070.safetensors')"
#     ниже `--model world_0.1b_x070.safetensors` — это он, путь
#     ~/Develop/SwiftRWKV/.testdata/world_0.1b_x070.safetensors

# 0а. эталон блока И головы реранкера (нужна только модель)
cd ~/Develop/rwkv-metal
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_block_reference.py \
    --model world_0.1b_x070.safetensors \
    --out   ~/Develop/SwiftRWKV/.testdata/block_ref.safetensors

# 0б. эталон эмбеддинг-пути (нужны модель и срез LitRetrieval из п.4)
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_embedding_reference.py \
    --model world_0.1b_x070.safetensors \
    --slice ~/Develop/SwiftRWKV/.testdata/litretrieval_slice.jsonl \
    --out   ~/Develop/SwiftRWKV/.testdata/embedding_ref.safetensors

# 1. эталон активаций x070
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_reference.py \
    --model world_0.1b_x070.safetensors \
    --out   ~/Develop/SwiftRWKV/.testdata/reference_0.1b.safetensors

# 2. квантованная база + MLX-сайдкар
cd ~/Develop/rwkv-quant
python -c "from rwkv_quant import quantize; \
           quantize('model.pth', '/tmp/0.1B_reduction.rwkvq', preset='reduction')"
python -m rwkv_quant.formats.export_mlx /tmp/0.1B_reduction.rwkvq \
       ~/Develop/SwiftRWKV/.testdata/0.1B_reduction.rwkvq_mlx

# 2а. крупный сайдкар для замеров деквантизации (плотная модель НЕ нужна).
#     Венв берётся с torch: у самого rwkv-quant его нет.
~/Develop/tests/venv/bin/python -m rwkv_quant.formats.export_mlx \
    ~/Develop/Synapse/Models/rwkv7-g1h-2.9b.rwkvq \
    ~/Develop/SwiftRWKV/.testdata/2.9B_compression.rwkvq_mlx
# 194 sb6-тензора, 1.8 ГБ; L=32 D=2560 vocab=65536

# 3. эталоны деквантизации и модели на квантованной базе
cd ~/Develop/rwkv-metal
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_rwkvq_reference.py \
    --sidecar ~/Develop/SwiftRWKV/.testdata/0.1B_reduction.rwkvq_mlx \
    --out     ~/Develop/SwiftRWKV/.testdata/rwkvq_dequant_ref.safetensors
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_rwkvq_model_reference.py \
    --model    world_0.1b_x070.safetensors \
    --sidecar  ~/Develop/SwiftRWKV/.testdata/0.1B_reduction.rwkvq_mlx \
    --out      ~/Develop/SwiftRWKV/.testdata/rwkvq_model_ref.safetensors

# 3а. нынешние пресеты (08.10): .rwkvq напрямую, эталоны codec и rwkv-metal
#     источник — ~/Develop/WKV-kvant/files_0110/0p1b_{reduction,compression}.rwkvq
cd ~/Develop/rwkv-metal && .venv/bin/python tools/gen_rwkvq_fixtures.py
#     -> .testdata/rwkvq2_<preset>{_dequant,_model}.safetensors, rwkvq2_<preset>.json
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_rwkvq2_logits.py 0p4b
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_rwkvq2_gemv.py
.venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_rwkvq2_gemv_sb6.py
#     -> .testdata/rwkvq2_compression_gemv.safetensors (эталон GEMV-ядра sb6)
#     -> .testdata/rwkvq2_reduction_gemv.safetensors (эталон GEMV-ядра sym)
#     -> .testdata/rwkvq2_0p4b_<preset>_logits.safetensors (ранги не по формуле)
#     сайдкары тех же файлов -- для сверки интерлива (венв с torch):
for p in reduction compression; do
  python -m rwkv_quant.formats.export_mlx ~/Develop/WKV-kvant/files_0110/0p1b_$p.rwkvq \
      ~/Develop/SwiftRWKV/.testdata/rwkvq2_$p.rwkvq_mlx
done

# 4. срез LitRetrieval (120 строк, по 40 на задачу) и словарь World
#    режется из ~/Develop/retrieval_literature/train.jsonl, тексты до 600
#    символов — важна структура, не длина
cp ~/Develop/rwkv-metal/rwkv_metal/tokenizer/rwkv_vocab_v20230424.txt \
   ~/Develop/SwiftRWKV/.testdata/
```

Пути переопределяются переменными окружения: `RWKV_PARITY_MODEL`,
`RWKV_PARITY_REFERENCE`, `RWKV_RWKVQ_SIDECAR`, `RWKV_RWKVQ_REFERENCE`,
`RWKV_RWKVQ_MODEL_REFERENCE`, `RWKV_LITRETRIEVAL_SLICE`, `RWKV_WORLD_VOCAB`,
`RWKV_WORLD_VOCAB_BYTES`, `RWKV_EMBEDDING_REFERENCE`, `RWKV_BLOCK_REFERENCE`,
`RWKV_RERANK_SLICE`.

### Снимок бэкбона

`BlockRefactorDump` оставлен в наборе и **пропускается** без `RWKV_DUMP`. Он
не проверяет ничего сам по себе — это инструмент для следующей правки,
которая тронет блок:

```bash
RWKV_DUMP=/tmp/after.safetensors  swift test --filter BlockRefactorDump
mv Sources/RWKVGen/RWKVBlock.swift /tmp/            # иначе не соберётся
git stash push -- Sources/RWKVGen/X070Backbone.swift
RWKV_DUMP=/tmp/before.safetensors swift test --filter BlockRefactorDump
git stash pop && mv /tmp/RWKVBlock.swift Sources/RWKVGen/
# сравнить: расхождение обязано быть ровно нулевым
```

## Уроки, которые стоит помнить

Отсортированы по тому, сколько времени стоило их не знать.

**Локальный Swift новее, чем у пользователей.** Разработка — на Xcode-beta
(Swift 6.4), CI — Xcode 26.3 (Swift 6.2): там `(a + b).map(Int.init)` над
`[Int32]` неоднозначен, а `MLXArray((0..<n).map { Int32((…) % … + …) })`
«не выводится за разумное время». Ловить локально:
`swift build --build-tests -Xswiftc -Xfrontend -Xswiftc
-warn-long-expression-type-checking=40` (отдельный `--build-path`) — всё, что
выше, переписать с явными типами замыкания. Было ~2.5 с на выражение.

**«На модели побольше будет хуже» — это гипотеза, а не осторожность.**
Дважды за сессию оговорка вида «на крупной модели эффект будет сильнее»
оказалась НЕВЕРНОЙ ПО НАПРАВЛЕНИЮ. Деквантизация: ждали, что её доля
вырастет с масштабом, — она упала (76–86% на 0.1B против 57–62% на 2.9B).
Цена bf16-активаций: ждали, что вырастет с глубиной, — упала (+0.098% на
12 слоях против +0.018% на 24). Осторожная формулировка звучит скромно, но
это всё равно утверждение о мире, и стоит она ровно столько же, сколько
смелая: ничего, пока не замерена.

**ЗАМЕР В DEBUG-СБОРКЕ НЕДЕЙСТВИТЕЛЕН ДЛЯ ВЫВОДОВ О ПРОИЗВОДИТЕЛЬНОСТИ, и
пересчитать его нельзя.** `swift test` собирает без оптимизации, и все
числа скорости в этой записке до 03.08 сняты именно так. Соблазн сказать
«ну значит всё быстрее в N раз» — ловушка: коэффициент НЕ ПОСТОЯННЫЙ.
Замерено на одной и той же паре веток декода 0.1B:

| | debug | release | отношение |
|---|---|---|---|
| декод без правки dtype | 34.99 | 15.74 | 2.22 |
| декод с правкой | 27.87 | 5.58 | **5.00** |

Отношение отличается ВДВОЕ между ветками, потому что debug раздувает
диспетчеризацию Swift, а она у веток разная. Следствие жёсткое: в debug
правка выглядела как ×1.26 («заметно, но не решает»), в release это
×2.82 («меняет продукт»). То есть debug не просто занижает — он
переворачивает ВЫВОД.

Что делать: любой замер скорости — только `swift test -c release --filter`
(или отдельная release-цель). Числа, снятые в debug, помечать явно и не
делать из них выводов о том, куда вкладывать работу.



**Вторая копия арифметики — это отложенное расхождение.** `X070Generation`
дублировал проходы блока и читал веса в обход общего пути. Итог: падение на
квантованной базе и МОЛЧАЛИВОЕ игнорирование LoRA-адаптеров — дообученная
модель генерировала так, будто её не дообучали. Комментарий в
`RWKVBlock.swift` предупреждал ровно об этом; полгода не понадобилось.

**Оптимизация, проверенная на синтетике, может не работать в бою — и узнать
это надо ДО того, как о ней написали.** bf16-выход деквантизации дал ×1.81 и
×2.56 на замере с bf16-входом. В настоящем проходе `x.dtype` оказался float32
(течёт WKV-шаг), и выигрыш ровно нулевой. Спасло то, что тест утверждал ТИП
прохода, а не время: он и упал, показав float32 там, где ожидался bfloat16.
Замер на искусственном входе отвечает на вопрос «может ли быть быстрее», а не
«стало ли». Второй вопрос требует настоящего пути.

**Мутация может быть непойманной потому, что проверяемое ею свойство
НЕНАБЛЮДАЕМО.** Подмена запрошенного типа деквантизации на fp16 не ловилась
ничем — и это не пробел в тестах: у fp16 мантисса длиннее, чем у bf16, а
результат всё равно поднимается матмулом до fp32 из-за той же течи. Третья
категория рядом с «пробел» и «мутация безвредна»: «мутация невидима в текущей
архитектуре». Её надо записывать, а не молча удалять, — когда течь закроют,
мутацию вернут.

**Гипотезу можно проверить дешевле, чем кажется, если посмотреть, что именно
она утверждает.** «Замерять надо на 1.5B» стояло в записке как требование
достать модель. А утверждение было про ОДНУ проекцию — и для него хватило
сайдкара: `RwkvqSidecar` грузится сам, деквантизация с матмулом на векторе
`[1,D]` не требует ни плотных весов, ни токенизатора, ни прогона. Замер занял
полчаса вместо скачивания шести гигабайт. Прежде чем добывать данные, стоит
перечитать, что именно надо доказать.

**Взаимно резервирующие защиты неотличимы от их отсутствия.** Нормировка
формы `[1,D]` в декоде стояла в ЧЕТЫРЁХ местах: на двух записях в состояние и
на двух выходах блоков. Мутационная проверка не поймала НИ ОДНУ из них —
каждая снималась, и оставшиеся три чинили результат. Свели к двум, по одной
на каждую запись в остаточный поток: теперь снятие любой роняет тест форм.
Правило: если защиту нельзя убить мутацией, она не защита, а шум.

**Ленивость MLX превращает рекуррентный цикл в построение графа.**
`prefillRecurrent` без `eval` на каждом шаге не считает, а НАКАПЛИВАЕТ граф.
На 2048 токенах прогон не закончился за четверть часа и съел под два
гигабайта; с `eval` та же длина идёт секунды. В `generate` этого не видно —
сэмплер читает выбранный id и тем самым вычисляет граф каждый токен. То есть
дефект прячется ровно там, где путь не заканчивается чтением на CPU.

**Тест со случайностью без сида — это отложенное красное.**
`testDecodeAppliesLoRAAdapters` инициализировал адаптеры через
`MLXRandom.normal` без сида, а сравнивал расхождение путей с границей 1e-4.
Пока броски были мелкими, тест был зелёным; на первом же крупном дал 1.9e-4.
Дефекта не было ни разу — была неповторяемая граница. И записанное когда-то
в комментарии «стало 1.1e-5» оказалось не свойством кода, а удачным броском.

**Разъезд форм внутри одного типа не проявляется ничем, пока его не сверить с
другой реализацией.** Множители token-shift в x070 лежат как `[1,1,D]`, и
`x + xx * gg(...)` разворачивал `[1,D]` в `[1,1,D]` бродкастом. Лишняя ось
доезжала до СОСТОЯНИЯ: сдвиги слоя 0 были `[1,D]`, всех верхних — `[1,1,D]`.
Считалось при этом всё правильно. Нашлось только сверкой форм с параллельным
путём — и урок в том, что формы надо сверять с ОБЪЯВЛЕННЫМИ, а не друг с
другом: две реализации могут разъехаться одинаково и остаться согласными.

**Штраф за повтор в стиле CTRL при полном покрытии истории РАЗГОНЯЕТ
распределение.** Логиты — это по сути `log p`, то есть почти всегда
отрицательны; умножение ВСЕХ логитов на 3 арифметически равно делению
температуры на 3. Разрывы между кандидатами утраиваются, мода становится
острее, повторов становится БОЛЬШЕ. Измерено на пятитокенном распределении,
300 шагов: 128 повторов без штрафа против **164 с `repetitionPenalty = 3`**.
Это свойство самой формулы, а не дефект; правильный ответ — аддитивный
`frequencyPenalty`, он от масштаба логитов не зависит. Найдено тестом,
который писался как «штраф обязан снижать повторы» и упал.

**Мутация, которая переписывает цикл другими словами, — не дефект.** В набор
попала «проверять массу до прибавления»: перенос `if` в начало тела цикла.
Она не ловилась, и правильно — при `mass = 0` на входе условие ложно, выход
происходит витком позже, множество кандидатов ТО ЖЕ САМОЕ. Непойманная
мутация — это либо пробел в тестах, либо доказательство, что мутация
безвредна; различать обязан разбор, а не список.

**Отсутствие короткого замыкания надо защищать, а не объяснять.** `topK == 1`
и `temperature → 0` соблазнительно свести к `argmax` отдельной веткой. Тогда
тест «topK = 1 совпадает с жадным» проверяет ветку, которую сам и задаёт, —
то есть сравнивает путь сам с собой и остаётся зелёным при полностью
сломанном отборе. Вырожденные конфигурации обязаны проходить общий путь.

**Состояния разных слоёв неотличимы по форме.** Всё, что хранит срез
состояния, обязано хранить и то, ЧЕЙ это срез. Иначе подстановка проходит
молча и обучение идёт на чужом слое до конца прогона.

**Выход за таблицу эмбеддингов в MLX не падает**, а возвращает мусор,
зависящий от формы батча. Найдено дважды: в эмбеддинг-пути (NaN) и в
реранкере (правдоподобные числа — хуже). Любой путь, где токенизатор и модель
приходят из разных мест, обязан один раз сверить максимальный id.

**Замер, снятый при свопе, недействителен, а не «чуть хуже».** Первый прогон
сравнения с Python показал 11.6 ГБ у одной стороны и 10.2 у другой при 2.7 ГБ
свопа. Любой замер обязан считать страницы свопа до и после и объявлять себя
негодным.

**Память на Metal смотреть по physical footprint, а не по RSS.** Буферы живут
в IOAccelerator: на прогоне с footprint 13 ГБ RSS показывал 0.2 ГБ.
Инструмент — `vmmap --summary <pid>`.

**Потолок буферного кэша обязателен, округление длины — нет.** Формы батчей
плавают, переиспользовать нечего, и без `cacheLimitGB` кэш растёт линейно.
А вот округление длины вверх памяти НЕ экономит (пик одинаков) и стоило 38%
времени кодирования. Округлять имеет смысл только длинные батчи.

**Разбор человекочитаемого вывода как источник истины не работает.** В
`Scripts/mutate.sh` это подвело дважды: сперва падение по сигналу считалось
ошибкой компиляции, потом строка итога с пропущенными тестами перестала
совпадать с шаблоном — и мутационная проверка молча объявляла сломанный код
здоровым. Решать должен код возврата.

**Меняя умолчание, ищи тесты, которые на нём стояли.** Смена
`lengthBucketMinTokens` мгновенно выродила тест на округление: он начал
сравнивать путь сам с собой, оставаясь зелёным.

**Различающее утверждение важнее допуска.** «Каждый вектор ближе к своему
эталону, чем к любому чужому» ослаблением границы не проходится, а «< 1e-4»
проходится. Несколько раз именно различающее утверждение ловило вырождение
теста, а не сам дефект.

**Ноль там, где его не может быть, — это не строгость, а будущее падение.**
Разбиение на пачки, выравнивание длины, разрез последовательности — всё это
меняет форму входа матмулов, и результат гуляет на 1e-7. Границу надо
СНАЧАЛА замерить.

**CHUNK = 16 — верхняя граница канона.** 32 взрывал градиенты на высоких
размерностях (замеры сообщества).

**Показатели token-shift в актуальном x070 — 0.7 для `x_k`/`x_v`**, без
добавки от `ratio_0_to_1`. По памяти легко написать 0.9/0.4 — устаревший
вариант.

**`w0` понижается с глубиной, и это ДОЛЬШЕ память.** Цепочка знаков через
сигмоиду читается наоборот: ниже `w0` → sigmoid ближе к 0 → показатель ближе
к 0 → `w` ближе к 1 → затухание слабее.

**QR в MLX не работает на GPU** — нужен явный CPU-поток. Для `head` при
словаре 65536 это десятки секунд одноразово.

**LitRetrieval: README расходится с данными.** Заявлены 7 эмоций, в данных —
закрытый пул из 25, у каждой строки свои 7. Источник истины — данные.

## Соседние репозитории

**`rwkv-metal`** — питоновский оригинал и эталон обучения (паритет, гейты
`tests/`). **`rwkv-quant`** — квантование, формат `.rwkvq`, Metal-бэкенд;
общая записка проекта и статья. Не перепроверено с 02.08: в `encode_pairs`
rwkv-metal нет потолка буферного кэша (в Swift вылечено), длинный прогон уводит
машину в своп — правка на одну строку (`mx.set_cache_limit`), решение Алексея.
