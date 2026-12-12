import Foundation
import MLX
import MLXNN
import RWKVKernel

// ───────────────────────────────────────────────────────────────────────
//  Инкрементальный (рекуррентный) инференс x070 для генерации (B=1).
//
//  RWKV — RNN: состояние полностью описывает контекст, не нужен KV-кэш по
//  длине. Состояние на слой:
//    • wkv      [H,D,D]  — матрица состояния WKV-ядра,
//    • tmixPrev [1,D]    — предыдущий x для token-shift в tmix,
//    • cmixPrev [1,D]    — предыдущий x для token-shift в cmix.
//  Плюс глобальный v_first [1,H,D] (value первого слоя, фиксируется на слое 0).
//
//  Decode по одному токену: чистые MLX-операции (вариант A), без Metal-ядра —
//  на 1 токен матрица [H,D,D] мала и это быстро.
// ───────────────────────────────────────────────────────────────────────

/// Рекуррентное состояние модели (B=1).
///
/// **Снимок.** Это значение: массивы MLX неизменяемы, а `prefill` и `step`
/// заменяют их новыми, а не правят. Поэтому `let saved = state` — уже снимок:
/// дальнейшая генерация в `state` его не трогает, и продолжение с `saved`
/// побитно то же, что было бы с исходного места. На диск и обратно —
/// `StateFile.saveSnapshot` / `loadSnapshot` (с отпечатком базы, как у
/// файла начального состояния).
public struct RWKVState {
    public var wkv: [MLXArray] { didSet { knownZero = false } }        // [nLayer] × [H, D, D]  fp32
    public var tmixPrev: [MLXArray] { didSet { knownZero = false } }   // [nLayer] × [1, D]
    public var cmixPrev: [MLXArray] { didSet { knownZero = false } }   // [nLayer] × [1, D]
    public var vFirst: MLXArray?      // [1, H, D] (устанавливается на слое 0)

    /// Подсказка `prefill`: состояние заведомо из нулей — создано
    /// `init(cfg:)` и с тех пор не писалось (любая запись в `wkv` / `tmixPrev`
    /// / `cmixPrev` её снимает). Только ускорение: решают значения
    /// (`isSequenceStart`), подсказка лишь избавляет от их сверки — одного
    /// чтения с GPU, а оно стоило 1.6–2.8 мс на префилл 1.5B / 2.9B (14.11).
    /// `vFirst` не в счёт: он живёт внутри одного шага.
    var knownZero = false

    /// Пустое состояние (нули) для модели заданной геометрии.
    public init(cfg: X070Config, dtype: DType = .bfloat16) {
        let H = cfg.nHead, D = cfg.headSize, E = cfg.nEmbd
        wkv = (0 ..< cfg.nLayer).map { _ in MLXArray.zeros([H, D, D], dtype: .float32) }
        tmixPrev = (0 ..< cfg.nLayer).map { _ in MLXArray.zeros([1, E], dtype: dtype) }
        cmixPrev = (0 ..< cfg.nLayer).map { _ in MLXArray.zeros([1, E], dtype: dtype) }
        vFirst = nil
        knownZero = true
    }

    /// Состояние из батчевого — строка `row` батча.
    ///
    /// Мост между параллельным путём (`bodyWithState` возвращает
    /// `RWKVBatchState`) и пошаговым декодом. Раскладка разная — там стопка
    /// `[L,B,…]`, здесь массив на слой, — поэтому это разбор, а не приведение
    /// типа.
    ///
    /// **`vFirst` намеренно остаётся nil, и это не потеря.** В x070 `v_first`
    /// не бегущая величина: слой 0 вычисляет её на КАЖДОЙ позиции, слои выше
    /// потребляют на ТОЙ ЖЕ позиции. `step` перезаписывает её на слое 0 раньше,
    /// чем любой слой выше её прочитает, — то есть через границу вызова она не
    /// переносится вообще. Поле в `RWKVState` существует ради передачи между
    /// слоями ОДНОГО шага, а не между шагами. Утверждение проверяется тестом:
    /// обнуление `vFirst` перед `step` не меняет логиты ни на бит.
    public init(_ batch: RWKVBatchState, row: Int = 0) {
        precondition(row >= 0 && row < batch.batch,
                     "строки \(row) нет: в состоянии \(batch.batch)")
        let L = batch.nLayer
        wkv = (0 ..< L).map { batch.layerWKV($0)[row] }               // [H,S,S]
        tmixPrev = (0 ..< L).map { batch.layerTmixShift($0)[row] }    // [1,D]
        cmixPrev = (0 ..< L).map { batch.layerCmixShift($0)[row] }    // [1,D]
        vFirst = nil
    }

    /// То же состояние батчем из одной строки (`RWKVBatchState`: стопка
    /// `[L,1,…]`) — обратное к `init(_:row:)`. Нужно, чтобы снимок генерации
    /// записать файлом состояния (`StateFile.saveSnapshot`) или подключить к
    /// модели как начальное (`backbone.initialState`). `vFirst` не переносится:
    /// он живёт внутри одного шага (см. `init(_:row:)`).
    public func asBatchState() -> RWKVBatchState {
        RWKVBatchState.stacked(wkv: wkv.map { $0.expandedDimensions(axis: 0) },
                               tmix: tmixPrev.map { $0.expandedDimensions(axis: 0) },
                               cmix: cmixPrev.map { $0.expandedDimensions(axis: 0) })
    }

    /// Состояние из готовых массивов (для собранного шага).
    init(wkv: [MLXArray], tmixPrev: [MLXArray], cmixPrev: [MLXArray]) {
        self.wkv = wkv
        self.tmixPrev = tmixPrev
        self.cmixPrev = cmixPrev
        self.vFirst = nil
    }

    /// Зафиксировать состояние (eval) — полезно между шагами генерации.
    public mutating func eval() {
        MLX.eval(wkv + tmixPrev + cmixPrev + (vFirst.map { [$0] } ?? []))
    }

    /// Все массивы состояния (для постановки в очередь вычисления).
    var arrays: [MLXArray] { wkv + tmixPrev + cmixPrev + (vFirst.map { [$0] } ?? []) }
}

// ───────────────────────────────────────────────────────────────────────
//  Конвейерный декод.
//
//  При `eval` на каждом токене GPU простаивает, пока CPU читает выбранный
//  токен, строит граф следующего шага и кодирует его запуски. Конвейер
//  (порт rwkv_quant/backends/metal/generate.py, как generate_step в mlx_lm):
//  токен остаётся МАССИВОМ на GPU, граф шага t+1 строится от него и ставится
//  в очередь `asyncEval`, ПОКА GPU считает токен t; ждём только готовности t.
//
//  Граф и его входы те же, что у синхронного цикла с тем же сэмплером,
//  поэтому токены, логиты и состояние обязаны совпасть ПОБИТНО — меняется
//  расписание, не счёт.
//
//  Цена: один шаг всегда посчитан «вперёд». При досрочной остановке его
//  токен выбрасывается, а состояние как раз то, что нужно: оно уже включает
//  последний выданный токен.
//
//  Токен выбирает `GPUSampler` — и жадно, и с температурой, top-k / top-p и
//  штрафами: всё на GPU, без чтения логитов на CPU.
// ───────────────────────────────────────────────────────────────────────

public struct DecodePipeline {
    private var token: MLXArray          // токен, который будет выдан следующим; уже в очереди
    private var sampler: GPUSampler

    /// - logits: логиты `[vocab]`, по которым выбирается первый токен
    ///   (например, результат `prefill`); `state` — состояние после них.
    /// - sampler: чем выбирать; по умолчанию жадно.
    public init(logits: MLXArray, state: RWKVState, sampler: GPUSampler? = nil) {
        var s = sampler ?? GPUSampler(vocab: logits.shape[logits.ndim - 1])
        token = s.next(logits)
        self.sampler = s
        asyncEval([token] + state.arrays + s.arrays)
    }

    /// Выдать очередной токен. К возврату `state` уже включает его (шаг по
    /// нему поставлен в очередь), а следующий токен считается на GPU.
    public mutating func next(_ model: X070Backbone, state: inout RWKVState) -> Int {
        let logits = model.step(token, state: &state)
        let upcoming = sampler.next(logits)
        asyncEval([upcoming] + state.arrays + sampler.arrays)
        let id = token.item(Int.self)    // ждём только готовности текущего
        token = upcoming
        model.pipelinedSteps += 1
        return id
    }
}

/// Прежнее имя конвейера (11.10 он умел только жадный выбор).
public typealias GreedyDecodePipeline = DecodePipeline

extension X070Backbone {

    // Веса, которые НЕ бывают ни квантованными, ни целями LoRA: множители
    // token-shift, нормировки, внутренние low-rank параметры x070. Их можно
    // читать напрямую.
    private func gg(_ key: String) -> MLXArray {
        guard let v = wOverride?[key] ?? w[key] else {
            preconditionFailure(
                "нет плотного веса \(key). Если база квантована (.rwkvq) или "
                + "на неё навешены адаптеры, проекции обязаны идти через "
                + "projectForBlock, а не через gg — см. tmixStep/cmixStep.")
        }
        return v
    }

    // Проекция ТЕМ ЖЕ путём, что у параллельного прохода: с деквантизацией
    // .rwkvq на лету и с прибавкой LoRA-адаптеров.
    //
    // Раньше здесь стоял `linear_(x, gg(key))`, и это была вторая копия
    // арифметики со всеми последствиями: на квантованной базе декод падал
    // force-unwrap'ом без сообщения, а навешенные адаптеры игнорировал молча
    // — дообученная модель генерировала так, будто её не дообучали. Второе
    // хуже: оно не падает.
    private func pj(_ x: MLXArray, _ wKey: String) -> MLXArray {
        precondition(wKey.hasSuffix(".weight"), "проекция \(wKey) не .weight")
        // decode: true — рекуррентный шаг есть путь генерации, градиент
        // через него не идёт; квантованная sym-база считается здесь ядром
        // GEMV без плотной матрицы (см. rwkvqSymDecodeKernel).
        return projectForBlock(x, wKey, lora: String(wKey.dropLast(7)), decode: true)
    }

    // ─────────────── Один рекуррентный WKV-шаг (вариант A) ───────────────
    // Вход: r,w,k,v,a,b — [H,D];  h — [H,D,D] (h[head, dv, dk]).
    // Возврат: (out [H,D], h' [H,D,D]). Всё в fp32 (как ядро).
    private func wkvStep(_ r: MLXArray, _ w: MLXArray, _ k: MLXArray, _ v: MLXArray,
                         _ a: MLXArray, _ b: MLXArray, _ h: MLXArray) -> (MLXArray, MLXArray) {
        let rf = r.asType(.float32), wf = w.asType(.float32), kf = k.asType(.float32)
        let vf = v.asType(.float32), af = a.asType(.float32), bf = b.asType(.float32)

        // sa[head,dv] = Σ_dk h[head,dv,dk] * a[head,dk]
        let sa = (h * af.expandedDimensions(axis: 1)).sum(axis: -1)          // [H,D]

        // h'[head,dv,dk] = w[dk]*h + v[dv]*k[dk] + sa[dv]*b[dk]
        let wTerm = h * wf.expandedDimensions(axis: 1)                       // [H,D,D] (по dk)
        let vk = vf.expandedDimensions(axis: 2) * kf.expandedDimensions(axis: 1)  // [H,D,D]
        let sab = sa.expandedDimensions(axis: 2) * bf.expandedDimensions(axis: 1) // [H,D,D]
        let hNew = wTerm + vk + sab

        // out[head,dv] = Σ_dk h'[head,dv,dk] * r[head,dk]
        let out = (hNew * rf.expandedDimensions(axis: 1)).sum(axis: -1)      // [H,D]
        return (out, hNew)
    }

    // ─────────────── tmix для одного токена ───────────────
    // x: [1, D] (выход ln1). Возвращает (res [1,D]) и мутирует state.
    private func tmixStep(_ x: MLXArray, _ layer: Int, _ state: inout RWKVState) -> MLXArray {
        let p = "blocks.\(layer).tmix."
        let D = cfg.nEmbd, H = cfg.nHead, S = cfg.headSize

        // fp16-модель (норма .rwkvq): prev приводится к типу x, как это
        // делает параллельный путь (rwkvTokenShift). Иначе пустое состояние
        // (оно заводится в bf16) или состояние из батчевого (стопка слоёв,
        // fp32) подняло бы слой 0 до fp32, и шаг разошёлся бы с ядром.
        // ТОЛЬКО для fp16: у bf16-модели шаг после моста из батчевого
        // состояния считает слой 0 в fp32 с самого начала, под этим сняты
        // эталоны декода, и сдвигать их незачем.
        let prev = x.dtype == .float16 ? state.tmixPrev[layer].asType(.float16)
                                       : state.tmixPrev[layer]      // [1,D]
        let xx = prev - x                     // token-shift: prev - x
        state.tmixPrev[layer] = x             // обновляем shift-state

        // Шесть лерпов одним broadcast: xs = x + xx*[6,1,D] -> [6,1,D].
        // Порядок в стеке -- r,w,k,v,a,g (см. xcoefStack), и он же
        // повторён здесь; перепутать их местами значит посчитать
        // правдоподобную чушь, поэтому разбор идёт явными индексами, а
        // не кортежем.
        let xr, xw, xk, xv, xa, xg: MLXArray
        if let coef = xcoefStack(layer) {
            let xs = x + xx * coef
            xr = xs[0]; xw = xs[1]; xk = xs[2]
            xv = xs[3]; xa = xs[4]; xg = xs[5]
        } else {
            xr = x + xx * gg(p+"x_r"); xw = x + xx * gg(p+"x_w"); xk = x + xx * gg(p+"x_k")
            xv = x + xx * gg(p+"x_v"); xa = x + xx * gg(p+"x_a"); xg = x + xx * gg(p+"x_g")
        }

        let r, k0: MLXArray
        var v: MLXArray
        if let (fr, fk, fv) = decodeRKV(xr, xk, xv, layer: layer) {
            r = fr.reshaped([H, S]); k0 = fk.reshaped([H, S]); v = fv.reshaped([H, S])
        } else {
            r = pj(xr, p+"r_proj.weight").reshaped([H, S])
            k0 = pj(xk, p+"k_proj.weight").reshaped([H, S])
            v = pj(xv, p+"v_proj.weight").reshaped([H, S])
        }

        // Низкоранговые ветки (gate, v, a, w) — плотные матрицы в типе
        // параметров. Когда x уже fp32 (все слои после первого WKV), обычный
        // матмул повышал бы МАТРИЦУ до fp32 на каждый вызов: на 1.5B это
        // ~2 млн элементов на слой на токен, то есть сотни мегабайт трафика
        // ради восьми умножений на вектор. В норме .rwkvq приводится вход:
        // (x в типе матрицы) · Wᵀ, результат — обратно в тип x. Так же
        // считает Metal-бэкенд rwkv-quant (`_mm`). У плотной модели счёт
        // прежний — под ним сняты эталоны декода.
        let narrow = useStepKernels && rwkvqBaseDType != nil
        func lin(_ y: MLXArray, _ m: MLXArray) -> MLXArray {
            guard narrow, y.dtype != m.dtype else { return matmul(y, m.transposed()) }
            narrowBranchCalls += 1
            return matmul(y.asType(m.dtype), m.transposed()).asType(y.dtype)
        }
        func lin(_ y: MLXArray, _ m: MLXArray, _ bias: MLXArray) -> MLXArray { lin(y, m) + bias }

        let gate = lin(sigmoid(lin(xg, gg(p+"g_lora_A.weight"))), gg(p+"g_lora_B.weight"))

        if layer == 0 {
            state.vFirst = v.reshaped([1, H, S])
        } else {
            let vv = sigmoid(lin(lin(xv, gg(p+"v_lora_A.weight")),
                                     gg(p+"v_lora_B.weight"), gg(p+"v_lora_B.bias"))).reshaped([H, S])
            let vf = state.vFirst!.reshaped([H, S])
            v = v + (vf - v) * vv
        }

        let a = sigmoid(lin(lin(xa, gg(p+"a_lora_A.weight")),
                                gg(p+"a_lora_B.weight"), gg(p+"a_lora_B.bias"))).reshaped([H, S])

        var ww = lin(tanh(lin(xw, gg(p+"w_lora_A.weight"))),
                         gg(p+"w_lora_B.weight"), gg(p+"w_lora_B.bias"))
        ww = wkv7Decay(ww, wkvDecay, dtype: x.dtype).reshaped([H, S])

        let kk = l2normLast(k0 * gg(p+"k_k"))
        let k = k0 * (1.0 + (a - 1.0) * gg(p+"k_a"))

        // WKV-шаг (fp32)
        let fused = useStepKernels && rwkvqBaseDType != nil
            && !castWKVOutputToComputeDType && wkvTailApplies(headSize: S)
        if fused {
            // один запуск на шаг WKV и один на хвост: group_norm + bonus + gate
            let (outK, hK) = wkv7StepForward(r, ww, k, v, -kk, kk * a, state.wkv[layer])
            state.wkv[layer] = hK
            stepKernelCalls += 1
            let tail = wkvTail(outK, r: r, k: k, v: v, rK: gg(p+"r_k"),
                               lnWeight: gg(p+"ln_x.weight"), lnBias: gg(p+"ln_x.bias"),
                               gate: gate, nHead: H, headSize: S)
            return pj(tail, p+"o_proj.weight")
        }
        var (outHD, hNew) = wkvStep(r, ww, k, v, -kk, kk * a, state.wkv[layer])
        state.wkv[layer] = hNew
        // Та же точка течи, что в параллельном пути (см. `castWKVOutput` в
        // RWKVBlock.swift). Состояние `hNew` остаётся fp32 ВСЕГДА — приводится
        // только выход, идущий в остаточный поток.
        if castWKVOutputToComputeDType { outHD = outHD.asType(x.dtype) }

        // ln_x (GroupNorm) для одного токена: [1, D]
        var out = lnXStep(outHD.reshaped([1, D]), gg(p+"ln_x.weight"), gg(p+"ln_x.bias"), H: H)
            .reshaped([H, S])
        // bonus = (r*k*r_k).sum(-1, keepdims) * v
        let bonus = (r * k * gg(p+"r_k")).sum(axis: -1, keepDims: true) * v   // [H,S]
        out = out + bonus

        return pj(out.reshaped([1, D]) * gate, p+"o_proj.weight")
    }

    // cmix для одного токена.
    private func cmixStep(_ x: MLXArray, _ layer: Int, _ state: inout RWKVState) -> MLXArray {
        let p = "blocks.\(layer).cmix."
        let prev = x.dtype == .float16 ? state.cmixPrev[layer].asType(.float16)
                                       : state.cmixPrev[layer]
        let xx = prev - x
        state.cmixPrev[layer] = x
        let xk = x + xx * gg(p+"x_k")
        let h = RWKVAblation.skipCmixKeyDecode    // только замер
            ? MLXArray.zeros([1, 4 * cfg.nEmbd], dtype: x.dtype) : relu(pj(xk, p+"key.weight"))
        cmixStepProbe?(layer, h)
        if RWKVAblation.skipCmixValueDecode { return MLXArray.zeros(x.shape, dtype: x.dtype) }   // только замер
        return pj(h * h, p+"value.weight")
    }

    // ─────────────── Публичные методы генерации ───────────────

    /// Обработать промпт ПАРАЛЛЕЛЬНЫМ проходом и оставить состояние, пригодное
    /// для пошагового декода. Возвращает логиты последнего токена `[vocab]`
    /// (не evaluated). Для B=1.
    ///
    /// Промпт — это последовательность, которая целиком известна заранее, то
    /// есть ровно тот случай, ради которого существует параллельный путь.
    /// Рекуррентный проход по промпту стоит столько же за токен, сколько
    /// генерация, и на длинном промпте это доминирующая часть ожидания.
    ///
    /// Своей арифметики здесь нет: `bodyWithState` — тот же проход, на котором
    /// стоит префикс-кэш реранкера. Расхождение с рекуррентным путём того же
    /// порядка, что между `body` и `step` вообще (замерено: 7.4e-7 на
    /// логитах), — это два ядра, считающие одно и то же, а не две разные
    /// модели. Рекуррентный вариант остался как `prefillRecurrent` и служит
    /// эталоном.
    ///
    /// **Состояние ПРОДОЛЖАЕТСЯ** (14.11): `ids` дописываются к тому, что
    /// `state` уже поглотил, — второй ход диалога, снимок, состояние после
    /// `generate` или `step`. Параллельный проход получает состояние входом
    /// (`asBatchState()`) — тот же путь, на котором реранкер продолжает с
    /// префикс-кэша. Начало последовательности — состояние из ОДНИХ НУЛЕЙ
    /// (`RWKVState(cfg:)` в любом типе) либо РОВНО `startState()`: с него
    /// проход идёт, как шёл всегда, — с подключённого начального состояния
    /// (`initialState`), если оно есть, иначе с нулей; выход побитно прежний.
    /// Второе условие не косметика: `startState()` хранит сдвиги в типе
    /// весов, а прямой путь берёт их fp32, и на `.rwkvq` (fp16-счёт поверх
    /// не-fp16 нормировок) продолжение с `startState()` расходится с прямым
    /// путём на 5e-4 в логитах; собранный префилл — ещё и иначе слит.
    /// Признак — сами значения, а не флаг: два состояния с одинаковыми
    /// числами продолжаются одинаково, в том числе прочитанные из файла.
    /// Цена — одна сверка состояния (одно чтение с GPU).
    ///
    /// До 14.11 `state` здесь ПЕРЕЗАПИСЫВАЛСЯ: второй ход через `generate`
    /// считался с нуля по одной новой реплике, история молча терялась
    /// (тест сравнивал путь сам с собой и был зелёным). Гейт —
    /// `PrefillContinuationTests`: продолжение против `step` по шагам.
    ///
    /// Собранный префилл (`useCompiledPrefill`) — только для начала
    /// последовательности; продолжение идёт обычным параллельным проходом.
    ///
    /// **Нарезка** (`prefillChunkTokens` > 0): промпт длиннее куска идёт
    /// кусками, последний — остатком. Начало сверяется один раз, по первому
    /// куску; остальные — продолжение того, что поглотили предыдущие.
    /// Логиты промежуточных кусков не нужны и не считаются — голова висит в
    /// графе невычисленной.
    ///
    /// Явного `eval` между кусками НЕТ, и это замер, а не забывчивость: граф
    /// MLX вычисляется в глубину, кусок за куском, и промежуточные массивы
    /// куска уходят раньше, чем начнётся следующий. 2.9B `.rwkvq`, T=4096,
    /// два круга вперемежку: с `state.eval()` после куска и без — пик тот
    /// же (+765 / +1140 МБ при кусках 256 / 512), без него на ~1% быстрее
    /// (нет ожидания GPU). Свойство держит тест пика памяти, а не строчка.
    public func prefill(_ ids: [Int], state: inout RWKVState) -> MLXArray {
        precondition(!ids.isEmpty, "prefill: пустой промпт")
        let n = prefillChunkTokens
        guard n > 0, ids.count > n else {
            return prefillPart(ids, state: &state, atStart: isSequenceStart(state))
        }
        var start = 0
        var atStart = isSequenceStart(state)
        while ids.count - start > n {
            _ = prefillPart(Array(ids[start ..< start + n]), state: &state, atStart: atStart)
            atStart = false
            start += n
        }
        return prefillPart(Array(ids[start...]), state: &state, atStart: atStart)
    }

    /// Один проход `prefill` без нарезки: с начала последовательности либо
    /// продолжением `state`.
    private func prefillPart(_ ids: [Int], state: inout RWKVState, atStart: Bool) -> MLXArray {
        let idsArray = MLXArray(ids.map { Int32($0) }, [1, ids.count])
        let lowMemory = prefillChunkTokens > 0      // барьер по слоям, см. prefillChunkTokens
        if atStart, !lowMemory, useCompiledPrefill, ids.count >= compiledPrefillMinTokens,
           trainLayers.isEmpty, !useBlockCheckpoint, stepIsCompilable {
            return prefillCompiled(idsArray, state: &state)
        }
        let (lnOut, batch) = bodyWithState(idsArray, state: atStart ? nil : state.asBatchState(),
                                           mask: nil, endIdx: nil, evalEachLayer: lowMemory)
        state = RWKVState(batch)
        let last = lnOut[0, ids.count - 1].reshaped([1, cfg.nEmbd])
        return pj(last, "head.weight").reshaped([cfg.vocab])
    }

    /// Начало последовательности для `prefill`: одни нули либо ровно
    /// `startState()` при действующем подключённом состоянии (внутри
    /// `withoutInitialState` подключённое не действует — там начало только
    /// нули). Одно чтение с GPU на обе сверки. NaN началом не считается:
    /// испорченное состояние продолжается и портит выход, а не подменяется
    /// молча стартом (тест `testNaNStateIsNotTreatedAsStart`).
    func isSequenceStart(_ s: RWKVState) -> Bool {
        precondition(s.wkv.count == cfg.nLayer && s.tmixPrev.count == cfg.nLayer
                     && s.cmixPrev.count == cfg.nLayer,
                     "состояние на \(s.wkv.count) слоёв, модель на \(cfg.nLayer)")
        if s.knownZero { return true }
        let parts = s.wkv + s.tmixPrev + s.cmixPrev
        func nonZero(_ xs: [MLXArray]) -> MLXArray {
            // число элементов «не нуль»: NaN != 0, так что NaN нулём не сочтётся
            MLX.stacked(xs.map { MLX.sum($0 .!= MLXArray(Float(0)).asType($0.dtype)).asType(.float32) }).sum()
        }
        var checks = [nonZero(parts)]
        if initialLayers != nil, !initialStateSuspended {
            let st = startState()
            let ref = st.wkv + st.tmixPrev + st.cmixPrev
            checks.append(MLX.stacked(zip(parts, ref).map { a, b in
                a.dtype == b.dtype && a.shape == b.shape
                    ? MLX.sum(a .!= b).asType(.float32) : MLXArray(Float(1))
            }).sum())
        }
        return MLX.stacked(checks).min().item(Float.self) == 0
    }

    /// Префилл через `compile`: граф параллельного прохода трассируется один
    /// раз НА ДЛИНУ промпта и дальше исполняется готовым, цепочки
    /// поэлементных операций сливаются. Те же правила, что у собранного шага
    /// (`useCompiledStep`): версия весов и запрет на bfloat16 в графе.
    ///
    /// Цена — трассировка на каждую новую длину. Кеш трасс MLX растёт с
    /// числом разных длин, поэтому после `compiledPrefillMaxLengths` длин
    /// функция пересоздаётся, и кеш начинается заново.
    private func prefillCompiled(_ idsArray: MLXArray, state: inout RWKVState) -> MLXArray {
        let T = idsArray.shape[1]
        if compiledPrefillFn == nil || compiledPrefillVersion != stepVersion
            || (!compiledPrefillLengths.contains(T)
                && compiledPrefillLengths.count >= compiledPrefillMaxLengths) {
            compiledPrefillFn = compile { [unowned self] ins in
                let (lnOut, batch) = self.bodyWithState(ins[0])
                let n = ins[0].shape[1]
                let last = lnOut[0, n - 1].reshaped([1, self.cfg.nEmbd])
                let logits = self.pj(last, "head.weight").reshaped([self.cfg.vocab])
                return [logits, batch.wkv, batch.tmixShift, batch.cmixShift]
            }
            compiledPrefillVersion = stepVersion
            compiledPrefillLengths = []
        }
        compiledPrefillLengths.insert(T)
        compiledPrefillCalls += 1
        let out = compiledPrefillFn!([idsArray])
        state = RWKVState(RWKVBatchState(wkv: out[1], tmixShift: out[2], cmixShift: out[3]))
        return out[0]
    }

    /// Тот же prefill, но токен за токеном через `step`.
    ///
    /// Оставлен НАМЕРЕННО, и не ради совместимости. Это эталон, относительно
    /// которого проверяется быстрый путь: тест «параллельный prefill согласен
    /// с рекуррентным» без него сравнивал бы параллельный проход сам с собой —
    /// то есть остался бы зелёным при полностью сломанном переносе состояния.
    ///
    /// Для длинных промптов пользоваться им незачем: он в разы медленнее.
    public func prefillRecurrent(_ ids: [Int], state: inout RWKVState) -> MLXArray {
        precondition(!ids.isEmpty, "prefill: пустой промпт")
        var logits = MLXArray.zeros([cfg.vocab])
        for id in ids {
            logits = step(id, state: &state)
            // eval на каждом токене ОБЯЗАТЕЛЕН, и это не «на всякий случай».
            //
            // MLX ленив: без него цикл не считает, а СТРОИТ граф — и к концу
            // длинного промпта это граф на тысячи шагов, который потом
            // разворачивается разом. В `generate` этого не видно, потому что
            // сэмплер читает выбранный id и тем самым вычисляет граф каждый
            // токен; здесь читать нечего.
            //
            // Найдено замером: прогон на 2048 токенов не закончился за
            // четверть часа и съел под два гигабайта, тогда как та же длина
            // по шагам с eval идёт секунды.
            state.eval()
        }
        return logits
    }

    /// Один шаг декодирования: id токена → logits [vocab] (не evaluated).
    ///
    /// `reshaped([1, D])` на обеих остаточных связях — не косметика.
    ///
    /// Множители token-shift (`x_r`, `x_k`, …) в x070 лежат как `[1,1,D]`, и
    /// `x + xx * gg(...)` разворачивает `[1,D]` в `[1,1,D]` по правилам
    /// бродкаста. Лишняя ось едет через gate в результат блока, оттуда в `x`
    /// следующего слоя, а из него — в СОСТОЯНИЕ: сдвиги слоя 0 оставались
    /// `[1,D]`, а всех верхних становились `[1,1,D]`.
    ///
    /// Считалось при этом всё правильно — бродкаст сходится, — и потому
    /// расхождение не проявлялось ничем: логиты верные, продолжение верное.
    /// Нашлось только сверкой ФОРМ с параллельным путём, который отдаёт
    /// честные `[1,D]`. Разъезд форм внутри одного типа оставлять нельзя:
    /// ровно так и появляется бродкаст там, где ждали совпадения размеров.
    ///
    /// Нормировка стоит здесь, а не внутри `tmixStep`/`cmixStep`, и ровно в
    /// двух местах — по одному на каждую запись в остаточный поток. Это
    /// проверяемо: снятие любой из двух даёт `[1,1,D]` в состоянии и роняет
    /// тест форм. Раньше их было четыре, и они друг друга ПОДМЕНЯЛИ — ни одна
    /// мутация не ловилась, потому что оставшиеся три чинили результат.
    public func step(_ id: Int, state: inout RWKVState) -> MLXArray {
        step(MLXArray([Int32(id)]), state: &state)
    }

    /// Тот же шаг, но токен приходит МАССИВОМ, а не числом.
    ///
    /// Разница не косметическая. `step(Int)` вынуждает вызывающего
    /// достать выбранный токен в CPU — то есть синхронизировать
    /// конвейер на каждом шаге. По трейсу это ~2 мс зазора CPU↔GPU, по
    /// прямому замеру 2.75 мс/ток на 2.9B из 32.26. С этой перегрузкой
    /// цикл генерации может держать токен на GPU и читать его назад
    /// реже, чем считает.
    public func step(_ id: MLXArray, state: inout RWKVState) -> MLXArray {
        guard useCompiledStep, stepIsCompilable else { return stepEager(id, state: &state) }
        let L = cfg.nLayer
        compiledStepCalls += 1
        // Пустое состояние заводится в bf16; в собранный граф bf16 не
        // пускается (см. useCompiledStep) — нули приводятся снаружи.
        let paramType = w["ln0.weight"]?.dtype ?? .float32
        func clean(_ a: [MLXArray]) -> [MLXArray] {
            a.map { $0.dtype == .bfloat16 ? $0.asType(paramType) : $0 }
        }
        if compiledStepFn == nil || compiledStepVersion != stepVersion {
            // Замыкание читает веса и переключатели В МОМЕНТ ТРАССИРОВКИ и
            // вшивает их в граф константами. Поэтому собранный шаг привязан
            // к версии (см. stepVersion): любая запись в веса, адаптеры,
            // базу или переключатель пути пересобирает его при следующем
            // вызове — устаревший граф не исполняется никогда.
            compiledStepFn = compile { [unowned self] ins in
                var st = RWKVState(wkv: Array(ins[1 ..< 1 + L]),
                                   tmixPrev: Array(ins[1 + L ..< 1 + 2 * L]),
                                   cmixPrev: Array(ins[1 + 2 * L ..< 1 + 3 * L]))
                let logits = self.stepEager(ins[0], state: &st)
                return [logits] + st.wkv + st.tmixPrev + st.cmixPrev + [st.vFirst!]
            }
            compiledStepVersion = stepVersion
        }
        let out = compiledStepFn!([id] + state.wkv + clean(state.tmixPrev) + clean(state.cmixPrev))
        state.wkv = Array(out[1 ..< 1 + L])
        state.tmixPrev = Array(out[1 + L ..< 1 + 2 * L])
        state.cmixPrev = Array(out[1 + 2 * L ..< 1 + 3 * L])
        state.vFirst = out[1 + 3 * L]
        return out[0]
    }

    /// Шаг покомандно, без `compile`: граф строится заново на каждый токен.
    func stepEager(_ id: MLXArray, state: inout RWKVState) -> MLXArray {
        let D = cfg.nEmbd
        // Через общий путь: таблица может быть квантованной.
        let emb = embedForBlock(id).reshaped([1, D])
        var x = layerNorm_(emb, gg("ln0.weight"), gg("ln0.bias"))
        for layer in 0 ..< cfg.nLayer {
            let h = tmixStep(layerNorm_(x, gg("blocks.\(layer).ln1.weight"),
                                        gg("blocks.\(layer).ln1.bias")), layer, &state)
            x = (x + h).reshaped([1, D])
            x = (x + cmixStep(layerNorm_(x, gg("blocks.\(layer).ln2.weight"),
                                         gg("blocks.\(layer).ln2.bias")), layer, &state))
                .reshaped([1, D])
        }
        let lnOut = layerNorm_(x, gg("ln_out.weight"), gg("ln_out.bias"))
        return pj(lnOut, "head.weight").reshaped([cfg.vocab])
    }
}

// ─────────────── Локальные утилиты (повтор для extension-доступа) ───────────────

private func l2normLast(_ x: MLXArray) -> MLXArray {
    x / sqrt((x * x).sum(axis: -1, keepDims: true) + 1e-12)
}
private func layerNorm_(_ x: MLXArray, _ weight: MLXArray, _ bias: MLXArray,
                        eps: Float = 1e-5) -> MLXArray {
    // fp16 — штатным ядром MLX, как в параллельном пути (см. layerNorm в
    // X070Backbone.swift): ручная формула в fp16 заметно грубее.
    if x.dtype == .float16 { return MLX.layerNorm(x, weight: weight, bias: bias, eps: eps) }
    let mean = x.mean(axis: -1, keepDims: true)
    let varc = (x - mean).square().mean(axis: -1, keepDims: true)
    return (x - mean) / sqrt(varc + eps) * weight + bias
}
private func linear_(_ x: MLXArray, _ w: MLXArray) -> MLXArray { matmul(x, w.transposed()) }
private func linear_(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray) -> MLXArray {
    matmul(x, w.transposed()) + b
}

// Per-token GroupNorm (eps=64e-5, pytorch_compatible): normalizes each head
// independently and ONLY over the current token — causally correct, unlike the
// parallel lnX (MLX GroupNorm on [B,T,D] mixes across all T).
private func lnXStep(_ x: MLXArray, _ weight: MLXArray, _ bias: MLXArray,
                     H: Int, eps: Float = 64e-5) -> MLXArray {
    let D = x.shape[x.shape.count - 1]
    let S = D / H
    let g = x.reshaped([H, S])
    let mean = g.mean(axis: -1, keepDims: true)
    let varc = (g - mean).square().mean(axis: -1, keepDims: true)
    let normed = ((g - mean) / sqrt(varc + eps)).reshaped([1, D])
    return normed * weight + bias
}
