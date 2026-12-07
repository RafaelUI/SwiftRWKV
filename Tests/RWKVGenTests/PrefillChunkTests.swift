//
//  PrefillChunkTests.swift
//  Нарезка префилла (`prefillChunkTokens`) и кэш снимков по префиксу
//  токенов (`PrefixStateCache`, `resume`) — 07.12.
//
//  Эталон — `step` по шагам: путь, с которым prefill обязан быть согласен
//  с точностью «параллельный против рекуррентного» (допуски — как в
//  PrefillContinuationTests, замер 14.11). Различающее в каждом сравнении —
//  неправильная сборка (последний кусок с нуля; хвост без кэша), отстоящая
//  от эталона на порядки дальше допуска.
//
import XCTest
import MLX
@testable import RWKVGen

final class PrefillChunkTests: XCTestCase {

    // 17 токенов: на 3-слойной крошечной модели начало ещё не забыто к концу
    // (с нуля по хвосту — 1.6e-2…3.5e-2 от эталона)
    let ids = [3, 17, 42, 5, 9, 33, 21, 8, 60, 2, 11, 14, 27, 6, 50, 1, 39]
    let attach = [9, 4, 33, 1]

    func model(_ dt: DType, seed: UInt64 = 7) -> X070Backbone {
        let cfg = TinyBackbone.config(nLayer: 3, vocab: 64)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg, seed: seed), cfg: cfg, computeDType: dt)
        bb.castWKVOutputToComputeDType = false   // точное тождество путей — без приведения выхода WKV (явно)
        return bb
    }

    func rel(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        let s = MLX.abs(b.asType(.float32)).max().item(Float.self)
        let d = MLX.abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        return s > 0 ? d / s : d
    }

    func bitwise(_ a: MLXArray, _ b: MLXArray) -> Bool {
        eval(a, b)
        return a.dtype == b.dtype && a.shape == b.shape && MLX.sum(a .!= b).item(Int.self) == 0
    }

    func bitwise(_ a: RWKVState, _ b: RWKVState) -> Bool {
        zip(a.wkv + a.tmixPrev + a.cmixPrev, b.wkv + b.tmixPrev + b.cmixPrev).allSatisfy { bitwise($0, $1) }
    }

    func worstState(_ a: RWKVState, _ b: RWKVState) -> Float {
        var w: Float = 0
        for l in 0 ..< a.wkv.count {
            w = max(w, rel(a.wkv[l], b.wkv[l]), rel(a.tmixPrev[l], b.tmixPrev[l]), rel(a.cmixPrev[l], b.cmixPrev[l]))
        }
        return w
    }

    func tol(_ dt: DType) -> Float { dt == .bfloat16 ? 2e-3 : 1e-5 }
    func tolState(_ dt: DType) -> Float {
        switch dt { case .float32: return 1e-5; case .float16: return 1e-3; default: return 5e-3 }
    }

    /// Шаги по `ids` с состояния `s`: логиты последнего и итоговое состояние.
    func stepwise(_ bb: X070Backbone, _ s: RWKVState, _ ids: [Int]) -> (MLXArray, RWKVState) {
        var st = s
        var lg = MLXArray.zeros([bb.cfg.vocab])
        for id in ids { lg = bb.step(id, state: &st); eval(lg) }
        st.eval()
        return (lg, st)
    }

    // ───────────────────────── нарезка ─────────────────────────

    /// По умолчанию нарезки нет; кусок не короче промпта — прежний путь побитно.
    func testDefaultAndLongChunkKeepTheOldPath() {
        let bb = model(.float32)
        XCTAssertEqual(bb.prefillChunkTokens, 0, "нарезка включена по умолчанию")
        var s0 = RWKVState(cfg: bb.cfg)
        let l0 = bb.prefill(ids, state: &s0)
        for n in [ids.count, ids.count + 5] {
            bb.prefillChunkTokens = n
            var s = RWKVState(cfg: bb.cfg)
            let l = bb.prefill(ids, state: &s)
            XCTAssertTrue(bitwise(l, l0), "кусок \(n) ≥ длины: логиты не прежние")
            XCTAssertTrue(bitwise(s, s0), "кусок \(n) ≥ длины: состояние не прежнее")
        }
    }

    /// Главное: нарезка любой длины (в том числе не делящей промпт нацело и
    /// в 1 токен) = шаги — по логитам и состоянию, во всех типах, с
    /// подключённым состоянием и без, обычным и собранным префиллом.
    func testChunkedMatchesStepwise() {
        for dt in [DType.float32, .bfloat16, .float16] {
            let bb = model(dt)
            for attached in [false, true] {
                bb.initialState = attached ? bb.foldPrompt(attach) : nil
                let (refL, refS) = stepwise(bb, bb.startState(), ids)
                for compiled in [false, true] {
                    bb.useCompiledPrefill = compiled
                    bb.compiledPrefillMinTokens = 4
                    for n in [1, 4, 5, 16, 64] {
                        let tag = "\(dt) подкл. \(attached) собр. \(compiled) кусок \(n)"
                        bb.prefillChunkTokens = n
                        var s = RWKVState(cfg: bb.cfg)
                        let calls = bb.compiledPrefillCalls
                        let lg = bb.prefill(ids, state: &s)
                        XCTAssertEqual(bb.compiledPrefillCalls, calls,
                                       "\(tag): собранный префилл в режиме нарезки (барьер внутри compile невозможен)")
                        XCTAssertLessThan(rel(lg, refL), tol(dt), "\(tag): логиты разошлись с шагами")
                        XCTAssertLessThan(worstState(s, refS), tolState(dt), "\(tag): состояние разошлось с шагами")
                        // различающее: последний кусок с начала последовательности
                        let tail = Array(ids[(((ids.count - 1) / n) * n)...])
                        var f = RWKVState(cfg: bb.cfg)
                        let cold = bb.prefill(tail, state: &f)
                        if tail.count < ids.count {
                            XCTAssertGreaterThan(rel(cold, refL), 5 * tol(dt),
                                                 "\(tag): хвост с нуля неотличим — сверка ничего не различает")
                        }
                    }
                }
                bb.useCompiledPrefill = false
                bb.compiledPrefillMinTokens = 64
                bb.prefillChunkTokens = 0
            }
            bb.initialState = nil
        }
    }

    /// Нарезка ПРОДОЛЖЕНИЯ: с состояния после первой реплики кусками = шаги.
    func testChunkedContinuationMatchesStepwise() {
        for dt in [DType.float32, .float16] {
            let bb = model(dt)
            var s1 = RWKVState(cfg: bb.cfg)
            _ = bb.prefill([7, 3, 12, 40], state: &s1)
            s1.eval()
            let (refL, refS) = stepwise(bb, s1, ids)
            bb.prefillChunkTokens = 5
            var s = s1
            let lg = bb.prefill(ids, state: &s)
            XCTAssertLessThan(rel(lg, refL), tol(dt), "\(dt): продолжение кусками разошлось с шагами")
            XCTAssertLessThan(worstState(s, refS), tolState(dt), "\(dt): состояние продолжения разошлось")
            var f = RWKVState(cfg: bb.cfg)
            XCTAssertGreaterThan(rel(bb.prefill(ids, state: &f), refL), 5 * tol(dt), "\(dt): старт с нуля неотличим")
        }
    }

    /// Ради чего нарезка: пик памяти определяется куском, а не промптом.
    /// Держит это порядок вычисления графа (кусок за куском), а не явный
    /// `eval` — проверяется само свойство.
    func testChunkingBoundsPeakMemory() {
        let cfg = TinyBackbone.config(nLayer: 2, nEmbd: 256, vocab: 64)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg, seed: 3), cfg: cfg, computeDType: .float32)
        let long = (0 ..< 4096).map { 1 + ($0 * 29) % 63 }
        func peak(_ n: Int) -> Int {
            bb.prefillChunkTokens = n
            var s = RWKVState(cfg: bb.cfg)
            GPU.clearCache()
            Memory.peakMemory = 0
            let base = Memory.activeMemory
            let lg = bb.prefill(long, state: &s)
            eval(lg); s.eval()
            return Memory.peakMemory - base
        }
        _ = peak(0)                      // прогрев ядер
        let whole = peak(0), chunked = peak(256)
        XCTAssertLessThan(Double(chunked), 0.25 * Double(whole),
                          "нарезка не снизила пик: целиком \(whole >> 20) МБ, кусками \(chunked >> 20) МБ")
        bb.prefillChunkTokens = 0
    }

    /// Режим нарезки ставит барьер после каждого слоя — и для промпта
    /// короче куска: на квантованной базе иначе плотные копии матриц
    /// нескольких слоёв живут разом. Числа — побитно те же, пик — ниже.
    /// Модель — 1.5B `.rwkvq` (`~/Develop/tests`): на 0.1B слои малы, и пик
    /// без барьера плавает 20…29 МБ против 16…18 с ним (зависит от того, что
    /// процесс делал раньше) — сверка там ненадёжна. Без файла — пропуск.
    func testLowMemoryModeLowersConstantPeakOnQuantisedBase() throws {
        let qp = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Develop/tests/rwkv7-g1l-1.5b-ctx34304.rwkvq").path
        try XCTSkipUnless(FileManager.default.fileExists(atPath: qp), "нет rwkv7-g1l-1.5b-ctx34304.rwkvq")
        let bb = try X070Backbone.load(fromRwkvq: qp)
        let short = (0 ..< 16).map { 300 + $0 * 41 }
        func peak(_ n: Int) -> (Int, MLXArray, RWKVState) {
            bb.prefillChunkTokens = n
            var s = RWKVState(cfg: bb.cfg)
            GPU.clearCache()
            Memory.peakMemory = 0
            let base = Memory.activeMemory
            let lg = bb.prefill(short, state: &s)
            eval(lg); s.eval()
            return (Memory.peakMemory - base, lg, s)
        }
        _ = peak(0); _ = peak(64)        // прогрев ядер
        let (plain, l0, s0) = peak(0)
        let (barrier, l1, s1) = peak(64)
        XCTAssertTrue(bitwise(l1, l0) && bitwise(s1, s0), "барьер изменил числа")
        print("пик префилла 16 токенов, 1.5B: без барьера \(plain >> 20) МБ, с барьером \(barrier >> 20) МБ")
        XCTAssertLessThan(Double(barrier), 0.6 * Double(plain),
                          "барьер не снизил пик: без него \(plain >> 20) МБ, с ним \(barrier >> 20) МБ")
        bb.prefillChunkTokens = 0
    }

    // ───────────────────────── кэш снимков ─────────────────────────

    /// Первый ход: кэш пуст — чтение с начала, снимок в точке; второй ход
    /// продолжает со снимка, и итог = промпт целиком с нуля = шаги.
    func testResumeContinuesFromSnapshot() {
        for dt in [DType.float32, .float16] {
            let bb = model(dt)
            let cache = PrefixStateCache()
            let turn1 = Array(ids[..<11]) + [20, 21]       // история (11) + хвост хода 1
            var s = RWKVState(cfg: bb.cfg)
            XCTAssertEqual(bb.resume(turn1, from: cache, checkpoints: [11], state: &s), 11, "\(dt): ход 1")
            XCTAssertEqual(cache.count, 1)
            var direct = RWKVState(cfg: bb.cfg)
            _ = bb.prefill(Array(ids[..<11]), state: &direct)
            XCTAssertTrue(bitwise(s, direct), "\(dt): снимок не равен prefill истории")

            let turn2 = ids                                 // та же история + другое продолжение
            var s2 = bb.startState()
            let n = bb.resume(turn2, from: cache, checkpoints: [14], state: &s2)
            XCTAssertEqual(n, 14, "\(dt): ход 2 не дошёл до точки")
            XCTAssertEqual(cache.count, 2)
            let lg = bb.prefill(Array(turn2[n...]), state: &s2)
            let (refL, refS) = stepwise(bb, RWKVState(cfg: bb.cfg), turn2)
            XCTAssertLessThan(rel(lg, refL), tol(dt), "\(dt): логиты со снимка разошлись с шагами")
            XCTAssertLessThan(worstState(s2, refS), tolState(dt), "\(dt): состояние со снимка разошлось")
            var f = RWKVState(cfg: bb.cfg)
            XCTAssertGreaterThan(rel(bb.prefill(Array(turn2[n...]), state: &f), refL), 5 * tol(dt),
                                 "\(dt): хвост без снимка неотличим")
        }
    }

    /// Снимок отдаётся, только если он СОБСТВЕННЫЙ префикс (хотя бы один
    /// токен остаётся на логиты), и из годных — самый длинный.
    func testLongestProperPrefix() {
        let bb = model(.float32)
        let cache = PrefixStateCache()
        var s = RWKVState(cfg: bb.cfg)
        _ = bb.resume(ids, from: cache, checkpoints: [3, 9, ids.count], state: &s)
        XCTAssertEqual(cache.entries.map { $0.tokens.count }, [3, 9], "точка = длина промпта не пропущена")
        // промпт ровно до снимка 9: снимок 9 не собственный — берётся 3
        XCTAssertEqual(bb.resume(Array(ids[..<9]), from: cache, state: &s), 3)
        XCTAssertEqual(bb.resume(ids, from: cache, state: &s), 9)
        // расходится на 6-м токене: годен только снимок 3
        var other = ids; other[5] += 1
        XCTAssertEqual(bb.resume(other, from: cache, state: &s), 3)
        // ничего общего: начало последовательности
        XCTAssertEqual(bb.resume([63, 62, 61, 60], from: cache, state: &s), 0)
        XCTAssertTrue(bb.isSequenceStart(s), "без снимка состояние — не начало")
        // точки вразнобой и с повтором, и ниже поглощённого
        let c2 = PrefixStateCache()
        _ = bb.resume(ids, from: c2, checkpoints: [9, 3, 9, 0, -2], state: &s)
        XCTAssertEqual(c2.entries.map { $0.tokens.count }, [3, 9])
    }

    /// Снимки чужой модели и модели в другом виде не находятся.
    func testForeignSnapshotsAreNotUsed() {
        let bb = model(.float32), other = model(.float32)
        let cache = PrefixStateCache()
        var s = RWKVState(cfg: bb.cfg)
        _ = bb.resume(ids, from: cache, checkpoints: [9], state: &s)
        XCTAssertEqual(other.resume(ids, from: cache, state: &s), 0, "снимок чужого объекта модели")
        XCTAssertEqual(bb.resume(ids, from: cache, state: &s), 9, "свой снимок не найден")
        bb.initialState = bb.foldPrompt(attach)
        XCTAssertEqual(bb.resume(ids, from: cache, state: &s), 0, "снимок до подключения состояния")
        bb.store(s, after: [1], in: cache)
        XCTAssertEqual(cache.count, 1, "устаревшие снимки не вычищены при записи")
        bb.initialState = nil
    }

    /// Вместимость: уходит давно не ИСПОЛЬЗОВАННЫЙ — найденный снимок
    /// становится свежим и переживает более поздний, но не тронутый.
    func testCapacityEvictsLeastRecentlyUsed() {
        let bb = model(.float32)
        let cache = PrefixStateCache(capacity: 2)
        var s = RWKVState(cfg: bb.cfg)
        _ = bb.resume(ids, from: cache, checkpoints: [3, 6], state: &s)          // [3, 6]
        XCTAssertEqual(bb.resume(Array(ids[..<5]), from: cache, state: &s), 3)   // 3 — свежий
        bb.store(s, after: Array(ids[..<9]), in: cache)                           // уходит 6
        XCTAssertEqual(cache.entries.map { $0.tokens.count }.sorted(), [3, 9],
                       "ушёл не тот: \(cache.entries.map { $0.tokens.count })")
    }

    /// Повтор префикса ЗАМЕНЯЕТ снимок, а не добавляет второй.
    func testStoringSamePrefixReplaces() {
        let bb = model(.float32)
        let cache = PrefixStateCache(capacity: 8)
        var a = RWKVState(cfg: bb.cfg), b = RWKVState(cfg: bb.cfg)
        _ = bb.prefill([1, 2, 3], state: &a)
        _ = bb.prefill([4, 5, 6], state: &b)
        bb.store(a, after: Array(ids[..<6]), in: cache)
        bb.store(b, after: Array(ids[..<6]), in: cache)
        XCTAssertEqual(cache.count, 1, "повтор префикса добавил второй снимок")
        var s = RWKVState(cfg: bb.cfg)
        XCTAssertEqual(bb.resume(ids, from: cache, state: &s), 6)
        XCTAssertTrue(bitwise(s, b), "найден не последний записанный снимок")
    }

    /// Кэш делят потоки: поиск и запись под замком. Без замка массив
    /// снимков рвётся на одновременных записи и поиске (падение или
    /// дубликаты и переполнение).
    func testConcurrentAccessIsSerialised() {
        let bb = model(.float32)
        let cache = PrefixStateCache(capacity: 16)
        var base = RWKVState(cfg: bb.cfg)
        _ = bb.prefill([1, 2, 3], state: &base)
        base.eval()
        let longer = ids + ids
        DispatchQueue.concurrentPerform(iterations: 4000) { i in
            if i % 2 == 0 {
                bb.store(base, after: Array(longer[..<(1 + i % 31)]), in: cache)
            } else {
                _ = cache.longestPrefix(of: longer, for: bb)
            }
        }
        let lens = cache.entries.map { $0.tokens.count }
        XCTAssertLessThanOrEqual(lens.count, 16, "переполнение: \(lens.count)")
        XCTAssertEqual(Set(lens).count, lens.count, "дубликаты префиксов: \(lens.sorted())")
    }

    /// Режим малой памяти одним вызовом: нарезка и потолок кэша буферов
    /// MLX (на весь процесс; прежний возвращается). После префилла целиком
    /// в кэше не больше потолка.
    func testLowMemoryModeSetsChunkAndBufferCache() {
        let cfg = TinyBackbone.config(nLayer: 2, nEmbd: 256, vocab: 64)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg, seed: 3), cfg: cfg, computeDType: .float32)
        let before = Memory.cacheLimit
        defer { Memory.cacheLimit = before }
        let limit = 8 << 20
        let prev = bb.enableLowMemoryMode(chunkTokens: 128, bufferCacheLimit: limit)
        XCTAssertEqual(prev, before, "возвращён не прежний потолок")
        XCTAssertEqual(bb.prefillChunkTokens, 128)
        XCTAssertEqual(Memory.cacheLimit, limit)
        bb.prefillChunkTokens = 0                           // целиком: транзиент заведомо больше потолка
        var s = RWKVState(cfg: bb.cfg)
        let lg = bb.prefill((0 ..< 2048).map { 1 + ($0 * 29) % 63 }, state: &s)
        eval(lg); s.eval()
        XCTAssertLessThanOrEqual(Memory.cacheMemory, limit,
                                 "кэш буферов \(Memory.cacheMemory >> 20) МБ больше потолка \(limit >> 20) МБ")
        XCTAssertEqual(X070Backbone.defaultLowMemoryBufferCache, 256 << 20)
    }

    /// Весь цикл через `generate`: продолжение со снимка жадно выдаёт то же,
    /// что полный промпт с нуля.
    func testGenerateFromSnapshotMatchesFullPrompt() {
        let bb = model(.float32)
        let tok = ByteTok()
        let cfg = GenerationConfig(maxTokens: 12, pipelined: false)
        let cache = PrefixStateCache()
        var s = RWKVState(cfg: bb.cfg)
        _ = bb.resume(Array(ids[..<12]) + [5], from: cache, checkpoints: [12], state: &s)
        var full = RWKVState(cfg: bb.cfg)
        let ref = bb.generate(prompt: ids, config: cfg, tokenizer: tok, state: &full)
        var st = RWKVState(cfg: bb.cfg)
        let n = bb.resume(ids, from: cache, state: &st)
        XCTAssertEqual(n, 12)
        let got = bb.generate(prompt: Array(ids[n...]), config: cfg, tokenizer: tok, state: &st)
        XCTAssertEqual(got.tokens, ref.tokens, "со снимка генерация другая")
    }
}

/// Токенизатор-заглушка: токен = байт.
private final class ByteTok: RWKVTokenizer {
    var count: Int { 64 }
    func encode(_ text: String) -> [Int] { text.utf8.map { Int($0) % 64 } }
    func decode(_ tokens: [Int]) -> String { String(decoding: tokens.map { UInt8($0 + 32) }, as: UTF8.self) }
    func rawBytes(_ id: Int) -> [UInt8]? { [UInt8(id + 32)] }
}
