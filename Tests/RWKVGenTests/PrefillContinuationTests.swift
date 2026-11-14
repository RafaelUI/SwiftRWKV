//
//  PrefillContinuationTests.swift
//  `prefill` ПРОДОЛЖАЕТ входное состояние (14.11).
//
//  До 14.11 prefill состояние перезаписывал, и второй ход `generate` с
//  состоянием первого считался с нуля — логиты второго хода были побитно
//  равны логитам с пустого состояния (ревью 11.11, п. 3.1). Тест снимка
//  этого не видел: он сравнивал путь сам с собой.
//
//  Эталон здесь — `step` по шагам с того же состояния: другой путь
//  (рекуррентный), которому prefill обязан быть согласен с точностью
//  «параллельный против рекуррентного». Различающее в каждом сравнении —
//  старт с нуля, отстоящий от эталона на порядки дальше допуска: без него
//  тест прошёл бы и при prefill, который состояние не читает.
//
//  Начало последовательности (нули в любом типе, ровно `startState()`)
//  обязано идти прежним путём побитно — сверка с прямым вызовом
//  `bodyWithState(ids)` (прежняя формула) и с нулевым стартом.
//
import XCTest
import MLX
@testable import RWKVGen

final class PrefillContinuationTests: XCTestCase {

    let first = [3, 17, 42, 5, 9, 33, 21, 8, 60, 2, 11]
    let more = [14, 27, 6, 50, 1, 39]
    let attach = [9, 4, 33, 1]

    func model(_ dt: DType) -> X070Backbone {
        let cfg = TinyBackbone.config(nLayer: 3, vocab: 64)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg, seed: 7), cfg: cfg, computeDType: dt)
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
        return a.dtype == b.dtype && a.shape == b.shape
            && MLX.sum(a .!= b).item(Int.self) == 0
    }

    func bitwise(_ a: RWKVState, _ b: RWKVState) -> Bool {
        zip(a.wkv + a.tmixPrev + a.cmixPrev, b.wkv + b.tmixPrev + b.cmixPrev).allSatisfy { bitwise($0, $1) }
    }

    /// Допуск «параллельный против рекуррентного» на этой модели, по типу
    /// счёта (относительный, к максимуму эталона). Замер 14.11, логиты /
    /// состояние: fp32 1.9e-7 / 3.9e-7, bf16 8.6e-5 / 9.4e-4, fp16 3.9e-7 /
    /// 9.7e-5; допуск — с запасом ×5 и больше. Старт с нуля отстоит от
    /// эталона на 1.6e-2…3.5e-2 — различающее требует больше 5 допусков.
    func tol(_ dt: DType) -> Float {
        switch dt {
        case .float32, .float16: return 1e-5
        default: return 2e-3
        }
    }

    func tolState(_ dt: DType) -> Float {
        switch dt {
        case .float32: return 1e-5
        case .float16: return 1e-3
        default: return 5e-3
        }
    }

    /// Состояние после первого хода — `startState()` + prefill(first).
    func afterFirst(_ bb: X070Backbone) -> RWKVState {
        var s = bb.startState()
        _ = bb.prefill(first, state: &s)
        s.eval()
        return s
    }

    /// Шаги по `ids` с состояния `s`: логиты последнего и итоговое состояние.
    func stepwise(_ bb: X070Backbone, _ s: RWKVState, _ ids: [Int]) -> (MLXArray, RWKVState) {
        var st = s
        var lg = MLXArray.zeros([bb.cfg.vocab])
        for id in ids { lg = bb.step(id, state: &st); eval(lg) }
        st.eval()
        return (lg, st)
    }

    /// Главное: prefill второго хода с состояния первого = step по шагам —
    /// по логитам и по состоянию послойно, во всех типах, с подключённым
    /// состоянием и без, обычным и собранным префиллом.
    func testContinuationMatchesStepwise() {
        for dt in [DType.float32, .bfloat16, .float16] {
            let bb = model(dt)
            for attached in [false, true] {
                bb.initialState = attached ? bb.foldPrompt(attach) : nil
                for compiled in [false, true] {
                    bb.useCompiledPrefill = compiled
                    bb.compiledPrefillMinTokens = 4   // собранный путь и на коротких репликах
                    // `long` (70 токенов) сюда не входит: крошечная модель за 70
                    // токенов забывает первый ход целиком (с нуля — 3e-7 к
                    // эталону), и сверка перестаёт что-либо различать
                    for ids in [more] {
                        let tag = "\(dt) подкл. \(attached) собр. \(compiled) T=\(ids.count)"
                        let s1 = afterFirst(bb)
                        let (refL, refS) = stepwise(bb, s1, ids)
                        var cont = s1
                        let got = bb.prefill(ids, state: &cont)
                        var fresh = bb.startState()
                        let cold = bb.prefill(ids, state: &fresh)
                        let d = rel(got, refL), dCold = rel(cold, refL)
                        XCTAssertLessThan(d, tol(dt), "\(tag): продолжение разошлось с шагами")
                        XCTAssertGreaterThan(dCold, 5 * tol(dt),
                                             "\(tag): старт с нуля неотличим от продолжения — сверка ничего не различает")
                        var worst: Float = 0
                        for l in 0 ..< bb.cfg.nLayer {
                            worst = max(worst, rel(cont.wkv[l], refS.wkv[l]),
                                        rel(cont.tmixPrev[l], refS.tmixPrev[l]),
                                        rel(cont.cmixPrev[l], refS.cmixPrev[l]))
                            XCTAssertEqual(cont.wkv[l].shape, refS.wkv[l].shape, "\(tag): форма wkv слоя \(l)")
                            XCTAssertEqual(cont.tmixPrev[l].shape, [1, bb.cfg.nEmbd], "\(tag): форма tmix слоя \(l)")
                        }
                        XCTAssertLessThan(worst, tolState(dt), "\(tag): состояние разошлось с шагами")
                    }
                }
                bb.useCompiledPrefill = false
                bb.compiledPrefillMinTokens = 64
            }
            bb.initialState = nil
        }
    }

    /// Начало последовательности идёт ПРЕЖНИМ путём побитно: нули любого
    /// типа и `startState()` — состояние как у прямого `bodyWithState(ids)`
    /// (формула до 14.11), логиты как у нулевого старта; с подключённым
    /// состоянием и без. (Побитность к коду до 14.11 целиком — дампом
    /// 3448 массивов до / после правки, WKV-kvant/work_1114.)
    func testStartStatesKeepTheOldPath() {
        for dt in [DType.float32, .bfloat16, .float16] {
            let bb = model(dt)
            let mdt = bb.weight("ln0.weight").dtype
            for attached in [false, true] {
                bb.initialState = attached ? bb.foldPrompt(attach) : nil
                // состояние — прежней формулой напрямую; логиты — с нулевого
                // старта bf16 (его началом считает любая редакция)
                let oldS = RWKVState(bb.states(MLXArray(first.map { Int32($0) }, [1, first.count])))
                var z = RWKVState(cfg: bb.cfg)
                let oldL = bb.prefill(first, state: &z)
                for (name, s0) in [("нули bf16", RWKVState(cfg: bb.cfg)),
                                   ("нули fp16", RWKVState(cfg: bb.cfg, dtype: .float16)),
                                   ("нули в типе весов", RWKVState(cfg: bb.cfg, dtype: mdt)),
                                   ("startState()", bb.startState())] {
                    var s = s0
                    let lg = bb.prefill(first, state: &s)
                    XCTAssertTrue(bitwise(lg, oldL), "\(dt) подкл. \(attached), \(name): логиты не прежние")
                    XCTAssertTrue(bitwise(s, oldS), "\(dt) подкл. \(attached), \(name): состояние не прежнее")
                }
            }
            bb.initialState = nil
        }
    }

    /// `startState()` с подключённым состоянием — тоже начало, а не
    /// продолжение явным состоянием: там, где эти два пути расходятся
    /// (собранный префилл; `.rwkvq`, где сдвиги `startState()` в типе
    /// весов), выход обязан совпасть с нулевым стартом побитно. На крошечной
    /// fp32-модели пути побитно равны, поэтому здесь реальная 0.1B и
    /// фикстура `.rwkvq`; без них — пропуск.
    func testStartStateIsStartWhereThePathsDiffer() throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let mp = home.appendingPathComponent("Develop/SwiftRWKV/.testdata/world_0.1b_x070.safetensors").path
        let qp = home.appendingPathComponent("Develop/WKV-kvant/files_0110/0p1b_compression.rwkvq").path
        var cases: [(String, X070Backbone, Bool)] = []
        if FileManager.default.fileExists(atPath: mp) {
            let w = try loadArrays(url: URL(fileURLWithPath: mp))
            let bb = X070Backbone(weights: w, cfg: X070Config(nLayer: 12, nEmbd: 768, headSize: 64, vocab: 65536),
                                  computeDType: .float32)
            cases.append(("0.1B fp32, собранный префилл", bb, true))
        }
        if FileManager.default.fileExists(atPath: qp) {
            cases.append(("0.1B COMPRESSION", try X070Backbone.load(fromRwkvq: qp), false))
        }
        try XCTSkipIf(cases.isEmpty, "нет ни world_0.1b_x070.safetensors, ни 0p1b_compression.rwkvq")
        let ids = (0 ..< 80).map { 300 + ($0 * 37) % 9000 }
        for (name, bb, compiled) in cases {
            bb.useCompiledPrefill = compiled
            bb.initialState = bb.foldPrompt([500, 21, 7044, 11])
            var z = RWKVState(cfg: bb.cfg)
            let zl = bb.prefill(ids, state: &z)
            var st = bb.startState()
            let sl = bb.prefill(ids, state: &st)
            XCTAssertTrue(bitwise(sl, zl), "\(name): startState() пошёл не как начало")
            XCTAssertTrue(bitwise(st, z), "\(name): состояние после startState() не как с нулевого старта")
            // различающее: явное продолжение с тех же чисел здесь действительно другое
            var explicit = bb.startState()
            let el = bb.withoutInitialState { bb.prefill(ids, state: &explicit) }
            XCTAssertFalse(bitwise(el, zl), "\(name): пути не расходятся — тест ничего не различает")
            bb.initialState = nil
            bb.useCompiledPrefill = false
        }
    }

    /// Внутри `withoutInitialState` подключённое не действует, поэтому
    /// `startState()` (числа подключённого) — не начало, а явное состояние:
    /// продолжение с него = шаги с него, и не равно старту с нулей.
    func testStartStateUnderSuspensionContinuesExplicitly() {
        let bb = model(.float32)
        bb.initialState = bb.foldPrompt(attach)
        let s = bb.startState()
        bb.withoutInitialState {
            let (refL, _) = stepwise(bb, s, more)
            var a = s
            let got = bb.prefill(more, state: &a)
            var z = RWKVState(cfg: bb.cfg)
            let cold = bb.prefill(more, state: &z)
            XCTAssertLessThan(rel(got, refL), tol(.float32), "под приостановкой startState() не продолжился")
            XCTAssertGreaterThan(rel(cold, refL), 5 * tol(.float32), "нули и подключённое неотличимы")
        }
        bb.initialState = nil
    }

    /// NaN в состоянии — не «нули»: prefill продолжает и NaN доходит до
    /// логитов, а не подменяется молча чистым стартом.
    func testNaNStateIsNotTreatedAsStart() {
        let bb = model(.float32)
        var s = RWKVState(cfg: bb.cfg, dtype: .float32)
        s.wkv[1] = s.wkv[1] * Float.nan
        let lg = bb.prefill(more, state: &s)
        XCTAssertTrue(MLX.isNaN(lg).any().item(Bool.self), "NaN-состояние сочтено началом")
        var z = RWKVState(cfg: bb.cfg, dtype: .float32)
        XCTAssertFalse(MLX.isNaN(bb.prefill(more, state: &z)).any().item(Bool.self))
    }

    /// Состояние, в котором ненулевой ровно один элемент, — уже не начало;
    /// в каждой из трёх частей и записью в свежее `RWKVState(cfg:)` (запись
    /// обязана снять подсказку `knownZero`), и в состоянии без подсказки.
    func testSingleNonZeroElementIsNotStart() {
        let bb = model(.float32)
        let E = bb.cfg.nEmbd, H = bb.cfg.nHead, S = bb.cfg.headSize
        let row = MLXArray((0 ..< E).map { $0 == E - 1 ? Float(0.5) : 0 }, [1, E])
        let mat = MLXArray((0 ..< H * S * S).map { $0 == 7 ? Float(0.5) : 0 }, [H, S, S])
        for part in 0 ..< 3 {
            var s = RWKVState(cfg: bb.cfg, dtype: .float32)
            XCTAssertTrue(s.knownZero)
            switch part {
            case 0: s.wkv[2] = mat
            case 1: s.tmixPrev[2] = row
            default: s.cmixPrev[2] = row
            }
            XCTAssertFalse(s.knownZero, "часть \(part): запись не сняла подсказку")
            XCTAssertFalse(bb.isSequenceStart(s), "часть \(part): один ненулевой элемент сочтён началом")
            var t = s
            t.knownZero = false
            XCTAssertFalse(bb.isSequenceStart(t), "часть \(part): без подсказки — тоже не начало")
        }
        XCTAssertTrue(bb.isSequenceStart(RWKVState(cfg: bb.cfg)))
        // нули без подсказки — тоже начало (решают значения)
        var z = RWKVState(RWKVState(cfg: bb.cfg, dtype: .float32).asBatchState())
        XCTAssertFalse(z.knownZero)
        XCTAssertTrue(bb.isSequenceStart(z))
        z.eval()
    }

    /// Второй ход `generate` с состояния первого = ручной цикл: шаги по
    /// реплике, затем жадный выбор `step` за `step` — те же токены и
    /// состояние в пределах допуска; с конвейером и без.
    func testGenerateSecondTurnContinuesTheConversation() throws {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Develop/SwiftRWKV/.testdata/rwkv_vocab_v20230424.txt").path
        try XCTSkipUnless(FileManager.default.fileExists(atPath: path), "нет словаря World")
        let tok = try XCTUnwrap(WorldTokenizer(vocabURL: URL(fileURLWithPath: path)))
        let bb = model(.float32)
        for pipelined in [true, false] {
            let cfg = GenerationConfig(maxTokens: 8, pipelined: pipelined)
            var s = bb.startState()
            let t1 = bb.generate(prompt: first, config: cfg, tokenizer: tok, state: &s)
            s.eval()
            let s1 = s
            let t2 = bb.generate(prompt: more, config: cfg, tokenizer: tok, state: &s)

            var (lg, ref) = stepwise(bb, s1, more)
            var want: [Int] = []
            for _ in 0 ..< 8 {
                let id = lg.argMax().item(Int.self)
                want.append(id)
                lg = bb.step(id, state: &ref)
                eval(lg)
            }
            XCTAssertEqual(t2.tokens, want, "конвейер \(pipelined): второй ход не продолжает первый")
            XCTAssertEqual(t1.tokens.count, 8)
            for l in 0 ..< bb.cfg.nLayer {
                XCTAssertLessThan(rel(s.wkv[l], ref.wkv[l]), tol(.float32), "конвейер \(pipelined): wkv слоя \(l)")
            }
        }
    }
}
