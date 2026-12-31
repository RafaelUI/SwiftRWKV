import XCTest
import MLX
import MLXRandom
@testable import RWKVKernel

// ───────────────────────────────────────────────────────────────────────
//  Ядра обучаемого WKV: прямое со стейджингом, обратное по схеме Бо Пэна
//  (`wkv7BackwardV2`) и удержание выходов прямого ядра до обратного прохода
//  (`wkv7KeepForwardOutputs`) вместо пересчёта внутри VJP.
//
//  Лосс везде берёт ОБА выхода — out и h_out — и дифференцируется по всем
//  семи входам, включая начальное состояние: у обратного ядра семь выходов и
//  два котангента, и дефект в любом из них обязан быть виден.
// ───────────────────────────────────────────────────────────────────────

final class WKV7TrainKernelTests: XCTestCase {

    struct Case {
        let ins: [MLXArray]      // r, w, k, v, a, b, h0
        let g: MLXArray, gh: MLXArray
    }

    func makeCase(B: Int = 2, T: Int = 48, H: Int = 3, seed: UInt64 = 0) -> Case {
        let D = WKV7_HEAD_SIZE
        MLXRandom.seed(seed)
        func rnd(_ s: Float) -> MLXArray { MLXRandom.normal([B, T, H, D]) * s }
        let r = rnd(0.5), v = rnd(0.5), k = rnd(0.5)
        let kk = k / sqrt((k * k).sum(axis: -1, keepDims: true) + 1e-12)
        let a = -kk, b = kk * sigmoid(rnd(1.0))
        let w = exp(-0.606531 * sigmoid(rnd(1.0)))
        // состояние и котангент по нему — НЕсимметричные матрицы: перепутанные
        // строка и колонка на симметричной были бы не видны
        let h0 = MLXRandom.normal([B, H, D, D]) * 0.1
        let g = rnd(1.0), gh = MLXRandom.normal([B, H, D, D]) * 0.3
        eval(r, w, k, v, a, b, h0, g, gh)
        return Case(ins: [r, w, k, v, a, b, h0], g: g, gh: gh)
    }

    static let names = ["dr", "dw", "dk", "dv", "da", "db", "dh_in"]

    /// v3 = true — обратное ядро v3 с `P` линиями на столбец; иначе `v2` решает
    /// между v2 и прежним (v3 при этом выключено явно: оно по умолчанию).
    func kernelGrads(_ c: Case, v2: Bool = true, keep: Bool = true, v3: Bool = false, P: Int = 4,
                     wRaw: Bool = false) -> [MLXArray] {
        wkv7BackwardV2 = v2; wkv7KeepForwardOutputs = keep; wkv7BackwardV3 = v3; wkv7BackwardV3P = P
        defer { wkv7BackwardV2 = true; wkv7KeepForwardOutputs = true; wkv7BackwardV3 = true; wkv7BackwardV3P = 4 }
        let f = grad({ (i: [MLXArray]) -> [MLXArray] in
            let (o, h) = wkv7TrainWithState(i[0], i[1], i[2], i[3], i[4], i[5], i[6], wRaw: wRaw)
            return [(o * c.g).sum() + (h * c.gh).sum()]
        }, argumentNumbers: Array(0 ..< 7))
        let d = f(c.ins); eval(d); return d
    }

    func referenceGrads(_ c: Case) -> [MLXArray] {
        let f = grad({ (i: [MLXArray]) -> [MLXArray] in
            let (o, h) = wkv7ReferenceWithState(i[0], i[1], i[2], i[3], i[4], i[5], i[6])
            return [(o * c.g).sum() + (h * c.gh).sum()]
        }, argumentNumbers: Array(0 ..< 7))
        let d = f(c.ins); eval(d); return d
    }

    func rel(_ ref: MLXArray, _ got: MLXArray) -> Float {
        MLX.abs(ref - got).max().item(Float.self) / (MLX.abs(ref).max().item(Float.self) + 1e-9)
    }
    func mismatches(_ a: MLXArray, _ b: MLXArray) -> Int {
        Int((a .!= b).asType(.int32).sum().item(Int32.self))
    }

    /// Оба обратных ядра сходятся с автоградом эталона по всем семи выходам.
    func testBothBackwardKernelsMatchReference() {
        let c = makeCase()
        let ref = referenceGrads(c)
        for v2 in [true, false] {
            let got = kernelGrads(c, v2: v2, keep: true)
            let errs = zip(ref, got).map { rel($0, $1) }
            print("ОБРАТНОЕ ЯДРО \(v2 ? "по схеме Бо Пэна" : "прежнее") к эталону: "
                  + zip(Self.names, errs).map { String(format: "%@ %.1e", $0, $1) }.joined(separator: ", "))
            for (n, e) in zip(Self.names, errs) {
                XCTAssertLessThan(e, 1e-3, "\(n), ядро \(v2 ? "новое" : "прежнее")")
            }
            for (n, gk) in zip(Self.names, got) {
                XCTAssertGreaterThan(MLX.abs(gk).max().item(Float.self), 0, "\(n) нулевой")
            }
        }
    }

    /// Ядра считают одно и то же (порядок сложения разный), а переключатель
    /// действительно их меняет.
    func testBackwardKernelsAgreeAndTheSwitchWorks() {
        let c = makeCase(seed: 3)
        let new = kernelGrads(c, v2: true, keep: true), old = kernelGrads(c, v2: false, keep: true)
        let errs = zip(old, new).map { rel($0, $1) }
        print("ОБРАТНЫЕ ЯДРА между собой: "
              + zip(Self.names, errs).map { String(format: "%@ %.1e", $0, $1) }.joined(separator: ", "))
        for (n, e) in zip(Self.names, errs) { XCTAssertLessThan(e, 1e-4, n) }
        XCTAssertGreaterThan(zip(old, new).map { mismatches($0, $1) }.reduce(0, +), 0,
                             "переключатель wkv7BackwardV2 ничего не меняет")
    }

    /// Удержание выходов прямого ядра — тот же счёт, что пересчёт: градиенты
    /// ПОБИТНО равны. И пересчёта действительно нет: прямое ядро ставится в
    /// граф один раз на вызов, а не два.
    func testKeptForwardOutputsGiveTheSameGradientsWithoutRecompute() {
        for v2 in [true, false] {
            let c = makeCase(seed: 5)
            var n = wkv7TrainForwardLaunches
            let kept = kernelGrads(c, v2: v2, keep: true)
            XCTAssertEqual(wkv7TrainForwardLaunches - n, 1, "удержание: прямое ядро пересчитано")
            n = wkv7TrainForwardLaunches
            let recomputed = kernelGrads(c, v2: v2, keep: false)
            XCTAssertEqual(wkv7TrainForwardLaunches - n, 2, "пересчёт: прямое ядро не пересчитано")
            for (name, (x, y)) in zip(Self.names, zip(kept, recomputed)) {
                XCTAssertEqual(mismatches(x, y), 0, "\(name), v2 = \(v2)")
            }
        }
    }

    /// Прямой проход: оба режима дают побитно одно и то же и сходятся с
    /// эталоном; стейджинг и разорванные суммы числа не портят.
    func testForwardValueIsTheSameInBothModes() {
        let c = makeCase(seed: 9)
        func run(_ keep: Bool) -> (MLXArray, MLXArray) {
            wkv7KeepForwardOutputs = keep
            defer { wkv7KeepForwardOutputs = true }
            let o = wkv7TrainWithState(c.ins[0], c.ins[1], c.ins[2], c.ins[3], c.ins[4], c.ins[5], c.ins[6])
            eval(o.0, o.1); return o
        }
        let a = run(true), b = run(false)
        XCTAssertEqual(mismatches(a.0, b.0), 0)
        XCTAssertEqual(mismatches(a.1, b.1), 0)
        let ref = wkv7ReferenceWithState(c.ins[0], c.ins[1], c.ins[2], c.ins[3], c.ins[4], c.ins[5], c.ins[6])
        print(String(format: "ПРЯМОЕ ОБУЧАЕМОЕ ЯДРО к эталону: out %.1e, h_out %.1e", rel(ref.0, a.0), rel(ref.1, a.1)))
        XCTAssertLessThan(rel(ref.0, a.0), 1e-4)
        XCTAssertLessThan(rel(ref.1, a.1), 1e-4)
        // и с замороженным ядром (одним запуском на всю длину)
        let seq = wkv7ForwardWithState(c.ins[0], c.ins[1], c.ins[2], c.ins[3], c.ins[4], c.ins[5], c.ins[6])
        XCTAssertLessThan(rel(seq.0, a.0), 1e-4)
        XCTAssertLessThan(rel(seq.1, a.1), 1e-4)
    }

    /// Градиент доходит до параметра ВЫШЕ ядра и равен цепному правилу; через
    /// удержанные выходы прямого ядра (они под stopGradient) он не идёт.
    func testGradientReachesAParameterAboveTheKernel() {
        let c = makeCase(seed: 13)
        let dr = kernelGrads(c, v2: true, keep: true)[0]
        for keep in [true, false] {
            wkv7KeepForwardOutputs = keep
            defer { wkv7KeepForwardOutputs = true }
            let f = grad({ (p: [MLXArray]) -> [MLXArray] in
                let (o, h) = wkv7TrainWithState(c.ins[0] * p[0], c.ins[1], c.ins[2], c.ins[3],
                                                c.ins[4], c.ins[5], c.ins[6])
                return [(o * c.g).sum() + (h * c.gh).sum()]
            }, argumentNumbers: [0])
            let got = f([MLXArray(Float(1))])[0].item(Float.self)
            let want = (dr * c.ins[0]).sum().item(Float.self)
            XCTAssertEqual(got, want, accuracy: Swift.abs(want) * 1e-4 + 1e-4, "keep = \(keep)")
            XCTAssertNotEqual(got, 0)
        }
    }

    /// Абляция выключена по умолчанию: подмена обратного прохода нулями —
    /// только прибор замера.
    func testAblationIsOffByDefault() {
        XCTAssertFalse(RWKVAblation.skipWKVBackward)
        XCTAssertFalse(RWKVAblation.skipProjectionBackward)
        XCTAssertTrue(wkv7BackwardV2)
        XCTAssertTrue(wkv7KeepForwardOutputs)
        XCTAssertTrue(wkv7BackwardV3)
        XCTAssertEqual(wkv7BackwardV3P, 4)
    }

    // ── Обратное ядро v3 (31.12, порт из rwkv-metal 0.5.1) ─────────────────

    /// v3 сходится с автоградом эталона по всем семи выходам при P 2, 4, 8.
    func testV3MatchesReference() {
        let c = makeCase(seed: 21)
        let ref = referenceGrads(c)
        for P in [4, 2, 8] {
            let got = kernelGrads(c, v3: true, P: P)
            let errs = zip(ref, got).map { rel($0, $1) }
            print("ОБРАТНОЕ ЯДРО v3, P = \(P), к эталону: "
                  + zip(Self.names, errs).map { String(format: "%@ %.1e", $0, $1) }.joined(separator: ", "))
            for (n, e) in zip(Self.names, errs) { XCTAssertLessThan(e, 1e-3, "\(n), P = \(P)") }
            for (n, gk) in zip(Self.names, got) {
                XCTAssertGreaterThan(MLX.abs(gk).max().item(Float.self), 0, "\(n) нулевой, P = \(P)")
            }
        }
    }

    /// v3 и v2 считают одно и то же (меняется только порядок сложения): fp32,
    /// порог 2e-5 от максимума — на малой форме, на форме 1.5B (H = 32, B = 1) и
    /// на широкой сетке; переключатель действительно меняет ядро.
    func testV3AgreesWithV2() {
        for (B, T, H) in [(2, 48, 3), (1, 64, 32), (20, 32, 2)] {
            let c = makeCase(B: B, T: T, H: H, seed: 31)
            let v2 = kernelGrads(c, v2: true), v3 = kernelGrads(c, v3: true)
            let errs = zip(v2, v3).map { rel($0, $1) }
            print("v3 к v2, B\(B) T\(T) H\(H): "
                  + zip(Self.names, errs).map { String(format: "%@ %.1e", $0, $1) }.joined(separator: ", "))
            for (n, e) in zip(Self.names, errs) { XCTAssertLessThan(e, 2e-5, "\(n), B\(B) T\(T) H\(H)") }
            XCTAssertGreaterThan(zip(v2, v3).map { mismatches($0, $1) }.reduce(0, +), 0,
                                 "переключатель wkv7BackwardV3 ничего не меняет")
        }
    }

    /// Сырое затухание (`wRaw`): v3 — тот же w и тот же множитель dw/draw, что v2.
    func testV3WRawAgreesWithV2() {
        let c0 = makeCase(seed: 41)
        MLXRandom.seed(42)
        let raw = MLXRandom.normal(c0.ins[1].shape) * 3.0 - 2.0
        var ins = c0.ins; ins[1] = raw
        let c = Case(ins: ins, g: c0.g, gh: c0.gh)
        let v2 = kernelGrads(c, v2: true, wRaw: true), v3 = kernelGrads(c, v3: true, wRaw: true)
        let errs = zip(v2, v3).map { rel($0, $1) }
        print("v3 к v2, сырое w: " + zip(Self.names, errs).map { String(format: "%@ %.1e", $0, $1) }.joined(separator: ", "))
        for (n, e) in zip(Self.names, errs) { XCTAssertLessThan(e, 2e-5, n) }
        // и путь действительно сырой: без wRaw градиент по w другой
        let plain = kernelGrads(c, v3: true)
        XCTAssertGreaterThan(rel(v3[1], plain[1]), 1e-2, "wRaw не дошёл до ядра v3")
    }

    /// С v3 удержание выходов прямого ядра и пересчёт дают побитно одно и то же.
    func testV3KeptAndRecomputedAreBitwiseEqual() {
        let c = makeCase(seed: 51)
        let kept = kernelGrads(c, keep: true, v3: true), rec = kernelGrads(c, keep: false, v3: true)
        for (name, (x, y)) in zip(Self.names, zip(kept, rec)) { XCTAssertEqual(mismatches(x, y), 0, name) }
    }
}
