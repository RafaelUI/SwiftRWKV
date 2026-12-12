import XCTest
import MLX
import MLXRandom
@testable import RWKVKernel
@testable import RWKVGen

// ───────────────────────────────────────────────────────────────────────
//  Затухание w в fp32 (12.12, порт W_IN_KERNEL из rwkv-metal 0.5.0).
//
//  Гейты: ядро с сырым w ПОБИТНО равно ядру, получившему w в fp32 от
//  операций MLX (прямой проход и все градиенты, кроме градиента по самому
//  сырому значению — там другой порядок умножений цепного правила); паддинг
//  сырым WKV7_W_RAW_PAD — ровно w = 1; на каждом пути модели `.inKernel`
//  побитно равен `.fp32`, а `.rounded` от него отличается (режим читается
//  везде); смена режима пересобирает собранный шаг. Что `.rounded` побитно
//  равен коду до правки, проверено снимком WDecayDump (до и после — ноль).
// ───────────────────────────────────────────────────────────────────────

final class WKVDecayTests: XCTestCase {

    // ── ядро ──

    struct Case {
        let ins: [MLXArray]      // r, raw, k, v, a, b, h0
        let g: MLXArray, gh: MLXArray
    }

    func makeCase(B: Int = 2, T: Int = 32, H: Int = 3, raw rawType: DType, seed: UInt64 = 3) -> Case {
        let D = WKV7_HEAD_SIZE
        MLXRandom.seed(seed)
        func rnd(_ s: Float) -> MLXArray { MLXRandom.normal([B, T, H, D]) * s }
        let r = rnd(0.5), v = rnd(0.5), k = rnd(0.5)
        let kk = k / sqrt((k * k).sum(axis: -1, keepDims: true) + 1e-12)
        let a = -kk, b = kk * sigmoid(rnd(1.0))
        // широкий диапазон: и медленные каналы (σ → 0, w → 1), и быстрые
        let raw = (rnd(3.0) - 2.0).asType(rawType)
        let h0 = MLXRandom.normal([B, H, D, D]) * 0.1
        let g = rnd(1.0), gh = MLXRandom.normal([B, H, D, D]) * 0.3
        eval(r, raw, k, v, a, b, h0, g, gh)
        return Case(ins: [r, raw, k, v, a, b, h0], g: g, gh: gh)
    }

    /// raw → ядро с wRaw, либо w = wkv7Decay(raw) операциями MLX → обычное ядро.
    func wkv(_ i: [MLXArray], raw: Bool) -> (MLXArray, MLXArray) {
        let w = raw ? i[1] : wkv7Decay(i[1], .fp32, dtype: .float32)
        return wkv7TrainWithState(i[0], w, i[2], i[3], i[4], i[5], i[6], wRaw: raw)
    }

    func grads(_ c: Case, raw: Bool, v2: Bool, keep: Bool) -> [MLXArray] {
        wkv7BackwardV2 = v2; wkv7KeepForwardOutputs = keep
        defer { wkv7BackwardV2 = true; wkv7KeepForwardOutputs = true }
        let f = grad({ (i: [MLXArray]) -> [MLXArray] in
            let (o, h) = self.wkv(i, raw: raw)
            return [(o * c.g).sum() + (h * c.gh).sum()]
        }, argumentNumbers: Array(0 ..< 7))
        let d = f(c.ins); eval(d); return d
    }

    func mismatches(_ a: MLXArray, _ b: MLXArray) -> Int {
        Int((a .!= b).asType(.int32).sum().item(Int32.self))
    }
    func rel(_ ref: MLXArray, _ got: MLXArray) -> Float {
        MLX.abs(ref - got).max().item(Float.self) / (MLX.abs(ref).max().item(Float.self) + 1e-30)
    }

    /// Прямой проход ядра с сырым w побитно равен w в fp32 от операций MLX — при
    /// сыром значении в fp32, bf16 и fp16, с удержанием выходов и с пересчётом.
    func testRawKernelForwardIsBitwiseFP32Decay() {
        for rt in [DType.float32, .bfloat16, .float16] {
            let c = makeCase(raw: rt)
            for keep in [true, false] {
                wkv7KeepForwardOutputs = keep
                defer { wkv7KeepForwardOutputs = true }
                let before = wkv7TrainRawLaunches
                let (o1, h1) = wkv(c.ins, raw: false)
                let (o2, h2) = wkv(c.ins, raw: true)
                eval(o1, h1, o2, h2)
                XCTAssertEqual(mismatches(o1, o2), 0, "out, \(rt), keep \(keep)")
                XCTAssertEqual(mismatches(h1, h2), 0, "h_out, \(rt), keep \(keep)")
                XCTAssertGreaterThan(wkv7TrainRawLaunches, before, "сырое ядро не запускалось")
            }
        }
    }

    /// Градиенты обоих обратных ядер: по r, k, v, a, b, h0 — побитно (ядро читает
    /// тот же w), по сырому значению — до порядка умножений цепного правила.
    func testRawKernelGradients() {
        let c = makeCase(raw: .float32)
        let names = ["dr", "draw", "dk", "dv", "da", "db", "dh_in"]
        for v2 in [true, false] {
            for keep in [true, false] {
                let ref = grads(c, raw: false, v2: v2, keep: keep)
                let got = grads(c, raw: true, v2: v2, keep: keep)
                for i in 0 ..< 7 where i != 1 {
                    XCTAssertEqual(mismatches(ref[i], got[i]), 0, "\(names[i]), v2 \(v2), keep \(keep)")
                }
                let e = rel(ref[1], got[1])
                print(String(format: "draw: ядро %@, keep %@ — отн. %.2e", v2 ? "v2" : "v1", keep ? "да" : "нет", e))
                XCTAssertLessThan(e, 1e-5, "draw, v2 \(v2), keep \(keep)")
                XCTAssertGreaterThan(MLX.abs(got[1]).max().item(Float.self), 0, "draw нулевой")
            }
        }
    }

    /// Пад сырым WKV7_W_RAW_PAD — ровно w = 1: тот же выход и состояние, что у
    /// обычного ядра с w = 1 на тех же позициях (k = b = 0 там же).
    func testRawPadIsExactlyOne() {
        let c = makeCase(raw: .float32)
        let T = c.ins[0].shape[1]
        let real = MLXArray((0 ..< T).map { Float($0 < 21 ? 1 : 0) }).reshaped([1, T, 1, 1])
        let rawPad = MLX.where(real .> 0, c.ins[1], MLXArray(WKV7_W_RAW_PAD))
        let wOne = MLX.where(real .> 0, wkv7Decay(c.ins[1], .fp32, dtype: .float32), MLXArray(Float(1)))
        let k = c.ins[2] * real, b = c.ins[5] * real
        let (o1, h1) = wkv7TrainWithState(c.ins[0], wOne, k, c.ins[3], c.ins[4], b, c.ins[6])
        let (o2, h2) = wkv7TrainWithState(c.ins[0], rawPad, k, c.ins[3], c.ins[4], b, c.ins[6], wRaw: true)
        XCTAssertEqual(mismatches(o1, o2), 0)
        XCTAssertEqual(mismatches(h1, h2), 0)
        XCTAssertEqual(wkv7Decay(MLXArray([WKV7_W_RAW_PAD]), .fp32, dtype: .float32).item(Float.self), 1)
    }

    // ── модель ──

    func backbone(_ dt: DType, _ mode: WKVDecay) -> (X070Backbone, X070Config) {
        let cfg = TinyBackbone.config(nLayer: 3)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg), cfg: cfg, computeDType: dt)
        bb.castWKVOutputToComputeDType = false
        bb.wkvDecay = mode
        return (bb, cfg)
    }

    /// Выходы одного пути модели при данном режиме затухания (bf16).
    func outputs(_ mode: WKVDecay, _ path: String) -> [MLXArray] {
        let (bb, cfg) = backbone(.bfloat16, mode)
        switch path {
        case "forward":
            return [bb.body(TinyBackbone.ids(2, 24, vocab: cfg.vocab, seed: 5))]
        case "train-body":      // обучаемое ядро без состояния (wkv7Train)
            bb.trainLayers = [1, 2]
            return [bb.body(TinyBackbone.ids(2, 32, vocab: cfg.vocab, seed: 7))]
        case "train":
            bb.trainLayers = [1, 2]
            let (h, s) = bb.bodyWithState(TinyBackbone.ids(2, 32, vocab: cfg.vocab, seed: 8),
                                          state: nil, mask: buildMask(lengths: [32, 21], total: 32),
                                          endIdx: lastRealIndex(lengths: [32, 21]))
            return [h, s.wkv]
        case "decode":
            // префилл всегда в .fp32: иначе он один различал бы режимы, и шаг,
            // не читающий режим, прошёл бы незамеченным
            bb.wkvDecay = .fp32
            var st = RWKVState(cfg: cfg)
            _ = bb.prefill(Array(0 ..< 20).map { ($0 * 7) % cfg.vocab }, state: &st)
            bb.wkvDecay = mode
            var out: [MLXArray] = []
            for i in 0 ..< 4 { out.append(bb.step((i * 11) % cfg.vocab, state: &st)) }
            return out + st.wkv
        case "debugTmix":
            return [bb.debugTmix(TinyBackbone.ids(1, 16, vocab: cfg.vocab, seed: 4))["w"]!]
        case "block-step", "block-train":
            var bw: [String: MLXArray] = [:]
            for (k, v) in TinyBackbone.weights(cfg) where k.hasPrefix("blocks.0.") {
                bw[String(k.dropFirst("blocks.0.".count))] = v.asType(.bfloat16)
            }
            let block = RWKVBlock(weights: bw, cfg: cfg, index: 0)
            block.wkvDecay = mode
            let T = path == "block-step" ? 2 : 32
            let x = bb.body(TinyBackbone.ids(2, T, vocab: cfg.vocab, seed: 9))
            let (y, _, h) = block(x, nil, hIn: nil)
            return [y, h]
        default: preconditionFailure(path)
        }
    }

    /// На каждом пути `.inKernel` побитно равен `.fp32`, `.rounded` отличается от
    /// них (режим читается на этом пути). Сырое ядро запускается только на
    /// обучаемых путях и только при `.inKernel`.
    func testEveryPathFollowsMode() {
        for path in ["forward", "train-body", "train", "decode", "debugTmix", "block-step", "block-train"] {
            let r0 = wkv7TrainRawLaunches
            let f = outputs(.fp32, path)
            eval(f)
            let r1 = wkv7TrainRawLaunches
            let k = outputs(.inKernel, path)
            eval(k)
            let r2 = wkv7TrainRawLaunches
            let r = outputs(.rounded, path)
            eval(r)
            for (a, b) in zip(f, k) { XCTAssertEqual(mismatches(a, b), 0, "\(path): inKernel ≠ fp32") }
            XCTAssertGreaterThan(zip(f, r).map { mismatches($0, $1) }.reduce(0, +), 0,
                                 "\(path): rounded = fp32 — режим не читается")
            XCTAssertEqual(r1, r0, "\(path): сырое ядро при .fp32")
            XCTAssertEqual(wkv7TrainRawLaunches, r2, "\(path): сырое ядро при .rounded")
            let trains = ["train-body", "train", "block-train"].contains(path)
            XCTAssertEqual(r2 > r1, trains, "\(path): сырое ядро при .inKernel")
        }
        // w в fp32 при .fp32 и в типе модели при .rounded
        XCTAssertEqual(outputs(.fp32, "debugTmix")[0].dtype, .float32)
        XCTAssertEqual(outputs(.rounded, "debugTmix")[0].dtype, .bfloat16)
    }

    /// Смена режима на живом объекте пересобирает собранный шаг декода (он вшивает
    /// переключатели в граф при трассировке).
    func testModeSwitchRebuildsCompiledStep() {
        let ids = Array(0 ..< 20).map { ($0 * 7) % 64 }
        func decode(_ bb: X070Backbone, _ cfg: X070Config) -> [MLXArray] {
            var st = RWKVState(cfg: cfg)
            var out = [bb.prefill(ids, state: &st)]
            for i in 0 ..< 3 { out.append(bb.step((i * 5) % cfg.vocab, state: &st)) }
            eval(out); return out
        }
        // fp16: bf16-модель в собранный граф не пускается (stepIsCompilable)
        let (bb, cfg) = backbone(.float16, .fp32)
        let calls0 = bb.compiledStepCalls
        let a = decode(bb, cfg)
        XCTAssertGreaterThan(bb.compiledStepCalls, calls0, "шаг не через собранный граф")
        bb.wkvDecay = .rounded
        let b = decode(bb, cfg)
        let (fresh, _) = backbone(.float16, .rounded)
        let c = decode(fresh, cfg)
        for (x, y) in zip(b, c) { XCTAssertEqual(mismatches(x, y), 0, "после переключения — не .rounded") }
        XCTAssertGreaterThan(zip(a, b).map { mismatches($0, $1) }.reduce(0, +), 0)
    }

    /// Умолчание — w в fp32, на обучаемом пути в ядре (решение Алексея, 12.12).
    func testDefaults() {
        let cfg = TinyBackbone.config(nLayer: 1)
        XCTAssertEqual(X070Backbone(weights: TinyBackbone.weights(cfg), cfg: cfg).wkvDecay, .inKernel)
        var bw: [String: MLXArray] = [:]
        for (k, v) in TinyBackbone.weights(cfg) where k.hasPrefix("blocks.0.") {
            bw[String(k.dropFirst("blocks.0.".count))] = v
        }
        XCTAssertEqual(RWKVBlock(weights: bw, cfg: cfg, index: 0).wkvDecay, .inKernel)
        XCTAssertEqual(WKV7_W_RAW_PAD, -60)
        XCTAssertEqual(StubContext().wkvDecay, .inKernel, "умолчание протокола")
    }

    /// Реализация протокола без своего wkvDecay — для умолчания расширения.
    final class StubContext: RWKVBlockContext {
        var nEmbd: Int { 64 }
        var nHead: Int { 1 }
        var headSize: Int { 64 }
        var hasValueResidual: Bool { false }
        func param(_ key: String) -> MLXArray { MLXArray(Float(0)) }
        func project(_ x: MLXArray, _ key: String) -> MLXArray { x }
        func groupNormHeads(_ x: MLXArray) -> MLXArray { x }
        func wkvPath(_ T: Int) -> WKVKernelPath { .forward }
        func cmixFrozen(_ xk: MLXArray) -> MLXArray? { nil }
    }
}
