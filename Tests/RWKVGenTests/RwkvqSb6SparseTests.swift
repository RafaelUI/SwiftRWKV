import XCTest
import MLX
import MLXRandom
@testable import RWKVGen
@testable import RWKVQuant

// ───────────────────────────────────────────────────────────────────────
//  Разреженная проекция sb6 (прототип 13.12, RwkvqSb6Sparse.swift): cmix
//  value на рекуррентном шаге по раскладке «по каналам».
//  Опоры: (1) перекладка — перестановка без потерь (коды, плоскости,
//  масштабы сверяются целыми числами); (2) выход — плотное ядро GEMV sb6 с
//  точностью до порядка суммирования, на всех sb6-тензорах пресета и всех
//  конфигурациях; (3) на бэкбоне флаг выключен — побитно прежнее, включён —
//  ядро зовётся ровно на value каждого слоя и только на шаге.
// ───────────────────────────────────────────────────────────────────────

final class RwkvqSb6SparseTests: XCTestCase {

    static func rowMajor(_ a: MLXArray) -> Bool {
        var s = 1, want: [Int] = []
        for d in a.shape.reversed() { want.insert(s, at: 0); s *= d }
        return a.strides == want
    }

    /// Полные коды [OUT, IN] из K3-интерлива (байт k блока = q[k] | q[16+k] << 4,
    /// плоскость k — слово после кодов, бит e — элемент e).
    static func codesFromK3(_ qblk: MLXArray, OUT: Int, IN: Int, xbits: Int) -> MLXArray {
        let NB = IN / 32
        let blk = qblk.reshaped([OUT, NB, (4 + xbits) * 4]).asType(.int32)
        let b = blk[0..., 0..., 0 ..< 16]
        var q = concatenated([b % 16, b.floorDivide(16)], axis: 2).reshaped([OUT, IN])
        for k in 0 ..< xbits {
            let pb = blk[0..., 0..., (16 + 4 * k) ..< (20 + 4 * k)]                   // [OUT, NB, 4]
            let bits = (pb.expandedDimensions(axis: 3).floorDivide(MLXArray((0 ..< 8).map { Int32(1 << $0) }).reshaped([1, 1, 1, 8]))) % 2
            q = q + bits.reshaped([OUT, IN]) * Int32(1 << (4 + k))
        }
        return q
    }

    /// Полные коды [OUT, IN] из раскладки по каналам.
    static func codesFromChannels(_ L: RwkvqSb6ChannelLayout) -> MLXArray {
        let IN = L.inFeatures, OUT = L.outFeatures
        let c = L.codes.asType(.int64)                                                   // [IN, OUT/8]
        let div = MLXArray((0 ..< 8).map { Int64(1) << Int64(4 * $0) }).reshaped([1, 1, 8])
        var q = (c.expandedDimensions(axis: 2).floorDivide(div) % 16).reshaped([IN, OUT])
        for (k, p) in L.planes.enumerated() {
            let pd = MLXArray((0 ..< 8).map { Int64(1 << $0) }).reshaped([1, 1, 8])
            let bits = (p.asType(.int64).expandedDimensions(axis: 2).floorDivide(pd) % 2).reshaped([IN, OUT])
            q = q + bits * Int64(1 << (4 + k))
        }
        return q.transposed().asType(.int32)
    }

    /// Перекладка — перестановка без потерь, и все буферы row-contiguous
    /// (иначе metalKernel копирует их на каждом вызове — 30–50 мкс, 13.12).
    func testChannelLayoutIsLosslessAndRowMajor() throws {
        let s = try RwkvqFileTests.base("compression")
        var n = 0
        var xb: Set<Int> = []
        for key in s.keys {
            guard let info = s.tensors[key], info.kind == .sb6, info.shape.count == 2 else { continue }
            let applies = rwkvqSb6SparseApplies(outFeatures: info.outFeatures, inFeatures: info.inFeatures,
                                                xbits: info.xbits, superBlock: info.superBlock)
            guard let L = s.sb6ChannelLayout(key) else {
                XCTAssertFalse(applies, "\(key): ядро берёт форму, а раскладки нет"); continue
            }
            XCTAssertEqual(L.xbits, info.xbits, key)
            let OUT = info.outFeatures, IN = info.inFeatures
            XCTAssertEqual(L.codes.shape, [IN, OUT / 8]); XCTAssertEqual(L.codes.dtype, .uint32)
            XCTAssertEqual(L.smT.shape, [IN / 32, OUT, 2]); XCTAssertEqual(L.ddT.shape, [IN / 256, OUT, 2])
            for (i, a) in ([L.codes, L.smT, L.ddT] + L.planes).enumerated() {
                XCTAssertTrue(Self.rowMajor(a), "\(key): буфер \(i) не row-contiguous, шаги \(a.strides)")
            }
            let want = Self.codesFromK3(s.arrays["\(key)::qblk"]!, OUT: OUT, IN: IN, xbits: info.xbits)
            XCTAssertTrue(arrayEqual(Self.codesFromChannels(L), want).item(Bool.self), "\(key): коды")
            XCTAssertTrue(arrayEqual(L.smT.transposed(1, 0, 2),
                                     s.arrays["\(key)::qsqm"]!.reshaped([OUT, IN / 32, 2])).item(Bool.self), "\(key): qs/qm")
            XCTAssertTrue(arrayEqual(L.ddT.transposed(1, 0, 2),
                                     s.arrays["\(key)::ddm"]!.reshaped([OUT, IN / 256, 2])).item(Bool.self), "\(key): d/dm")
            XCTAssertEqual(L.nbytes, s.arrays["\(key)::qblk"]!.nbytes + s.arrays["\(key)::qsqm"]!.nbytes
                           + s.arrays["\(key)::ddm"]!.nbytes, "\(key): модель не растёт — те же байты")
            xb.insert(info.xbits); n += 1
        }
        XCTAssertGreaterThanOrEqual(n, 24, "раскладка построена на малом числе тензоров")
        XCTAssertEqual(xb, [0, 1, 2], "пресет обязан покрыть 4, 5 и 6 бит")
    }

    static let configs: [RwkvqSb6SparseConfig?] = [
        nil,
        RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: 8, fused: false),
        RwkvqSb6SparseConfig(opl: 8, unr: 2, ks: 8, fused: true),
        RwkvqSb6SparseConfig(opl: 4, unr: 4, ks: 4, fused: true),
        RwkvqSb6SparseConfig(opl: 2, unr: 3, ks: 2, fused: false),
    ]

    /// Против плотного ядра GEMV sb6 на всех тензорах, которые берёт ядро:
    /// вход с 85 % нулей (как relu²), плотный, нулевой; входы f32/f16/bf16;
    /// все конфигурации — на части тензоров. Нулевой вход — ровно ноль.
    func testSparseMatchesDenseGEMV() throws {
        let s = try RwkvqFileTests.base("compression")
        MLXRandom.seed(29)
        var n = 0
        var worst: Float = 0
        for key in s.keys {
            guard let L = s.sb6ChannelLayout(key) else { continue }
            let IN = L.inFeatures
            let keep = MLXRandom.uniform(low: 0, high: 1, [1, IN]) .>= Float(0.85)
            let xs = MLX.where(keep, MLX.abs(MLXRandom.normal([1, IN])), MLXArray(Float(0)))
            let xd = MLXRandom.normal([1, IN])
            for (x, tag) in [(xs, "85 % нулей"), (xd, "плотный")] {
                let want = try XCTUnwrap(s.sb6GEMV(key, x), key)
                let cfgs = n % 6 == 0 ? Self.configs : [nil]
                for c in cfgs {
                    let got = rwkvqSb6SparseGEMV(x, layout: L, config: c)
                    XCTAssertEqual(got.shape, want.shape); XCTAssertEqual(got.dtype, .float32)
                    let e = RwkvqModelTests.relErr(got, want)
                    worst = max(worst, e)
                    XCTAssertLessThan(e, 2e-5, "\(key) \(tag) \(String(describing: c)): отн. ошибка \(e)")
                }
            }
            for dt in [DType.float16, .bfloat16] {
                let x = xs.asType(dt)
                let e = RwkvqModelTests.relErr(rwkvqSb6SparseGEMV(x, layout: L), try XCTUnwrap(s.sb6GEMV(key, x)))
                XCTAssertLessThan(e, 2e-5, "\(key) вход \(dt)")
            }
            let z = rwkvqSb6SparseGEMV(MLXArray.zeros([1, IN]), layout: L, config: Self.configs[2])
            XCTAssertEqual(MLX.abs(z).max().item(Float.self), 0, "\(key): нулевой вход")
            // детерминированность: оба способа сведения дают побитно тот же выход
            for c in [Self.configs[1], Self.configs[2]] {
                XCTAssertEqual(RwkvqFileTests.mismatches(rwkvqSb6SparseGEMV(xs, layout: L, config: c),
                                                         rwkvqSb6SparseGEMV(xs, layout: L, config: c)), 0, key)
            }
            n += 1
        }
        XCTAssertGreaterThanOrEqual(n, 24)
        print(String(format: "sb6 разреженное против плотного GEMV: %d тензоров, худшая отн. ошибка %.2e", n, worst))
    }

    static func steps(_ bb: X070Backbone, _ ids: [Int]) -> MLXArray {
        var st = RWKVState(cfg: bb.cfg)
        var rows: [MLXArray] = []
        for id in ids { rows.append(bb.step(id, state: &st).asType(.float32)); st.eval() }
        let l = stacked(rows, axis: 0); eval(l)
        return l
    }

    /// Флаг на бэкбоне: выключен — побитно прежнее даже с построенными
    /// раскладками; включён — разреженное ядро ровно на cmix value каждого
    /// слоя за шаг, параллельный проход его не зовёт; собранный шаг
    /// пересобирается при переключении.
    func testBackboneFlag() throws {
        let f = try RwkvqModelTests.fixture("compression")
        let bb = try X070Backbone.load(fromRwkvq: f.path, useNativeKernel: false)
        bb.useCompiledStep = false
        let ids = f.ref["input_ids"]![0, 0 ..< 10].asArray(Int32.self).map(Int.init)
        let L = bb.cfg.nLayer
        let plain = Self.steps(bb, ids)
        let (layers, bytes) = bb.buildSparseValueLayouts()
        XCTAssertEqual(layers, L, "раскладка на value каждого слоя")
        XCTAssertGreaterThan(bytes, 0)
        XCTAssertEqual(Set(bb.sparseValueLayouts.keys), Set((0 ..< L).map { "blocks.\($0).cmix.value.weight" }),
                       "раскладки — ровно cmix value")
        for lay in bb.sparseValueLayouts.values {
            XCTAssertEqual([lay.outFeatures, lay.inFeatures], [bb.cfg.nEmbd, 4 * bb.cfg.nEmbd], "форма value [D, 4D]")
        }
        XCTAssertEqual(RwkvqFileTests.mismatches(Self.steps(bb, ids), plain), 0, "флаг выключен — путь прежний")
        XCTAssertEqual(bb.sparseValueCalls, 0)
        bb.sparseValueDecode = true
        let sparse = Self.steps(bb, ids)
        XCTAssertEqual(bb.sparseValueCalls, ids.count * L, "за шаг — value каждого слоя")
        let kl = RwkvqModelTests.kl(plain, sparse)
        let same = (argMax(plain, axis: -1) .== argMax(sparse, axis: -1)).asType(.int32).sum().item(Int.self)
        print(String(format: "РАЗРЕЖЕННЫЙ VALUE: KL(плотный‖разреженный) %.3e, top-1 %d из %d", kl, same, ids.count))
        XCTAssertLessThan(kl, 1e-6)
        XCTAssertEqual(same, ids.count)
        XCTAssertGreaterThan(RwkvqFileTests.mismatches(plain, sparse), 0, "пути неразличимы — ядро не включилось")
        // параллельный проход разреженное ядро не зовёт
        let before = bb.sparseValueCalls
        _ = bb(f.ref["input_ids"]!).sum().item(Float.self)
        XCTAssertEqual(bb.sparseValueCalls, before, "параллельный проход ушёл в разреженное ядро")
        // короткий проход (несколько строк и одна) разреженное ядро не зовёт и
        // с флагом даёт побитно тот же выход
        let rowsBefore = bb.shortPassKernelRows
        bb.shortPassKernelRows = 16
        for n in [4, 1] {
            let x = f.ref["input_ids"]![0..., 0 ..< n]
            bb.sparseValueDecode = false
            let off = bb(x).asType(.float32); eval(off)
            bb.sparseValueDecode = true
            let c = bb.sparseValueCalls
            let on = bb(x).asType(.float32); eval(on)
            XCTAssertEqual(bb.sparseValueCalls, c, "короткий проход из \(n) строк ушёл в разреженное ядро")
            XCTAssertEqual(RwkvqFileTests.mismatches(on, off), 0, "короткий проход из \(n) строк")
        }
        bb.shortPassKernelRows = rowsBefore
        // собранный шаг: переключение флага пересобирает граф
        bb.useCompiledStep = true
        bb.sparseValueDecode = false
        let c0 = bb.sparseValueCalls
        let compiledPlain = Self.steps(bb, Array(ids[0 ..< 3]))
        XCTAssertEqual(bb.sparseValueCalls, c0, "собранный шаг без флага")
        bb.sparseValueDecode = true
        let compiledSparse = Self.steps(bb, Array(ids[0 ..< 3]))
        XCTAssertGreaterThan(bb.sparseValueCalls, c0, "включённый флаг не пересобрал шаг")
        XCTAssertGreaterThan(RwkvqFileTests.mismatches(compiledPlain, compiledSparse), 0)
        XCTAssertLessThan(RwkvqModelTests.kl(compiledPlain, compiledSparse), 1e-6)
    }
}
