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

    /// Деквант из раскладки по каналам — побитно деквант из K3 тех же байт, на
    /// всех sb6-тензорах пресета (4/5/6 бит), во все три типа выхода.
    func testChannelDequantIsBitExact() throws {
        let s = try RwkvqFileTests.base("compression")
        var n = 0
        for key in s.keys {
            guard let L = s.sb6ChannelLayout(key), let info = s.tensors[key] else { continue }
            let dts: [DType] = n % 4 == 0 ? [.float32, .float16, .bfloat16] : [.float16]
            for dt in dts {
                let want = rwkvqDequantDense(qblk: s.arrays["\(key)::qblk"]!, qsqm: s.arrays["\(key)::qsqm"]!,
                                             ddm: s.arrays["\(key)::ddm"]!, outFeatures: info.outFeatures,
                                             inFeatures: info.inFeatures, superBlock: info.superBlock,
                                             xbits: info.xbits, dtype: dt)
                let got = rwkvqDequantChannels(L, superBlock: info.superBlock, dtype: dt)
                XCTAssertEqual(got.shape, want.shape); XCTAssertEqual(got.dtype, dt)
                XCTAssertEqual(RwkvqFileTests.mismatches(got, want), 0, "\(key) \(dt): деквант по каналам")
            }
            n += 1
        }
        XCTAssertGreaterThanOrEqual(n, 24)
    }

    static func isValue(_ k: String) -> Bool { k.hasPrefix("blocks.") && k.hasSuffix(".ffn.value.weight") }

    /// Чтение `.rwkvq` с перекладкой: value лежит по каналам ВМЕСТО K3 (не
    /// рядом), остальное — как было; байты базы те же; деквант любого тензора —
    /// побитно прежний. То же — перекладка уже открытой базы.
    func testReaderRelaysValueInsteadOfK3() throws {
        let k3 = try RwkvqFileTests.base("compression")
        let ch = try RwkvqSidecar(rwkvq: try RwkvqFileTests.sourcePath("compression"), only: nil,
                                  sb6Channels: Self.isValue)
        let re = k3.relayingSb6Channels(Set(k3.keys.filter(Self.isValue)))
        let values = k3.keys.filter { Self.isValue($0) && k3.tensors[$0]?.kind == .sb6 }
        XCTAssertEqual(values.count, k3.nLayer, "value каждого слоя — sb6")
        for (s, tag) in [(ch, "при чтении"), (re, "открытой базы")] {
            XCTAssertEqual(s.packedBytes, k3.packedBytes, "\(tag): база не растёт")
            for key in k3.keys {
                let moved = values.contains(key)
                XCTAssertEqual(s.storedSb6ChannelLayout(key) != nil, moved, "\(tag) \(key): по каналам")
                XCTAssertEqual(s.arrays["\(key)::qblk"] != nil, k3.arrays["\(key)::qblk"] != nil && !moved,
                               "\(tag) \(key): K3 лежит рядом с раскладкой или пропал")
                if moved {
                    for a in s.storedSb6ChannelLayout(key)!.buffers.values {
                        XCTAssertTrue(Self.rowMajor(a), "\(tag) \(key): не row-contiguous")
                    }
                }
                if k3.tensors[key]?.kind == .sb6 || k3.tensors[key]?.kind == .sym {
                    XCTAssertEqual(RwkvqFileTests.mismatches(try s.dequantize(key, dtype: .float16),
                                                             try k3.dequantize(key, dtype: .float16)), 0,
                                   "\(tag) \(key): деквант")
                }
            }
        }
    }

    static func steps(_ bb: X070Backbone, _ ids: [Int]) -> MLXArray {
        var st = RWKVState(cfg: bb.cfg)
        var rows: [MLXArray] = []
        for id in ids { rows.append(bb.step(id, state: &st).asType(.float32)); st.eval() }
        let l = stacked(rows, axis: 0); eval(l)
        return l
    }

    /// limit: 1e-6 — разреженное против плотного GEMV (13.12: 2–4e-7); против
    /// деквант + fp16-матмул — пол шума формата (3–4e-6 на 1.5B/2.9B), 2e-5.
    static func assertClose(_ a: MLXArray, _ b: MLXArray, _ what: String, limit: Float = 1e-6,
                            line: UInt = #line) {
        let kl = RwkvqModelTests.kl(a, b)
        let same = (argMax(a, axis: -1) .== argMax(b, axis: -1)).asType(.int32).sum().item(Int.self)
        let n = a.shape.dropLast().reduce(1, *)
        print(String(format: "РАЗРЕЖЕННЫЙ VALUE, %@: KL %.3e, top-1 %d из %d", what, kl, same, n))
        XCTAssertLessThan(kl, limit, what, line: line)
        XCTAssertEqual(same, n, what, line: line)
        XCTAssertGreaterThan(RwkvqFileTests.mismatches(a, b), 0, "\(what): пути неразличимы", line: line)
    }

    /// Бэкбон из `.rwkvq` по умолчанию держит cmix value по каналам: K3 у
    /// value нет, байты базы те же; длинный параллельный проход побитно тот же,
    /// что у K3-модели (`sparseValue: false`); на шаге и коротком проходе —
    /// разреженное ядро ровно на value каждого слоя, числа в допуске порядка
    /// суммирования; флаг выключен — деквант и матмул; собранный шаг
    /// пересобирается при переключении.
    func testBackboneDefault() throws {
        let f = try RwkvqModelTests.fixture("compression")
        let bb = try X070Backbone.load(fromRwkvq: f.path, useNativeKernel: false)
        let k3 = try X070Backbone.load(fromRwkvq: f.path, useNativeKernel: false, sparseValue: false)
        for m in [bb, k3] { m.useCompiledStep = false }
        let L = bb.cfg.nLayer
        XCTAssertTrue(bb.sparseValueDecode, "умолчание — вкл.")
        XCTAssertEqual(bb.sb6ChannelStats.tensors, L, "по каналам — value каждого слоя")
        XCTAssertEqual(k3.sb6ChannelStats.tensors, 0)
        XCTAssertEqual(bb.rwkvqSidecar!.packedBytes, k3.rwkvqSidecar!.packedBytes, "модель не растёт")
        for i in 0 ..< L {
            let world = bb.rwkvqKeys["blocks.\(i).cmix.value.weight"]!
            let lay = try XCTUnwrap(bb.rwkvqSidecar!.storedSb6ChannelLayout(world))
            XCTAssertEqual([lay.outFeatures, lay.inFeatures], [bb.cfg.nEmbd, 4 * bb.cfg.nEmbd], "форма value [D, 4D]")
            XCTAssertNil(bb.rwkvqSidecar!.arrays["\(world)::qblk"], "K3 value рядом с раскладкой")
            XCTAssertNil(bb.rwkvqSidecar!.storedSb6ChannelLayout(bb.rwkvqKeys["blocks.\(i).cmix.key.weight"]!),
                         "по каналам лёг key")
        }
        // длинный параллельный проход: деквант побитно тот же — выход тоже
        let ids = f.ref["input_ids"]!
        XCTAssertGreaterThan(ids.shape[1], bb.shortPassKernelRows, "вход обязан быть длинным проходом")
        XCTAssertEqual(RwkvqFileTests.mismatches(bb(ids).asType(.float32), k3(ids).asType(.float32)), 0,
                       "параллельный проход")
        XCTAssertEqual(bb.sparseValueCalls, 0, "параллельный проход ушёл в разреженное ядро")
        // шаг
        let toks = ids[0, 0 ..< 10].asArray(Int32.self).map(Int.init)
        let plain = Self.steps(k3, toks)
        let sparse = Self.steps(bb, toks)
        XCTAssertEqual(bb.sparseValueCalls, toks.count * L, "за шаг — value каждого слоя")
        Self.assertClose(plain, sparse, "шаг")
        bb.sparseValueDecode = false
        let c0 = bb.sparseValueCalls
        Self.assertClose(plain, Self.steps(bb, toks), "шаг, флаг выкл. (деквант)", limit: 2e-5)
        XCTAssertEqual(bb.sparseValueCalls, c0, "флаг выключен, а ядро зовётся")
        bb.sparseValueDecode = true
        // короткий проход: по строке на запуск
        XCTAssertGreaterThanOrEqual(bb.shortPassKernelRows, 4)
        for n in [4, 1] {
            let x = ids[0..., 0 ..< n]
            let c = bb.sparseValueCalls
            let on = bb(x).asType(.float32)
            XCTAssertEqual(bb.sparseValueCalls - c, L, "короткий проход из \(n) строк: value каждого слоя")
            Self.assertClose(k3(x).asType(.float32), on, "короткий проход, \(n) строк")
        }
        // собранный шаг: переключение флага пересобирает граф
        bb.useCompiledStep = true
        bb.sparseValueDecode = false
        let c1 = bb.sparseValueCalls
        let compiledPlain = Self.steps(bb, Array(toks[0 ..< 3]))
        XCTAssertEqual(bb.sparseValueCalls, c1, "собранный шаг без флага")
        bb.sparseValueDecode = true
        let compiledSparse = Self.steps(bb, Array(toks[0 ..< 3]))
        XCTAssertGreaterThan(bb.sparseValueCalls, c1, "включённый флаг не пересобрал шаг")
        Self.assertClose(compiledPlain, compiledSparse, "собранный шаг (деквант против ядра)", limit: 2e-5)
    }

    /// Где перекладки нет: `sparseValue: false`, родной контейнер, прежний путь
    /// базы (`baseDType: nil`), sym (REDUCTION). Прежний сайдкар — перекладка есть.
    func testWhereNoRelayout() throws {
        let f = try RwkvqModelTests.fixture("compression")
        XCTAssertEqual(try X070Backbone.load(fromRwkvq: f.path, useNativeKernel: true).sb6ChannelStats.tensors, 0)
        XCTAssertEqual(try X070Backbone.load(fromRwkvq: f.path, baseDType: nil).sb6ChannelStats.tensors, 0)
        let r = try RwkvqModelTests.fixture("reduction")
        XCTAssertEqual(try X070Backbone.load(fromRwkvq: r.path).sb6ChannelStats.tensors, 0, "sym не перекладывается")
        let sc = try RwkvqFileTests.base("compression")
        let viaSidecar = try X070Backbone.load(fromSidecar: sc)
        XCTAssertEqual(viaSidecar.sb6ChannelStats.tensors, viaSidecar.cfg.nLayer, "открытая база")
        XCTAssertNotNil(sc.arrays["blocks.0.ffn.value.weight::qblk"], "переданная база не тронута")
        XCTAssertEqual(try X070Backbone.load(fromSidecar: sc, sparseValue: false).sb6ChannelStats.tensors, 0)
    }
}
