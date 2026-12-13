import XCTest
import MLX
import MLXRandom
@testable import RWKVGen
@testable import RWKVQuant

// ───────────────────────────────────────────────────────────────────────
//  Разреженная проекция sym-6 (REDUCTION, RwkvqSymSparse.swift) — те же опоры,
//  что у sb6 (RwkvqSb6SparseTests): перекладка без потерь, деквант побитно,
//  выход против sym-GEMV в допуске порядка суммирования, хранение ВМЕСТО
//  интерлива, бэкбон по умолчанию.
// ───────────────────────────────────────────────────────────────────────

final class RwkvqSymSparseTests: XCTestCase {

    /// Коды [OUT, IN] (0…63, со сдвигом) из sym-6 интерлива — формулой эталона
    /// `rwkvqDequantSymReference`, без ядер.
    static func codesFromInterleave(_ qblk: MLXArray, OUT: Int, IN: Int) -> MLXArray {
        let NP = IN / 32
        let blk = qblk.reshaped([OUT, NP, 24]).asType(.int32)
        let cb = blk[0..., 0..., 0 ..< 16].reshaped([OUT, NP * 2, 8])
        var q = concatenated([cb % 16, cb.floorDivide(16)], axis: 2)
        let pw = MLXArray((0 ..< 8).map { Int32(1 << $0) }).reshaped([1, 1, 1, 8])
        for (off, weight) in [(16, Int32(16)), (20, Int32(32))] {
            let plane = blk[0..., 0..., off ..< (off + 4)].reshaped([OUT, IN / 8, 1, 1])
            let bits = (plane.floorDivide(pw) % 2).reshaped([OUT, NP * 2, 16])
            q = q + bits * weight
        }
        return q.reshaped([OUT, IN])
    }

    /// Коды [OUT, IN] из раскладки по каналам.
    static func codesFromChannels(_ L: RwkvqSymChannelLayout) -> MLXArray {
        let IN = L.inFeatures, OUT = L.outFeatures
        let div = MLXArray((0 ..< 8).map { Int64(1) << Int64(4 * $0) }).reshaped([1, 1, 8])
        var q = (L.codes.asType(.int64).expandedDimensions(axis: 2).floorDivide(div) % 16).reshaped([IN, OUT])
        let pd = MLXArray((0 ..< 8).map { Int64(1 << $0) }).reshaped([1, 1, 8])
        for (k, p) in [L.qh0, L.qh1].enumerated() {
            let bits = (p.asType(.int64).expandedDimensions(axis: 2).floorDivide(pd) % 2).reshaped([IN, OUT])
            q = q + bits * Int64(1 << (4 + k))
        }
        return q.transposed().asType(.int32)
    }

    static func sym6Keys(_ s: RwkvqSidecar) -> [String] {
        s.keys.filter { k in
            guard let i = s.tensors[k], i.kind == .sym, i.shape.count == 2 else { return false }
            return rwkvqSymSparseApplies(outFeatures: i.outFeatures, inFeatures: i.inFeatures, bits: i.bits)
                && s.arrays["\(k)::qblk"] != nil
        }
    }

    /// Перекладка — перестановка без потерь, буферы row-contiguous, байты те же.
    func testChannelLayoutIsLosslessAndRowMajor() throws {
        let s = try RwkvqFileTests.base("reduction")
        let keys = Self.sym6Keys(s)
        XCTAssertGreaterThanOrEqual(keys.count, 24, "мало sym-6 тензоров")
        for key in keys {
            let info = s.tensors[key]!, OUT = info.outFeatures, IN = info.inFeatures
            let L = try XCTUnwrap(s.symChannelLayout(key), key)
            XCTAssertEqual(L.codes.shape, [IN, OUT / 8]); XCTAssertEqual(L.qsT.shape, [IN / 16, OUT])
            XCTAssertEqual(L.dT.shape, [IN / 256, OUT])
            for a in L.buffers.values {
                XCTAssertTrue(RwkvqSb6SparseTests.rowMajor(a), "\(key): шаги \(a.strides)")
            }
            XCTAssertTrue(arrayEqual(Self.codesFromChannels(L),
                                     Self.codesFromInterleave(s.arrays["\(key)::qblk"]!, OUT: OUT, IN: IN)).item(Bool.self),
                          "\(key): коды")
            XCTAssertTrue(arrayEqual(L.qsT.transposed(), s.arrays["\(key)::qs"]!.reshaped([OUT, IN / 16])).item(Bool.self))
            XCTAssertTrue(arrayEqual(L.dT.transposed(), s.arrays["\(key)::d"]!.reshaped([OUT, IN / 256])).item(Bool.self))
            XCTAssertEqual(L.nbytes, s.arrays["\(key)::qblk"]!.nbytes + s.arrays["\(key)::qs"]!.nbytes
                           + s.arrays["\(key)::d"]!.nbytes, "\(key): байты те же")
        }
    }

    /// Деквант из раскладки — побитно `rwkvqDequantSym` из интерлива, все три типа.
    func testChannelDequantIsBitExact() throws {
        let s = try RwkvqFileTests.base("reduction")
        for (n, key) in Self.sym6Keys(s).enumerated() {
            let info = s.tensors[key]!
            let L = try XCTUnwrap(s.symChannelLayout(key))
            for dt in (n % 4 == 0 ? [DType.float32, .float16, .bfloat16] : [.float16]) {
                let want = rwkvqDequantSym(qblk: s.arrays["\(key)::qblk"]!, qs: s.arrays["\(key)::qs"]!,
                                           d: s.arrays["\(key)::d"]!, outFeatures: info.outFeatures,
                                           inFeatures: info.inFeatures, bits: 6, dtype: dt)
                let got = rwkvqDequantSymChannels(L, dtype: dt)
                XCTAssertEqual(got.dtype, dt)
                XCTAssertEqual(RwkvqFileTests.mismatches(got, want), 0, "\(key) \(dt)")
            }
        }
    }

    /// Против sym-GEMV: вход с 85 % нулей, плотный, нулевой; f32/f16/bf16; обе
    /// формы сведения; детерминированность.
    func testSparseMatchesSymGEMV() throws {
        let s = try RwkvqFileTests.base("reduction")
        MLXRandom.seed(31)
        var worst: Float = 0
        let cfgs: [RwkvqSb6SparseConfig?] = [nil, RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: 8, fused: true),
                                             RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: 4, fused: false)]
        for (n, key) in Self.sym6Keys(s).enumerated() {
            let L = try XCTUnwrap(s.symChannelLayout(key))
            let IN = L.inFeatures
            let keep = MLXRandom.uniform(low: 0, high: 1, [1, IN]) .>= Float(0.85)
            let xs = MLX.where(keep, MLX.abs(MLXRandom.normal([1, IN])), MLXArray(Float(0)))
            for (x, tag) in [(xs, "85 % нулей"), (MLXRandom.normal([1, IN]), "плотный")] {
                let want = try XCTUnwrap(s.symGEMV(key, x))
                for c in (n % 6 == 0 ? cfgs : [nil]) {
                    let e = RwkvqModelTests.relErr(rwkvqSymSparseGEMV(x, layout: L, config: c), want)
                    worst = max(worst, e)
                    XCTAssertLessThan(e, 2e-5, "\(key) \(tag) \(String(describing: c))")
                }
            }
            for dt in [DType.float16, .bfloat16] {
                let x = xs.asType(dt)
                XCTAssertLessThan(RwkvqModelTests.relErr(rwkvqSymSparseGEMV(x, layout: L), try XCTUnwrap(s.symGEMV(key, x))),
                                  2e-5, "\(key) вход \(dt)")
            }
            XCTAssertEqual(MLX.abs(rwkvqSymSparseGEMV(MLXArray.zeros([1, IN]), layout: L, config: cfgs[1])).max().item(Float.self), 0)
            for c in cfgs.dropFirst() {
                XCTAssertEqual(RwkvqFileTests.mismatches(rwkvqSymSparseGEMV(xs, layout: L, config: c),
                                                         rwkvqSymSparseGEMV(xs, layout: L, config: c)), 0)
            }
        }
        print(String(format: "sym разреженное против sym-GEMV: худшая отн. ошибка %.2e", worst))
    }

    /// Случайные байты интерлива: масштабы блока — любые int8, в том числе
    /// отрицательные (в фикстуре их может не быть), коды — все 64 значения.
    /// Деквант по каналам — побитно, разреженное ядро — против sym-GEMV.
    func testRandomBytesIncludingNegativeScales() throws {
        MLXRandom.seed(17)
        let OUT = 512, IN = 1024
        let qblk = MLXRandom.randInt(0 ..< 256, [OUT, IN / 32 * 24]).asType(.uint8)
        let qs = MLXRandom.randInt(0 ..< 256, [OUT, IN / 16]).asType(.uint8)
        let d = MLXRandom.uniform(low: 0.001, high: 0.01, [OUT, IN / 256]).asType(.float16)
        XCTAssertGreaterThan((qs .>= UInt8(128)).asType(.int32).sum().item(Int.self), 0, "нет отрицательных масштабов")
        let L = rwkvqSymChannelLayout(qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN)
        for dt in [DType.float32, .float16, .bfloat16] {
            XCTAssertEqual(RwkvqFileTests.mismatches(
                rwkvqDequantSymChannels(L, dtype: dt),
                rwkvqDequantSym(qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN, bits: 6, dtype: dt)), 0, "\(dt)")
        }
        let keep = MLXRandom.uniform(low: 0, high: 1, [1, IN]) .>= Float(0.85)
        let x = MLX.where(keep, MLX.abs(MLXRandom.normal([1, IN])), MLXArray(Float(0)))
        let want = rwkvqSymGEMV(x, qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN, bits: 6)
        XCTAssertLessThan(RwkvqModelTests.relErr(rwkvqSymSparseGEMV(x, layout: L), want), 2e-5)
    }

    /// Чтение с перекладкой: value по каналам ВМЕСТО интерлива, сведённые r/k/v
    /// не трогаются, байты те же, деквант всех тензоров побитно; то же — у
    /// открытой базы.
    func testReaderRelaysValueInsteadOfInterleave() throws {
        let base = try RwkvqFileTests.base("reduction")
        let isValue = RwkvqSb6SparseTests.isValue
        let ch = try RwkvqSidecar(rwkvq: try RwkvqFileTests.sourcePath("reduction"), only: nil, channels: isValue)
        let re = base.relayingChannels(Set(base.keys.filter(isValue)))
        let values = Self.sym6Keys(base).filter(isValue)
        XCTAssertEqual(values.count, base.nLayer)
        for (s, tag) in [(ch, "при чтении"), (re, "открытой базы")] {
            XCTAssertEqual(s.packedBytes, base.packedBytes, "\(tag): база не растёт")
            for key in base.keys {
                let moved = values.contains(key)
                XCTAssertEqual(s.storedSymChannelLayout(key) != nil, moved, "\(tag) \(key)")
                XCTAssertEqual(s.arrays["\(key)::qblk"] != nil, base.arrays["\(key)::qblk"] != nil && !moved, "\(tag) \(key): интерлив")
                if base.tensors[key]?.kind == .sym || base.tensors[key]?.kind == .sb6 {
                    XCTAssertEqual(RwkvqFileTests.mismatches(try s.dequantize(key, dtype: .float16),
                                                             try base.dequantize(key, dtype: .float16)), 0, "\(tag) \(key)")
                }
            }
        }
    }

    /// Бэкбон REDUCTION по умолчанию: value по каналам, длинный проход побитно
    /// тот же, шаг и короткий проход — разреженным ядром в допуске.
    func testBackboneDefault() throws {
        let f = try RwkvqModelTests.fixture("reduction")
        let bb = try X070Backbone.load(fromRwkvq: f.path)
        let plain = try X070Backbone.load(fromRwkvq: f.path, sparseValue: false)
        for m in [bb, plain] { m.useCompiledStep = false }
        let L = bb.cfg.nLayer
        XCTAssertEqual(bb.channelStats.tensors, L)
        XCTAssertEqual(plain.channelStats.tensors, 0)
        XCTAssertEqual(bb.rwkvqSidecar!.packedBytes, plain.rwkvqSidecar!.packedBytes, "модель не растёт")
        let ids = f.ref["input_ids"]!
        XCTAssertEqual(RwkvqFileTests.mismatches(bb(ids).asType(.float32), plain(ids).asType(.float32)), 0,
                       "параллельный проход")
        let toks = ids[0, 0 ..< 10].asArray(Int32.self).map(Int.init)
        let a = RwkvqSb6SparseTests.steps(plain, toks)
        let c0 = bb.sparseValueCalls
        let b = RwkvqSb6SparseTests.steps(bb, toks)
        XCTAssertEqual(bb.sparseValueCalls - c0, toks.count * L, "за шаг — value каждого слоя")
        RwkvqSb6SparseTests.assertClose(a, b, "REDUCTION шаг")
        for n in [4, 1] {
            let x = ids[0..., 0 ..< n]
            let c = bb.sparseValueCalls
            let on = bb(x).asType(.float32)
            XCTAssertEqual(bb.sparseValueCalls - c, L, "короткий проход из \(n) строк")
            RwkvqSb6SparseTests.assertClose(plain(x).asType(.float32), on, "REDUCTION короткий проход, \(n) строк")
        }
        bb.sparseValueDecode = false
        let c1 = bb.sparseValueCalls
        RwkvqSb6SparseTests.assertClose(a, RwkvqSb6SparseTests.steps(bb, toks), "REDUCTION шаг, флаг выкл. (деквант)", limit: 2e-5)
        XCTAssertEqual(bb.sparseValueCalls, c1)
    }
}
