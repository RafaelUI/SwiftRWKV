import Foundation
import MLX
import MLXFast

// ───────────────────────────────────────────────────────────────────────
//  Разреженная проекция sb6 на рекуррентном шаге (ПРОТОТИП 13.12, флаг
//  выкл. по умолчанию). Назначение — down-проекция cmix value: её вход
//  relu(key)² на декоде на 85–88 % нулевой.
//
//  Раскладка «по каналам» — ТЕ ЖЕ коды и масштабы, что K3-интерлив sb6
//  (xbits = 0, 4 бита), другой порядок:
//    codes [IN, OUT/8] uint32 — строка = входной канал j; ниббл i слова w —
//                               код выхода 8w + i
//    smT   [NB, OUT, 2] uint8   (qs, qm) блока 32
//    ddT   [NSB, OUT, 2] half   (d, dm) суперблока 256
//  Ядро: simdgroup — TILE = 32·OPL выходов (OPL на дорожку) × свой отрезок
//  каналов (split-K). По блоку 32 каналов simd_ballot(x ≠ 0): пустой блок
//  пропускается целиком (ни кодов, ни масштабов), у непустого коды читаются
//  только у ненулевых каналов. Масштаб — как у плотного ядра:
//  s = half(qs·d), mn = half(qm·dm), acc += s·Σ q·x + mn·Σ x.
//  Сведение split-K: «fused» — в threadgroup-памяти в фиксированном порядке
//  (один запуск); «split» — частичные [KS, OUT] и sum (два запуска).
//  Детерминировано; с плотным совпадает до порядка суммирования (не побитно).
//
//  ВАЖНО (13.12): все три буфера обязаны быть ROW-contiguous. MLX
//  metalKernel иначе копирует вход на КАЖДОМ вызове (ensure_row_contiguous):
//  `smT = qsqm.transposed(1, 0, 2) * 1` сохраняет транспонированные шаги —
//  это стоило 30–50 мкс на запуск и съедало весь выигрыш.
// ───────────────────────────────────────────────────────────────────────

/// Раскладка sb6 по каналам (см. шапку файла).
public struct RwkvqSb6ChannelLayout {
    public let codes: MLXArray
    public let smT: MLXArray
    public let ddT: MLXArray
    /// Старшие битплоскости (5–6-битные тензоры): [IN, OUT/8] uint8, бит i
    /// байта w канала j — бит 4 (5) кода выхода 8w + i. Пусто у 4-битных.
    public let planes: [MLXArray]
    public let inFeatures: Int
    public let outFeatures: Int
    public var xbits: Int { planes.count }
    public var nbytes: Int { codes.nbytes + smT.nbytes + ddT.nbytes + planes.reduce(0) { $0 + $1.nbytes } }
}

/// Конфигурация ядра: OPL выходов на дорожку, UNR — развёртка цикла по
/// ненулевым каналам, ks — simdgroup по каналам на плитку, fused — сведение
/// внутри threadgroup (ks simdgroup в ней) или частичными суммами + sum.
public struct RwkvqSb6SparseConfig: Hashable, Sendable {
    public var opl: Int
    public var unr: Int
    public var ks: Int
    public var fused: Bool
    public init(opl: Int, unr: Int, ks: Int, fused: Bool) {
        self.opl = opl; self.unr = unr; self.ks = ks; self.fused = fused
    }
}

/// Переопределение конфигурации по форме (замеры); nil — умолчание.
public nonisolated(unsafe) var rwkvqSb6SparseConfigOverride: ((Int, Int) -> RwkvqSb6SparseConfig?)? = nil

public func rwkvqSb6SparseConfig(outFeatures OUT: Int, inFeatures IN: Int) -> RwkvqSb6SparseConfig {
    if let o = rwkvqSb6SparseConfigOverride?(OUT, IN) { return o }
    // split O8 U2 KS=32 (замер 13.12: 1.5B/2.9B декод −13/−18 %; слитное — 1.5B −15, 2.9B −15);
    // KS — наибольший делитель числа блоков не больше 32
    var ks = 32
    while (IN / 32) % ks != 0 { ks /= 2 }
    return RwkvqSb6SparseConfig(opl: 8, unr: 2, ks: ks, fused: false)
}

/// Берёт ли разреженное ядро форму: sb6, 4–6 бит, суперблок 8.
public func rwkvqSb6SparseApplies(outFeatures OUT: Int, inFeatures IN: Int, xbits: Int, superBlock: Int) -> Bool {
    (0 ... 2).contains(xbits) && superBlock == 8 && IN % 256 == 0 && OUT % 256 == 0
}

/// Перекладка K3-интерлива (qblk [OUT, NB·16] uint8, qsqm [OUT, NB, 2] uint8,
/// ddm [OUT, NSB, 2] f16) в раскладку по каналам. Операции MLX, результат
/// вычислен и row-contiguous.
public func rwkvqSb6ChannelLayout(qblk: MLXArray, qsqm: MLXArray, ddm: MLXArray,
                                  outFeatures OUT: Int, inFeatures IN: Int, xbits: Int = 0) -> RwkvqSb6ChannelLayout {
    precondition(IN % 256 == 0 && OUT % 256 == 0, "sb6 по каналам: форма \(OUT)×\(IN)")
    precondition(qblk.dtype == .uint8 && qsqm.dtype == .uint8 && ddm.dtype == .float16,
                 "sb6 по каналам: типы \(qblk.dtype)/\(qsqm.dtype)/\(ddm.dtype)")
    let NB = IN / 32, NSB = IN / 256, SUB = (4 + xbits) * 4
    precondition((0 ... 2).contains(xbits) && qblk.size == OUT * NB * SUB,
                 "sb6 по каналам: qblk \(qblk.shape) не сходится с xbits \(xbits)")
    let blk = qblk.reshaped([OUT, NB, SUB])
    // байт k блока = q[k] | q[16+k] << 4  →  q [OUT, IN]
    let qb = blk[0..., 0..., 0 ..< 16].asType(.uint32)
    let lo = qb & MLXArray(UInt32(15)), hi = qb >> MLXArray(UInt32(4))
    let q = concatenated([lo, hi], axis: 2).reshaped([OUT, IN])
    // по каналам: слово w канала j — выходы 8w..8w+7, ниббл i = выход 8w+i
    let shifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) }).reshaped([1, 1, 8])
    let codes = (q.transposed().reshaped([IN, OUT / 8, 8]) * shifts).sum(axis: 2).asType(.uint32).contiguous()
    let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2).contiguous()
    let ddT = ddm.reshaped([OUT, NSB, 2]).transposed(1, 0, 2).contiguous()
    // плоскость k: слово (4 байта) после кодов блока, бит e — элемент e блока
    var planes: [MLXArray] = []
    let bitIdx = MLXArray((0 ..< 8).map { UInt32($0) }).reshaped([1, 1, 1, 8])
    let bitVal = MLXArray((0 ..< 8).map { UInt32(1) << UInt32($0) }).reshaped([1, 1, 8])
    for k in 0 ..< xbits {
        let pb = blk[0..., 0..., (16 + 4 * k) ..< (20 + 4 * k)].asType(.uint32)          // [OUT, NB, 4]
        let bits = ((pb.expandedDimensions(axis: 3) >> bitIdx) & MLXArray(UInt32(1))).reshaped([OUT, IN])
        let plane = (bits.transposed().reshaped([IN, OUT / 8, 8]) * bitVal).sum(axis: 2).asType(.uint8).contiguous()
        planes.append(plane)
    }
    eval([codes, smT, ddT] + planes)
    return RwkvqSb6ChannelLayout(codes: codes, smT: smT, ddT: ddT, planes: planes, inFeatures: IN, outFeatures: OUT)
}

private struct SparseKey: Hashable {
    let IN: Int, OUT: Int, xbits: Int
    let cfg: RwkvqSb6SparseConfig
    let xType: String
}

private nonisolated(unsafe) var sparseKernelCache: [SparseKey: MLXFastKernel] = [:]

private func metalTypeName(_ t: DType) -> String {
    switch t {
    case .float32: return "float"
    case .float16: return "half"
    case .bfloat16: return "bfloat16_t"
    default: preconditionFailure("sb6 разреженное: тип входа \(t)")
    }
}

private func sparseBody(opl: Int, xbits: Int) -> String {
    let pDecl = (0 ..< xbits).map { "uint p\($0)[UNR];" }.joined(separator: " ")
    let pLoad = (0 ..< xbits).map { "p\($0)[u] = (uint)qh\($0)[(b * 32 + bit) * WB + pofs] >> psh;" }.joined(separator: " ")
    let pZero = (0 ..< xbits).map { "p\($0)[u] = 0u;" }.joined(separator: " ")
    let pUse = (0 ..< xbits).map { " | (((p\($0)[u] >> i) & 1u) << \(4 + $0))" }.joined()
    let ct = opl == 8 ? "uint" : opl == 4 ? "ushort" : "uchar"
    let smTy = opl == 8 ? "uint4" : opl == 4 ? "uint2" : "uint"
    let smw = opl == 8 ? "{smv.x, smv.y, smv.z, smv.w}" : opl == 4 ? "{smv.x, smv.y}" : "{smv}"
    let ddLoad: String
    switch opl {
    case 8: ddLoad = "uint4 da = ((device const uint4*)ddT)[(sb * OUT_C + o0) / 4]; uint4 db = ((device const uint4*)ddT)[(sb * OUT_C + o0) / 4 + 1]; uint ddw[8] = {da.x, da.y, da.z, da.w, db.x, db.y, db.z, db.w};"
    case 4: ddLoad = "uint4 da = ((device const uint4*)ddT)[(sb * OUT_C + o0) / 4]; uint ddw[4] = {da.x, da.y, da.z, da.w};"
    default: ddLoad = "uint2 da = ((device const uint2*)ddT)[(sb * OUT_C + o0) / 2]; uint ddw[2] = {da.x, da.y};"
    }
    return """
        device const \(ct)* cw = (device const \(ct)*)codes;
        uint pofs = o0 / 8, psh = o0 % 8;
        float acc[OPL];
        for (uint i = 0; i < OPL; i++) acc[i] = 0.0f;
        float dsc[OPL], dmn[OPL];
        for (uint i = 0; i < OPL; i++) { dsc[i] = 0.0f; dmn[i] = 0.0f; }
        uint sbCur = 0xFFFFFFFFu;
        for (uint b = bBeg; b < bEnd; b++) {
            float xl = (float)x[b * 32 + lane];
            uint mask = (uint)((ulong)simd_ballot(xl != 0.0f));
            if (mask == 0) continue;
            \(smTy) smv = ((device const \(smTy)*)smT)[(b * OUT_C + o0) / OPL];
            uint sb = b / 8;
            if (sb != sbCur) {
                sbCur = sb;
                \(ddLoad)
                for (uint i = 0; i < OPL; i++) { half2 h = as_type<half2>(ddw[i]); dsc[i] = (float)h.x; dmn[i] = (float)h.y; }
            }
            float xbs = simd_sum(xl);
            float part[OPL];
            for (uint i = 0; i < OPL; i++) part[i] = 0.0f;
            while (mask != 0) {
                float xv[UNR]; uint wv[UNR]; \(pDecl)
                for (uint u = 0; u < UNR; u++) {
                    if (mask != 0) {
                        uint bit = ctz(mask); mask &= mask - 1;
                        xv[u] = simd_shuffle(xl, (ushort)bit);
                        wv[u] = (uint)cw[(b * 32 + bit) * WR + cofs]; \(pLoad)
                    } else { xv[u] = 0.0f; wv[u] = 0u; \(pZero) }
                }
                for (uint u = 0; u < UNR; u++)
                    for (uint i = 0; i < OPL; i++) part[i] += (float)(((wv[u] >> (4 * i)) & 0xFu)\(pUse)) * xv[u];
            }
            uint smw[OPL / 2] = \(smw);
            for (uint i = 0; i < OPL; i++) {
                uint sw = smw[i / 2] >> (16 * (i % 2));
                half s  = (half)((float)(sw & 0xFFu) * dsc[i]);
                half mn = (half)((float)as_type<char>((uchar)((sw >> 8) & 0xFFu)) * dmn[i]);
                acc[i] += (float)s * part[i] + (float)mn * xbs;
            }
        }
    """
}

private func sparseKernel(_ key: SparseKey) -> MLXFastKernel {
    if let k = sparseKernelCache[key] { return k }
    let c = key.cfg, IN = key.IN, OUT = key.OUT
    precondition([2, 4, 8].contains(c.opl) && c.unr >= 1 && (IN / 32) % c.ks == 0
                 && (!c.fused || (c.ks * 32 <= 1024 && c.ks * 32 * c.opl * 4 <= 32768)),
                 "sb6 разреженное: конфигурация \(c) для \(OUT)×\(IN)")
    let header = """
    constant uint OUT_C = \(OUT);
    constant uint OPL = \(c.opl);
    constant uint UNR = \(c.unr);
    constant uint TILE = \(32 * c.opl);
    constant uint WR = \(OUT / c.opl);
    constant uint WB = \(OUT / 8);
    constant uint BPS = \(IN / 32 / c.ks);
    constant uint KS = \(c.ks);
    """
    let pre = (c.fused ? "    threadgroup float red[KS * TILE];\n" : "") + """
        uint tix  = thread_position_in_threadgroup.x;
        uint lane = tix % 32, sg = tix / 32;
        uint tile = threadgroup_position_in_grid.x;
        uint ksi  = \(c.fused ? "sg" : "threadgroup_position_in_grid.y");
        uint o0   = tile * TILE + lane * OPL;
        uint cofs = o0 / OPL;
        uint bBeg = ksi * BPS, bEnd = bBeg + BPS;
    """
    let post = c.fused ? """
        for (uint i = 0; i < OPL; i++) red[sg * TILE + lane * OPL + i] = acc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = tix; t < TILE; t += KS * 32) {
            float s = 0.0f;
            for (uint q = 0; q < KS; q++) s += red[q * TILE + t];
            y[tile * TILE + t] = s;
        }
    """ : """
        for (uint i = 0; i < OPL; i++) y[ksi * OUT_C + o0 + i] = acc[i];
    """
    let name = "rwkvq_sb6_sparse_\(IN)_\(OUT)_x\(key.xbits)_o\(c.opl)u\(c.unr)k\(c.ks)\(c.fused ? "f" : "s")_\(key.xType)"
    let k = MLXFast.metalKernel(name: name, inputNames: ["x", "codes", "smT", "ddT"] + (0 ..< key.xbits).map { "qh\($0)" },
                                outputNames: ["y"], source: pre + sparseBody(opl: c.opl, xbits: key.xbits) + post, header: header)
    sparseKernelCache[key] = k
    return k
}

/// y = x · Wᵀ по раскладке sb6 по каналам. x — [1, IN] (f32/f16/bf16); выход [1, OUT] fp32.
public func rwkvqSb6SparseGEMV(_ x: MLXArray, layout L: RwkvqSb6ChannelLayout,
                               config: RwkvqSb6SparseConfig? = nil) -> MLXArray {
    let IN = L.inFeatures, OUT = L.outFeatures
    precondition(x.ndim == 2 && x.shape == [1, IN], "sb6 разреженное: вход \(x.shape), ожидался [1, \(IN)]")
    let c = config ?? rwkvqSb6SparseConfig(outFeatures: OUT, inFeatures: IN)
    let kern = sparseKernel(SparseKey(IN: IN, OUT: OUT, xbits: L.xbits, cfg: c, xType: metalTypeName(x.dtype)))
    let ins = [x.reshaped([IN]), L.codes, L.smT, L.ddT] + L.planes
    let tiles = OUT / (32 * c.opl)
    if c.fused {
        return kern(ins,
                    grid: (tiles * c.ks * 32, 1, 1), threadGroup: (c.ks * 32, 1, 1),
                    outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
    }
    let p = kern(ins,
                 grid: (tiles * 32, c.ks, 1), threadGroup: (32, 1, 1),
                 outputShapes: [[c.ks, OUT]], outputDTypes: [.float32])[0]
    return p.sum(axis: 0, keepDims: true)
}

extension RwkvqSidecar {
    /// Раскладка по каналам для sb6-тензора; nil — если тензор не sb6 или ядро его не берёт.
    public func sb6ChannelLayout(_ key: String) -> RwkvqSb6ChannelLayout? {
        guard let info = tensors[key], info.kind == .sb6, info.shape.count == 2,
              rwkvqSb6SparseApplies(outFeatures: info.outFeatures, inFeatures: info.inFeatures,
                                    xbits: info.xbits, superBlock: info.superBlock),
              let qblk = arrays["\(key)::qblk"], let qsqm = arrays["\(key)::qsqm"],
              let ddm = arrays["\(key)::ddm"] else { return nil }
        return rwkvqSb6ChannelLayout(qblk: qblk, qsqm: qsqm, ddm: ddm,
                                     outFeatures: info.outFeatures, inFeatures: info.inFeatures, xbits: info.xbits)
    }
}
