import Foundation
import MLX
import MLXFast

// ───────────────────────────────────────────────────────────────────────
//  Разреженная проекция sb6 на рекуррентном шаге (13.12). Назначение —
//  down-проекция cmix value: её вход relu(key)² на декоде на 85–88 % нулевой.
//  Декод целиком: 1.5B −15 %, 2.9B −18 %, 7B −12…−20 %; KL к плотному GEMV
//  2–4e-7 (пол шума формата 3–4e-6).
//
//  Value хранится в раскладке по каналам ВМЕСТО K3 (перекладка при чтении
//  .rwkvq, X070Backbone.load(fromRwkvq:sparseValue:)): байты те же, модель не
//  растёт. Префилл, обучение и длинный проход деквантуют из неё ядром
//  `rwkvqDequantChannels` — побитно как из K3; короткий проход — разреженным
//  ядром по строке.
//
//  Раскладка «по каналам» — ТЕ ЖЕ коды и масштабы, что K3-интерлив sb6
//  (xbits = 0, 4 бита; 5–6 бит — плюс битплоскости), другой порядок:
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

/// Формы [OUT, IN], на которых сведение split-K — внутри threadgroup (слитное).
let rwkvqSb6SparseFusedShapes: Set<[Int]> = [[2048, 8192], [4096, 16384]]

public func rwkvqSb6SparseConfig(outFeatures OUT: Int, inFeatures IN: Int) -> RwkvqSb6SparseConfig {
    if let o = rwkvqSb6SparseConfigOverride?(OUT, IN) { return o }
    // O8 U2, KS — наибольший делитель числа блоков не больше 32. Сведение — по
    // форме (замер 13.12, декод целиком, M4 Air, 10 ядер GPU): 1.5B (2048×8192)
    // слитное −15 % против split −13; 2.9B (2560×10240) split −18 против −15
    // (10 threadgroup по 1024 на 10 ядер); 7B (4096×16384) слитное −20…−12 против
    // split −20…−11. Прочие формы — split (не замерены).
    var ks = 32
    while (IN / 32) % ks != 0 { ks /= 2 }
    let fused = rwkvqSb6SparseFusedShapes.contains([OUT, IN])
    return RwkvqSb6SparseConfig(opl: 8, unr: 2, ks: ks, fused: fused)
}

/// Берёт ли разреженное ядро форму: sb6, 4–6 бит, суперблок 8.
public func rwkvqSb6SparseApplies(outFeatures OUT: Int, inFeatures IN: Int, xbits: Int, superBlock: Int) -> Bool {
    (0 ... 2).contains(xbits) && superBlock == 8 && IN % 256 == 0 && OUT % 256 == 0
}

/// Ядро перекладки K3 → по каналам: поток на слово кодов (канал j, слово w —
/// выходы 8w..8w+7) и тот же байт каждой битплоскости. Перестановка бит, без
/// арифметики; транзиент — только выход (прежняя перекладка операциями MLX
/// держала коды [OUT, IN] uint32 и их произведение со сдвигами — до 3× размера
/// тензора в uint32, на value 7B ~0.8 ГБ на время загрузки).
private struct RelayKey: Hashable { let IN: Int, OUT: Int, xbits: Int }
private nonisolated(unsafe) var relayKernelCache: [RelayKey: MLXFastKernel] = [:]

private func relayKernel(IN: Int, OUT: Int, xbits: Int) -> MLXFastKernel {
    let key = RelayKey(IN: IN, OUT: OUT, xbits: xbits)
    if let k = relayKernelCache[key] { return k }
    let header = """
    constant uint W8 = \(OUT / 8);
    constant uint NB_C = \(IN / 32);
    constant uint SUB = \((4 + xbits) * 4);
    constant uint TOTAL = \(IN * OUT / 8);
    """
    let pDecl = (0 ..< xbits).map { "uint p\($0) = 0u;" }.joined(separator: " ")
    let pAcc = (0 ..< xbits).map { "p\($0) |= (((uint)qb[\(16 + 4 * $0) + c / 8] >> (c % 8)) & 1u) << i;" }.joined(separator: " ")
    let pStore = (0 ..< xbits).map { "qh\($0)[idx] = (uchar)p\($0);" }.joined(separator: " ")
    let source = """
        uint idx = thread_position_in_grid.x;
        if (idx >= TOTAL) return;
        uint j = idx / W8, w = idx % W8;
        uint blk = j / 32, c = j % 32, k = c % 16, sh = (c / 16) * 4;
        uint word = 0u; \(pDecl)
        for (uint i = 0; i < 8; i++) {
            device const uchar* qb = qblk + ((w * 8 + i) * NB_C + blk) * SUB;
            word |= (((uint)qb[k] >> sh) & 0xFu) << (4 * i);
            \(pAcc)
        }
        codes[idx] = word; \(pStore)
    """
    let k = MLXFast.metalKernel(name: "rwkvq_sb6_to_channels_\(IN)_\(OUT)_x\(xbits)", inputNames: ["qblk"],
                                outputNames: ["codes"] + (0 ..< xbits).map { "qh\($0)" },
                                source: source, header: header)
    relayKernelCache[key] = k
    return k
}

/// Перекладка K3-интерлива (qblk [OUT, NB·16] uint8, qsqm [OUT, NB, 2] uint8,
/// ddm [OUT, NSB, 2] f16) в раскладку по каналам. Коды и плоскости — ядром,
/// масштабы — транспонированием; результат вычислен и row-contiguous.
public func rwkvqSb6ChannelLayout(qblk: MLXArray, qsqm: MLXArray, ddm: MLXArray,
                                  outFeatures OUT: Int, inFeatures IN: Int, xbits: Int = 0) -> RwkvqSb6ChannelLayout {
    precondition(IN % 256 == 0 && OUT % 256 == 0, "sb6 по каналам: форма \(OUT)×\(IN)")
    precondition(qblk.dtype == .uint8 && qsqm.dtype == .uint8 && ddm.dtype == .float16,
                 "sb6 по каналам: типы \(qblk.dtype)/\(qsqm.dtype)/\(ddm.dtype)")
    let NB = IN / 32, NSB = IN / 256, SUB = (4 + xbits) * 4
    precondition((0 ... 2).contains(xbits) && qblk.size == OUT * NB * SUB,
                 "sb6 по каналам: qblk \(qblk.shape) не сходится с xbits \(xbits)")
    let total = IN * OUT / 8, tg = 256
    let outs = relayKernel(IN: IN, OUT: OUT, xbits: xbits)(
        [qblk.reshaped([OUT * NB * SUB])],
        grid: ((total + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
        outputShapes: Array(repeating: [IN, OUT / 8], count: 1 + xbits),
        outputDTypes: [.uint32] + Array(repeating: DType.uint8, count: xbits))
    let codes = outs[0], planes = Array(outs[1...])
    let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2).contiguous()
    let ddT = ddm.reshaped([OUT, NSB, 2]).transposed(1, 0, 2).contiguous()
    eval([codes, smT, ddT] + planes)
    return RwkvqSb6ChannelLayout(codes: codes, smT: smT, ddT: ddT, planes: planes, inFeatures: IN, outFeatures: OUT)
}

// ───────────────────────────────────────────────────────────────────────
//  Деквант из раскладки по каналам → плотный [OUT, IN] (префилл, обучение,
//  короткий проход: у value, переложенного при загрузке, K3 нет). Арифметика
//  ДОСЛОВНО та же, что у rwkvqDequantDense: s = half(qs·d), mn = half(qm·dm),
//  комбайн в float, одно округление на записи — выход совпадает ПОБИТНО (тест),
//  поэтому эталоны паритета, снятые через K3, на этом пути не сдвигаются.
//  Threadgroup — блок 32 каналов × 256 выходов: коды (и плоскости) плитки
//  читаются в threadgroup-память слитно, поток пишет 32 подряд своей строки.
// ───────────────────────────────────────────────────────────────────────

private struct ChDequantKey: Hashable { let IN: Int, OUT: Int, xbits: Int, sb: Int, out: String }
private nonisolated(unsafe) var chDequantKernelCache: [ChDequantKey: MLXFastKernel] = [:]

private func dequantOutTypeName(_ d: DType) -> String {
    switch d {
    case .float32: return "float"
    case .bfloat16: return "bfloat16_t"
    case .float16: return "float16_t"
    default: preconditionFailure("sb6 по каналам: деквант в \(d) не поддержан")
    }
}

private func chDequantKernel(_ key: ChDequantKey) -> MLXFastKernel {
    if let k = chDequantKernelCache[key] { return k }
    let header = """
    constant uint IN_C = \(key.IN);
    constant uint OUT_C = \(key.OUT);
    constant uint W8 = \(key.OUT / 8);
    constant uint SB_C = \(key.sb);
    """
    let tgDecl = (0 ..< key.xbits).map { "threadgroup uchar tp\($0)[1024];" }.joined(separator: "\n")
    let tgLoad = (0 ..< key.xbits).map { "tp\($0)[e] = qh\($0)[src];" }.joined(separator: " ")
    let pUse = (0 ..< key.xbits).map { " | ((((uint)tp\($0)[c * 32 + w]) >> i) & 1u) << \(4 + $0)" }.joined()
    let T = key.out
    let source = """
        threadgroup uint tc[1024];
    \(tgDecl)
        uint t = thread_position_in_threadgroup.x;
        uint tile = threadgroup_position_in_grid.x;
        uint b = threadgroup_position_in_grid.y;
        for (uint e = t; e < 1024; e += 256) {
            uint src = (b * 32 + e / 32) * W8 + tile * 32 + e % 32;
            tc[e] = codes[src]; \(tgLoad)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint o = tile * 256 + t;
        uint w = t / 8, i = t % 8;
        uchar2 sm = ((device const uchar2*)smT)[b * OUT_C + o];
        half2  dd = ((device const half2*)ddT)[(b / SB_C) * OUT_C + o];
        half s  = (half)((float)sm.x * (float)dd.x);
        half mn = (half)((float)as_type<char>(sm.y) * (float)dd.y);
        float sf = float(s);
        float mf = float(mn);
        device \(T)* orow = out + o * IN_C + b * 32;
        for (uint c = 0; c < 32; c++) {
            uint q = ((tc[c * 32 + w] >> (4 * i)) & 0xFu)\(pUse);
            orow[c] = (\(T))(float(q) * sf + mf);
        }
    """
    let k = MLXFast.metalKernel(
        name: "rwkvq_sb6_channels_dequant_\(key.IN)_\(key.OUT)_x\(key.xbits)_\(T)",
        inputNames: ["codes", "smT", "ddT"] + (0 ..< key.xbits).map { "qh\($0)" },
        outputNames: ["out"], source: source, header: header)
    chDequantKernelCache[key] = k
    return k
}

/// Раскладка по каналам → плотный вес [OUT, IN] в `dtype` (арифметика float),
/// побитно как `rwkvqDequantDense` из K3 тех же байт.
public func rwkvqDequantChannels(_ L: RwkvqSb6ChannelLayout, superBlock: Int = 8,
                                 dtype: DType = .float32) -> MLXArray {
    let IN = L.inFeatures, OUT = L.outFeatures
    precondition(superBlock == 8 && IN % 256 == 0 && OUT % 256 == 0,
                 "sb6 по каналам: деквант \(OUT)×\(IN), суперблок \(superBlock)")
    let kern = chDequantKernel(ChDequantKey(IN: IN, OUT: OUT, xbits: L.xbits, sb: superBlock,
                                            out: dequantOutTypeName(dtype)))
    return kern([L.codes, L.smT, L.ddT] + L.planes,
                grid: (OUT, IN / 32, 1), threadGroup: (256, 1, 1),
                outputShapes: [[OUT, IN]], outputDTypes: [dtype])[0]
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

/// Имена буферов раскладки по каналам в базе (`<ключ>::<имя>`), которыми
/// sb6-тензор хранится ВМЕСТО K3 (qblk, qsqm, ddm) — перекладка при загрузке.
public enum RwkvqSb6ChannelBuffer {
    public static let codes = "ch_codes"
    public static let smT = "ch_smT"
    public static let ddT = "ch_ddT"
    public static func plane(_ k: Int) -> String { "ch_qh\(k)" }
}

extension RwkvqSb6ChannelLayout {
    /// Буферы под именами базы (без ключа тензора).
    public var buffers: [String: MLXArray] {
        var out = [RwkvqSb6ChannelBuffer.codes: codes, RwkvqSb6ChannelBuffer.smT: smT,
                   RwkvqSb6ChannelBuffer.ddT: ddT]
        for (k, p) in planes.enumerated() { out[RwkvqSb6ChannelBuffer.plane(k)] = p }
        return out
    }
}

extension RwkvqSidecar {
    /// Раскладка по каналам, которой тензор ХРАНИТСЯ в базе; nil — тензор в
    /// K3 (или не sb6). Без вычислений: обёртка над буферами базы — поэтому
    /// её и не кэширует бэкбон (подкачка весов заменяет буферы базы).
    public func storedSb6ChannelLayout(_ key: String) -> RwkvqSb6ChannelLayout? {
        guard let info = tensors[key], info.kind == .sb6, info.shape.count == 2,
              let codes = arrays["\(key)::\(RwkvqSb6ChannelBuffer.codes)"],
              let smT = arrays["\(key)::\(RwkvqSb6ChannelBuffer.smT)"],
              let ddT = arrays["\(key)::\(RwkvqSb6ChannelBuffer.ddT)"] else { return nil }
        var planes: [MLXArray] = []
        for k in 0 ..< info.xbits {
            guard let p = arrays["\(key)::\(RwkvqSb6ChannelBuffer.plane(k))"] else { return nil }
            planes.append(p)
        }
        return RwkvqSb6ChannelLayout(codes: codes, smT: smT, ddT: ddT, planes: planes,
                                     inFeatures: info.inFeatures, outFeatures: info.outFeatures)
    }

    /// Раскладка по каналам для sb6-тензора: хранимая либо построенная из K3
    /// (копия); nil — если тензор не sb6 или ядро его не берёт.
    public func sb6ChannelLayout(_ key: String) -> RwkvqSb6ChannelLayout? {
        if let L = storedSb6ChannelLayout(key) { return L }
        guard let info = tensors[key], info.kind == .sb6, info.shape.count == 2,
              rwkvqSb6SparseApplies(outFeatures: info.outFeatures, inFeatures: info.inFeatures,
                                    xbits: info.xbits, superBlock: info.superBlock),
              let qblk = arrays["\(key)::qblk"], let qsqm = arrays["\(key)::qsqm"],
              let ddm = arrays["\(key)::ddm"] else { return nil }
        return rwkvqSb6ChannelLayout(qblk: qblk, qsqm: qsqm, ddm: ddm,
                                     outFeatures: info.outFeatures, inFeatures: info.inFeatures, xbits: info.xbits)
    }

    /// Та же база, где тензоры из `keys`, которые берёт разреженное ядро (sb6 —
    /// RwkvqSb6Sparse, sym-6 — RwkvqSymSparse), лежат по каналам ВМЕСТО
    /// интерлива (байты те же). Остальные — как были. Буферы интерлива этой
    /// базы живут, пока жив этот объект: загрузчик `.rwkvq` поэтому
    /// перекладывает при чтении (`init(rwkvq:only:fusingSym:channels:)`), а
    /// этот путь — для уже открытой базы (прежний сайдкар).
    public func relayingChannels(_ keys: Set<String>) -> RwkvqSidecar {
        var a = arrays
        for key in keys.sorted() {
            if storedSb6ChannelLayout(key) == nil, let L = sb6ChannelLayout(key) {
                for p in ["qblk", "qsqm", "ddm"] { a["\(key)::\(p)"] = nil }
                for (n, v) in L.buffers { a["\(key)::\(n)"] = v }
            } else if storedSymChannelLayout(key) == nil, symFused.values.allSatisfy({ !$0.keys.contains(key) }),
                      let L = symChannelLayout(key) {
                for p in ["qblk", "qs", "d"] { a["\(key)::\(p)"] = nil }
                for (n, v) in L.buffers { a["\(key)::\(n)"] = v }
            }
        }
        return RwkvqSidecar(arrays: a, tensors: tensors, naming: naming, nLayer: nLayer, nEmbd: nEmbd,
                            headSize: headSize, vocabSize: vocabSize, symFused: symFused)
    }
}
