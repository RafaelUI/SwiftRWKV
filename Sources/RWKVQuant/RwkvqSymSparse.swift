import Foundation
import MLX
import MLXFast

// ───────────────────────────────────────────────────────────────────────
//  Разреженная проекция sym (6 бит, REDUCTION) на рекуррентном шаге — то же,
//  что RwkvqSb6Sparse.swift для sb6 (13.12): вход cmix value relu(key)² на
//  декоде на 85–88 % нулевой.
//
//  Раскладка «по каналам» — те же коды и масштабы, что sym-интерлив
//  (пара блоков 16: 16 Б нибблов, 4 Б qh, 4 Б qh2), другой порядок:
//    codes [IN, OUT/8] uint32 — строка = входной канал j; ниббл i слова w —
//                               младшие 4 бита кода выхода 8w + i
//    qh0/1 [IN, OUT/8] uint8  — биты 4 и 5 кода (бит i байта w — выход 8w + i)
//    qsT   [NB, OUT] uint8    — масштаб блока 16 (int8)
//    dT    [NSB, OUT] half    — масштаб суперблока 256
//  Код хранится со сдвигом +32 (0…63): w = (q − 32)·half(qs·d).
//  Ядро: как у sb6 — simdgroup на TILE = 256 выходов (8 на дорожку) × отрезок
//  пар (split-K); по паре блоков (32 канала) simd_ballot(x ≠ 0), пустая пара
//  пропускается целиком, у непустой коды читаются только у ненулевых
//  каналов. Две половины пары — разные блоки (свой масштаб): Σ q·x и Σ x
//  копятся раздельно, acc += s0·(Σ₀ q·x − 32·Σ₀ x) + s1·(Σ₁ q·x − 32·Σ₁ x).
//  Числа — как у sym-GEMV до порядка суммирования (вес — точное q·s, сумма в
//  fp32), не побитно.
//
//  Деквант из раскладки (`rwkvqDequantSymChannels`) — побитно как
//  `rwkvqDequantSym` из интерлива во всех трёх ветках типа (fp16 — с
//  произведением в half): префилл и обучение не сдвигаются.
//  Все буферы — row-contiguous (см. RwkvqSb6Sparse.swift, 13.12).
// ───────────────────────────────────────────────────────────────────────

/// Раскладка sym-6 по каналам (см. шапку файла).
public struct RwkvqSymChannelLayout {
    public let codes: MLXArray
    public let qh0: MLXArray
    public let qh1: MLXArray
    public let qsT: MLXArray
    public let dT: MLXArray
    public let inFeatures: Int
    public let outFeatures: Int
    public var nbytes: Int { codes.nbytes + qh0.nbytes + qh1.nbytes + qsT.nbytes + dT.nbytes }

    /// Буферы под именами базы (`<ключ>::<имя>`, без ключа тензора).
    public var buffers: [String: MLXArray] {
        [RwkvqSymChannelBuffer.codes: codes, RwkvqSymChannelBuffer.plane(0): qh0,
         RwkvqSymChannelBuffer.plane(1): qh1, RwkvqSymChannelBuffer.qsT: qsT, RwkvqSymChannelBuffer.dT: dT]
    }
}

/// Имена буферов sym-раскладки по каналам в базе — ВМЕСТО qblk/qs/d.
public enum RwkvqSymChannelBuffer {
    public static let codes = "ch_codes"
    public static let qsT = "ch_qsT"
    public static let dT = "ch_dT"
    public static func plane(_ k: Int) -> String { "ch_qh\(k)" }
}

/// Берёт ли разреженное ядро sym-форму: 6 бит, IN и OUT кратны 256.
public func rwkvqSymSparseApplies(outFeatures OUT: Int, inFeatures IN: Int, bits: Int) -> Bool {
    bits == 6 && IN % 256 == 0 && OUT % 256 == 0
}

/// Переопределение конфигурации по форме (замеры); nil — умолчание.
public nonisolated(unsafe) var rwkvqSymSparseConfigOverride: ((Int, Int) -> RwkvqSb6SparseConfig?)? = nil

/// Конфигурация (OPL = 8 всегда; UNR не используется): KS — наибольший делитель
/// числа пар не больше 32; сведение — по форме. Синтетика 13.12 (`decode-bench
/// --sym-sparse-bench 0.85`, 85 % нулей, цепочкой, связка вычтена), мкс на запуск,
/// sym-GEMV → split / слитное при KS = 32: 1.5B 149 → 43 / 39; 2.9B 223 → 63 / 86
/// (10 threadgroup на 10 ядер, как у sb6); 7B 563 → 170 / 150.
public func rwkvqSymSparseConfig(outFeatures OUT: Int, inFeatures IN: Int) -> RwkvqSb6SparseConfig {
    if let o = rwkvqSymSparseConfigOverride?(OUT, IN) { return o }
    var ks = 32
    while (IN / 32) % ks != 0 { ks /= 2 }
    return RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: ks, fused: rwkvqSymSparseFusedShapes.contains([OUT, IN]))
}

/// Формы [OUT, IN], на которых сведение split-K — слитное.
let rwkvqSymSparseFusedShapes: Set<[Int]> = [[2048, 8192], [4096, 16384]]

// ── перекладка ──────────────────────────────────────────────────────────

private struct SymRelayKey: Hashable { let IN: Int, OUT: Int }
private nonisolated(unsafe) var symRelayKernelCache: [SymRelayKey: MLXFastKernel] = [:]

private func symRelayKernel(IN: Int, OUT: Int) -> MLXFastKernel {
    let key = SymRelayKey(IN: IN, OUT: OUT)
    if let k = symRelayKernelCache[key] { return k }
    let header = """
    constant uint W8 = \(OUT / 8);
    constant uint NPAIR = \(IN / 32);
    constant uint TOTAL = \(IN * OUT / 8);
    """
    // колонка c пары: блок c/16, внутри блока cc = c%16 — байт cc%8 блока,
    // ниббл cc/8; плоскости — слово после кодов пары, бит c
    let source = """
        uint idx = thread_position_in_grid.x;
        if (idx >= TOTAL) return;
        uint j = idx / W8, w = idx % W8;
        uint p = j / 32, c = j % 32;
        uint k = (c / 16) * 8 + (c % 8), sh = ((c % 16) / 8) * 4;
        uint word = 0u, p0 = 0u, p1 = 0u;
        for (uint i = 0; i < 8; i++) {
            device const uchar* qb = qblk + ((w * 8 + i) * NPAIR + p) * 24;
            word |= (((uint)qb[k] >> sh) & 0xFu) << (4 * i);
            p0 |= (((uint)qb[16 + c / 8] >> (c % 8)) & 1u) << i;
            p1 |= (((uint)qb[20 + c / 8] >> (c % 8)) & 1u) << i;
        }
        codes[idx] = word; qh0[idx] = (uchar)p0; qh1[idx] = (uchar)p1;
    """
    let k = MLXFast.metalKernel(name: "rwkvq_sym6_to_channels_\(IN)_\(OUT)", inputNames: ["qblk"],
                                outputNames: ["codes", "qh0", "qh1"], source: source, header: header)
    symRelayKernelCache[key] = k
    return k
}

/// Перекладка sym-6 интерлива (qblk [OUT, NPAIR·24] uint8, qs [OUT, NB] uint8,
/// d [OUT, NSB] f16) в раскладку по каналам. Результат вычислен и row-contiguous.
public func rwkvqSymChannelLayout(qblk: MLXArray, qs: MLXArray, d: MLXArray,
                                  outFeatures OUT: Int, inFeatures IN: Int) -> RwkvqSymChannelLayout {
    precondition(IN % 256 == 0 && OUT % 256 == 0, "sym по каналам: форма \(OUT)×\(IN)")
    precondition(qblk.dtype == .uint8 && qs.dtype == .uint8 && d.dtype == .float16
                 && qblk.size == OUT * IN / 32 * 24 && qs.size == OUT * IN / 16 && d.size == OUT * IN / 256,
                 "sym по каналам: буферы \(qblk.shape)/\(qs.shape)/\(d.shape) не sym-6 \(OUT)×\(IN)")
    let total = IN * OUT / 8, tg = 256
    let outs = symRelayKernel(IN: IN, OUT: OUT)(
        [qblk.reshaped([-1])],
        grid: ((total + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
        outputShapes: [[IN, OUT / 8], [IN, OUT / 8], [IN, OUT / 8]],
        outputDTypes: [.uint32, .uint8, .uint8])
    let qsT = qs.reshaped([OUT, IN / 16]).transposed().contiguous()
    let dT = d.reshaped([OUT, IN / 256]).transposed().contiguous()
    eval(outs + [qsT, dT])
    return RwkvqSymChannelLayout(codes: outs[0], qh0: outs[1], qh1: outs[2], qsT: qsT, dT: dT,
                                 inFeatures: IN, outFeatures: OUT)
}

// ── деквант ─────────────────────────────────────────────────────────────

private struct SymChDequantKey: Hashable { let IN: Int, OUT: Int, out: String }
private nonisolated(unsafe) var symChDequantKernelCache: [SymChDequantKey: MLXFastKernel] = [:]

private func symChOutTypeName(_ d: DType) -> String {
    switch d {
    case .float32: return "float"
    case .bfloat16: return "bfloat16_t"
    case .float16: return "half"
    default: preconditionFailure("sym по каналам: деквант в \(d) не поддержан")
    }
}

private func symChDequantKernel(_ key: SymChDequantKey) -> MLXFastKernel {
    if let k = symChDequantKernelCache[key] { return k }
    let header = """
    constant uint IN_C = \(key.IN);
    constant uint OUT_C = \(key.OUT);
    constant uint W8 = \(key.OUT / 8);
    """
    // ветки записи — дословно как symWrites в RwkvqDequant.swift
    let T = key.out
    let write: String
    switch T {
    case "half": write = "orow[c] = ((half)(float)q - (half)32.0h) * s;"
    case "bfloat16_t": write = "orow[c] = (bfloat16_t)(((float)q - 32.0f) * (float)s);"
    default: write = "orow[c] = ((float)q - 32.0f) * (float)s;"
    }
    let source = """
        threadgroup uint tc[1024];
        threadgroup uchar t0[1024];
        threadgroup uchar t1[1024];
        uint t = thread_position_in_threadgroup.x;
        uint tile = threadgroup_position_in_grid.x;
        uint p = threadgroup_position_in_grid.y;
        for (uint e = t; e < 1024; e += 256) {
            uint src = (p * 32 + e / 32) * W8 + tile * 32 + e % 32;
            tc[e] = codes[src]; t0[e] = qh0[src]; t1[e] = qh1[src];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint o = tile * 256 + t;
        uint w = t / 8, i = t % 8;
        float dsb = (float)dT[(p / 8) * OUT_C + o];
        half s0 = (half)((float)as_type<char>(qsT[(2 * p) * OUT_C + o]) * dsb);
        half s1 = (half)((float)as_type<char>(qsT[(2 * p + 1) * OUT_C + o]) * dsb);
        device \(T)* orow = out + o * IN_C + p * 32;
        for (uint c = 0; c < 32; c++) {
            uint e = c * 32 + w;
            uchar q = (uchar)(((tc[e] >> (4 * i)) & 0xFu) | ((((uint)t0[e] >> i) & 1u) << 4)
                              | ((((uint)t1[e] >> i) & 1u) << 5));
            half s = c < 16 ? s0 : s1;
            \(write)
        }
    """
    let k = MLXFast.metalKernel(name: "rwkvq_sym6_channels_dequant_\(key.IN)_\(key.OUT)_\(T)",
                                inputNames: ["codes", "qh0", "qh1", "qsT", "dT"],
                                outputNames: ["out"], source: source, header: header)
    symChDequantKernelCache[key] = k
    return k
}

/// Раскладка по каналам → плотный вес [OUT, IN] в `dtype`, побитно как
/// `rwkvqDequantSym` из интерлива тех же байт (fp16 — произведение в half).
public func rwkvqDequantSymChannels(_ L: RwkvqSymChannelLayout, dtype: DType = .float32) -> MLXArray {
    let IN = L.inFeatures, OUT = L.outFeatures
    let kern = symChDequantKernel(SymChDequantKey(IN: IN, OUT: OUT, out: symChOutTypeName(dtype)))
    return kern([L.codes, L.qh0, L.qh1, L.qsT, L.dT],
                grid: (OUT, IN / 32, 1), threadGroup: (256, 1, 1),
                outputShapes: [[OUT, IN]], outputDTypes: [dtype])[0]
}

// ── разреженное ядро ────────────────────────────────────────────────────

private struct SymSparseKey: Hashable {
    let IN: Int, OUT: Int
    let cfg: RwkvqSb6SparseConfig
    let xType: String
}
private nonisolated(unsafe) var symSparseKernelCache: [SymSparseKey: MLXFastKernel] = [:]

private func symSparseXType(_ t: DType) -> String {
    switch t {
    case .float32: return "float"
    case .float16: return "half"
    case .bfloat16: return "bfloat16_t"
    default: preconditionFailure("sym разреженное: тип входа \(t)")
    }
}

private func symSparseKernel(_ key: SymSparseKey) -> MLXFastKernel {
    if let k = symSparseKernelCache[key] { return k }
    let c = key.cfg, IN = key.IN, OUT = key.OUT
    precondition(c.opl == 8 && (IN / 32) % c.ks == 0
                 && (!c.fused || (c.ks * 32 <= 1024 && c.ks * 256 * 4 <= 32768)),
                 "sym разреженное: конфигурация \(c) для \(OUT)×\(IN)")
    let header = """
    constant uint OUT_C = \(OUT);
    constant uint TILE = 256;
    constant uint WB = \(OUT / 8);
    constant uint BPS = \(IN / 32 / c.ks);
    constant uint KS = \(c.ks);
    """
    let pre = (c.fused ? "    threadgroup float red[KS * TILE];\n" : "") + """
        uint tix  = thread_position_in_threadgroup.x;
        uint lane = tix % 32, sg = tix / 32;
        uint tile = threadgroup_position_in_grid.x;
        uint ksi  = \(c.fused ? "sg" : "threadgroup_position_in_grid.y");
        uint o0   = tile * TILE + lane * 8;
        uint cofs = o0 / 8;
        uint pBeg = ksi * BPS, pEnd = pBeg + BPS;
        float acc[8];
        for (uint i = 0; i < 8; i++) acc[i] = 0.0f;
        float dsc[8];
        for (uint i = 0; i < 8; i++) dsc[i] = 0.0f;
        uint sbCur = 0xFFFFFFFFu;
        for (uint p = pBeg; p < pEnd; p++) {
            float xl = (float)x[p * 32 + lane];
            uint mask = (uint)((ulong)simd_ballot(xl != 0.0f));
            if (mask == 0) continue;
            uint sb = p / 8;
            if (sb != sbCur) {
                sbCur = sb;
                uint4 dw = ((device const uint4*)dT)[(sb * OUT_C + o0) / 8];
                uint dd[4] = {dw.x, dw.y, dw.z, dw.w};
                for (uint i = 0; i < 4; i++) {
                    half2 h = as_type<half2>(dd[i]);
                    dsc[2 * i] = (float)h.x; dsc[2 * i + 1] = (float)h.y;
                }
            }
            float xb0 = simd_sum(lane < 16 ? xl : 0.0f);
            float xb1 = simd_sum(lane < 16 ? 0.0f : xl);
            float part0[8], part1[8];
            for (uint i = 0; i < 8; i++) { part0[i] = 0.0f; part1[i] = 0.0f; }
            while (mask != 0) {
                uint bit = ctz(mask); mask &= mask - 1;
                float xv = simd_shuffle(xl, (ushort)bit);
                uint row = (p * 32 + bit) * WB + cofs;
                uint wv = codes[row];
                uint h0 = (uint)qh0[row], h1 = (uint)qh1[row];
                if (bit < 16) {
                    for (uint i = 0; i < 8; i++)
                        part0[i] += (float)(((wv >> (4 * i)) & 0xFu) | (((h0 >> i) & 1u) << 4) | (((h1 >> i) & 1u) << 5)) * xv;
                } else {
                    for (uint i = 0; i < 8; i++)
                        part1[i] += (float)(((wv >> (4 * i)) & 0xFu) | (((h0 >> i) & 1u) << 4) | (((h1 >> i) & 1u) << 5)) * xv;
                }
            }
            uint2 q0 = ((device const uint2*)qsT)[((2 * p) * OUT_C + o0) / 8];
            uint2 q1 = ((device const uint2*)qsT)[((2 * p + 1) * OUT_C + o0) / 8];
            for (uint i = 0; i < 8; i++) {
                uint sh = 8 * (i % 4);
                char c0 = as_type<char>((uchar)(((i < 4 ? q0.x : q0.y) >> sh) & 0xFFu));
                char c1 = as_type<char>((uchar)(((i < 4 ? q1.x : q1.y) >> sh) & 0xFFu));
                half s0 = (half)((float)c0 * dsc[i]);
                half s1 = (half)((float)c1 * dsc[i]);
                acc[i] += (float)s0 * (part0[i] - 32.0f * xb0) + (float)s1 * (part1[i] - 32.0f * xb1);
            }
        }
    """
    let post = c.fused ? """
        for (uint i = 0; i < 8; i++) red[sg * TILE + lane * 8 + i] = acc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = tix; t < TILE; t += KS * 32) {
            float s = 0.0f;
            for (uint q = 0; q < KS; q++) s += red[q * TILE + t];
            y[tile * TILE + t] = s;
        }
    """ : """
        for (uint i = 0; i < 8; i++) y[ksi * OUT_C + o0 + i] = acc[i];
    """
    let name = "rwkvq_sym6_sparse_\(IN)_\(OUT)_k\(c.ks)\(c.fused ? "f" : "s")_\(key.xType)"
    let k = MLXFast.metalKernel(name: name, inputNames: ["x", "codes", "qh0", "qh1", "qsT", "dT"],
                                outputNames: ["y"], source: pre + post, header: header)
    symSparseKernelCache[key] = k
    return k
}

/// y = x · Wᵀ по sym-раскладке по каналам. x — [1, IN] (f32/f16/bf16); выход [1, OUT] fp32.
public func rwkvqSymSparseGEMV(_ x: MLXArray, layout L: RwkvqSymChannelLayout,
                               config: RwkvqSb6SparseConfig? = nil) -> MLXArray {
    let IN = L.inFeatures, OUT = L.outFeatures
    precondition(x.ndim == 2 && x.shape == [1, IN], "sym разреженное: вход \(x.shape), ожидался [1, \(IN)]")
    let c = config ?? rwkvqSymSparseConfig(outFeatures: OUT, inFeatures: IN)
    let kern = symSparseKernel(SymSparseKey(IN: IN, OUT: OUT, cfg: c, xType: symSparseXType(x.dtype)))
    let ins = [x.reshaped([IN]), L.codes, L.qh0, L.qh1, L.qsT, L.dT]
    let tiles = OUT / 256
    if c.fused {
        return kern(ins, grid: (tiles * c.ks * 32, 1, 1), threadGroup: (c.ks * 32, 1, 1),
                    outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
    }
    let part = kern(ins, grid: (tiles * 32, c.ks, 1), threadGroup: (32, 1, 1),
                    outputShapes: [[c.ks, OUT]], outputDTypes: [.float32])[0]
    return part.sum(axis: 0, keepDims: true)
}

extension RwkvqSidecar {
    /// sym-раскладка по каналам, которой тензор ХРАНИТСЯ в базе; nil — интерлив.
    public func storedSymChannelLayout(_ key: String) -> RwkvqSymChannelLayout? {
        guard let info = tensors[key], info.kind == .sym, info.shape.count == 2,
              let codes = arrays["\(key)::\(RwkvqSymChannelBuffer.codes)"],
              let q0 = arrays["\(key)::\(RwkvqSymChannelBuffer.plane(0))"],
              let q1 = arrays["\(key)::\(RwkvqSymChannelBuffer.plane(1))"],
              let qsT = arrays["\(key)::\(RwkvqSymChannelBuffer.qsT)"],
              let dT = arrays["\(key)::\(RwkvqSymChannelBuffer.dT)"] else { return nil }
        return RwkvqSymChannelLayout(codes: codes, qh0: q0, qh1: q1, qsT: qsT, dT: dT,
                                     inFeatures: info.inFeatures, outFeatures: info.outFeatures)
    }

    /// sym-раскладка по каналам: хранимая либо построенная из интерлива (копия);
    /// nil — тензор не sym-6 или ядро не берёт форму.
    public func symChannelLayout(_ key: String) -> RwkvqSymChannelLayout? {
        if let L = storedSymChannelLayout(key) { return L }
        guard let info = tensors[key], info.kind == .sym, info.shape.count == 2,
              rwkvqSymSparseApplies(outFeatures: info.outFeatures, inFeatures: info.inFeatures, bits: info.bits),
              let qblk = arrays["\(key)::qblk"], let qs = arrays["\(key)::qs"],
              let d = arrays["\(key)::d"] else { return nil }
        return rwkvqSymChannelLayout(qblk: qblk, qs: qs, d: d,
                                     outFeatures: info.outFeatures, inFeatures: info.inFeatures)
    }
}
