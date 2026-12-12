import Foundation
import MLX
import MLXFast

// ───────────────────────────────────────────────────────────────────────
//  Разреженная down-проекция value sb6, версия 2 (13.12, этап 1 плана):
//  та же раскладка по каналам (codesT [IN, OUT/8] uint32, smT [NB, OUT, 2]
//  uint8, ddT [NSB, OUT, 2] half), но
//    • масштабы блока — одним широким чтением на дорожку (uint4 / uint2 / uint);
//    • d/dm — раз на суперблок (в регистрах), не на каждый блок;
//    • OPL выходов на дорожку (8, 4, 2): больше потоков при той же работе;
//    • цикл по ненулевым каналам развёрнут на UNR (загрузки кодов идут подряд);
//    • «слитный» вариант: split-K внутри одной threadgroup (KSF simdgroup),
//      сведение в threadgroup-памяти в фиксированном порядке — без отдельного sum.
//  Округление масштаба к half — как в плотном ядре (s = half(qs·d), mn = half(qm·dm)).
// ───────────────────────────────────────────────────────────────────────

nonisolated(unsafe) private var sparseKern2Cache: [String: MLXFastKernel] = [:]

private func sparseBodyV2(opl: Int) -> String {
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
        float acc[OPL];
        for (uint i = 0; i < OPL; i++) acc[i] = 0.0f;
        float dsc[OPL], dmn[OPL];
        for (uint i = 0; i < OPL; i++) { dsc[i] = 0.0f; dmn[i] = 0.0f; }
        uint sbCur = 0xFFFFFFFFu;
        for (uint b = bBeg; b < bEnd; b++) {
            float xl = x[b * 32 + lane];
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
                float xv[UNR]; uint wv[UNR];
                for (uint u = 0; u < UNR; u++) {
                    if (mask != 0) {
                        uint bit = ctz(mask); mask &= mask - 1;
                        xv[u] = simd_shuffle(xl, (ushort)bit);
                        wv[u] = (uint)cw[(b * 32 + bit) * WR + cofs];
                    } else { xv[u] = 0.0f; wv[u] = 0u; }
                }
                for (uint u = 0; u < UNR; u++)
                    for (uint i = 0; i < OPL; i++) part[i] += (float)((wv[u] >> (4 * i)) & 0xFu) * xv[u];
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

private func header2(IN: Int, OUT: Int, opl: Int, unr: Int, bps: Int, nsg: Int) -> String {
    """
    constant uint IN_C = \(IN);
    constant uint OUT_C = \(OUT);
    constant uint OPL = \(opl);
    constant uint UNR = \(unr);
    constant uint TILE = \(32 * opl);
    constant uint WR = \(OUT / opl);
    constant uint BPS = \(bps);
    constant uint NSG = \(nsg);
    """
}

/// split-K по threadgroup'ам: частичные суммы [KS, OUT] → sum (два запуска).
func sparseValueSplit(_ x: MLXArray, codes: MLXArray, smT: MLXArray, ddT: MLXArray,
                      IN: Int, OUT: Int, opl: Int, unr: Int, ks: Int, nsg: Int) -> MLXArray {
    let key = "s_\(IN)_\(OUT)_\(opl)_\(unr)_\(ks)_\(nsg)"
    let k: MLXFastKernel
    if let c = sparseKern2Cache[key] { k = c } else {
        let src = """
            uint tix  = thread_position_in_threadgroup.x;
            uint lane = tix % 32, sg = tix / 32;
            uint tile = threadgroup_position_in_grid.x;
            uint ksi  = threadgroup_position_in_grid.y * NSG + sg;
            uint o0   = tile * TILE + lane * OPL;
            uint cofs = o0 / OPL;
            uint bBeg = ksi * BPS, bEnd = bBeg + BPS;
        """ + sparseBodyV2(opl: opl) + """
            for (uint i = 0; i < OPL; i++) partial[ksi * OUT_C + o0 + i] = acc[i];
        """
        k = MLXFast.metalKernel(name: "sparse_value2_\(key)", inputNames: ["x", "codes", "smT", "ddT"],
                                outputNames: ["partial"], source: src,
                                header: header2(IN: IN, OUT: OUT, opl: opl, unr: unr, bps: IN / 32 / ks, nsg: nsg))
        sparseKern2Cache[key] = k
    }
    let p = k([x.reshaped([IN]).asType(.float32), codes, smT, ddT],
              grid: (OUT / (32 * opl) * nsg * 32, ks / nsg, 1), threadGroup: (nsg * 32, 1, 1),
              outputShapes: [[ks, OUT]], outputDTypes: [.float32])[0]
    return p.sum(axis: 0, keepDims: true)
}

/// Слитное: threadgroup = плитка TILE выходов × KSF simdgroup по каналам; сведение в
/// threadgroup-памяти в порядке simdgroup 0..KSF-1 — один запуск, выход [1, OUT].
func sparseValueFused(_ x: MLXArray, codes: MLXArray, smT: MLXArray, ddT: MLXArray,
                      IN: Int, OUT: Int, opl: Int, unr: Int, ksf: Int) -> MLXArray {
    let key = "f_\(IN)_\(OUT)_\(opl)_\(unr)_\(ksf)"
    let k: MLXFastKernel
    if let c = sparseKern2Cache[key] { k = c } else {
        let src = """
            threadgroup float red[NSG * TILE];
            uint tix  = thread_position_in_threadgroup.x;
            uint lane = tix % 32, sg = tix / 32;
            uint tile = threadgroup_position_in_grid.x;
            uint o0   = tile * TILE + lane * OPL;
            uint cofs = o0 / OPL;
            uint bBeg = sg * BPS, bEnd = bBeg + BPS;
        """ + sparseBodyV2(opl: opl) + """
            for (uint i = 0; i < OPL; i++) red[sg * TILE + lane * OPL + i] = acc[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = tix; t < TILE; t += NSG * 32) {
                float s = 0.0f;
                for (uint q = 0; q < NSG; q++) s += red[q * TILE + t];
                y[tile * TILE + t] = s;
            }
        """
        k = MLXFast.metalKernel(name: "sparse_value2_\(key)", inputNames: ["x", "codes", "smT", "ddT"],
                                outputNames: ["y"], source: src,
                                header: header2(IN: IN, OUT: OUT, opl: opl, unr: unr, bps: IN / 32 / ksf, nsg: ksf))
        sparseKern2Cache[key] = k
    }
    return k([x.reshaped([IN]).asType(.float32), codes, smT, ddT],
             grid: (OUT / (32 * opl) * ksf * 32, 1, 1), threadGroup: (ksf * 32, 1, 1),
             outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
}

/// Пол: пользовательское ядро той же формы выхода, читает один элемент x и пишет нули.
func emptyKernelArm(_ x: MLXArray, OUT: Int) -> MLXArray {
    let key = "empty_\(OUT)"
    let k: MLXFastKernel
    if let c = sparseKern2Cache[key] { k = c } else {
        k = MLXFast.metalKernel(name: "sparse_value2_\(key)", inputNames: ["x"], outputNames: ["y"],
                                source: "uint t = thread_position_in_grid.x; y[t] = x[0] * 0.0f;")
        sparseKern2Cache[key] = k
    }
    return k([x.reshaped([-1]).asType(.float32)], grid: (OUT, 1, 1), threadGroup: (256, 1, 1),
             outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
}

/// Зонды постоянной части (сетка слитного O8 KSF=32): 0 — пустая сетка, 1 — + threadgroup 32 КБ,
/// 2 — цикл по блокам x с ballot (без весов), 3 — как 2, но x читается как float4 сразу на 4 блока.
func probeArm(_ x: MLXArray, IN: Int, OUT: Int, mode: Int) -> MLXArray {
    let key = "probe_\(IN)_\(OUT)_\(mode)"
    let k: MLXFastKernel
    if let c = sparseKern2Cache[key] { k = c } else {
        let body: String
        switch mode {
        case 0: body = "float acc = 0.0f;"
        case 1: body = "threadgroup float red[32 * 256]; red[tix] = (float)tix; threadgroup_barrier(mem_flags::mem_threadgroup); float acc = red[(tix + 1) % 1024] * 0.0f;"
        default: body = """
            float acc = 0.0f;
            for (uint b = sg * BPS; b < (sg + 1) * BPS; b++) {
                float xl = x[b * 32 + lane];
                uint mask = (uint)((ulong)simd_ballot(xl != 0.0f));
                if (mask == 0) continue;
                acc += xl;
            }
        """
        }
        let src = """
            uint tix  = thread_position_in_threadgroup.x;
            uint lane = tix % 32, sg = tix / 32;
            uint tile = threadgroup_position_in_grid.x;
        """ + body + """
            if (sg == 0) for (uint i = 0; i < 8; i++) y[tile * 256 + lane * 8 + i] = acc;
        """
        k = MLXFast.metalKernel(name: "sparse_value2_\(key)", inputNames: ["x"], outputNames: ["y"], source: src,
                                header: "constant uint BPS = \(IN / 32 / 32);")
        sparseKern2Cache[key] = k
    }
    return k([x.reshaped([IN]).asType(.float32)], grid: (OUT / 256 * 1024, 1, 1), threadGroup: (1024, 1, 1),
             outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
}

/// Зонд 4: как зонд 2, но привязаны и буферы весов (не читаются, кроме одного слова на поток в мёртвой ветке).
func probeBoundArm(_ x: MLXArray, codes: MLXArray, smT: MLXArray, ddT: MLXArray, IN: Int, OUT: Int, touch: Bool) -> MLXArray {
    let key = "probeb_\(IN)_\(OUT)_\(touch)"
    let k: MLXFastKernel
    if let c = sparseKern2Cache[key] { k = c } else {
        let src = """
            uint tix  = thread_position_in_threadgroup.x;
            uint lane = tix % 32, sg = tix / 32;
            uint tile = threadgroup_position_in_grid.x;
            float acc = 0.0f;
            for (uint b = sg * BPS; b < (sg + 1) * BPS; b++) {
                float xl = x[b * 32 + lane];
                uint mask = (uint)((ulong)simd_ballot(xl != 0.0f));
                if (mask == 0) continue;
                acc += xl + (float)codes[b * 32 + lane] + (float)smT[b] + (float)ddT[b];
            }
            \(touch ? "if (tix == 0) acc += (float)codes[tile] + (float)smT[tile] + (float)ddT[tile];" : "")
            if (sg == 0) for (uint i = 0; i < 8; i++) y[tile * 256 + lane * 8 + i] = acc;
        """
        k = MLXFast.metalKernel(name: "sparse_value2_\(key)", inputNames: ["x", "codes", "smT", "ddT"], outputNames: ["y"],
                                source: src, header: "constant uint BPS = \(IN / 32 / 32);")
        sparseKern2Cache[key] = k
    }
    return k([x.reshaped([IN]).asType(.float32), codes, smT, ddT], grid: (OUT / 256 * 1024, 1, 1), threadGroup: (1024, 1, 1),
             outputShapes: [[1, OUT]], outputDTypes: [.float32])[0]
}
