import Foundation
import MLX
import MLXFast
import MLXRandom
import RWKVQuant
import Cmlx

// ───────────────────────────────────────────────────────────────────────
//  Премисса разреженной down-проекции cmix (12.12, задача 2): синтетика, ДО
//  встраивания. value sb6 4 бита (xbits = 0), раскладка ПО КАНАЛАМ — те же
//  коды и масштабы, другой порядок байтов:
//    codesT [IN, OUT/8] uint32 — канал j: 8 выходов на слово, ниббл i = выход 8w+i
//    smT    [NB, OUT]  (qs, qm)   ddT [NSB, OUT] (d, dm) half
//  Ядро: simdgroup — 256 выходов (8 на дорожку) × часть каналов (split-K);
//  блок из 32 каналов: simd_ballot(x ≠ 0) — пустой пропускается целиком,
//  коды читаются только у ненулевых; частичные суммы [KS, OUT] → sum.
//  Сравнение с плотным ядром sb6 ЦЕПОЧКОЙ (вход зависит от прошлого выхода;
//  цена связки снята отдельным плечом). Сверка с плотным — допуском.
//
//      swift run -c release decode-bench --sparse-value-bench 0.85
// ───────────────────────────────────────────────────────────────────────

nonisolated(unsafe) private var sparseKernCache: [String: MLXFastKernel] = [:]

private func sparseValueKernel(IN: Int, OUT: Int, ks: Int, nsg: Int) -> MLXFastKernel {
    let key = "\(IN)_\(OUT)_\(ks)_\(nsg)"
    if let k = sparseKernCache[key] { return k }
    let header = """
    constant uint IN_C = \(IN);
    constant uint OUT_C = \(OUT);
    constant uint W8 = \(OUT / 8);
    constant uint NB = \(IN / 32);
    constant uint BPS = \(IN / 32 / ks);
    constant uint NSG = \(nsg);
    """
    let source = """
        uint tix  = thread_position_in_threadgroup.x;
        uint lane = tix % 32, sg = tix / 32;
        uint tile = threadgroup_position_in_grid.x;
        uint ksi  = threadgroup_position_in_grid.y * NSG + sg;
        uint o0   = tile * 256 + lane * 8;
        device const uint*   cw  = (device const uint*)codes;
        device const uchar2* sm2 = (device const uchar2*)smT;
        device const half2*  dd2 = (device const half2*)ddT;
        float acc[8];
        for (uint i = 0; i < 8; i++) acc[i] = 0.0f;
        for (uint b = ksi * BPS; b < (ksi + 1) * BPS; b++) {
            float xl = x[b * 32 + lane];
            uint mask = (uint)((ulong)simd_ballot(xl != 0.0f));
            if (mask == 0) continue;
            float xbs = simd_sum(xl);
            float part[8];
            for (uint i = 0; i < 8; i++) part[i] = 0.0f;
            while (mask != 0) {
                uint bit = ctz(mask); mask &= mask - 1;
                float xj = simd_shuffle(xl, (ushort)bit);
                uint w = cw[(b * 32 + bit) * W8 + tile * 32 + lane];
                for (uint i = 0; i < 8; i++) part[i] += (float)((w >> (4 * i)) & 0xFu) * xj;
            }
            uint sb = b / 8;
            for (uint i = 0; i < 8; i++) {
                uchar2 sm = sm2[b * OUT_C + o0 + i];
                half2  dd = dd2[sb * OUT_C + o0 + i];
                half s  = (half)((float)sm.x * (float)dd.x);
                half mn = (half)((float)as_type<char>(sm.y) * (float)dd.y);
                acc[i] += (float)s * part[i] + (float)mn * xbs;
            }
        }
        for (uint i = 0; i < 8; i++) partial[ksi * OUT_C + o0 + i] = acc[i];
    """
    let k = MLXFast.metalKernel(name: "sparse_value_sb6_\(key)", inputNames: ["x", "codes", "smT", "ddT"],
                                outputNames: ["partial"], source: source, header: header)
    sparseKernCache[key] = k
    return k
}

func sparseValue(_ x: MLXArray, codes: MLXArray, smT: MLXArray, ddT: MLXArray,
                 IN: Int, OUT: Int, ks: Int, nsg: Int) -> MLXArray {
    let k = sparseValueKernel(IN: IN, OUT: OUT, ks: ks, nsg: nsg)
    let p = k([x.reshaped([IN]).asType(.float32), codes, smT, ddT],
              grid: (OUT / 256 * nsg * 32, ks / nsg, 1), threadGroup: (nsg * 32, 1, 1),
              outputShapes: [[ks, OUT]], outputDTypes: [.float32])[0]
    return p.sum(axis: 0, keepDims: true)
}

func sparseValueBench(_ zeroFrac: Double, _ args: Args) {
    if let w = ProcessInfo.processInfo.environment["SV_WIRED_GB"], let gb = Double(w) {
        var prev: Int = 0
        let rc = mlx_set_wired_limit(&prev, Int(gb * 1e9))
        print("wired limit \(gb) ГБ: rc \(rc), было \(prev)")
    }
    for (name, OUT, IN) in [("1.5B value", 2048, 8192), ("2.9B value", 2560, 10240)] {
        let NB = IN / 32, NSB = IN / 256
        MLXRandom.seed(3)
        let q = MLXRandom.randInt(0 ..< 16, [OUT, IN]).asType(.uint8)            // коды 4 бита
        let sm = MLXRandom.randInt(0 ..< 64, [OUT, NB, 2]).asType(.uint8)       // qs, qm (6 бит)
        let dd = MLXRandom.uniform(low: 0.001, high: 0.01, [OUT, NSB, 2]).asType(.float16)
        // плотная K3-раскладка: байт k блока = q[k] | q[16+k] << 4
        let q4 = q.reshaped([OUT, NB, 2, 16]).asType(.uint32)
        let qblk = (q4[0..., 0..., 0, 0...] + q4[0..., 0..., 1, 0...] * 16).asType(.uint8).reshaped([OUT, NB * 16])
        // по каналам: слово w канала j — выходы 8w..8w+7, ниббл i = выход 8w+i
        let shifts = MLXArray((0 ..< 8).map { UInt32(1) << UInt32(4 * $0) }).reshaped([1, 1, 8])
        let codes = (q.transposed().asType(.uint32).reshaped([IN, OUT / 8, 8]) * shifts).sum(axis: 2).asType(.uint32)
        let smT = sm.transposed(1, 0, 2), ddT = dd.transposed(1, 0, 2)
        // СТРОГО построчные копии: smT * 1 сохраняет транспонированные шаги (не row-contiguous), и
        // metalKernel (ensure_row_contiguous) копировал бы их на КАЖДОМ вызове — ~30–50 мкс (13.12)
        let smTc = MLXArray(smT.asArray(UInt8.self), [NB, OUT, 2])
        let ddTc = MLXArray(ddT.asArray(Float16.self), [NSB, OUT, 2])
        let smT1 = smT * 1; eval(smT1, smTc, codes)
        print("шаги smT*1: \(smT1.strides), smTc: \(smTc.strides), codes: \(codes.strides)")
        let keep = MLXRandom.uniform(low: 0, high: 1, [1, IN]) .>= Float(zeroFrac)
        let xr = MLXRandom.normal([1, IN]).asType(.float32)
        let x0 = MLX.where(keep, MLX.abs(xr), MLXArray(Float(0)))               // ≥ 0, как h²
        eval(qblk, codes, sm, dd, smTc, ddTc, x0)
        let bytesDense = Double(OUT * NB * 16 + OUT * NB * 2 + OUT * NSB * 4)

        let ref = rwkvqSb6GEMV(x0, qblk: qblk, qsqm: sm, ddm: dd, outFeatures: OUT, inFeatures: IN,
                               xbits: 0, config: (nsg: 4, rs: 4))
        eval(ref)
        var arms: [(String, (MLXArray) -> MLXArray)] = [
            ("цепочка", { $0[0..., 0 ..< OUT] }),
            ("плотное (2,2)", { rwkvqSb6GEMV($0, qblk: qblk, qsqm: sm, ddm: dd, outFeatures: OUT, inFeatures: IN, xbits: 0, config: (nsg: 2, rs: 2)) }),
            ("пустое ядро", { emptyKernelArm($0, OUT: OUT) }),
            ("зонд 0 сетка", { probeArm($0, IN: IN, OUT: OUT, mode: 0) }),
            ("зонд 1 +tg", { probeArm($0, IN: IN, OUT: OUT, mode: 1) }),
            ("зонд 2 +x ballot", { probeArm($0, IN: IN, OUT: OUT, mode: 2) }),
            ("зонд 4 +буферы", { probeBoundArm($0, codes: codes, smT: smTc, ddT: ddTc, IN: IN, OUT: OUT, touch: false) }),
            ("зонд 5 +буферы, касание", { probeBoundArm($0, codes: codes, smT: smTc, ddT: ddTc, IN: IN, OUT: OUT, touch: true) }),
            ("v1 KS=32 NSG=1", { sparseValue($0, codes: codes, smT: smTc, ddT: ddTc, IN: IN, OUT: OUT, ks: 32, nsg: 1) }),
        ]
        let only = ProcessInfo.processInfo.environment["SV_ARMS"]   // подстрока имени плеча (через |)
        func want(_ n: String) -> Bool { only.map { $0.split(separator: "|").contains { n.contains($0) } } ?? true }
        for opl in [8, 4] {
            for ks in [32, 64] where NB % ks == 0 {
                for unr in [1, 2, 4] {
                    let n = "split O\(opl) KS=\(ks) U\(unr)"
                    if want(n) { arms.append((n, { sparseValueSplit($0, codes: codes, smT: smTc, ddT: ddTc, IN: IN, OUT: OUT, opl: opl, unr: unr, ks: ks, nsg: 1) })) }
                }
            }
        }
        for opl in [8, 4, 2] {
            for ksf in [8, 16, 32] where NB % ksf == 0 && ksf * 32 * opl * 4 <= 32768 {
                for unr in [1, 2, 4] {
                    let n = "fused O\(opl) KSF=\(ksf) U\(unr)"
                    if want(n) { arms.append((n, { sparseValueFused($0, codes: codes, smT: smTc, ddT: ddTc, IN: IN, OUT: OUT, opl: opl, unr: unr, ksf: ksf) })) }
                }
            }
        }
        // сверка
        var line = String(format: "%@ %dx%d, нулей %.2f:", name, OUT, IN, zeroFrac)
        for (n, f) in arms.dropFirst(8) {
            let y = f(x0); eval(y)
            let rel = (MLX.abs(y - ref).max() / MLX.abs(ref).max()).item(Float.self)
            if rel > 1e-5 { line += " [\(n): ОТН. ОШИБКА \(rel)]" }
        }
        // цепочкой: вход = x0 · (1 + 0·прошлый[0])
        func run(_ f: (MLXArray) -> MLXArray) -> Double {
            let t0 = Date()
            var y = MLXArray.zeros([1, OUT])
            for _ in 0 ..< 24 { y = f(x0 * (1 + y[0..., 0 ..< 1] * 0)) }
            eval(y)
            return Date().timeIntervalSince(t0) * 1e6 / 24
        }
        for (_, f) in arms { for _ in 0 ..< 3 { _ = run(f) } }
        var t: [[Double]] = Array(repeating: [], count: arms.count)
        for r in 0 ..< max(args.rounds, 9) {
            for i in 0 ..< arms.count { let k = (i + r) % arms.count; t[k].append(run(arms[k].1)) }
        }
        let base = median(t[0])
        print(line + String(format: " связка %.1f мкс", base))
        for (i, a) in arms.enumerated().dropFirst() {
            let us = median(t[i]) - base
            print(String(format: "   %-26@ %7.1f мкс (без связки)  %5.0f ГБ/с плотных байт   %.2f мс на 24 слоя",
                         a.0 as NSString, us, bytesDense / us / 1e3, us * 24 / 1000))
        }
        fflush(stdout)
    }
}
