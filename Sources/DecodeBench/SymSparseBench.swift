import Foundation
import MLX
import MLXRandom
import RWKVQuant

// ───────────────────────────────────────────────────────────────────────
//  Премисса разреженного value для sym-6 (REDUCTION, 13.12): синтетика на
//  формах value 1.5B / 2.9B / 7B — sym-GEMV против разреженного ядра
//  (RwkvqSymSparse.swift) цепочкой (вход зависит от прошлого выхода; связка
//  вычтена), плечи по кругу в одном процессе.
//      decode-bench --sym-sparse-bench 0.85 [--rounds 9]
// ───────────────────────────────────────────────────────────────────────

func symSparseBench(_ zeroFrac: Double, _ args: Args) {
    MLXRandom.seed(7)
    for (name, OUT, IN) in [("1.5B", 2048, 8192), ("2.9B", 2560, 10240), ("7B", 4096, 16384)] {
        let qblk = MLXRandom.randInt(0 ..< 256, [OUT, IN / 32 * 24]).asType(.uint8)
        let qs = MLXRandom.randInt(0 ..< 256, [OUT, IN / 16]).asType(.uint8)
        let d = (MLXRandom.uniform(low: 0.001, high: 0.01, [OUT, IN / 256])).asType(.float16)
        eval(qblk, qs, d)
        let L = rwkvqSymChannelLayout(qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN)
        let keep = MLXRandom.uniform(low: 0, high: 1, [1, IN]) .>= Float(zeroFrac)
        let x0 = MLX.where(keep, MLX.abs(MLXRandom.normal([1, IN])), MLXArray(Float(0)))
        eval(x0)
        let ref = rwkvqSymGEMV(x0, qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN, bits: 6)
        var arms: [(String, (MLXArray) -> MLXArray)] = [
            ("цепочка", { $0[0..., 0 ..< OUT] }),
            ("sym-GEMV (2,2)", { rwkvqSymGEMV($0, qblk: qblk, qs: qs, d: d, outFeatures: OUT, inFeatures: IN, bits: 6) }),
        ]
        for ks in [8, 16, 32] where (IN / 32) % ks == 0 {
            arms.append(("split KS=\(ks)", { rwkvqSymSparseGEMV($0, layout: L, config: RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: ks, fused: false)) }))
            arms.append(("fused KS=\(ks)", { rwkvqSymSparseGEMV($0, layout: L, config: RwkvqSb6SparseConfig(opl: 8, unr: 1, ks: ks, fused: true)) }))
        }
        var line = String(format: "%@ %dx%d, нулей %.2f:", name, OUT, IN, zeroFrac)
        for (n, f) in arms.dropFirst(2) {
            let y = f(x0); eval(y)
            let rel = (MLX.abs(y - ref).max() / MLX.abs(ref).max()).item(Float.self)
            if rel > 1e-5 { line += " [\(n): ОТН. ОШИБКА \(rel)]" }
        }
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
            print(String(format: "   %-18@ %7.1f мкс", a.0 as NSString, median(t[i]) - base))
        }
        fflush(stdout)
    }
}
