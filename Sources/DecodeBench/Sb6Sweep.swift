import Foundation
import MLX
import MLXRandom
import RWKVQuant
import RWKVGen

// ───────────────────────────────────────────────────────────────────────
//  Перебор (NSG, RS) ядра sb6-GEMV по формам декода (12.12, задача 2).
//
//  Порядок сложения на строку от (NSG, RS) не зависит (блоки p = lane,
//  lane+32, … и simd_sum по 32 дорожкам), поэтому выход обязан совпасть
//  побитно — это проверяется здесь же. Данные случайные: время ядра от
//  значений не зависит. Замер — 24 запуска одной формы под одним eval
//  (как слои одного токена), медиана по раундам, конфигурации по кругу.
//
//      swift run -c release decode-bench --sb6-sweep 1
// ───────────────────────────────────────────────────────────────────────

func sb6Sweep(_ args: Args) {
    // (имя, OUT, IN, xbits) — формы 1.5B и 2.9B g1l (compression)
    let shapes: [(String, Int, Int, Int)] = [
        ("1.5B value", 2048, 8192, 0), ("1.5B key", 8192, 2048, 1), ("1.5B tmix", 2048, 2048, 1),
        ("2.9B value", 2560, 10240, 0), ("2.9B key", 10240, 2560, 1), ("2.9B tmix", 2560, 2560, 1),
    ]
    let configs: [(Int, Int)] = [(4, 4), (4, 2), (4, 1), (8, 1), (8, 2), (2, 1), (2, 2), (1, 1), (16, 1)]
    for (name, OUT, IN, xbits) in shapes {
        let NB = IN / 32, NSB = IN / 256, SU = 4 + xbits
        MLXRandom.seed(1)
        let qblk = MLXRandom.randInt(0 ..< 256, [OUT, NB * SU * 4]).asType(.uint8)
        let qsqm = MLXRandom.randInt(0 ..< 256, [OUT, NB, 2]).asType(.uint8)
        let ddm = (MLXRandom.uniform(low: 0.001, high: 0.01, [OUT, NSB, 2])).asType(.float16)
        let x = MLXRandom.normal([1, IN])
        eval(qblk, qsqm, ddm, x)
        let bytes = Double(OUT * NB * SU * 4 + OUT * NB * 2 + OUT * NSB * 4)
        let usable = configs.filter { OUT % ($0.0 * $0.1) == 0 }
        var ref: MLXArray? = nil
        var exact = true
        for c in usable {
            let y = rwkvqSb6GEMV(x, qblk: qblk, qsqm: qsqm, ddm: ddm, outFeatures: OUT, inFeatures: IN,
                                 xbits: xbits, config: (nsg: c.0, rs: c.1))
            eval(y)
            if let r = ref { if (r .!= y).any().item(Bool.self) { exact = false } } else { ref = y }
        }
        // Цепочка, как в декоде: вход каждого запуска зависит от выхода
        // предыдущего (иначе GPU исполняет их внахлёст и прячет недогруз).
        func run(_ c: (Int, Int)) -> Double {
            let t0 = Date()
            var y = MLXArray.zeros([1, OUT])
            for _ in 0 ..< 24 {
                let xi = x + y[0..., 0 ..< 1] * 0
                y = rwkvqSb6GEMV(xi, qblk: qblk, qsqm: qsqm, ddm: ddm, outFeatures: OUT,
                                 inFeatures: IN, xbits: xbits, config: (nsg: c.0, rs: c.1))
            }
            eval(y)
            return Date().timeIntervalSince(t0) * 1e3 / 24
        }
        for c in usable { for _ in 0 ..< 3 { _ = run(c) } }
        var t: [[Double]] = Array(repeating: [], count: usable.count)
        for r in 0 ..< max(args.rounds, 7) {
            for i in 0 ..< usable.count {
                let k = (i + r) % usable.count
                t[k].append(run(usable[k]))
            }
        }
        var line = String(format: "%@ %dx%d x%d: ", name, OUT, IN, xbits)
        for (i, c) in usable.enumerated() {
            let ms = median(t[i])
            line += String(format: " (%d,%d) %.3f мс %.0f ГБ/с |", c.0, c.1, ms, bytes / ms / 1e6)
        }
        print(line + (exact ? " выход побитно одинаков" : " ВЫХОД РАЗНЫЙ")); fflush(stdout)
    }
}

/// Сколько проекций шага идёт ядром sb6 / sym и сколько лежит в родном контейнере.
func sb6Count(_ path: String) throws {
    let bb = try X070Backbone.load(fromRwkvq: expand(path))
    bb.useCompiledStep = false
    var st = RWKVState(cfg: bb.cfg)
    _ = bb.step(1, state: &st)
    let s0 = bb.rwkvqSb6GEMVCalls, y0 = bb.rwkvqSymGEMVCalls
    let lg = bb.step(2, state: &st); eval(lg)
    print("за шаг: sb6-GEMV \(bb.rwkvqSb6GEMVCalls - s0), sym-GEMV \(bb.rwkvqSymGEMVCalls - y0); родной контейнер: \(bb.rwkvqNative.count) тензоров \(bb.rwkvqNative.keys.sorted().prefix(4))")
}
