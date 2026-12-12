//
//  FFNSparsityDump.swift
//  Доля нулей после ReLU в cmix на ПУТИ ДЕКОДА (12.12, задача 2 — разреженная
//  down-проекция). Замер, не проверка: по слоям средняя доля нулей на токен,
//  5-й перцентиль по токенам и доля каналов, нулевых у всех токенов (мёртвых).
//  Текст — docs/*.md (как probe_ffn_sparsity.py в rwkv-metal).
//
//      RWKV_FFN_MODEL=…/model.safetensors|….rwkvq [RWKV_FFN_TOKENS=512] \
//      [RWKV_FFN_OUT=…/ffn.json] swift test --filter FFNSparsityDump
//
import XCTest
import MLX
@testable import RWKVGen

final class FFNSparsityDump: XCTestCase {
    func testDump() throws {
        let env = ProcessInfo.processInfo.environment
        guard let mp = env["RWKV_FFN_MODEL"] else { throw XCTSkip("RWKV_FFN_MODEL не задан — замер вручную") }
        let n = Int(env["RWKV_FFN_TOKENS"] ?? "") ?? 512
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let tok = try XCTUnwrap(WorldTokenizer(vocabURL: root.appendingPathComponent(".testdata/rwkv_vocab_v20230424.txt")))
        let docs = try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("docs").path)
            .filter { $0.hasSuffix(".md") && !$0.hasPrefix("LOG") }.sorted()
        let text = try docs.map { try String(contentsOf: root.appendingPathComponent("docs/" + $0), encoding: .utf8) }
            .joined(separator: "\n\n")
        let ids = Array(tok.encode(text).prefix(n))

        let bb: X070Backbone
        if mp.hasSuffix(".rwkvq") {
            bb = try X070Backbone.load(fromRwkvq: mp)
        } else {
            let w = try loadArrays(url: URL(fileURLWithPath: mp))
            let L = w.keys.compactMap { $0.hasPrefix("blocks.") ? Int($0.split(separator: ".")[1]) : nil }.max()! + 1
            let cfg = X070Config(nLayer: L, nEmbd: w["ln_out.weight"]!.shape[0],
                                 headSize: w["blocks.0.tmix.k_k"]!.shape[1], vocab: w["head.weight"]!.shape[0])
            bb = X070Backbone(weights: w, cfg: cfg, computeDType: .bfloat16)
        }
        bb.useCompiledStep = false
        let L = bb.cfg.nLayer
        var frac = Array(repeating: [Float](), count: L)        // доля нулей по токенам
        var dead: [MLXArray?] = Array(repeating: nil, count: L) // нулевые у всех токенов
        var cur: [MLXArray?] = Array(repeating: nil, count: L)
        bb.cmixStepProbe = { layer, h in cur[layer] = h }
        var st = RWKVState(cfg: bb.cfg)
        for id in ids {
            let lg = bb.step(id, state: &st)
            let z = cur.map { ($0! .== 0).reshaped([-1]) }
            let f = stacked(z.map { $0.asType(.float32).mean() })
            for l in 0 ..< L { dead[l] = dead[l].map { logicalAnd($0, z[l]) } ?? z[l] }
            eval([lg, f] + dead.compactMap { $0 } + st.wkv)
            let fs = f.asArray(Float.self)
            for l in 0 ..< L { frac[l].append(fs[l]) }
        }
        var rows: [[String: Any]] = []
        var means: [Float] = [], p5s: [Float] = [], deads: [Float] = []
        for l in 0 ..< L {
            let s = frac[l].sorted()
            let mean = s.reduce(0, +) / Float(s.count)
            let p5 = s[Int(Float(s.count - 1) * 0.05)]
            let d = dead[l]!.asType(.float32).mean().item(Float.self)
            means.append(mean); p5s.append(p5); deads.append(d)
            print(String(format: "слой %2d: нулей %.3f (p5 %.3f), мёртвых каналов %.4f", l, mean, p5, d))
            rows.append(["layer": l, "zero": mean, "p5": p5, "dead": d])
        }
        let avg = means.reduce(0, +) / Float(L)
        print(String(format: "RESULT %@ токенов %d: нулей в среднем %.3f (мин %.3f, макс %.3f), p5 средний %.3f, мёртвых %.4f",
                     (mp as NSString).lastPathComponent, ids.count, avg, means.min()!, means.max()!,
                     p5s.reduce(0, +) / Float(L), deads.reduce(0, +) / Float(L)))
        if let out = env["RWKV_FFN_OUT"] {
            let data = try JSONSerialization.data(withJSONObject: ["model": mp, "tokens": ids.count, "layers": rows,
                                                                   "zero_mean": avg], options: [.prettyPrinted])
            try data.write(to: URL(fileURLWithPath: out))
        }
    }
}
