import Foundation
import MLX
import RWKVGen
import RWKVQuant

// ───────────────────────────────────────────────────────────────────────
//  Прототип разреженного cmix value на настоящих весах (13.12, этап 2).
//
//  Скорость — одно плечо на процесс (правило замеров), плечи вперемежку:
//      decode-bench --sparse-value-decode <модель.rwkvq> --arm dense|sparse \
//          [--rounds 5] [--steps 64] [--warmup 8]
//      SPARSE_CFG=o8u2k32s|o8u2k32f — конфигурация ядра (умолчание библиотеки)
//  Качество — teacher forcing по docs/*.md, оба пути в одном процессе:
//      decode-bench --sparse-value-kl <модель.rwkvq> [--steps 512]
//  KL(плотный ‖ разреженный) по токенам, совпадение top-1, max |Δlogit|.
// ───────────────────────────────────────────────────────────────────────

private func parseSparseCfg(_ s: String) -> RwkvqSb6SparseConfig? {
    // o8u2k32s / o8u2k32f
    let r = s.range(of: #"^o(\d+)u(\d+)k(\d+)([sf])$"#, options: .regularExpression)
    guard r != nil else { return nil }
    let nums = s.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
    return RwkvqSb6SparseConfig(opl: nums[0], unr: nums[1], ks: nums[2], fused: s.hasSuffix("f"))
}

private func applySparseCfgEnv() -> String {
    guard let s = ProcessInfo.processInfo.environment["SPARSE_CFG"] else { return "default" }
    guard let c = parseSparseCfg(s) else { print("SPARSE_CFG: не разобрано \(s)"); exit(2) }
    rwkvqSb6SparseConfigOverride = { _, _ in c }
    return s
}

func sparseValueDecodeArm(_ path: String, _ args: Args) throws {
    let cfgName = applySparseCfgEnv()
    let bb = try X070Backbone.load(fromRwkvq: expand(path))
    let cfg = bb.cfg
    var layers = 0, bytes = 0
    switch args.batchArm {
    case "dense": break
    case "sparse":
        (layers, bytes) = bb.buildSparseValueLayouts()
        bb.sparseValueDecode = true
    default: print("--arm dense | sparse, получено \(args.batchArm)"); exit(2)
    }
    let (ids, _) = inputIds(args.steps, vocab: cfg.vocab, vocabPath: args.vocab)
    let (warm, _) = inputIds(args.warmup, vocab: cfg.vocab, vocabPath: args.vocab)
    _ = decode(bb, cfg: cfg, ids: warm)
    let calls0 = bb.sparseValueCalls
    var dec: [Double] = []
    var top: [Int] = []
    for _ in 0 ..< args.rounds {
        let (dt, out, _) = decode(bb, cfg: cfg, ids: ids)
        dec.append(dt * 1e3 / Double(args.steps)); top = out
    }
    let topHash = top.reduce(0) { ($0 &* 31) &+ $1 }
    print(String(format: "SPARSEV arm=%@ cfg=%@ L=%d D=%d decode_ms_tok=%.3f all=%@ top_hash=%d layers=%d copy_mb=%.1f traced_calls=%d footprint_gb=%.2f",
                 args.batchArm, cfgName, cfg.nLayer, cfg.nEmbd, median(dec),
                 dec.map { String(format: "%.2f", $0) }.joined(separator: "/"), topHash, layers,
                 Double(bytes) / 1e6, bb.sparseValueCalls - calls0, processFootprintGB()))
    fflush(stdout)
}

/// Токены docs/*.md (как FFNSparsityDump / probe_ffn_sparsity.py).
private func docsIds(_ n: Int, vocabPath: String) -> [Int] {
    let root = URL(fileURLWithPath: expand("~/Develop/SwiftRWKV"))
    guard let tok = WorldTokenizer(vocabURL: URL(fileURLWithPath: expand(vocabPath))),
          let docs = try? FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("docs").path)
    else { print("нет словаря или docs/"); exit(2) }
    let text = docs.filter { $0.hasSuffix(".md") && !$0.hasPrefix("LOG") }.sorted()
        .compactMap { try? String(contentsOf: root.appendingPathComponent("docs/" + $0), encoding: .utf8) }
        .joined(separator: "\n\n")
    return Array(tok.encode(text).prefix(n))
}

func sparseValueKL(_ path: String, _ args: Args) throws {
    let cfgName = applySparseCfgEnv()
    let bb = try X070Backbone.load(fromRwkvq: expand(path))
    let cfg = bb.cfg
    let ids = docsIds(args.steps, vocabPath: args.vocab)
    // плотный проход: лог-вероятности fp32 на каждом шаге
    var ref: [MLXArray] = []
    var st = RWKVState(cfg: cfg)
    for id in ids {
        let l = bb.step(id, state: &st).reshaped([-1]).asType(.float32)
        let lp = l - logSumExp(l, keepDims: true)
        eval(lp); st.eval()
        ref.append(lp)
    }
    // SPARSE_KL_BASELINE=1 — пол шума: вместо разреженного value второй проход
    // идёт плотным путём с деквантом и matmul (ядро GEMV sb6 выключено), то есть
    // другим законным порядком сложения той же арифметики.
    let baseline = ProcessInfo.processInfo.environment["SPARSE_KL_BASELINE"] == "1"
    var layers = 0, bytes = 0
    if baseline {
        bb.rwkvqSb6DecodeKernel = false
    } else {
        (layers, bytes) = bb.buildSparseValueLayouts()
        bb.sparseValueDecode = true
    }
    let calls0 = bb.sparseValueCalls
    st = RWKVState(cfg: cfg)
    var kl: [Double] = [], dmax: [Double] = []
    var agree = 0
    for (t, id) in ids.enumerated() {
        let l = bb.step(id, state: &st).reshaped([-1]).asType(.float32)
        let lq = l - logSumExp(l, keepDims: true)
        let p = exp(ref[t])
        let k = (p * (ref[t] - lq)).sum()
        let d = MLX.abs(ref[t] - lq).max()
        let same = argMax(ref[t]) .== argMax(lq)
        eval(k, d, same); st.eval()
        kl.append(Double(k.item(Float.self))); dmax.append(Double(d.item(Float.self)))
        if same.item(Bool.self) { agree += 1 }
    }
    let s = kl.sorted()
    let mean = kl.reduce(0, +) / Double(kl.count)
    print(String(format: "SPARSEKL%@ cfg=%@ L=%d tokens=%d layers=%d copy_mb=%.1f traced_calls=%d kl_mean=%.3e kl_p50=%.3e kl_p99=%.3e kl_max=%.3e top1=%d/%d dlogp_max=%.3e",
                 baseline ? "_BASELINE(dequant)" : "", cfgName, cfg.nLayer, ids.count, layers, Double(bytes) / 1e6, bb.sparseValueCalls - calls0,
                 mean, s[s.count / 2], s[min(s.count - 1, s.count * 99 / 100)], s.last ?? 0,
                 agree, ids.count, dmax.max() ?? 0))
    fflush(stdout)
}
