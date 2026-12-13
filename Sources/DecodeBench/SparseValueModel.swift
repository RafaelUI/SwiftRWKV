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

/// Сколько весов лежит по каналам и их байты.
private func sparseLayers(_ bb: X070Backbone) -> (Int, Int) {
    let s = bb.channelStats
    return (s.tensors, s.bytes)
}

func sparseValueDecodeArm(_ path: String, _ args: Args) throws {
    let cfgName = applySparseCfgEnv()
    let sparse: Bool
    switch args.batchArm {
    case "dense": sparse = false
    case "sparse": sparse = true
    default: print("--arm dense | sparse, получено \(args.batchArm)"); exit(2)
    }
    let bb = try X070Backbone.load(fromRwkvq: expand(path), sparseValue: sparse)
    let cfg = bb.cfg
    let (layers, bytes) = sparseLayers(bb)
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

/// Префилл (длинный параллельный проход: value деквантом — из раскладки по
/// каналам либо из K3), плечо на процесс:
///     decode-bench --sparse-value-prefill <модель.rwkvq> --arm dense|sparse --steps 512 [--rounds 5]
func sparseValuePrefillArm(_ path: String, _ args: Args) throws {
    let sparse = args.batchArm == "sparse"
    guard sparse || args.batchArm == "dense" else { print("--arm dense | sparse"); exit(2) }
    let bb = try X070Backbone.load(fromRwkvq: expand(path), sparseValue: sparse)
    let (ids, _) = inputIds(args.steps, vocab: bb.cfg.vocab, vocabPath: args.vocab)
    func once() -> (Double, MLXArray) {
        var st = RWKVState(cfg: bb.cfg)
        let t = Date()
        let lg = bb.prefill(ids, state: &st)
        eval(lg); st.eval()
        return (Date().timeIntervalSince(t) * 1e3, lg)
    }
    _ = once()
    var ts: [Double] = []
    var last = MLXArray(0)
    for _ in 0 ..< args.rounds { let (t, l) = once(); ts.append(t); last = l }
    let h = last.asType(.float32).sum().item(Float.self)
    print(String(format: "PREFILLV arm=%@ L=%d T=%d prefill_ms=%.1f all=%@ logit_sum=%.6f channels=%d footprint_gb=%.2f",
                 args.batchArm, bb.cfg.nLayer, ids.count, median(ts),
                 ts.map { String(format: "%.0f", $0) }.joined(separator: "/"), h,
                 bb.channelStats.tensors, processFootprintGB()))
    fflush(stdout)
}

/// Перплексия рекуррентным шагом (teacher forcing) по чанкам текста — путь,
/// который меняет разреженный value. Плечи последовательно в одном процессе:
/// value в K3 (GEMV), потом по каналам (разреженное ядро); модель первого
/// плеча отпускается до загрузки второго.
///     decode-bench --sparse-value-ppl <модель.rwkvq> --text ~/Develop/test.txt [--steps 512]
/// Чанки разделены строкой «——— CHUNK ———»; категория — по первым символам
/// (кириллица ru/sr по буквам ј/љ/њ/ћ/ђ/џ, латиница en, код — import/""" , CJK zh).
/// Вывод: ppl по категориям в обоих плечах и средняя ΔNLL на токен (разреженное −
/// плотное) с 95 % интервалом парного бутстрэпа по чанкам.
func sparseValuePPL(_ path: String, _ args: Args) throws {
    guard let textPath = args.text,
          let raw = try? String(contentsOf: URL(fileURLWithPath: expand(textPath)), encoding: .utf8),
          let tok = WorldTokenizer(vocabURL: URL(fileURLWithPath: expand(args.vocab))) else {
        print("--text <файл> и словарь (--vocab) обязательны"); exit(2)
    }
    let chunks = raw.components(separatedBy: "——————————————— CHUNK ———————————————")
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    func category(_ s: String) -> String {
        let head = String(s.prefix(400))
        if head.hasPrefix("import ") || head.hasPrefix("\"\"\"") || head.contains("func ") { return "code" }
        if head.unicodeScalars.contains(where: { (0x4E00 ... 0x9FFF).contains($0.value) }) { return "zh" }
        if head.contains(where: { "јљњћђџЈЉЊЋЂЏ".contains($0) }) { return "sr" }
        if head.unicodeScalars.contains(where: { (0x0400 ... 0x04FF).contains($0.value) }) { return "ru" }
        return "en"
    }
    let ids = chunks.map { Array(tok.encode($0).prefix(args.steps + 1)) }
    let cats = chunks.map(category)
    // NLL на токен по чанкам, одно плечо
    func nll(sparse: Bool) throws -> [[Double]] {
        let bb = try X070Backbone.load(fromRwkvq: expand(path), sparseValue: sparse)
        var out: [[Double]] = []
        for c in ids {
            var st = RWKVState(cfg: bb.cfg)
            var row: [MLXArray] = []
            for t in 0 ..< c.count - 1 {
                let l = bb.step(c[t], state: &st).reshaped([-1]).asType(.float32)
                let v = logSumExp(l) - l[c[t + 1]]
                eval(v); st.eval()
                row.append(v)
            }
            out.append(stacked(row).asArray(Float.self).map(Double.init))
        }
        print("плечо \(sparse ? "sparse" : "dense"): по каналам \(bb.channelStats.tensors), вызовов разреженного ядра \(bb.sparseValueCalls)")
        return out
    }
    let dense = try nll(sparse: false)
    GPU.clearCache()
    let sparse = try nll(sparse: true)
    func ppl(_ rows: [[Double]], _ sel: [Int]) -> Double {
        let all = sel.flatMap { rows[$0] }
        return exp(all.reduce(0, +) / Double(all.count))
    }
    let groups = ["ru", "en", "sr", "code", "zh"]
    for g in groups + ["all"] {
        let sel = cats.indices.filter { g == "all" || cats[$0] == g }
        guard !sel.isEmpty else { continue }
        let n = sel.reduce(0) { $0 + dense[$1].count }
        // парный бутстрэп по чанкам: средняя ΔNLL на токен
        var diffs: [Double] = []
        var rng = SystemRandomNumberGenerator()
        func meanDiff(_ pick: [Int]) -> Double {
            var s = 0.0, k = 0
            for i in pick { for (a, b) in zip(sparse[i], dense[i]) { s += a - b; k += 1 } }
            return s / Double(k)
        }
        let point = meanDiff(sel)
        for _ in 0 ..< 2000 { diffs.append(meanDiff(sel.map { _ in sel[Int.random(in: 0 ..< sel.count, using: &rng)] })) }
        diffs.sort()
        print(String(format: "PPL %-4@ чанков %2d токенов %5d | dense %.4f | sparse %.4f | ΔNLL/ток %+.2e [%+.2e; %+.2e]",
                     g, sel.count, n, ppl(dense, sel), ppl(sparse, sel), point, diffs[50], diffs[1949]))
    }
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
    // плотный проход (value в K3, ядро GEMV): лог-вероятности fp32 на каждом шаге;
    // модель отпускается до загрузки второй (7B вдвоём не помещается)
    var ref: [MLXArray] = []
    let ids: [Int]
    let cfg: X070Config
    do {
        let dense = try X070Backbone.load(fromRwkvq: expand(path), sparseValue: false)
        cfg = dense.cfg
        ids = docsIds(args.steps, vocabPath: args.vocab)
        var st = RWKVState(cfg: cfg)
        for id in ids {
            let l = dense.step(id, state: &st).reshaped([-1]).asType(.float32)
            let lp = l - logSumExp(l, keepDims: true)
            eval(lp); st.eval()
            ref.append(lp)
        }
    }
    GPU.clearCache()
    // SPARSE_KL_BASELINE=1 — пол шума: вместо разреженного value второй проход
    // идёт плотным путём с деквантом и matmul (ядро GEMV sb6 выключено), то есть
    // другим законным порядком сложения той же арифметики.
    let baseline = ProcessInfo.processInfo.environment["SPARSE_KL_BASELINE"] == "1"
    let bb = try X070Backbone.load(fromRwkvq: expand(path), sparseValue: !baseline)
    if baseline { bb.rwkvqSb6DecodeKernel = false }
    let (layers, bytes) = sparseLayers(bb)
    let calls0 = bb.sparseValueCalls
    var st = RWKVState(cfg: cfg)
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
