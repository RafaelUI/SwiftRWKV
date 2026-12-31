import Foundation
import MLX
import MLXNN
import MLXRandom
import RWKVGen
import RWKVKernel

// ───────────────────────────────────────────────────────────────────────
//  --train-text-ab МОДЕЛЬ.rwkvq: LoRA на настоящем тексте, обратное ядро WKV — по
//  --tta-v3 0|1 (31.12, проверка ядра v3 в реальном дообучении).
//
//  Адаптеры r16 (alpha 32) на верхней половине слоёв, LoRAConfig по умолчанию
//  (обратный проход по блокам), lr 1e-4, warmup 3. Окна T из --tta-train (порядок
//  детерминирован сидом — одинаковые батчи у плеч), отложенный лосс — 8 окон
//  по 512 из --tta-eval до и после. Строка JSON дописывается в --tta-out.
// ───────────────────────────────────────────────────────────────────────

struct TrainTextABOptions {
    var train = ""
    var eval = ""
    var out = "tta.jsonl"
    var v3 = true
    var seed: UInt64 = 0
    var steps = 40
    var T = 512
}

private struct LCG {
    var s: UInt64
    mutating func next(_ n: Int) -> Int {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return Int((s >> 33) % UInt64(n))
    }
}

func trainTextAB(_ path: String, vocab: String, _ o: TrainTextABOptions) throws {
    setvbuf(stdout, nil, _IOLBF, 0)
    wkv7BackwardV3 = o.v3
    guard let tok = WorldTokenizer(vocabURL: URL(fileURLWithPath: expand(vocab))) else {
        print("словарь не прочитан: \(vocab)"); exit(2)
    }
    let tr = tok.encode(try String(contentsOfFile: expand(o.train), encoding: .utf8)).map { Int32($0) }
    let ev = tok.encode(try String(contentsOfFile: expand(o.eval), encoding: .utf8)).map { Int32($0) }
    let t0 = Date()
    let bb = try X070Backbone.load(fromRwkvq: expand(path))
    let L = bb.cfg.nLayer
    MLXRandom.seed(o.seed)
    _ = LoRA.add(to: bb, spec: LoRASpec(rank: 16, alpha: 32, layers: L / 2 ..< L))
    let loadS = Date().timeIntervalSince(t0)

    func window(_ src: [Int32], _ off: Int, _ T: Int) -> LoRABatch {
        (x: MLXArray(Array(src[off ..< off + T])).reshaped([1, T]),
         y: MLXArray(Array(src[off + 1 ..< off + T + 1])).reshaped([1, T]))
    }
    var er = LCG(s: 99)
    let evalWins = (0 ..< 8).map { _ in window(ev, er.next(ev.count - 513), 512) }
    func heldout() -> Float {
        var s: Float = 0
        for w in evalWins {
            let lg = bb(w.x).asType(.float32)
            let ce = crossEntropy(logits: lg.reshaped([-1, lg.shape[2]]), targets: w.y.reshaped([-1]), reduction: .mean)
            s += ce.item(Float.self)
        }
        return s / Float(evalWins.count)
    }
    let ev0 = heldout()

    var rng = LCG(s: 1234 &+ o.seed)
    var cfg = LoRAConfig(lr: 1e-4, maxSteps: o.steps, warmupSteps: 3, cacheLimitGB: 1.5, logEvery: 1)
    cfg.sequentialBackward = true
    var losses: [Float] = [], stamps: [Date] = []
    let tStart = Date()
    LoRAFinetune.run(bb, nextBatch: { window(tr, rng.next(tr.count - o.T - 1), o.T) }, config: cfg) { _, l, _, _ in
        losses.append(l); stamps.append(Date())
    }
    let trainS = Date().timeIntervalSince(tStart)
    let per = zip(stamps.dropFirst(), stamps).map { $0.timeIntervalSince($1) * 1e3 }
    let ev1 = heldout()
    let nonfinite = losses.filter { !$0.isFinite }.count
    let rec: [String: Any] = [
        "arm": o.v3 ? "v3" : "v2", "seed": o.seed, "T": o.T, "steps": o.steps, "L": L,
        "load_s": loadS, "train_s": trainS, "step_ms": median(Array(per.dropFirst(2))),
        "heldout_before": ev0, "heldout_after": ev1, "losses": losses, "nonfinite": nonfinite,
        "peak_mlx_gb": Double(GPU.peakMemory) / 1e9,
    ]
    let data = try JSONSerialization.data(withJSONObject: rec)
    let line = String(data: data, encoding: .utf8)! + "\n"
    if let h = FileHandle(forWritingAtPath: expand(o.out)) {
        h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); h.closeFile()
    } else {
        try line.write(toFile: expand(o.out), atomically: true, encoding: .utf8)
    }
    print(String(format: "TTA %@ сид %d: шаг %.0f мс, отложенный %.4f -> %.4f, лосс %.4f -> %.4f, nan %d",
                 o.v3 ? "v3" : "v2", Int(o.seed), median(Array(per.dropFirst(2))), ev0, ev1,
                 losses.first ?? .nan, losses.suffix(5).reduce(0, +) / Float(min(5, losses.count)), nonfinite))
    fflush(stdout)
}
