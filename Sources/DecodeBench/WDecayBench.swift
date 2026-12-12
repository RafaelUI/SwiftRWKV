import Foundation
import MLX
import RWKVGen

// ───────────────────────────────────────────────────────────────────────
//  Одно плечо замера затухания w (12.12, перенос W_IN_KERNEL): режим
//  `WKVDecay`, префилл T=512, декод и (по --wdecay-train) шаг градиента
//  LoRA по всем слоям, T=512, без блочного чекпоинта — там сырое w в ядре
//  экономит промежуточные тензоры σ и exp.
//
//  Плечи — ОТДЕЛЬНЫМИ процессами вперемежку, с паузой (правило замеров):
//      swift run -c release decode-bench --wdecay-bench <модель> --arm rounded|fp32|inKernel \
//          [--wdecay-train] [--rounds 5] [--steps 64]
//  Модель — .safetensors (плотная, bf16) или .rwkvq.
// ───────────────────────────────────────────────────────────────────────

func wdecayBench(_ path: String, _ args: Args) throws {
    let p = expand(path)
    let bb: X070Backbone
    if p.hasSuffix(".rwkvq") {
        bb = try X070Backbone.load(fromRwkvq: p)
    } else {
        let weights = try loadArrays(url: URL(fileURLWithPath: p))
        let nLayer = weights.keys.compactMap { k -> Int? in
            k.hasPrefix("blocks.") ? Int(k.split(separator: ".")[1]) : nil
        }.max().map { $0 + 1 } ?? 0
        let cfg = X070Config(nLayer: nLayer, nEmbd: weights["ln_out.weight"]!.shape[0],
                             headSize: weights["blocks.0.tmix.k_k"]!.shape[1],
                             vocab: weights["head.weight"]!.shape[0])
        bb = X070Backbone(weights: weights, cfg: cfg, computeDType: .bfloat16)
    }
    switch args.batchArm {
    case "rounded": bb.wkvDecay = .rounded
    case "fp32": bb.wkvDecay = .fp32
    case "inKernel": bb.wkvDecay = .inKernel
    default: print("--arm rounded | fp32 | inKernel, получено \(args.batchArm)"); exit(2)
    }
    let cfg = bb.cfg
    func ms(_ t0: Date) -> Double { Date().timeIntervalSince(t0) * 1e3 }

    // префилл T=512
    let (pids, _) = inputIds(513, vocab: cfg.vocab, vocabPath: args.vocab)
    let pre512 = Array(pids.prefix(512))
    func prefill() -> Double {
        var st = RWKVState(cfg: cfg)
        let t0 = Date()
        let l = bb.prefill(pre512, state: &st)
        eval(l); st.eval()
        return ms(t0)
    }
    _ = prefill()
    var pre: [Double] = []
    for _ in 0 ..< args.rounds { pre.append(prefill()) }

    // декод
    let (ids, _) = inputIds(args.steps, vocab: cfg.vocab, vocabPath: args.vocab)
    let (warm, _) = inputIds(args.warmup, vocab: cfg.vocab, vocabPath: args.vocab)
    _ = decode(bb, cfg: cfg, ids: warm)
    var dec: [Double] = []
    var top: [Int] = []
    for _ in 0 ..< args.rounds {
        let (dt, out, _) = decode(bb, cfg: cfg, ids: ids)
        dec.append(dt * 1e3 / Double(args.steps)); top = out
    }
    let topHash = top.reduce(0) { ($0 &* 31) &+ $1 }
    var line = String(format: "WDECAY arm=%@ L=%d D=%d prefill512_ms=%.1f decode_ms_tok=%.3f tok_s=%.1f top_hash=%d",
                      args.batchArm, cfg.nLayer, cfg.nEmbd, median(pre), median(dec), 1000 / median(dec), topHash)

    if args.wdecayTrain {
        LoRA.add(to: bb, spec: LoRASpec(rank: 16, alpha: 32))
        bb.trainLayers = Set(0 ..< cfg.nLayer)
        let keys = bb.loraTargets
        let all = MLXArray(pids.map { Int32($0) }, [1, 513])
        let x = all[0..., 0 ..< 512], y = all[0..., 1 ..< 513]
        func step() -> (Double, Double, Float) {
            let params = keys.map { bb.loraAdapter($0).0 } + keys.map { bb.loraAdapter($0).1 }
            GPU.clearCache()
            GPU.resetPeakMemory()
            let t0 = Date()
            let vg = valueAndGrad({ (ps: [MLXArray]) -> [MLXArray] in
                for (i, k) in keys.enumerated() { bb.setLoraAdapter(k, ps[i], ps[keys.count + i]) }
                let l = bb(x).asType(.float32)
                let lp = l - logSumExp(l, axis: -1, keepDims: true)
                return [-takeAlong(lp, y.expandedDimensions(axis: -1), axis: -1).mean()]
            }, argumentNumbers: Array(0 ..< params.count))
            let (loss, g) = vg(params)
            eval(loss, g)
            let dt = ms(t0)
            for (i, k) in keys.enumerated() { bb.setLoraAdapter(k, params[i], params[keys.count + i]) }
            return (dt, Double(GPU.peakMemory) / 1e9, loss[0].item(Float.self))
        }
        _ = step()
        var tt: [Double] = [], pk: [Double] = []
        var loss: Float = 0
        for _ in 0 ..< args.rounds { let (t, m, l) = step(); tt.append(t); pk.append(m); loss = l }
        line += String(format: " train512_ms=%.1f train_peak_gb=%.3f loss=%.6f", median(tt), pk.max() ?? 0, loss)
    }
    line += String(format: " footprint_gb=%.2f", processFootprintGB())
    print(line); fflush(stdout)
}
