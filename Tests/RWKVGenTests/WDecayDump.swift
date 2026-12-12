//
//  WDecayDump.swift
//  Снимок всех путей, через которые идёт затухание w, на bf16 и fp16 — в
//  файл. Инструмент для правки затухания (12.12, перенос W_IN_KERNEL из
//  rwkv-metal 0.5.0): снимок до правки и после неё с прежним путём обязаны
//  совпасть РОВНО.
//
//      RWKV_WDECAY_DUMP=…/before.safetensors swift test --filter WDecayDump
//
//  Пути: проход тела и логиты; маска и продолжение состояния; обучаемое ядро
//  на части слоёв (с маской) и градиент LoRA по нему; префилл и шаги декода;
//  отдельный блок на развёрнутом шаге (T = 2) и на обучаемом ядре (T = 32) с
//  градиентом по входу. Только API, который есть по обе стороны правки.
//  Режим затухания — из RWKV_WDECAY_MODE (после правки; до неё не читается).
//
import XCTest
import MLX
@testable import RWKVGen

final class WDecayDump: XCTestCase {

    func testDump() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["RWKV_WDECAY_DUMP"] else {
            throw XCTSkip("RWKV_WDECAY_DUMP не задан — снимок снимается вручную")
        }
        var out: [String: MLXArray] = [:]
        for (tag, dt) in [("bf16", DType.bfloat16), ("fp16", DType.float16), ("fp32", DType.float32)] {
            dump(tag, dt, env["RWKV_WDECAY_MODE"], into: &out)
        }
        eval(Array(out.values))
        try save(arrays: out.mapValues { $0.asType(.float32) }, url: URL(fileURLWithPath: path))
        print("снимок записан: \(path), тензоров \(out.count)")
    }

    private func make(_ dt: DType, nLayer: Int, mode: String?) -> (X070Backbone, X070Config) {
        let cfg = TinyBackbone.config(nLayer: nLayer)
        let bb = X070Backbone(weights: TinyBackbone.weights(cfg), cfg: cfg, computeDType: dt)
        bb.castWKVOutputToComputeDType = false
        applyMode(bb, mode)
        return (bb, cfg)
    }

    private func dump(_ tag: String, _ dt: DType, _ mode: String?, into out: inout [String: MLXArray]) {
        func put(_ k: String, _ v: MLXArray) { out["\(tag)_\(k)"] = v }

        // 1. проход тела и логиты
        let (bb, cfg) = make(dt, nLayer: 3, mode: mode)
        let ids = TinyBackbone.ids(2, 24, vocab: cfg.vocab, seed: 5)
        put("body", bb.body(ids))
        put("logits", bb(ids))

        // 2. маска и продолжение
        let mask = buildMask(lengths: [24, 17], total: 24)
        let (hs, st) = bb.bodyWithState(ids, state: nil, mask: mask,
                                        endIdx: lastRealIndex(lengths: [24, 17]))
        put("masked_body", hs)
        put("masked_wkv", st.wkv)
        let (hs2, st2) = bb.bodyWithState(TinyBackbone.ids(2, 16, vocab: cfg.vocab, seed: 6), state: st)
        put("cont_body", hs2)
        put("cont_wkv", st2.wkv)

        // 3. обучаемое ядро на слоях 1, 2 — с маской, и градиент LoRA
        let (bl, cfgL) = make(dt, nLayer: 3, mode: mode)
        _ = LoRA.add(to: bl, spec: LoRASpec(rank: 8, alpha: 16))
        bl.trainLayers = [1, 2]
        let idsL = TinyBackbone.ids(2, 32, vocab: cfgL.vocab, seed: 8)
        let maskL = buildMask(lengths: [32, 21], total: 32)
        let endL = lastRealIndex(lengths: [32, 21])
        let (tb, tst) = bl.bodyWithState(idsL, state: nil, mask: maskL, endIdx: endL)
        put("train_masked_body", tb)
        put("train_masked_wkv", tst.wkv)
        let keys = LoRA.adapterState(bl).keys.sorted()
        let params = keys.map { LoRA.adapterState(bl)[$0]! }
        func loss(_ ps: [MLXArray]) -> [MLXArray] {
            for (i, k) in keys.enumerated() {
                if k.hasSuffix(".A") { bl.loraA[String(k.dropLast(2))] = ps[i] }
                else { bl.loraB[String(k.dropLast(2))] = ps[i] }
            }
            let (h, s) = bl.bodyWithState(idsL, state: nil, mask: maskL, endIdx: endL)
            return [h.asType(.float32).square().mean() + s.wkv.square().mean()]
        }
        let grads = grad(loss, argumentNumbers: Array(0 ..< params.count))(params)
        for (i, k) in keys.enumerated() { put("lora_grad_\(k)", grads[i]) }

        // 4. префилл и шаги декода (собранный шаг по умолчанию)
        let (bd, _) = make(dt, nLayer: 3, mode: mode)
        var rs = RWKVState(cfg: cfg)
        put("prefill_logits", bd.prefill(Array(0 ..< 20).map { ($0 * 7) % cfg.vocab }, state: &rs))
        for i in 0 ..< 6 { put("step_logits_\(i)", bd.step((i * 11) % cfg.vocab, state: &rs)) }
        put("step_wkv", stacked(rs.wkv))

        // 5. отдельный блок: развёрнутый шаг и обучаемое ядро, градиент по входу
        var bw: [String: MLXArray] = [:]
        for (k, v) in TinyBackbone.weights(cfg) where k.hasPrefix("blocks.0.") {
            bw[String(k.dropFirst("blocks.0.".count))] = v.asType(dt)
        }
        let block = RWKVBlock(weights: bw, cfg: cfg, index: 0)
        applyMode(block, mode)
        let x2 = TinyBackbone.weights(cfg)["emb.weight"]![0 ..< 4].reshaped([2, 2, cfg.nEmbd]).asType(dt)
        let (y2, _, h2) = block(x2, nil, hIn: nil)
        put("block_step_y", y2)
        put("block_step_h", h2)
        let x32 = bb.body(TinyBackbone.ids(2, 32, vocab: cfg.vocab, seed: 9))
        func blockLoss(_ xs: [MLXArray]) -> [MLXArray] {
            let (y, _, h) = block(xs[0], nil, hIn: nil)
            return [y.asType(.float32).square().mean() + h.square().mean()]
        }
        let (y32, _, h32) = block(x32, nil, hIn: nil)
        put("block_train_y", y32)
        put("block_train_h", h32)
        put("block_train_dx", grad(blockLoss, argumentNumbers: [0])([x32])[0])
    }
}
