import XCTest
import MLX
@testable import RWKVGen

// ───────────────────────────────────────────────────────────────────────
//  Обмен состоянием RWKV-PEFT (.pth) с rwkv-metal 0.5.0
//  (model/official_state.py, 12.12) — 13.12.
//
//  Эталон — Scripts/dump_peft_metal.py: свёртка 64 токенов на World 0.1B (fp32)
//  в rwkv-metal, записанная его save_official_state в fp32 и bf16, и сам wkv.
//    1. Файлы rwkv-metal читаются importPEFT побитно (bf16 — округление и только оно).
//    2. Раскладка: своя свёртка тех же токенов совпадает с файлом как есть и
//       далеко от транспонированного (независимая сверка, не круг через один код).
//    3. Обратно: exportPEFT того же wkv пишется в .testdata/peft_swift_fp32.pth;
//       `dump_peft_metal.py --check-swift` читает его load_official_state и
//       сверяет побитно (13.12: побитно равен).
// ───────────────────────────────────────────────────────────────────────

final class PEFTStateMetalTests: XCTestCase {

    static func ref() throws -> [String: MLXArray] {
        let u = RwkvqFileTests.testdata.appendingPathComponent("peft_metal_ref.safetensors")
        try XCTSkipIf(!FileManager.default.fileExists(atPath: u.path),
                      "нет эталона peft_metal_ref.safetensors — см. Scripts/dump_peft_metal.py")
        return try loadArrays(url: u)
    }

    func testMetalFilesReadBitwise() throws {
        let r = try Self.ref()
        let want = r["wkv"]!
        for (name, expect) in [("peft_metal_fp32.pth", want),
                               ("peft_metal_bf16.pth", want.asType(.bfloat16).asType(.float32))] {
            let (st, ignored) = try StateFile.importPEFT(RwkvqFileTests.testdata.appendingPathComponent(name))
            XCTAssertEqual(st.wkv.shape, want.shape, name)
            XCTAssertEqual(RwkvqFileTests.mismatches(st.wkv, expect), 0, "\(name): не побитно")
            XCTAssertEqual(MLX.abs(st.tmixShift).max().item(Float.self), 0, name)
            XCTAssertTrue(ignored.isEmpty, "\(name): лишние ключи \(ignored)")
        }
    }

    func testOwnFoldMatchesMetalFileLayout() throws {
        let r = try Self.ref()
        let w = try loadArrays(url: RwkvqFileTests.testdata.appendingPathComponent("world_0.1b_x070.safetensors"))
        let cfg = X070Config(nLayer: 12, nEmbd: 768, headSize: 64, vocab: 65536)
        let bb = X070Backbone(weights: w, cfg: cfg, computeDType: .float32)
        bb.castWKVOutputToComputeDType = false
        bb.wkvDecay = .inKernel
        let (file, _) = try StateFile.importPEFT(RwkvqFileTests.testdata.appendingPathComponent("peft_metal_fp32.pth"),
                                                 base: bb)
        let ids = r["ids"]!.asArray(Int32.self).map(Int.init)
        let own = bb.foldPrompt(ids).wkv.asType(.float32)
        func rel(_ a: MLXArray) -> Float { (norm(a - own) / norm(own)).item(Float.self) }
        let asIs = rel(file.wkv), transposed = rel(file.wkv.swappedAxes(-1, -2))
        print(String(format: "PEFT rwkv-metal: своя свёртка против файла %.3e, против транспонированного %.3e",
                     asIs, transposed))
        XCTAssertLessThan(asIs, 1e-5, "раскладка или свёртка разошлась с rwkv-metal")   // 13.12: 3.6e-7
        XCTAssertGreaterThan(transposed, 100 * asIs, "транспонирование не различимо — проверка пустая")
    }

    func testSwiftFileForMetal() throws {
        let r = try Self.ref()
        let wkv = r["wkv"]!
        let L = wkv.dim(0), D = wkv.dim(2) * wkv.dim(3)
        let z = MLXArray.zeros([L, 1, 1, D])
        let url = RwkvqFileTests.testdata.appendingPathComponent("peft_swift_fp32.pth")
        try StateFile.exportPEFT(RWKVBatchState(wkv: wkv, tmixShift: z, cmixShift: z), to: url)
        let (back, _) = try StateFile.importPEFT(url)
        XCTAssertEqual(RwkvqFileTests.mismatches(back.wkv, wkv), 0, "круг через свой файл")
    }
}
