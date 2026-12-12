// Режим затухания для WDecayDump: RWKV_WDECAY_MODE = rounded | fp32 | inKernel
// (не задан — умолчание объекта).
@testable import RWKVGen

func applyMode(_ obj: AnyObject, _ mode: String?) {
    guard let mode else { return }
    let m: WKVDecay
    switch mode {
    case "rounded": m = .rounded
    case "fp32": m = .fp32
    case "inKernel": m = .inKernel
    default: preconditionFailure("RWKV_WDECAY_MODE: \(mode)")
    }
    if let bb = obj as? X070Backbone { bb.wkvDecay = m }
    else if let b = obj as? RWKVBlock { b.wkvDecay = m }
    else { preconditionFailure("applyMode: \(type(of: obj))") }
}
