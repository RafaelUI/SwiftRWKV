import Foundation
import MLX

// ───────────────────────────────────────────────────────────────────────
//  Сайдкар .rwkvq_mlx: torch-free представление квантованной базы.
//
//  Порт rwkv_metal/lora/rwkvq_linear.py (часть загрузки).
//
//  Почему сайдкар, а не чтение .rwkvq напрямую: разбор .rwkvq требует torch
//  (rwkv_quant/formats/reader.py), а здесь его нет и быть не должно.
//  Конвертация одноразовая, на стороне rwkv-quant:
//
//      python -m rwkv_quant.formats.export_mlx model.rwkvq out/model.rwkvq_mlx
//
//  и даёт пару файлов: <path>.safetensors с буферами всех раскладок
//  (sb6/asym/rtn/dense) и <path>.json с манифестом.
//
//  С 04.08 экспорт ПОЛНЫЙ: манифест содержит КАЖДЫЙ тензор чекпоинта, не
//  только sb6-проекции. `dequantize(_:)` разворачивает любую раскладку —
//  этот файл САМОДОСТАТОЧЕН, второй (dense .pth/.safetensors) не нужен.
//  См. `RwkvqSidecar.buildDenseWeights` в RWKVGen — сборка x070-словаря
//  целиком из одного сайдкара (порт rwkv_metal/model/convert.py).
// ───────────────────────────────────────────────────────────────────────

public enum RwkvqError: Error, CustomStringConvertible {
    case missingFile(String)
    case malformedManifest(String)
    case missingBuffer(tensor: String, buffer: String)
    case shapeMismatch(tensor: String, expected: [Int], got: [Int])
    case unsupportedKind(tensor: String, kind: String)
    /// Сайдкар неполного экспорта: одни сжатые проекции, без плотных
    /// параметров (так писал `export_mlx` до августа 2026). Подключить к уже
    /// загруженной плотной модели его можно, собрать из него модель — нет.
    case partialExport(tensors: Int)

    public var description: String {
        switch self {
        case .missingFile(let p):
            return "нет файла сайдкара: \(p)"
        case .malformedManifest(let why):
            return "манифест сайдкара повреждён: \(why)"
        case .missingBuffer(let t, let b):
            return "в сайдкаре нет буфера \(b) для тензора \(t)"
        case .shapeMismatch(let t, let e, let g):
            return "\(t): ожидалась форма \(e), в сайдкаре \(g)"
        case .unsupportedKind(let t, let k):
            return "\(t): \(k)"
        case .partialExport(let n):
            return "сайдкар — неполный экспорт: в нём \(n) тензоров, и все — сжатые проекции, без норм и "
                + "прочих плотных параметров (так писал export_mlx до августа 2026). Собрать из него модель "
                + "нельзя: переэкспортируйте полным export_mlx либо откройте .rwkvq напрямую — "
                + "X070Backbone.load(fromRwkvq:). К уже загруженной плотной модели его можно подключить "
                + "attachRwkvq."
        }
    }
}

/// Раскладка тензора. Манифест полного экспорта содержит все пять, и
/// `dequantize(_:)` разворачивает любую из них.
public enum RwkvqKind: String, Sendable {
    case sb6        // блок 32 с min, суперблок 8: COMPRESSION и прежний REDUCTION
    case sym        // Q6_K: блок 16 БЕЗ min, int8-масштаб блока, fp16 d на суперблок
                    // 256; 6 и 8 бит. Нынешний REDUCTION целиком на ней
    case asym       // low-rank LoRA, fp32 scale/min на блок
    case rtn        // per-row, коды int8 либо нибблы
    case dense      // bf16 как есть: нормы, token-shift миксы, bias-термы
}

/// Метаданные одного тензора манифеста.
///
/// Поля `xbits`/`groupSize`/`superBlock` осмысленны только у `sb6`; у
/// остальных раскладок они нулевые, и трогать их незачем. Форма тоже
/// не обязана быть двумерной: в полном экспорте есть одномерные нормы
/// и `(1,1,C)` token-shift миксы.
public struct RwkvqTensorInfo: Sendable {
    public let kind: RwkvqKind
    public let shape: [Int]
    public let bits: Int
    public let xbits: Int
    public let groupSize: Int      // gw_gs (sb6: блок; asym: блок LoRA)
    public let superBlock: Int     // gw_sb, только sb6
    public let packed: Bool        // только rtn: коды нибблами (bits<=4)
    public let outlierCount: Int   // только rtn: сколько SpQR-выбросов
    /// Надо ли транспонировать тензор после деквантизации, чтобы получить
    /// вес в Linear-конвенции [out, in]. ДАННЫЕ ФАЙЛА, А НЕ ТАБЛИЦА ИМЁН:
    /// сырой world-чекпоинт хранит w/a/v/g{1,2} как [in, out], но .rwkvq с
    /// 28.08 квантует их вдоль оси редукции и хранит уже [out, in] — второй
    /// поворот там ломает форму. Манифест v2 пишет это поле явно; для
    /// прежних оно выводится по таблице имён (`RwkvqNaming.isRawLoRAWorld`).
    public let transposed: Bool

    public var isSb6: Bool { kind == .sb6 }
    /// Раскладки, которые остаются в памяти сжатыми и считаются проекцией.
    public var isQuantizedBase: Bool { kind == .sb6 || kind == .sym }
    /// Только для двумерных. У одномерных записей полного экспорта
    /// обращение к ним — ошибка вызывающего, а не данных.
    public var outFeatures: Int { shape[0] }
    public var inFeatures: Int { shape[1] }
}

/// Загруженный сайдкар: буферы плюс манифест.
public final class RwkvqSidecar {

    public let arrays: [String: MLXArray]
    public let tensors: [String: RwkvqTensorInfo]
    public let naming: String
    public let nLayer: Int
    public let nEmbd: Int
    public let headSize: Int
    public let vocabSize: Int

    /// Группы sym-тензоров, строки которых сведены в один буфер ради декода
    /// одним запуском ядра (см. `fusingSym` в RwkvqSymGEMV.swift).
    public let symFused: [String: RwkvqSymFusedGroup]

    /// Старшая версия формата, которую читает этот код (и .rwkvq, и сайдкар).
    public static let maxFormatVersion = 2

    /// Уже разобранная база — общий конец обоих входов (сайдкар и .rwkvq
    /// напрямую, см. RwkvqFile.swift).
    init(arrays: [String: MLXArray], tensors: [String: RwkvqTensorInfo],
         naming: String, nLayer: Int, nEmbd: Int, headSize: Int, vocabSize: Int,
         symFused: [String: RwkvqSymFusedGroup] = [:]) {
        self.symFused = symFused
        self.arrays = arrays
        self.tensors = tensors
        self.naming = naming
        self.nLayer = nLayer
        self.nEmbd = nEmbd
        self.headSize = headSize
        self.vocabSize = vocabSize
    }

    /// - path: путь БЕЗ суффикса — рядом должны лежать `<path>.safetensors`
    ///   и `<path>.json` (так их кладёт export_mlx).
    public init(path: String) throws {
        let base = (path as NSString).expandingTildeInPath
        let st = base + ".safetensors"
        let js = base + ".json"
        let fm = FileManager.default
        guard fm.fileExists(atPath: st) else { throw RwkvqError.missingFile(st) }
        guard fm.fileExists(atPath: js) else { throw RwkvqError.missingFile(js) }

        self.arrays = try loadArrays(url: URL(fileURLWithPath: st))

        let raw = try JSONSerialization.jsonObject(
            with: try Data(contentsOf: URL(fileURLWithPath: js)))
        guard let root = raw as? [String: Any],
              let tensorDict = root["tensors"] as? [String: Any] else {
            throw RwkvqError.malformedManifest("нет секции \"tensors\"")
        }
        self.symFused = [:]
        let namingValue = root["naming"] as? String ?? "world"
        self.naming = namingValue
        self.nLayer = root["n_layer"] as? Int ?? 0
        self.nEmbd = root["n_embd"] as? Int ?? 0
        self.headSize = root["head_size"] as? Int ?? 64
        self.vocabSize = root["vocab_size"] as? Int ?? 0

        // Разбор ПО РАСКЛАДКАМ. Прежняя версия требовала от КАЖДОЙ записи
        // двумерную форму и поля xbits/gw_gs/gw_sb — то есть предполагала,
        // что в манифесте бывает только sb6. Это было верно для первых
        // сайдкаров и перестало быть верным, как только экспорт стал
        // полным: одномерные нормы и (1,1,C) token-shift миксы роняли
        // загрузку целиком, ещё до всякого обращения к весам.
        var infos: [String: RwkvqTensorInfo] = [:]
        for (key, value) in tensorDict {
            guard let d = value as? [String: Any],
                  let shape = d["shape"] as? [Int] else {
                throw RwkvqError.malformedManifest("нет формы у \(key)")
            }
            // манифесты первых сайдкаров поля kind не имели вовсе и
            // содержали только sb6 — отсюда умолчание
            let raw = d["kind"] as? String ?? "sb6"
            guard let kind = RwkvqKind(rawValue: raw) else {
                throw RwkvqError.malformedManifest(
                    "неизвестная раскладка \(raw) у \(key)")
            }
            let transposed = (d["transposed"] as? Bool)
                ?? (namingValue == "world" && RwkvqNaming.isRawLoRAWorld(key))
            if kind == .sb6 {
                guard shape.count == 2,
                      let bits = d["bits"] as? Int,
                      let xbits = d["xbits"] as? Int,
                      let gs = d["gw_gs"] as? Int,
                      let sb = d["gw_sb"] as? Int else {
                    throw RwkvqError.malformedManifest(
                        "неполная sb6-запись для \(key)")
                }
                infos[key] = RwkvqTensorInfo(kind: kind, shape: shape, bits: bits,
                                             xbits: xbits, groupSize: gs,
                                             superBlock: sb, packed: false,
                                             outlierCount: 0, transposed: transposed)
            } else {
                infos[key] = RwkvqTensorInfo(
                    kind: kind, shape: shape,
                    bits: d["bits"] as? Int ?? 16, xbits: 0,
                    groupSize: d["gw_gs"] as? Int ?? 0,
                    superBlock: d["gw_sb"] as? Int ?? 0,
                    packed: d["packed"] as? Bool ?? false,
                    outlierCount: d["outliers"] as? Int ?? 0,
                    transposed: transposed)
            }
        }
        self.tensors = infos
    }

    public var keys: [String] { tensors.keys.sorted() }

    /// Та же база, но только с перечисленными тензорами. Нужна, чтобы после
    /// сборки модели не держать в памяти буферы, которые уже никто не
    /// прочитает (развёрнутые в плотный вид ветки, emb, переложенные в
    /// родной контейнер sb6): сама база общая и неизменяемая, обрезка — это
    /// новый объект над теми же буферами оставшихся ключей.
    public func pruned(keeping keep: Set<String>) -> RwkvqSidecar {
        var a: [String: MLXArray] = [:]
        for (name, v) in arrays {
            guard let r = name.range(of: "::") else { continue }
            if keep.contains(String(name[..<r.lowerBound])) { a[name] = v }
        }
        return RwkvqSidecar(arrays: a, tensors: tensors.filter { keep.contains($0.key) },
                            naming: naming, nLayer: nLayer, nEmbd: nEmbd,
                            headSize: headSize, vocabSize: vocabSize,
                            symFused: symFused.filter { $0.value.keys.allSatisfy(keep.contains) })
    }

    public func contains(_ key: String) -> Bool { tensors[key] != nil }

    /// Восстановить плотный вес — любая раскладка манифеста
    /// (sb6/sym/asym/rtn/dense). В ТОМ ЖЕ виде, в каком тензор лежал в
    /// исходном чекпоинте: поворот (`RwkvqTensorInfo.transposed`) делает
    /// вызывающий — блоки и масштабы посчитаны вдоль хранимых строк.
    ///
    /// Результат ТРАНЗИЕНТНЫЙ и намеренно не кэшируется для sb6/asym/rtn:
    /// смысл квантованной базы в том, что она живёт в памяти сжатой. Кэш
    /// плотных весов молча превращает QLoRA обратно в LoRA, только с лишними
    /// шагами. Для `dense` кэшировать нечего — там и так лежит готовый
    /// плотный тензор, эта ветка просто меняет тип хранения при надобности.
    ///
    /// `dtype` — тип хранения; арифметика деквантизации всегда float.
    /// Просить `.bfloat16` стоит там, где результат всё равно тут же уйдёт в
    /// bf16-вычисления: транзиент вдвое меньше, а числа те же до бита.
    public func dequantize(_ key: String, dtype: DType = .float32) throws -> MLXArray {
        guard let info = tensors[key] else {
            throw RwkvqError.missingBuffer(tensor: key, buffer: "manifest")
        }
        switch info.kind {
        case .dense:
            guard let v = arrays["\(key)::dense"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "dense")
            }
            return v.asType(dtype)

        case .sb6:
            // переложен по каналам при загрузке (см. RwkvqSb6Sparse.swift):
            // деквант оттуда побитно тот же
            if let L = storedSb6ChannelLayout(key) {
                return rwkvqDequantChannels(L, superBlock: info.superBlock, dtype: dtype)
            }
            guard let qblk = arrays["\(key)::qblk"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "qblk")
            }
            guard let qsqm = arrays["\(key)::qsqm"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "qsqm")
            }
            guard let ddm = arrays["\(key)::ddm"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "ddm")
            }
            return rwkvqDequantDense(qblk: qblk, qsqm: qsqm, ddm: ddm,
                                     outFeatures: info.outFeatures,
                                     inFeatures: info.inFeatures,
                                     superBlock: info.superBlock,
                                     xbits: info.xbits,
                                     dtype: dtype)

        case .sym:
            // переложен по каналам при загрузке (RwkvqSymSparse.swift): побитно то же
            if let L = storedSymChannelLayout(key) {
                return rwkvqDequantSymChannels(L, dtype: dtype)
            }
            guard let qblk = arrays["\(key)::qblk"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "qblk")
            }
            guard let qs = arrays["\(key)::qs"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "qs")
            }
            guard let d = arrays["\(key)::d"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "d")
            }
            return rwkvqDequantSym(qblk: qblk, qs: qs, d: d,
                                   outFeatures: info.outFeatures,
                                   inFeatures: info.inFeatures,
                                   bits: info.bits, dtype: dtype)

        case .asym:
            guard let codes = arrays["\(key)::codes"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "codes")
            }
            guard let scale = arrays["\(key)::gw_scale"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "gw_scale")
            }
            guard let mn = arrays["\(key)::gw_min"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "gw_min")
            }
            return rwkvqDequantAsym(codes: codes, scale: scale, min: mn,
                                    groupSize: info.groupSize, dtype: dtype)

        case .rtn:
            let codes: MLXArray
            if info.packed {
                guard let packed = arrays["\(key)::codes_packed"] else {
                    throw RwkvqError.missingBuffer(tensor: key, buffer: "codes_packed")
                }
                codes = rwkvqUnpackInt4(packed, columns: info.inFeatures)
            } else {
                guard let c = arrays["\(key)::codes"] else {
                    throw RwkvqError.missingBuffer(tensor: key, buffer: "codes")
                }
                codes = c
            }
            guard let scale = arrays["\(key)::scale"] else {
                throw RwkvqError.missingBuffer(tensor: key, buffer: "scale")
            }
            // SpQR-выбросы: ни REDUCTION, ни COMPRESSION их не используют
            // (outlier_fracs={} в обоих пресетах rwkv-quant/presets.py) --
            // падаем явно, а не молча теряем точность на непротестированном
            // пути, если когда-нибудь появится пресет, который их включает.
            if info.outlierCount > 0 {
                throw RwkvqError.unsupportedKind(tensor: key,
                    kind: "rtn+outliers (SpQR scatter не реализован)")
            }
            return rwkvqDequantRTN(codes: codes, scale: scale, dtype: dtype)
        }
    }

    /// Суммарный размер сжатых буферов в байтах — чтобы можно было честно
    /// сказать, сколько база занимает в памяти.
    public var packedBytes: Int {
        arrays.values.reduce(0) { $0 + $1.size * $1.dtype.size }
    }
}

// ───────────────────────────────────────────────────────────────────────
//  Имена тензоров
// ───────────────────────────────────────────────────────────────────────

/// Соответствие имён x070 (как в SwiftRWKV) ↔ world (как в .rwkvq).
///
/// Официальные чекпоинты BlinkDL именуют проекции att.receptance/key/value/
/// output и ffn.key/value; SwiftRWKV — tmix.r_proj/k_proj/v_proj/o_proj и
/// cmix.key/value. Математика одна, различается только раскладка имён,
/// поэтому переименование — чистая таблица, а не преобразование.
public enum RwkvqNaming {

    static let tmix: [String: String] = [
        "r_proj": "receptance", "k_proj": "key",
        "v_proj": "value", "o_proj": "output",
    ]

    /// x070-имя → world-имя, или nil если соответствия нет.
    public static func worldKey(forX070 key: String) -> String? {
        if key == "emb.weight" || key == "head.weight" { return key }
        let parts = key.split(separator: ".").map(String.init)
        // blocks.<i>.<tmix|cmix>.<name>.weight
        guard parts.count == 5, parts[0] == "blocks", parts[4] == "weight",
              let layer = Int(parts[1]) else { return nil }
        switch parts[2] {
        case "tmix":
            guard let mapped = tmix[parts[3]] else { return nil }
            return "blocks.\(layer).att.\(mapped).weight"
        case "cmix":
            guard parts[3] == "key" || parts[3] == "value" else { return nil }
            return "blocks.\(layer).ffn.\(parts[3]).weight"
        default:
            return nil
        }
    }

    /// Ключ world-чекпоинта, который СЫРОЙ чекпоинт хранит в ориентации
    /// [in, out]: blocks.N.att.{w,a,v,g}{1,2}. Порт codec.is_raw_lora_world;
    /// нужен только манифестам без поля `transposed`.
    public static func isRawLoRAWorld(_ key: String) -> Bool {
        let parts = key.split(separator: ".").map(String.init)
        guard parts.count == 4, parts[0] == "blocks", Int(parts[1]) != nil,
              parts[2] == "att", parts[3].count == 2 else { return false }
        let c = Array(parts[3])
        return "wavg".contains(c[0]) && (c[1] == "1" || c[1] == "2")
    }

    /// world-имя → x070-имя.
    public static func x070Key(forWorld key: String) -> String? {
        if key == "emb.weight" || key == "head.weight" { return key }
        let parts = key.split(separator: ".").map(String.init)
        guard parts.count == 5, parts[0] == "blocks", parts[4] == "weight",
              let layer = Int(parts[1]) else { return nil }
        switch parts[2] {
        case "att":
            guard let mapped = tmix.first(where: { $0.value == parts[3] })?.key
            else { return nil }
            return "blocks.\(layer).tmix.\(mapped).weight"
        case "ffn":
            guard parts[3] == "key" || parts[3] == "value" else { return nil }
            return "blocks.\(layer).cmix.\(parts[3]).weight"
        default:
            return nil
        }
    }
}
