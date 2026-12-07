import MLX

// ───────────────────────────────────────────────────────────────────────
//  Режим малой памяти одним вызовом (07.12): нарезка префилла с барьером
//  по слоям (`prefillChunkTokens`) и потолок кэша буферов MLX.
//
//  Зачем потолок. Освобождённые буферы MLX не возвращаются системе, а
//  остаются в кэше до `Memory.clearCache()`: пик префилла так и висит в
//  памяти процесса весь ответ. Замер 07.12, 2.9B `.rwkvq`, промпт 2048 и 64
//  шага декода, отдельные процессы, два круга, своп +0, память процесса
//  (phys_footprint) после декода: целиком без потолка 4577 МБ, с потолком
//  1 ГБ 3258, 256 МБ 2495, 0 — 2249; кусками по 256 — 2751 / 2497 / 2249.
//  Скорость декода от потолка не зависит (37…39 ток/с во всех плечах),
//  префилл — только при нуле (−4…6%: буферы заводятся заново на каждом
//  слое). Отсюда умолчание 256 МБ.
// ───────────────────────────────────────────────────────────────────────

extension X070Backbone {

    /// Потолок кэша буферов по умолчанию для `enableLowMemoryMode`.
    public static let defaultLowMemoryBufferCache = 256 << 20

    /// Режим малой памяти: префилл кусками по `chunkTokens` с барьером по
    /// слоям (`prefillChunkTokens`) и потолок кэша буферов MLX
    /// `bufferCacheLimit` байт.
    ///
    /// **Потолок кэша — на весь процесс.** Кэш буферов у MLX один, и
    /// `Memory.cacheLimit` действует на все модели и весь код на MLX в
    /// процессе, не только на этот бэкбон. Прежнее значение возвращается —
    /// чтобы его можно было восстановить.
    ///
    /// Куски: 256 — пик ~+0.4 ГБ сверх весов на 2.9B при −10% скорости
    /// префилла, 512 — ~+0.66 ГБ при −8%, 128 — ~+0.28 ГБ при −20% (см.
    /// `prefillChunkTokens`).
    @discardableResult
    public func enableLowMemoryMode(chunkTokens: Int = 256,
                                    bufferCacheLimit: Int = X070Backbone.defaultLowMemoryBufferCache) -> Int {
        precondition(chunkTokens > 0, "enableLowMemoryMode: chunkTokens \(chunkTokens) ≤ 0")
        precondition(bufferCacheLimit >= 0, "enableLowMemoryMode: bufferCacheLimit \(bufferCacheLimit) < 0")
        prefillChunkTokens = chunkTokens
        let previous = Memory.cacheLimit
        Memory.cacheLimit = bufferCacheLimit
        return previous
    }
}
