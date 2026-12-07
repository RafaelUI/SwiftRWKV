import Foundation
import MLX

// ───────────────────────────────────────────────────────────────────────
//  Кэш снимков состояния по префиксу токенов (07.12).
//
//  Зачем. Чат на каждом ходу собирает промпт заново — история плюс новая
//  реплика — и без кэша каждый ход читает всю историю с нуля: O(всего
//  диалога) по времени, а без нарезки (`prefillChunkTokens`) и по памяти.
//  Состояние RNN назад не отматывается, поэтому кэшируются СНИМКИ в точках,
//  которые повторятся в следующем промпте (обычно — конец истории перед
//  «Assistant:»), и следующий ход дочитывает только хвост после самого
//  длинного подходящего снимка.
//
//  Почему сверка по ТОКЕНАМ, а не по строкам. Токенизатор World — жадный
//  самый длинный матч: токен может лечь через границу двух строк, и
//  encode(a + b) не обязан начинаться с encode(a). Снимок годится, только
//  если его токены — буквально префикс токенов нового промпта.
//
//  Почему снимок дёшев. `RWKVState` — значение над неизменяемыми массивами
//  MLX: снимок — это копия ссылок, а не данных. Весит он столько, сколько
//  само состояние: L·H·S·S·4 байта плюс сдвиги — 2.9B (32×40×64×64) около
//  21 МБ, 0.1B около 2.4 МБ.
//
//  Потоки. Кэш — класс под замком: его делят задачи (одна генерация на
//  модель за раз — это про модель, не про кэш). Под замком только поиск и
//  запись; префилл между точками идёт без него.
//
//  Чужие снимки. Снимок верен только для той модели, в том виде, в каком
//  её сняли: смена весов, LoRA, подключённого состояния, ядер меняет
//  `stepVersion`, и такие снимки молча не находятся (и вычищаются при
//  следующей записи). Модель другого объекта не подходит тоже.
// ───────────────────────────────────────────────────────────────────────

/// Кэш снимков `RWKVState` по префиксу токенов.
///
/// **Потокобезопасен**: поиск и запись идут под замком, так что один кэш
/// можно делить между задачами (например, на модель, а не на чат). Сам
/// префилл в `resume` идёт вне замка — долгий проход не держит остальных.
/// Это про кэш, а не про модель: одна генерация на бэкбон за раз, как и
/// прежде. Снимки при записи вычисляются (`eval`): в кэше лежат готовые
/// массивы, а не ленивые графы.
public final class PrefixStateCache: @unchecked Sendable {

    /// Один снимок: состояние после ровно этих токенов.
    public struct Entry {
        public let tokens: [Int]
        public let state: RWKVState
        let owner: ObjectIdentifier
        let version: Int
    }

    /// Сколько снимков держать; при переполнении уходит давно не
    /// использованный.
    public let capacity: Int
    private var stored: [Entry] = []      // от давно использованных к недавним
    private let lock = NSLock()

    public init(capacity: Int = 8) {
        precondition(capacity > 0, "PrefixStateCache: capacity \(capacity) ≤ 0")
        self.capacity = capacity
    }

    private func locked<T>(_ body: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }
        return body()
    }

    /// Снимки от давно использованных к недавним (копия на момент вызова).
    public var entries: [Entry] { locked { stored } }

    public var count: Int { locked { stored.count } }

    public func removeAll() { locked { stored.removeAll() } }

    static func matches(_ e: Entry, _ bb: X070Backbone) -> Bool {
        e.owner == ObjectIdentifier(bb) && e.version == bb.stepVersion
    }

    /// Самый длинный годный снимок, чьи токены — СОБСТВЕННЫЙ префикс `ids`
    /// (короче `ids`: хотя бы один токен остаётся на логиты). Найденный
    /// становится недавно использованным.
    func longestPrefix(of ids: [Int], for bb: X070Backbone) -> Entry? {
        locked {
            var best: Int? = nil
            for (i, e) in stored.enumerated()
            where Self.matches(e, bb) && e.tokens.count < ids.count && ids.starts(with: e.tokens) {
                if best == nil || e.tokens.count > stored[best!].tokens.count { best = i }
            }
            guard let i = best else { return nil }
            let e = stored.remove(at: i)
            stored.append(e)
            return e
        }
    }

    func insert(_ tokens: [Int], _ state: RWKVState, for bb: X070Backbone) {
        precondition(!tokens.isEmpty, "PrefixStateCache: снимок после пустого префикса")
        let e = Entry(tokens: tokens, state: state, owner: ObjectIdentifier(bb), version: bb.stepVersion)
        locked {
            stored.removeAll { !Self.matches($0, bb) || $0.tokens == tokens }
            stored.append(e)
            if stored.count > capacity { stored.removeFirst(stored.count - capacity) }
        }
    }
}

extension X070Backbone {

    /// Положить в кэш снимок: `state` поглотил ровно `tokens` с начала
    /// последовательности.
    public func store(_ state: RWKVState, after tokens: [Int], in cache: PrefixStateCache) {
        precondition(state.wkv.count == cfg.nLayer, "состояние на \(state.wkv.count) слоёв, модель на \(cfg.nLayer)")
        var s = state
        s.eval()
        cache.insert(tokens, s, for: self)
    }

    /// Подготовить `state` к промпту `ids` через кэш.
    ///
    /// Берёт самый длинный годный снимок, чьи токены — префикс `ids` (нет
    /// такого — начало последовательности), и дочитывает от него до каждой
    /// точки из `checkpoints` (число токенов от начала `ids`), складывая
    /// снимки в кэш. Точки вне (поглощённое, `ids.count`) пропускаются.
    ///
    /// Возвращает, сколько токенов `ids` поглотил `state` — всегда меньше
    /// `ids.count`. Остаток подаётся дальше обычным путём:
    ///
    ///     let n = model.resume(ids, from: cache, checkpoints: [history.count], state: &state)
    ///     model.generate(prompt: Array(ids[n...]), config: cfg, tokenizer: tok, state: &state)
    ///
    /// Прежнее содержимое `state` не читается: он заменяется снимком или
    /// началом последовательности.
    @discardableResult
    public func resume(_ ids: [Int], from cache: PrefixStateCache,
                       checkpoints: [Int] = [], state: inout RWKVState) -> Int {
        precondition(!ids.isEmpty, "resume: пустой промпт")
        var done = 0
        if let e = cache.longestPrefix(of: ids, for: self) {
            state = e.state
            done = e.tokens.count
        } else {
            state = RWKVState(cfg: cfg)
        }
        for c in Set(checkpoints).sorted() where c > done && c < ids.count {
            _ = prefill(Array(ids[done ..< c]), state: &state)
            store(state, after: Array(ids[..<c]), in: cache)
            done = c
        }
        return done
    }
}
