#!/bin/bash
# Мутационная проверка (07.12): нарезка префилла (prefillChunkTokens) и кэш
# снимков по префиксу токенов (PrefixStateCache, resume).
#   ./Scripts/mutations_prefill_chunk.sh [фильтр тестов]
# Не включена (равносильна): `guard n > 0, ids.count > n` → `ids.count >= n` —
# промпт ровно в кусок проходит тот же единственный prefillPart.
# «Перекрытие на токен» (start += n - 1) при куске 1 зацикливается — вместо
# него пропуск токена. Явного eval между кусками нет (см. prefill): пик держит
# порядок вычисления графа, и ловит это тест пика (мутация «нарезка не
# включается»).
# Не включена (равносильна по числам): снимок в `store` без `eval` — eval только
# материализует те же массивы; проверить это из теста нечем.
set -uo pipefail
cd "$(dirname "$0")/.."
M=Scripts/mutate.sh
XG=Sources/RWKVGen/X070Generation.swift
PC=Sources/RWKVGen/PrefixStateCache.swift
FILTER="${1:-PrefillChunkTests|PrefillContinuationTests|PrefillTests}"
run() { local d="$1"; shift; printf '%-60s ' "$d"; "$M" "$@" --filter "$FILTER"; }

# ── нарезка ──
run "нарезка не включается" \
    "$XG" 'guard n > 0, ids.count > n else {' 'guard false else {'
run "каждый кусок — с начала последовательности" \
    "$XG" '            atStart = false
            start += n' '            start += n'
run "первый кусок — никогда не начало" \
    "$XG" '        var atStart = isSequenceStart(state)
        while' '        var atStart = false
        while'
run "последний кусок — с начала" \
    "$XG" 'return prefillPart(Array(ids[start...]), state: &state, atStart: atStart)' 'return prefillPart(Array(ids[start...]), state: &state, atStart: true)'
run "между кусками пропадает токен" \
    "$XG" '            start += n' '            start += n + 1'
run "граница цикла: остаток ровно в кусок уходит пустым хвостом" \
    "$XG" 'while ids.count - start > n {' 'while ids.count - start >= n {'

run "барьер по слоям не ставится" \
    "$XG" 'mask: nil, endIdx: nil, evalEachLayer: lowMemory)' 'mask: nil, endIdx: nil, evalEachLayer: false)'
run "собранный префилл и в режиме нарезки" \
    "$XG" 'if atStart, !lowMemory, useCompiledPrefill,' 'if atStart, useCompiledPrefill,'
run "барьер вычисляет не тот массив" \
    "Sources/RWKVGen/X070Backbone.swift" 'if evalEachLayer { eval([x, vf, hOut, ts, cs]) }' 'if evalEachLayer { eval([vf]) }'

# ── кэш ──
run "кэш без замка" \
    "$PC" 'lock.lock(); defer { lock.unlock() }' ''
# ── режим малой памяти ──
LM=Sources/RWKVGen/LowMemory.swift
run "режим малой памяти не ставит нарезку" \
    "$LM" '        prefillChunkTokens = chunkTokens
' ''
run "режим малой памяти не ставит потолок кэша" \
    "$LM" '        Memory.cacheLimit = bufferCacheLimit
' ''
run "возвращается новый потолок, а не прежний" \
    "$LM" '        return previous' '        return Memory.cacheLimit'

run "снимок длиной в весь промпт годится" \
    "$PC" 'e.tokens.count < ids.count && ids.starts(with: e.tokens)' 'e.tokens.count <= ids.count && ids.starts(with: e.tokens)'
run "берётся не префикс" \
    "$PC" 'e.tokens.count < ids.count && ids.starts(with: e.tokens)' 'e.tokens.count < ids.count'
run "берётся самый короткий" \
    "$PC" 'e.tokens.count > stored[best!].tokens.count' 'e.tokens.count < stored[best!].tokens.count'
run "не сверяется объект модели" \
    "$PC" 'e.owner == ObjectIdentifier(bb) && e.version == bb.stepVersion' 'e.version == bb.stepVersion'
run "не сверяется версия модели" \
    "$PC" 'e.owner == ObjectIdentifier(bb) && e.version == bb.stepVersion' 'e.owner == ObjectIdentifier(bb)'
run "найденный не становится свежим" \
    "$PC" '            let e = stored.remove(at: i)
            stored.append(e)
            return e' '            return stored[i]'
run "вытесняется свежий" \
    "$PC" 'stored.removeFirst(stored.count - capacity)' 'stored.removeLast(stored.count - capacity)'
run "устаревшие не вычищаются при записи" \
    "$PC" 'stored.removeAll { !Self.matches($0, bb) || $0.tokens == tokens }' 'stored.removeAll { $0.tokens == tokens }'
run "повтор префикса не заменяет" \
    "$PC" 'stored.removeAll { !Self.matches($0, bb) || $0.tokens == tokens }' 'stored.removeAll { !Self.matches($0, bb) }'
run "без снимка состояние не сбрасывается" \
    "$PC" '            state = RWKVState(cfg: cfg)
' '
'
run "снимок кладётся не под тем префиксом" \
    "$PC" 'store(state, after: Array(ids[..<c]), in: cache)' 'store(state, after: Array(ids[..<(c - 1)]), in: cache)'
run "точки не упорядочиваются" \
    "$PC" 'for c in Set(checkpoints).sorted() where' 'for c in checkpoints where'
run "точка в конце промпта не пропускается" \
    "$PC" 'where c > done && c < ids.count {' 'where c > done && c <= ids.count {'
