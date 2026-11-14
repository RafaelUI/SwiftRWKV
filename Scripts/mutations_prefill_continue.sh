#!/bin/bash
# Мутационная проверка (14.11): prefill продолжает входное состояние, начало
# последовательности (нули / ровно startState()) идёт прежним путём.
#   ./Scripts/mutations_prefill_continue.sh [фильтр тестов]
set -uo pipefail
cd "$(dirname "$0")/.."
M=Scripts/mutate.sh
XG=Sources/RWKVGen/X070Generation.swift
FILTER="${1:-PrefillContinuationTests|StateSnapshotTests|PrefillTests}"
run() { local d="$1"; shift; printf '%-60s ' "$d"; "$M" "$@" --filter "$FILTER"; }

run "состояние не идёт в проход (перезапись, как до 14.11)" \
    "$XG" 'state: atStart ? nil : state.asBatchState())' 'state: nil)'
run "начало — всегда" \
    "$XG" 'return MLX.stacked(checks).min().item(Float.self) == 0' 'return true'
run "начало — никогда" \
    "$XG" 'return MLX.stacked(checks).min().item(Float.self) == 0' 'return false'
run "startState() не считается началом" \
    "$XG" 'if initialLayers != nil, !initialStateSuspended {' 'if false {'
run "startState() — начало и под приостановкой подключённого" \
    "$XG" 'if initialLayers != nil, !initialStateSuspended {' 'if initialLayers != nil {'
run "NaN считается нулём" \
    "$XG" 'MLX.sum($0 .!= MLXArray(Float(0)).asType($0.dtype))' 'MLX.sum(MLX.abs($0) .> MLXArray(Float(0)).asType($0.dtype))'
run "сверка с нулём — только матрицы WKV" \
    "$XG" 'let parts = s.wkv + s.tmixPrev + s.cmixPrev' 'let parts = s.wkv'
run "собранный префилл и при продолжении" \
    "$XG" 'if atStart, useCompiledPrefill, ids.count >= compiledPrefillMinTokens,' 'if useCompiledPrefill, ids.count >= compiledPrefillMinTokens,'
run "в продолжение сдвиги tmix не доходят" \
    "$XG" '                               tmix: tmixPrev.map { $0.expandedDimensions(axis: 0) },' '                               tmix: tmixPrev.map { $0.expandedDimensions(axis: 0) * 0 },'
# подсказка knownZero (только ускорение): запись обязана её снимать, ставится только в init(cfg:)
run "запись в wkv не снимает подсказку" \
    "$XG" 'public var wkv: [MLXArray] { didSet { knownZero = false } }' 'public var wkv: [MLXArray]'
run "запись в tmixPrev не снимает подсказку" \
    "$XG" 'public var tmixPrev: [MLXArray] { didSet { knownZero = false } }' 'public var tmixPrev: [MLXArray]'
run "запись в cmixPrev не снимает подсказку" \
    "$XG" 'public var cmixPrev: [MLXArray] { didSet { knownZero = false } }' 'public var cmixPrev: [MLXArray]'
run "подсказка у любого состояния" \
    "$XG" '    var knownZero = false
' '    var knownZero = true
'
