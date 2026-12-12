#!/bin/bash
# Мутационная проверка (13.12): разреженная проекция sb6 по раскладке «по
# каналам» (RwkvqSb6Sparse.swift) и флаг sparseValueDecode на бэкбоне.
#
#   ./Scripts/mutations_sb6_sparse.sh
#
# Не мутируются (равносильны по числам, только скорость):
#   • `if (mask == 0) continue;` — пустой блок дал бы part = 0, xbs = 0;
#   • `sbCur = sb;` — d/dm перечитывались бы на каждом блоке.
# Не мутируется тип входа в ключе кэша ядра: MLX пересобрал бы библиотеку под
# тем же именем — опасность та же, что в WKV7Train.swift, тестом
# детерминированно не ловится.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
SP=Sources/RWKVQuant/RwkvqSb6Sparse.swift
BB=Sources/RWKVGen/X070Backbone.swift
FILTER='RwkvqSb6SparseTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

run "перекладка: масштабы не row-contiguous (копия на вызове)" \
    "$SP" 'let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2).contiguous()' 'let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2) * 1'
run "перекладка: старший ниббл сдвинут на 3" \
    "$SP" 'hi = qb >> MLXArray(UInt32(4))' 'hi = qb >> MLXArray(UInt32(3))'
run "ядро: обе плоскости в бит 4" \
    "$SP" '& 1u) << \(4 + $0))' '& 1u) << 4)'
run "ядро: сдвиг плоскости по выходу забыт" \
    "$SP" 'psh = o0 % 8;' 'psh = 0;'
run "ядро: вход канала — значение своей дорожки" \
    "$SP" 'xv[u] = simd_shuffle(xl, (ushort)bit);' 'xv[u] = xl;'
run "ядро: d/dm не загружаются" \
    "$SP" 'if (sb != sbCur) {' 'if (sb == 0xFFFFFFFFu) {'
run "ядро: d вместо dm в смещении" \
    "$SP" 'dmn[i] = (float)h.y;' 'dmn[i] = (float)h.x;'
run "ядро: смещение по своему каналу, не по блоку" \
    "$SP" '(float)mn * xbs;' '(float)mn * xl;'
run "слитное: последняя доля split-K потеряна" \
    "$SP" 'for (uint q = 0; q < KS; q++) s += red' 'for (uint q = 0; q + 1 < KS; q++) s += red'
run "split: частичные суммы не сведены" \
    "$SP" 'return p.sum(axis: 0, keepDims: true)' 'return p[0 ..< 1]'
run "конфигурация: KS не подгоняется под число блоков" \
    "$SP" 'while (IN / 32) % ks != 0 { ks /= 2 }' ''
run "применимость: только 4 бита" \
    "$SP" '(0 ... 2).contains(xbits) && superBlock == 8' 'xbits == 0 && superBlock == 8'
run "бэкбон: флаг не проверяется" \
    "$BB" 'if decode, sparseValueDecode, x2d.shape[0] == 1, let lay' 'if decode, x2d.shape[0] == 1, let lay'
run "бэкбон: и на коротком проходе из нескольких строк" \
    "$BB" 'if decode, sparseValueDecode, x2d.shape[0] == 1, let lay' 'if sparseValueDecode, let lay'
run "бэкбон: и на коротком проходе из одной строки" \
    "$BB" 'if decode, sparseValueDecode, x2d.shape[0] == 1, let lay' 'if sparseValueDecode, x2d.shape[0] == 1, let lay'
run "бэкбон: счётчик не ведётся" \
    "$BB" $'                sparseValueCalls += 1\n' ''
run "бэкбон: флаг не пересобирает шаг" \
    "$BB" 'public var sparseValueDecode = false { didSet { stepVersion &+= 1 } }' 'public var sparseValueDecode = false'
run "бэкбон: раскладка не на value, а на key" \
    "$BB" 'let k = "blocks.\(i).cmix.value.weight"' 'let k = "blocks.\(i).cmix.key.weight"'
