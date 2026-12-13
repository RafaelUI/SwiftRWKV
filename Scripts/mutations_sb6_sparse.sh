#!/bin/bash
# Мутационная проверка (13.12): разреженная проекция sb6 по раскладке «по
# каналам» (RwkvqSb6Sparse.swift): перекладка ядром, деквант из раскладки,
# хранение ВМЕСТО K3 при чтении .rwkvq и на открытой базе, загрузка бэкбона
# (sparseValue) и флаг sparseValueDecode на шаге и коротком проходе.
#
#   ./Scripts/mutations_sb6_sparse.sh
#
# Не мутируются (равносильны по числам, только скорость):
#   • `if (mask == 0) continue;` — пустой блок дал бы part = 0, xbs = 0;
#   • `sbCur = sb;` — d/dm перечитывались бы на каждом блоке.
#   • таблица слитного сведения по форме (rwkvqSb6SparseFusedShapes) — оба
#     способа сведения проверены против GEMV, выбор меняет только скорость.
# Не мутируется тип входа в ключе кэша ядра: MLX пересобрал бы библиотеку под
# тем же именем — опасность та же, что в WKV7Train.swift, тестом
# детерминированно не ловится.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
SP=Sources/RWKVQuant/RwkvqSb6Sparse.swift
BB=Sources/RWKVGen/X070Backbone.swift
LD=Sources/RWKVGen/RwkvqStandaloneLoad.swift
FILTER='RwkvqSb6SparseTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

run "перекладка: масштабы не row-contiguous (копия на вызове)" \
    "$SP" 'let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2).contiguous()' 'let smT = qsqm.reshaped([OUT, NB, 2]).transposed(1, 0, 2) * 1'
run "перекладка: старший ниббл сдвинут на 3" \
    "$SP" 'sh = (c / 16) * 4;' 'sh = (c / 16) * 3;'
run "перекладка: бит плоскости не того элемента" \
    "$SP" '+ c / 8] >> (c % 8)) & 1u) << i;' '+ c / 8] >> (c % 4)) & 1u) << i;'
run "деквант: масштаб в float без округления в half" \
    "$SP" 'orow[c] = (\(T))(float(q) * sf + mf);' 'orow[c] = (\(T))(float(q) * ((float)sm.x * (float)dd.x) + mf);'
run "деквант: плитка кодов не своя" \
    "$SP" 'W8 + tile * 32 + e % 32;' 'W8 + tile * 8 + e % 32;'
run "деквант: бит плоскости соседнего выхода" \
    "$SP" '[c * 32 + w]) >> i) & 1u)' '[c * 32 + w]) >> (i ^ 1)) & 1u)'
run "деквант: суперблок не свой" \
    "$SP" '((device const half2*)ddT)[(b / SB_C) * OUT_C + o]' '((device const half2*)ddT)[(b / 4) * OUT_C + o]'
run "хранимая раскладка: плоскости не берутся" \
    "$SP" '        for k in 0 ..< info.xbits {
            guard let p = arrays' '        for k in 0 ..< 0 {
            guard let p = arrays'
run "открытая база: K3 остаётся рядом" \
    "$SP" 'for p in ["qblk", "qsqm", "ddm"] { a["\(key)::\(p)"] = nil }' ''
run "база: деквант не смотрит раскладку" \
    "Sources/RWKVQuant/RwkvqSidecar.swift" 'if let L = storedSb6ChannelLayout(key) {' 'if false, let L = storedSb6ChannelLayout(key) {'
run "чтение: перекладки нет" \
    "Sources/RWKVQuant/RwkvqFile.swift" 'if channels?(key) == true,' 'if channels?(key) == false,'
run "чтение: K3 остаётся рядом с раскладкой" \
    "Sources/RWKVQuant/RwkvqFile.swift" '                    } else {
                        arrays["\(key)::qblk"] = k3.qblk' '                    }
                    do {
                        arrays["\(key)::qblk"] = k3.qblk'
run "загрузка: и с родным контейнером" \
    "$LD" 'guard sparseValue, baseDType != nil, !useNativeKernel else' 'guard sparseValue, baseDType != nil else'
run "загрузка: и на прежнем пути базы" \
    "$LD" 'guard sparseValue, baseDType != nil, !useNativeKernel else' 'guard sparseValue, !useNativeKernel else'
run "загрузка: по каналам — key, не value" \
    "$LD" '$0.hasSuffix(".ffn.value.weight")' '$0.hasSuffix(".ffn.key.weight")'
run "загрузка: умолчание sparseValue выкл." \
    "$LD" 'denseEmbedding: Bool = false,
                            sparseValue: Bool = true)' 'denseEmbedding: Bool = false,
                            sparseValue: Bool = false)'
run "загрузка: прежний сайдкар не перекладывается" \
    "$LD" '        var base = sidecar
        if let pick' '        var base = sidecar
        if false, let pick'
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
    "$BB" 'if sparseValueDecode, let lay = sc.storedSb6ChannelLayout(world),' 'if let lay = sc.storedSb6ChannelLayout(world),'
run "бэкбон: короткий проход — все строки одним запуском" \
    "$BB" 'let y = rows(1, { rwkvqSb6SparseGEMV($0, layout: lay) })' 'let y = Optional(rwkvqSb6SparseGEMV(x2d[0 ..< 1], layout: lay))'
run "бэкбон: счётчик не ведётся" \
    "$BB" 'let y = rows(1, { rwkvqSb6SparseGEMV($0, layout: lay) }) {
                sparseValueCalls += 1' \
          'let y = rows(1, { rwkvqSb6SparseGEMV($0, layout: lay) }) {'
run "бэкбон: флаг не пересобирает шаг" \
    "$BB" 'public var sparseValueDecode = true { didSet { stepVersion &+= 1 } }' 'public var sparseValueDecode = true'
run "бэкбон: умолчание флага выкл." \
    "$BB" 'public var sparseValueDecode = true {' 'public var sparseValueDecode = false {'
