#!/bin/bash
# Мутационная проверка (13.12): разреженная проекция sym-6 (REDUCTION) по
# раскладке «по каналам» (RwkvqSymSparse.swift): перекладка, деквант побитно,
# разреженное ядро, хранение вместо интерлива, подключение на бэкбоне.
#
#   ./Scripts/mutations_sym_sparse.sh
#
# Не мутируются (равносильны по числам, только скорость): `if (mask == 0)
# continue;`, `sbCur = sb;`, таблица слитного сведения по форме.
# «fp16: произведение во float вместо half» — равносилен: (q − 32) и s точны в
# half, их точное произведение помещается во float, и одно округление к half
# даёт то же, что умножение в half (оно округляет точное произведение).
# «fp16: сдвиг снят после умножения» (q·s − 32·s) — компилятор Metal (fast-math)
# сводит обратно к (q − 32)·s: тоже равносилен.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
SP=Sources/RWKVQuant/RwkvqSymSparse.swift
BB=Sources/RWKVGen/X070Backbone.swift
FILTER='RwkvqSymSparseTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

run "перекладка: старший ниббл не тот" \
    "$SP" 'sh = ((c % 16) / 8) * 4;' 'sh = ((c % 16) / 8) * 3;'
run "перекладка: байт кода без смещения блока" \
    "$SP" 'uint k = (c / 16) * 8 + (c % 8)' 'uint k = (c % 8)'
run "перекладка: плоскости перепутаны" \
    "$SP" 'p1 |= (((uint)qb[20 + c / 8]' 'p1 |= (((uint)qb[16 + c / 8]'
run "перекладка: масштабы блока не row-contiguous" \
    "$SP" 'let qsT = qs.reshaped([OUT, IN / 16]).transposed().contiguous()' 'let qsT = qs.reshaped([OUT, IN / 16]).transposed() * 1'
run "деквант: масштаб второго блока пары — первого" \
    "$SP" 'half s = c < 16 ? s0 : s1;' 'half s = s0;'
run "деквант: масштаб блока без округления до half" \
    "$SP" 'half s = c < 16 ? s0 : s1;' 'float s = (float)as_type<char>(qsT[(2 * p + c / 16) * OUT_C + o]) * dsb;'
run "деквант: бит 5 из плоскости 0" \
    "$SP" '| ((((uint)t1[e] >> i) & 1u) << 5));' '| ((((uint)t0[e] >> i) & 1u) << 5));'
run "деквант: суперблок не свой" \
    "$SP" 'float dsb = (float)dT[(p / 8) * OUT_C + o];' 'float dsb = (float)dT[(p / 4) * OUT_C + o];'
run "ядро: сдвиг +32 не снят" \
    "$SP" '(part0[i] - 32.0f * xb0)' '(part0[i] - 0.0f * xb0)'
run "ядро: сумма входа второго блока — по всей паре" \
    "$SP" 'float xb1 = simd_sum(lane < 16 ? 0.0f : xl);' 'float xb1 = simd_sum(xl);'
run "ядро: канал второй половины в первый блок" \
    "$SP" 'if (bit < 16) {' 'if (bit < 32) {'
run "ядро: масштаб блока как беззнаковый" \
    "$SP" 'half s0 = (half)((float)c0 * dsc[i]);' 'half s0 = (half)((float)(uchar)c0 * dsc[i]);'
run "ядро: d соседнего выхода" \
    "$SP" 'dsc[2 * i] = (float)h.x; dsc[2 * i + 1] = (float)h.y;' 'dsc[2 * i] = (float)h.y; dsc[2 * i + 1] = (float)h.x;'
run "split: частичные суммы не сведены" \
    "$SP" 'return part.sum(axis: 0, keepDims: true)' 'return part[0 ..< 1]'
run "хранимая раскладка: плоскость 1 = плоскость 0" \
    "$SP" 'let q1 = arrays["\(key)::\(RwkvqSymChannelBuffer.plane(1))"],' 'let q1 = arrays["\(key)::\(RwkvqSymChannelBuffer.plane(0))"],'
run "база: деквант sym не смотрит раскладку" \
    Sources/RWKVQuant/RwkvqSidecar.swift 'if let L = storedSymChannelLayout(key) {' 'if false, let L = storedSymChannelLayout(key) {'
run "чтение: sym не перекладывается" \
    Sources/RWKVQuant/RwkvqFile.swift 'if !eight, channels?(key) == true,' 'if !eight, channels?(key) == false,'
run "открытая база: интерлив sym остаётся рядом" \
    Sources/RWKVQuant/RwkvqSb6Sparse.swift 'for p in ["qblk", "qs", "d"] { a["\(key)::\(p)"] = nil }' ''
run "бэкбон: sym-раскладка не берётся ядром" \
    "$BB" 'if sparseValueDecode, let lay = sc.storedSymChannelLayout(world),' 'if false, let lay = sc.storedSymChannelLayout(world),'
run "бэкбон: sym-раскладка не считается" \
    "$BB" $'            if let L = sc.storedSymChannelLayout(world) { n += 1; bytes += L.nbytes }\n' ''

echo
echo "Итог: смотри строки НЕ ПОЙМАНА выше."
