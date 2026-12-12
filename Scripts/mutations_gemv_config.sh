#!/bin/bash
# Мутационная проверка (12.12): раскладка потоков (NSG, RS) ядер sb6 и sym —
# умолчание (2, 2) кроме головы, побитная независимость выхода, переопределение.
#
#   ./Scripts/mutations_gemv_config.sh
#
# Не мутируется имя ядра без суффикса s<NSG>r<RS>: MLX пересобрал бы библиотеку
# под тем же именем — числа верные, опасность та же, что с типами входов
# (WKV7Train.swift); тестом детерминированно не ловится.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
SB=Sources/RWKVQuant/RwkvqSb6GEMV.swift
SY=Sources/RWKVQuant/RwkvqSymGEMV.swift

FILTER='RwkvqSb6GEMVTests|RwkvqSymGEMVTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

run "sb6: прочие формы — прежние (4, 4)" \
    "$SB" 'return (2, 2)                                           // tmix, cmix key и value' 'return (4, 4)'
run "sb6: голова — (2, 2)" \
    "$SB" 'if OUT >= 32768 { return (4, 4) }                       // head' 'if OUT >= 32768 { return (2, 2) }'
run "sb6: переопределение не действует" \
    "$SB" 'if let o = rwkvqSb6GEMVConfigOverride?(OUT, IN, xbits) { return o }' ''
run "sym: прочие формы — прежние (4, 4)" \
    "$SY" 'return OUT >= 32768 ? (4, 4) : (2, 2)' 'return (4, 4)'
run "sym: голова — (2, 2)" \
    "$SY" 'return OUT >= 32768 ? (4, 4) : (2, 2)' 'return (2, 2)'
run "sym: переопределение не действует" \
    "$SY" 'if let o = rwkvqSymGEMVConfigOverride?(OUT, IN, bits) { return o }' ''
run "sym: NSG ядра не из конфигурации" \
    "$SY" 'constant uint NSG   = \(nsg);' 'constant uint NSG   = 4;'
run "sym: RS ядра не из конфигурации" \
    "$SY" 'constant uint RS    = \(rs);' 'constant uint RS    = 4;'
run "sym: ключ кэша без раскладки" \
    "$SY" $'outPer: per,\n                         nsg: NSG, rs: RS)' $'outPer: per,\n                         nsg: 4, rs: 4)'
run "sym: применимость по прежней кратности 16" \
    "$SY" $'&& OUT % { let c = rwkvqSymGEMVConfig(outFeatures: OUT, inFeatures: IN, bits: bits)\n                   return c.nsg * c.rs }() == 0' '&& OUT % 16 == 0'
run "sym: сетка фьюза по прежней раскладке" \
    "$SY" $'        let nTG = OUT / (NSG * RS)\n        return kern(inputs,\n                    grid: (nTG * NSG * 32, 1, 1),' $'        let nTG = OUT / 16\n        return kern(inputs,\n                    grid: (nTG * 4 * 32, 1, 1),'
