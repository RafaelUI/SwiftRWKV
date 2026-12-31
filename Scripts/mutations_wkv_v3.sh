#!/bin/bash
# Мутационная проверка (31.12): обратное ядро WKV v3 (порт `_get_ckpt_bwd_v3` из rwkv-metal 0.5.1).
#
#   ./Scripts/mutations_wkv_v3.sh
#
# Не мутируется (равносильно или не ловится детерминированно, с причиной):
#  • загрузки шага / запись выходов не линией q == 0, а другой линией столбца — все P линий
#    столбца держат одни и те же скаляры и одну и ту же сведённую сумму: числа те же;
#  • барьер после записи dsb_sh — гонка, проявляется не на каждом запуске;
#  • имя ядра без P — MLX пересобрал бы библиотеку под тем же именем (числа верные, опасность
#    та же, что с типами входов, см. WKV7Train.swift); ключ кэша без P мутируется ниже.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
K=Sources/RWKVKernel/WKV7Train.swift
FILTER='WKV7TrainKernelTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

run "умолчание: v3 выключено" \
    "$K" 'public nonisolated(unsafe) var wkv7BackwardV3 = true' 'public nonisolated(unsafe) var wkv7BackwardV3 = false'
run "умолчание: P = 2" \
    "$K" 'public nonisolated(unsafe) var wkv7BackwardV3P = 4' 'public nonisolated(unsafe) var wkv7BackwardV3P = 2'
run "выбор ядра: v3 не берётся" \
    "$K" 'let kern = wkv7BackwardV3 ? ckptBwdKernelV3' 'let kern = false ? ckptBwdKernelV3'
run "сведение по линиям: нет" \
    "$K" 'while o >= 1 { out +=' 'while o >= 99 { out +='
run "сведение по линиям: на шаг короче" \
    "$K" 'var out = "", o = P >> 1' 'var out = "", o = P >> 2'
run "раскладка: i и q перепутаны" \
    "$K" 'uint i    = tid / P_C, q = tid % P_C;' 'uint i    = tid % P_C, q = tid / P_C;'
run "раскладка: часть столбца с нуля у всех линий" \
    "$K" 'uint j0   = q * JN_C;' 'uint j0   = 0;'
run "сетка: без множителя P" \
    "$K" 'grid: (B*H*D*P, 1, 1), threadGroup: (D*P, 1, 1),' 'grid: (B*H*D, 1, 1), threadGroup: (D, 1, 1),'
run "кэш ядер: ключ без P" \
    "$K" 'let key = "\(H)_\(T)_P\(P)"' 'let key = "\(H)_\(T)"'
run "сырое w: без множителя dw/draw" \
    "$K" '"dw_out[base+i] = dw * wf_sh[i];"' '"dw_out[base+i] = dw;"'
run "реконструкция: умножение на w вместо деления" \
    "$K" 'float iwi = 1.0f/w_sh[i];' 'float iwi = w_sh[i];'
run "строка dS: r и dy перепутаны" \
    "$K" 'dst[jj]  += dy_sh[i]*r_sh[j];' 'dst[jj]  += r_sh[i]*dy_sh[j];'
run "столбец dS: затухание по j вместо i" \
    "$K" 'dstT[jj] = dstT[jj]*w_sh[i] + a_sh[i]*dsb_sh[j];' 'dstT[jj] = dstT[jj]*w_sh[j] + a_sh[i]*dsb_sh[j];'
run "строка dS: a по i вместо j" \
    "$K" 'dst[jj]  = dst[jj]*w_sh[j] + dsb*a_sh[j];' 'dst[jj]  = dst[jj]*w_sh[j] + dsb*a_sh[i];'
run "dh_in: без смещения части столбца" \
    "$K" 'for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + j0 + jj] = dst[jj];' 'for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + jj] = dst[jj];'
run "v3: dw по строке вместо колонки" \
    "$K" 'dw0 += tA*sA; dw1 += tB*sB;' 'dw0 += uA*sA; dw1 += uB*sB;'
run "v3: dk: k вместо v" \
    "$K" 'dkv0 += tA*v_sh[j]; dkv1 += tB*v_sh[j+1];' 'dkv0 += tA*k_sh[j]; dkv1 += tB*k_sh[j+1];'
run "v3: db: a вместо sa" \
    "$K" 'db0 += tA*sa_sh[j]; db1 += tB*sa_sh[j+1];' 'db0 += tA*a_sh[j]; db1 += tB*a_sh[j+1];'
run "v3: dv: v вместо k" \
    "$K" 'dvv0 += uA*k_sh[j]; dvv1 += uB*k_sh[j+1];' 'dvv0 += uA*v_sh[j]; dvv1 += uB*v_sh[j+1];'
run "v3: dsb: k вместо b" \
    "$K" 'dsb0 += uA*b_sh[j]; dsb1 += uB*b_sh[j+1];' 'dsb0 += uA*k_sh[j]; dsb1 += uB*k_sh[j+1];'
