#!/bin/bash
# Мутационная проверка (12.12): затухание w в fp32, сырое значение в обучаемое
# ядро (порт W_IN_KERNEL из rwkv-metal 0.5.0), режимы WKVDecay.
#
#   ./Scripts/mutations_wkv_decay.sh
#
# «exp в сигмоиде не precise» — РАВНОСИЛЬНЫЙ мутант (проверено 12.12: не пойман):
# пользовательские ядра MLX компилирует без fast-math, и metal::exp там
# совпадает с metal::precise::exp. Заменён наивной формулой сигмоиды —
# математически той же, по битам другой.
#
# Не мутируется имя ядра с суффиксом _wraw: без него MLX пересобрал бы
# библиотеку под тем же именем (числа верные, но та же опасность, что с
# типами входов, см. WKV7Train.swift) — тестом детерминированно не ловится.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
K=Sources/RWKVKernel/WKV7Train.swift
BL=Sources/RWKVGen/RWKVBlock.swift
BB=Sources/RWKVGen/X070Backbone.swift
GEN=Sources/RWKVGen/X070Generation.swift
DEC=Sources/RWKVGen/WKVDecay.swift

FILTER='WKVDecayTests'
run() {
    local desc="$1"; shift
    printf '%-62s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

# ── ядро ──
run "сигмоида: наивная формула вместо формулы MLX" \
    "$K" 'float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));' 'return 1.0f / (1.0f + metal::precise::exp(-x)); float y = 0.0f;'
run "сигмоида: ветви знака перепутаны" \
    "$K" 'return (x < 0.0f) ? y : 1.0f - y;' 'return (x < 0.0f) ? 1.0f - y : y;'
run "затухание: константа" \
    "$K" 'return metal::precise::exp(-0.606531f * wkv_sig(x)); }' 'return metal::precise::exp(-0.6065f * wkv_sig(x)); }'
run "прямое ядро: сырое значение как w" \
    "$K" '"w_sh[dv]=wkv_decay(w[base+dv]);"' '"w_sh[dv]=w[base+dv];"'
run "прямое ядро: ключ кэша без _wraw" \
    "$K" $'+ (wRaw ? "_wraw" : "")\n    if let k = ckptFwdCache[key]' $'\n    if let k = ckptFwdCache[key]'
run "обратное v1: реконструкция по сырому" \
    "$K" '"/wkv_decay(w[base+dk]);"' '"/w[base+dk];"'
run "обратное v1: перенос состояния по сырому" \
    "$K" '"C_row[dk]*wkv_decay(w[base+dk]) +"' '"C_row[dk]*w[base+dk] +"'
run "обратное v1: производная без (1−σ)" \
    "$K" '"dw_out[base+dv] = dw_val * (-0.606531f * _w * (_s * (1.0f - _s)));"' '"dw_out[base+dv] = dw_val * (-0.606531f * _w * _s);"'
run "обратное v1: ключ кэша без _wraw" \
    "$K" $'+ (wRaw ? "_wraw" : "")\n    if let k = ckptBwdCache[key]' $'\n    if let k = ckptBwdCache[key]'
run "обратное v2: w_sh — сырое значение" \
    "$K" '"w_sh[i] = _w; float wfac' '"w_sh[i] = w[base+i]; float wfac'
run "обратное v2: производная без w" \
    "$K" 'float wfac = -0.606531f * _w * (_s * (1.0f - _s));' 'float wfac = -0.606531f * (_s * (1.0f - _s));'
run "обратное v2: градиент не по сырому" \
    "$K" '"dw_out[base+i] = dw * wfac;"' '"dw_out[base+i] = dw;"'
run "обратное v2: ключ кэша без _wraw" \
    "$K" $'+ (wRaw ? "_wraw" : "")\n    if let k = ckptBwd2Cache[key]' $'\n    if let k = ckptBwd2Cache[key]'
run "паддинг сырым: −10 вместо −60" \
    "$K" 'public let WKV7_W_RAW_PAD: Float = -60' 'public let WKV7_W_RAW_PAD: Float = -10'
run "счётчик сырого ядра не растёт" \
    "$K" 'if wRaw { wkv7TrainRawLaunches += 1 }' ''

# ── блок ──
run "сырое значение не идёт в ядро" \
    "$BL" '{ wRaw = true } else { wRaw = false }' '{ wRaw = false } else { wRaw = false }'
run "сырое значение и на замороженном пути" \
    "$BL" 'if case .train = ctx.wkvPath(T), ctx.wkvDecay == .inKernel { wRaw = true }' 'if ctx.wkvDecay == .inKernel { wRaw = true }'
run "затухание дважды при сыром" \
    "$BL" 'if !wRaw { ww = wkv7Decay(ww, ctx.wkvDecay, dtype: x.dtype) }' 'ww = wkv7Decay(ww, ctx.wkvDecay, dtype: x.dtype)'
run "блок: режим не читается" \
    "$BL" 'if !wRaw { ww = wkv7Decay(ww, ctx.wkvDecay, dtype: x.dtype) }' 'if !wRaw { ww = wkv7Decay(ww, .fp32, dtype: x.dtype) }'
run "маска при сыром — как у w (×m + 1−m)" \
    "$BL" 'ww = wRaw ? MLX.where' 'ww = false ? MLX.where'
run "ядро с состоянием: wRaw не передан" \
    "$BL" 'wkv7TrainWithState(r, ww, kWkv, v, -kk, bWkv, hIn, wRaw: wRaw)' 'wkv7TrainWithState(r, ww, kWkv, v, -kk, bWkv, hIn, wRaw: false)'
run "ядро без состояния: wRaw не передан" \
    "$BL" 'out = wkv7Train(r, ww, kWkv, v, -kk, bWkv, wRaw: wRaw)' 'out = wkv7Train(r, ww, kWkv, v, -kk, bWkv, wRaw: false)'
run "контекст бэкбона: режим не из бэкбона" \
    "$BL" 'var wkvDecay: WKVDecay { backbone.wkvDecay }' 'var wkvDecay: WKVDecay { .inKernel }'
run "умолчание протокола — прежнее" \
    "$BL" 'var wkvDecay: WKVDecay { .inKernel }' 'var wkvDecay: WKVDecay { .rounded }'
run "умолчание отдельного блока — прежнее" \
    "$BL" 'public var wkvDecay: WKVDecay = .inKernel' 'public var wkvDecay: WKVDecay = .rounded'

# ── бэкбон и декод ──
run "умолчание бэкбона — прежнее" \
    "$BB" 'public var wkvDecay: WKVDecay = .inKernel { didSet' 'public var wkvDecay: WKVDecay = .rounded { didSet'
run "смена режима не пересобирает шаг" \
    "$BB" 'public var wkvDecay: WKVDecay = .inKernel { didSet { stepVersion &+= 1 } }' 'public var wkvDecay: WKVDecay = .inKernel'
run "debugTmix: режим не читается" \
    "$BB" 'ww = wkv7Decay(ww, wkvDecay, dtype: x.dtype).reshaped([B,T,H,S])' 'ww = wkv7Decay(ww, .fp32, dtype: x.dtype).reshaped([B,T,H,S])'
run "шаг декода: режим не читается" \
    "$GEN" 'ww = wkv7Decay(ww, wkvDecay, dtype: x.dtype).reshaped([H, S])' 'ww = wkv7Decay(ww, .fp32, dtype: x.dtype).reshaped([H, S])'

# ── формула ──
run "fp32 тоже округляется" \
    "$DEC" 'return mode == .rounded ? w.asType(dtype) : w' 'return w.asType(dtype)'
run "rounded не округляется" \
    "$DEC" 'return mode == .rounded ? w.asType(dtype) : w' 'return w'
run "сигмоида в типе модели" \
    "$DEC" 'sigmoid(raw.asType(.float32))' 'sigmoid(raw)'
