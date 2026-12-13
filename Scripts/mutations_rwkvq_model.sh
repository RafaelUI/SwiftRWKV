#!/bin/bash
# Мутационная проверка сборки модели из .rwkvq: проводка, плотная цель,
# ориентация low-rank веток и ТИПЫ (норма fp16).
#
#   ./Scripts/mutations_rwkvq_model.sh [фильтр тестов]
#
# Подмена типа — дефект, который не падает: модель считает, логиты
# правдоподобны, просто KL к исходной на несколько процентов хуже. Ловится
# только сквозным эталоном, и мутации проверяют, что эталон это ловит.
set -uo pipefail
cd "$(dirname "$0")/.."

M=Scripts/mutate.sh
BB=Sources/RWKVGen/X070Backbone.swift
RB=Sources/RWKVGen/RwkvqBase.swift
LD=Sources/RWKVGen/RwkvqStandaloneLoad.swift
FC=Sources/RWKVQuant/RwkvqFullConvert.swift
SC=Sources/RWKVQuant/RwkvqSidecar.swift
NA=Sources/RWKVQuant/RwkvqNative.swift

FILTER="${1:-RwkvqModelTests}"
run() {
    local desc="$1"; shift
    printf '%-58s ' "$desc"
    "$M" "$@" --filter "$FILTER"
}

echo "── проводка ──"
run "k_proj читает чужой тензор (att.value)" \
    "$SC" '"r_proj": "receptance", "k_proj": "key",' '"r_proj": "receptance", "k_proj": "value",'
run "low-rank ветки поворачиваются всегда (таблица имён)" \
    "$FC" 'let v = info.transposed ? raw.transposed() : raw
            guard v.ndim == 2' \
          'let v = raw.transposed()
            guard v.ndim == 2'
run "плотная цель не подключается" \
    "$RB" 'if info.kind == .dense {' 'if info.kind == .dense, key.isEmpty {'
run "плотная цель берёт вес соседней проекции" \
    "$RB" 'let raw = try? sidecar.dequantize(world, dtype: .bfloat16) else {' \
          'let raw = try? sidecar.dequantize(world.replacingOccurrences(of: "blocks.0.att.output", with: "blocks.1.att.output"), dtype: .bfloat16) else {'
run "удерживается вся база, а не нужные ключи" \
    "$RB" ': sidecar.pruned(keeping: needed).fusingSym(' \
          ': sidecar.fusingSym('
run "цель вне файла не проверяется до сборки" \
    "$LD" 'if let first {' 'if let first, first.isEmpty {'

echo
echo "── типы ──"
run "плотные параметры по умолчанию bf16" \
    "$LD" 'paramDType: DType = .float16,' 'paramDType: DType = .bfloat16,'
run "emb деквантуется в bf16 (и лишь потом приводится)" \
    "$LD" 'weights["emb.weight"] = try small.dequantize("emb.weight", dtype: computeDType)' \
          'weights["emb.weight"] = try small.dequantize("emb.weight", dtype: .bfloat16)'
run "ветки и нормы деквантуются в bf16" \
    "$FC" 'try dequantize(worldKey, dtype: computeDType)' 'try dequantize(worldKey, dtype: .bfloat16)'
run "база по умолчанию — прежний путь (без приведения)" \
    "$LD" 'paramDType: DType = .float16,
                            baseDType: DType? = .float16,
                            useNativeKernel: Bool = false,
                            denseEmbedding: Bool = false,' \
          'paramDType: DType = .float16,
                            baseDType: DType? = nil,
                            useNativeKernel: Bool = false,
                            denseEmbedding: Bool = false,'
run "деквант базы округляется в bf16" \
    "$BB" 'self.rwkvqWeight(wKey, dt)!' \
          'self.rwkvqWeight(wKey, .bfloat16)!.asType(dt)'
run "родное ядро получает вход в fp16" \
    "$BB" 'let inType = rwkvqNativeInputDType ?? (half ? DType.float16 : DType.float32)' \
          'let inType = rwkvqNativeInputDType ?? DType.float16'
run "нормировка fp16 идёт ручной формулой" \
    "$BB" 'if x.dtype == .float16 || (fast && x.dtype == .float32) {' 'if x.dtype == .float64 || (fast && x.dtype == .float32) {'
run "зажим scale обнуляется всегда (fp16)" \
    "$NA" 'let clamped = exactScales' \
          'let clamped = false && exactScales'
run "зажим scale: тип решает не сверка декванта" \
    "$NA" 'useHalf = arrayEqual(a, b).item(Bool.self)' 'useHalf = false'
run "шаг: prev не приводится к типу fp16-модели" \
    Sources/RWKVGen/X070Generation.swift \
    'let prev = x.dtype == .float16 ? state.tmixPrev[layer].asType(.float16)' \
    'let prev = x.dtype == .float64 ? state.tmixPrev[layer].asType(.float16)'

echo
echo "Итог: смотри строки НЕ ПОЙМАНА выше."
