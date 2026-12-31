import Foundation
import MLX
import MLXFast

// ───────────────────────────────────────────────────────────────────────
//  Дифференцируемое WKV-7 для ОБУЧЕНИЯ верхних слоёв.
//  Порт wkv7_checkpoint.py: forward + backward в один GPU-вызов на весь T.
//
//  Для frozen-бэкбона остаётся wkv7Forward (WKV7.swift, без autodiff).
//  Здесь же — версия, завёрнутая в CustomFunction, чтобы MLX-autodiff
//  подхватил наш ручной backward.
//
//  Ключевые отличия от Python-версии:
//   • Swift-овский VJP { primals, cotangents } НЕ получает outputs forward'а,
//     поэтому sa_out и h_checkpoints ПЕРЕСЧИТЫВАЕМ внутри VJP (один лишний
//     forward — это и есть gradient checkpointing, экономит память).
//   • Возвращаются два выхода — out и h_out (sa/ckpts остаются внутренними),
//     значит cotangents = [d_out, d_h_out].
//
//  Требования: T % WKV7_CHUNK == 0, D == WKV7_HEAD_SIZE. Всё в fp32.
// ───────────────────────────────────────────────────────────────────────

private var ckptFwdCache: [String: MLXFastKernel] = [:]
private var ckptBwdCache: [String: MLXFastKernel] = [:]

// ── Затухание w из СЫРОГО значения внутри ядра (12.12, порт W_IN_KERNEL из
// rwkv-metal 0.5.0) ───────────────────────────────────────────────────────
//
// При wRaw вход `w` — значение ДО активации (w0 + B(tanh(A(xw))) в x070),
// ядро само считает w = exp(−e^−½·σ(raw)) в fp32, а обратное ядро отдаёт
// градиент по сырому значению (dw · dw/draw). Формула сигмоиды — как в MLX
// (backend/metal/kernels/unary_ops.h, Sigmoid; библиотека MLX собрана с
// -fno-fast-math, поэтому exp — precise): прямой проход ПОБИТНО совпадает с
// w в fp32, посчитанным операциями MLX (`wkv7Decay` в RWKVGen). Зачем — без
// промежуточных fp32-тензоров σ и exp [B,T,H,S], которые автоград держит до
// обратного прохода. Паддинг сырым значением — `WKV7_W_RAW_PAD`.

/// Сырое значение затухания для пад-позиций: σ(−60) ≈ 9e-27, w = exp(−5e-27) =
/// 1.0f ровно (состояние не затухает, h_prev = h/1 точно), производная ~1e-27.
public let WKV7_W_RAW_PAD: Float = -60

private let wkvDecayHelpers = """
inline float wkv_sig(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : 1.0f - y;
}
inline float wkv_decay(float x) { return metal::precise::exp(-0.606531f * wkv_sig(x)); }
"""

/// Подстановка ровно одного вхождения: правка исходника ядра не должна молча
/// промахнуться (иначе ядро с сырым w стало бы обычным).
private func sub1(_ src: String, _ old: String, _ new: String) -> String {
    let n = src.components(separatedBy: old).count - 1
    precondition(n == 1, "подстрока ядра встречается \(n) раз(а), нужна одна: \(old)")
    return src.replacingOccurrences(of: old, with: new)
}

private func ckptFwdKernel(H: Int, T: Int, wRaw: Bool) -> MLXFastKernel {
    let key = "\(H)_\(T)" + (wRaw ? "_wraw" : "")
    if let k = ckptFwdCache[key] { return k }
    let N = T / WKV7_CHUNK
    var header = """
    constant uint HEAD_SIZE_C = \(WKV7_HEAD_SIZE);
    constant uint T_C         = \(T);
    constant uint CHUNK_C     = \(WKV7_CHUNK);
    constant uint N_CHUNKS_C  = \(N);
    constant uint H_C         = \(H);
    """
    // Из _get_ckpt_fwd (wkv7_checkpoint.py), нынешняя редакция:
    //  • a / w / k / b / r одинаковы для всех 64 потоков группы — читаются из
    //    глобальной памяти один раз и раздаются через threadgroup (без этого
    //    каждое значение читалось 64 раза; в rwkv-metal это стоило половины
    //    времени ядра, здесь замерено 58 → 28 мс на 24 слоя 1.5B при T = 512);
    // Порядок сложения НЕ тронут (в rwkv-metal суммы ещё и разорваны на восемь
    // аккумуляторов, ~4e-8 сдвига): выход обязан остаться ПОБИТНО равным
    // замороженному ядру — на этом стоит согласие кэша состояний с обучением
    // (WKV7StateTests.testForwardAndTrainAgreeOnState). Разрыв сумм мерился:
    // см. NEXT_SESSION.
    // Память threadgroup: 5 × 64 float = 1280 байт (Metal считает вдвое —
    // 2560 при пределе 32768).
    var source = """
        uint dv  = thread_position_in_threadgroup.y;
        uint bhi = threadgroup_position_in_grid.x;
        uint bi  = bhi / H_C, hi = bhi % H_C;

        threadgroup float a_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
        threadgroup float b_sh[HEAD_SIZE_C], r_sh[HEAD_SIZE_C];

        float h_row[HEAD_SIZE_C];
        uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_row[dk] = h_in[hb+dk];

        for (uint c=0; c<N_CHUNKS_C; c++) {
            for (uint t=0; t<CHUNK_C; t++) {
                uint base = ((bi*T_C + c*CHUNK_C + t)*H_C + hi)*HEAD_SIZE_C;

                a_sh[dv]=a[base+dv]; w_sh[dv]=w[base+dv]; k_sh[dv]=k[base+dv];
                b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sa = 0;
                for (uint dk=0; dk<HEAD_SIZE_C; dk++) sa += h_row[dk]*a_sh[dk];
                sa_out[base+dv] = sa;

                float vv = v[base+dv];
                for (uint dk=0; dk<HEAD_SIZE_C; dk++)
                    h_row[dk] = w_sh[dk]*h_row[dk] + vv*k_sh[dk] + sa*b_sh[dk];

                float y = 0;
                for (uint dk=0; dk<HEAD_SIZE_C; dk++) y += h_row[dk]*r_sh[dk];
                out[base+dv] = y;

                // следующий t перезапишет *_sh, пока их ещё читают
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint ckb = ((bi*H_C+hi)*N_CHUNKS_C + c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
            for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_checkpoints[ckb+dk] = h_row[dk];
        }
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_out[hb+dk] = h_row[dk];
    """
    if wRaw {
        source = sub1(source, "w_sh[dv]=w[base+dv];", "w_sh[dv]=wkv_decay(w[base+dv]);")
        header += wkvDecayHelpers
    }
    let kern = MLXFast.metalKernel(
        name: "wkv7_ckpt_fwd_H\(H)_T\(T)" + (wRaw ? "_wraw" : ""),
        inputNames: ["r","w","k","v","a","b","h_in"],
        outputNames: ["out","h_out","sa_out","h_checkpoints"],
        source: source, header: header
    )
    ckptFwdCache[key] = kern
    return kern
}

private func ckptBwdKernel(H: Int, T: Int, wRaw: Bool) -> MLXFastKernel {
    let key = "\(H)_\(T)" + (wRaw ? "_wraw" : "")
    if let k = ckptBwdCache[key] { return k }
    let N = T / WKV7_CHUNK
    var header = """
    constant uint HEAD_SIZE_C = \(WKV7_HEAD_SIZE);
    constant uint T_C         = \(T);
    constant uint CHUNK_C     = \(WKV7_CHUNK);
    constant uint N_CHUNKS_C  = \(N);
    constant uint H_C         = \(H);
    """
    // Из _get_ckpt_bwd (wkv7_checkpoint.py), с одним отличием: общих на
    // threadgroup копий входов шага (k_sh, v_sh, r_sh, w_sh, a_sh, b_sh,
    // dy_sh, sa_sh, dsa_sh) здесь НЕТ.
    //
    // Почему. Память threadgroup у Metal ограничена 32768 байтами, и считает
    // он её вдвое против объявленного (4096 float — уже предел, проверено
    // валидацией). Одна матрица обмена accum[64][64] занимает предел
    // целиком; девять векторов поверх давали 37376. Без валидации ядро
    // при этом ЗАПУСКАЕТСЯ и обычно считает верно, а портит память рядом —
    // отсюда срывы GPU на обучении настоящих моделей (CommandBuffer Hang /
    // PageFault, NaN в градиентах нижних слоёв; найдено 10.10 прогоном с
    // MTL_SHADER_VALIDATION=1).
    //
    // Чем заменены. Копии были не нужны по существу: k, v, r, w, a, b,
    // d_out, sa_fwd — входные буферы, их читает любой поток напрямую, а
    // dsa каждый поток читал только свой — это локальная переменная.
    // Значения и порядок операций те же, поэтому выход ПОБИТНО прежний
    // (сверено снимком до и после на четырёх формах). Заодно ушли два
    // барьера на шаг.
    var source = """
        uint dv = thread_position_in_threadgroup.x;
        uint bhi = threadgroup_position_in_grid.x;
        uint bi = bhi / H_C, hi = bhi % H_C;

        threadgroup float accum[HEAD_SIZE_C][HEAD_SIZE_C];

        float C_row[HEAD_SIZE_C], h_row[HEAD_SIZE_C];
        uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) C_row[dk] = d_h_out[hb+dk];

        for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
            uint ckb = ((bi*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C;
            for (uint dk=0; dk<HEAD_SIZE_C; dk++) h_row[dk] = h_ckpts[ckb+dk];

            for (int t=(int)CHUNK_C-1; t>=0; t--) {
                uint base = ((bi*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;

                float dy_dv = d_out[base+dv];
                for (uint dk=0; dk<HEAD_SIZE_C; dk++) C_row[dk] += dy_dv*r[base+dk];

                float dsa_dv=0, dv_val=0;
                for (uint dk=0; dk<HEAD_SIZE_C; dk++) {
                    dsa_dv += C_row[dk]*b[base+dk];
                    dv_val += C_row[dk]*k[base+dk];
                }
                dv_out[base+dv] = dv_val;

                for (uint dk=0; dk<HEAD_SIZE_C; dk++) accum[dv][dk] = dy_dv*h_row[dk];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float dr_val=0; for (uint s=0; s<HEAD_SIZE_C; s++) dr_val+=accum[s][dv];
                dr_out[base+dv] = dr_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sa_dv=sa_fwd[base+dv], v_dv=v[base+dv];
                for (uint dk=0; dk<HEAD_SIZE_C; dk++) {
                    float hp=(h_row[dk]-v_dv*k[base+dk]-sa_dv*b[base+dk])/w[base+dk];
                    accum[dv][dk]=C_row[dk]*hp; h_row[dk]=hp;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float dw_val=0; for (uint s=0; s<HEAD_SIZE_C; s++) dw_val+=accum[s][dv];
                dw_out[base+dv] = dw_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint dk=0; dk<HEAD_SIZE_C; dk++) accum[dv][dk]=C_row[dk]*v_dv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float dk_val=0; for (uint s=0; s<HEAD_SIZE_C; s++) dk_val+=accum[s][dv];
                dk_out[base+dv] = dk_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint dk=0; dk<HEAD_SIZE_C; dk++) accum[dv][dk]=dsa_dv*h_row[dk];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float da_val=0; for (uint s=0; s<HEAD_SIZE_C; s++) da_val+=accum[s][dv];
                da_out[base+dv] = da_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint dk=0; dk<HEAD_SIZE_C; dk++) accum[dv][dk]=sa_dv*C_row[dk];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float db_val=0; for (uint s=0; s<HEAD_SIZE_C; s++) db_val+=accum[s][dv];
                db_out[base+dv] = db_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint dk=0; dk<HEAD_SIZE_C; dk++)
                    C_row[dk] = C_row[dk]*w[base+dk] + dsa_dv*a[base+dk];
            }
        }
        for (uint dk=0; dk<HEAD_SIZE_C; dk++) dh_in_out[hb+dk] = C_row[dk];
    """
    if wRaw {
        // Общих копий входов здесь нет (см. выше): w читается в двух местах — оба
        // через ту же wkv_decay, что в прямом ядре (те же биты, иначе
        // реконструкция h_prev = (h − …)/w разойдётся); множитель цепного правила
        // dw/draw = −0.606531·w·σ(1−σ) — у строки dv.
        source = sub1(source, "/w[base+dk];", "/wkv_decay(w[base+dk]);")
        source = sub1(source, "C_row[dk]*w[base+dk] +", "C_row[dk]*wkv_decay(w[base+dk]) +")
        source = sub1(source, "dw_out[base+dv] = dw_val;",
                      "float _s = wkv_sig(w[base+dv]); float _w = metal::precise::exp(-0.606531f * _s); "
                      + "dw_out[base+dv] = dw_val * (-0.606531f * _w * (_s * (1.0f - _s)));")
        header += wkvDecayHelpers
    }
    let kern = MLXFast.metalKernel(
        name: "wkv7_ckpt_bwd_H\(H)_T\(T)" + (wRaw ? "_wraw" : ""),
        inputNames: ["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"],
        outputNames: ["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        source: source, header: header
    )
    ckptBwdCache[key] = kern
    return kern
}

private var ckptBwd2Cache: [String: MLXFastKernel] = [:]

/// Скалярное произведение четырьмя независимыми аккумуляторами (цепочка
/// зависимых FMA рвётся — ядро упирается в её латентность).
private func dot4(_ dst: String, _ a: (String) -> String, _ b: (String) -> String) -> String {
    var lines = ["float \(dst)0=0.0f,\(dst)1=0.0f,\(dst)2=0.0f,\(dst)3=0.0f;",
                 "for (uint j=0; j<HEAD_SIZE_C; j+=4) {"]
    for u in 0 ..< 4 { lines.append("    \(dst)\(u) += \(a("j+\(u)")) * \(b("j+\(u)"));") }
    lines.append("}")
    lines.append("float \(dst) = (\(dst)0+\(dst)1)+(\(dst)2+\(dst)3);")
    return lines.joined(separator: "\n                ")
}

/// Обратное ядро по схеме ядра Бо Пэна (RWKV-CUDA/rwkv7_fast_fused); порт
/// `_get_ckpt_bwd_v2` из rwkv-metal.
///
/// Прежнее ядро держит СТРОКУ состояния, как прямое, и потому считает
/// dr / dw / dk / da / db МЕЖПОТОКОВЫМИ редукциями: пять обменов через
/// threadgroup на шаг времени, каждый — запись матрицы 64×64 и два барьера.
/// Здесь поток держит КОЛОНКУ: stT[j] = h[j][i]. Тогда все пять величин —
/// скалярные произведения внутри потока с общими векторами шага, а
/// межпотоковый обмен остаётся один (dSb, нужен для da). Пять произведений
/// идут одним проходом по j: порознь они читали три регистровых массива по
/// пять раз.
///
/// Математика та же, порядок сложения другой: с прежним ядром сходится до
/// ~1e-5 (fp32). Память threadgroup: 9 × 64 float = 2304 байта.
private func ckptBwdKernelV2(H: Int, T: Int, wRaw: Bool) -> MLXFastKernel {
    let key = "\(H)_\(T)" + (wRaw ? "_wraw" : "")
    if let k = ckptBwd2Cache[key] { return k }
    let N = T / WKV7_CHUNK
    var header = """
    constant uint HEAD_SIZE_C = \(WKV7_HEAD_SIZE);
    constant uint T_C         = \(T);
    constant uint CHUNK_C     = \(WKV7_CHUNK);
    constant uint N_CHUNKS_C  = \(N);
    constant uint H_C         = \(H);
    """
    let dr = dot4("dr", { "stT[\($0)]" }, { "dy_sh[\($0)]" })
    let da = dot4("da", { "stT[\($0)]" }, { "dsb_sh[\($0)]" })
    var source = """
        uint i    = thread_position_in_threadgroup.x;
        uint bhi  = threadgroup_position_in_grid.x;
        uint bidx = bhi / H_C, hi = bhi % H_C;

        threadgroup float r_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
        threadgroup float v_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
        threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C];
        threadgroup float dsb_sh[HEAD_SIZE_C];

        // stT — колонка i состояния; dst — строка i градиента по состоянию,
        // dstT — его же колонка: dv / dSb берутся по строке, dw / dk / db — по колонке.
        float stT[HEAD_SIZE_C], dst[HEAD_SIZE_C], dstT[HEAD_SIZE_C];

        uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
        uint hrow  = hbase + i*HEAD_SIZE_C;
        for (uint j=0; j<HEAD_SIZE_C; j++) {
            dst[j]  = d_h_out[hrow + j];
            dstT[j] = d_h_out[hbase + j*HEAD_SIZE_C + i];
        }

        for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
            uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
            for (uint j=0; j<HEAD_SIZE_C; j++)
                stT[j] = h_ckpts[ckb + j*HEAD_SIZE_C + i];

            for (int t=(int)CHUNK_C-1; t>=0; t--) {
                uint base = ((bidx*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;

                r_sh[i]=r[base+i]; w_sh[i]=w[base+i]; k_sh[i]=k[base+i];
                v_sh[i]=v[base+i]; a_sh[i]=a[base+i]; b_sh[i]=b[base+i];
                dy_sh[i]=d_out[base+i]; sa_sh[i]=sa_fwd[base+i];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float ri=r_sh[i], wi=w_sh[i], ki=k_sh[i];
                float ai=a_sh[i], bb=b_sh[i], dyi=dy_sh[i];

                // dr[i] = sum_j h[j][i]*dy[j] — состояние ДО реконструкции
                \(dr)
                dr_out[base+i] = dr;

                // h_prev[j][i] = (h[j][i] - v[j]*k[i] - sa[j]*b[i]) / w[i]
                float iwi = 1.0f/wi;
                for (uint j=0; j<HEAD_SIZE_C; j++) {
                    stT[j]   = (stT[j] - v_sh[j]*ki - sa_sh[j]*bb) * iwi;
                    dst[j]  += dyi*r_sh[j];
                    dstT[j] += ri*dy_sh[j];
                }

                float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
                float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
                for (uint j=0; j<HEAD_SIZE_C; j+=2) {
                    float tA=dstT[j],   tB=dstT[j+1];
                    float sA=stT[j],    sB=stT[j+1];
                    float uA=dst[j],    uB=dst[j+1];
                    dw0  += tA*sA;         dw1  += tB*sB;
                    dkv0 += tA*v_sh[j];    dkv1 += tB*v_sh[j+1];
                    db0  += tA*sa_sh[j];   db1  += tB*sa_sh[j+1];
                    dvv0 += uA*k_sh[j];    dvv1 += uB*k_sh[j+1];
                    dsb0 += uA*b_sh[j];    dsb1 += uB*b_sh[j+1];
                }
                float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1;
                float db=db0+db1, dsb=dsb0+dsb1;
                dw_out[base+i] = dw;
                dk_out[base+i] = dkv;
                dv_out[base+i] = dvv;
                db_out[base+i] = db;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dsb_sh[i] = dsb;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // единственная межпотоковая величина: da[i] = sum_j h_prev[j][i]*dSb[j]
                \(da)
                da_out[base+i] = da;

                for (uint j=0; j<HEAD_SIZE_C; j++) {
                    dst[j]  = dst[j]*w_sh[j] + dsb*a_sh[j];
                    dstT[j] = dstT[j]*wi + ai*dsb_sh[j];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint j=0; j<HEAD_SIZE_C; j++) dh_in_out[hrow + j] = dst[j];
    """
    if wRaw {
        // тот же w, что в прямом ядре, и множитель dw/draw (как _W_RAW_LOAD в rwkv-metal)
        source = sub1(source, "w_sh[i]=w[base+i];",
                      "float _s = wkv_sig(w[base+i]); float _w = metal::precise::exp(-0.606531f * _s); "
                      + "w_sh[i] = _w; float wfac = -0.606531f * _w * (_s * (1.0f - _s));")
        source = sub1(source, "dw_out[base+i] = dw;", "dw_out[base+i] = dw * wfac;")
        header += wkvDecayHelpers
    }
    let kern = MLXFast.metalKernel(
        name: "wkv7_ckpt_bwd2_H\(H)_T\(T)" + (wRaw ? "_wraw" : ""),
        inputNames: ["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"],
        outputNames: ["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        source: source, header: header
    )
    ckptBwd2Cache[key] = kern
    return kern
}

// ── Обратное ядро v3 (31.12, порт `_get_ckpt_bwd_v3` из rwkv-metal 0.5.1) ─────
//
// v2 держит на поток три массива по 64 float (stT, dst, dstT) и упирается в
// регистры: в rwkv-metal gpudebug показал 96 регистров (предел), сброс 800
// байт на поток, ALU 4.7 %. Здесь столбец i делят P соседних линий ОДНОЙ
// SIMD-группы (tid = i·P + q), у каждой — свои JN = 64/P элементов. Скалярные
// произведения — частичная сумма и `simd_shuffle_xor` по P линиям: без
// threadgroup-памяти и лишних барьеров. Входы шага грузит и выходы пишет линия
// q == 0; скаляры столбца (r[i], w[i], …) читаются из threadgroup в месте
// использования, без копий в регистры (−3.7 % в rwkv-metal, побитно то же).
// Барьер ПЕРЕД записью dsb_sh не нужен: прошлый шаг дочитал dsb_sh до своего
// последнего барьера.
//
// Числа: меняется только порядок сложения (в rwkv-metal к v2 ~2.5e-7 от
// максимума); прямой проход не тронут — согласие с замороженным ядром
// (WKV7StateTests) остаётся побитным. P = 4 лучше всего на M4 (rwkv-metal:
// P = 2 медленнее на 18–21 %, 8 — на 13 %).
private var ckptBwd3Cache: [String: MLXFastKernel] = [:]

/// x += simd_shuffle_xor(x, o) по o = P/2 … 1: после — сумма P линий у каждой.
private func xorReduce(_ x: String, _ P: Int) -> String {
    var out = "", o = P >> 1
    while o >= 1 { out += "\n            \(x) += simd_shuffle_xor(\(x), \(o)u);"; o >>= 1 }
    return out
}

/// Скалярное произведение части столбца (два аккумулятора) и сведение по P линиям.
private func dotV3(_ dst: String, _ ea: (String) -> String, _ eb: (String) -> String, _ P: Int) -> String {
    "            float \(dst);\n"
    + "            { float _a0=0.0f, _a1=0.0f;\n"
    + "              for (uint jj=0; jj<JN_C; jj+=2) {\n"
    + "                  _a0 += \(ea("jj"))*\(eb("j0+jj"));\n"
    + "                  _a1 += \(ea("jj+1"))*\(eb("j0+jj+1")); }\n"
    + "              \(dst) = _a0 + _a1; }" + xorReduce(dst, P)
}

private func ckptBwdKernelV3(H: Int, T: Int, P: Int, wRaw: Bool) -> MLXFastKernel {
    precondition([2, 4, 8, 16].contains(P), "P обратного ядра v3: 2, 4, 8 или 16, а не \(P)")
    let key = "\(H)_\(T)_P\(P)" + (wRaw ? "_wraw" : "")
    if let k = ckptBwd3Cache[key] { return k }
    let N = T / WKV7_CHUNK
    var header = """
    constant uint HEAD_SIZE_C = \(WKV7_HEAD_SIZE);
    constant uint T_C         = \(T);
    constant uint CHUNK_C     = \(WKV7_CHUNK);
    constant uint N_CHUNKS_C  = \(N);
    constant uint H_C         = \(H);
    constant uint P_C         = \(P);
    constant uint JN_C        = \(WKV7_HEAD_SIZE / P);
    """
    let dr = dotV3("dr", { "stT[\($0)]" }, { "dy_sh[\($0)]" }, P)
    let da = dotV3("da", { "stT[\($0)]" }, { "dsb_sh[\($0)]" }, P)
    let red5 = ["dw", "dkv", "dvv", "db", "dsb"].map { xorReduce($0, P) }.joined()
    var source = """
        // поток tid: столбец i = tid / P_C, его часть j0..j0+JN_C-1 (q = tid % P_C)
        uint tid  = thread_position_in_threadgroup.x;
        uint i    = tid / P_C, q = tid % P_C;
        uint j0   = q * JN_C;
        uint bhi  = threadgroup_position_in_grid.x;
        uint bidx = bhi / H_C, hi = bhi % H_C;

        threadgroup float r_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
        threadgroup float v_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
        threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C], dsb_sh[HEAD_SIZE_C];
        threadgroup float wf_sh[HEAD_SIZE_C];

        // stT[jj] = h[j0+jj][i], dst[jj] = dS[i][j0+jj], dstT[jj] = dS[j0+jj][i]
        float stT[JN_C], dst[JN_C], dstT[JN_C];
        uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
        uint hrow  = hbase + i*HEAD_SIZE_C;
        for (uint jj=0; jj<JN_C; jj++) {
            dst[jj]  = d_h_out[hrow + j0 + jj];
            dstT[jj] = d_h_out[hbase + (j0+jj)*HEAD_SIZE_C + i];
        }
        for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
            uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
            for (uint jj=0; jj<JN_C; jj++) stT[jj] = h_ckpts[ckb + (j0+jj)*HEAD_SIZE_C + i];
            for (int t=(int)CHUNK_C-1; t>=0; t--) {
                uint base = ((bidx*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;
                if (q == 0) {
                    r_sh[i]=r[base+i]; w_sh[i]=w[base+i]; k_sh[i]=k[base+i];
                    v_sh[i]=v[base+i]; a_sh[i]=a[base+i]; b_sh[i]=b[base+i];
                    dy_sh[i]=d_out[base+i]; sa_sh[i]=sa_fwd[base+i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // dr[i] = sum_j h[j][i]*dy[j] — состояние ДО реконструкции
    \(dr)
                if (q == 0) dr_out[base+i] = dr;

                // h_prev[j][i] = (h[j][i] - v[j]*k[i] - sa[j]*b[i]) / w[i]
                float iwi = 1.0f/w_sh[i];
                for (uint jj=0; jj<JN_C; jj++) {
                    uint j = j0 + jj;
                    stT[jj]   = (stT[jj] - v_sh[j]*k_sh[i] - sa_sh[j]*b_sh[i]) * iwi;
                    dst[jj]  += dy_sh[i]*r_sh[j];
                    dstT[jj] += r_sh[i]*dy_sh[j];
                }
                float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
                float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
                for (uint jj=0; jj<JN_C; jj+=2) {
                    uint j = j0 + jj;
                    float tA=dstT[jj], tB=dstT[jj+1], sA=stT[jj], sB=stT[jj+1];
                    float uA=dst[jj],  uB=dst[jj+1];
                    dw0  += tA*sA;         dw1  += tB*sB;
                    dkv0 += tA*v_sh[j];    dkv1 += tB*v_sh[j+1];
                    db0  += tA*sa_sh[j];   db1  += tB*sa_sh[j+1];
                    dvv0 += uA*k_sh[j];    dvv1 += uB*k_sh[j+1];
                    dsb0 += uA*b_sh[j];    dsb1 += uB*b_sh[j+1];
                }
                float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1, db=db0+db1, dsb=dsb0+dsb1;\(red5)
                if (q == 0) {
                    dw_out[base+i] = dw;
                    dk_out[base+i] = dkv; dv_out[base+i] = dvv; db_out[base+i] = db;
                    dsb_sh[i] = dsb;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // da[i] = sum_j h_prev[j][i]*dSb[j]
    \(da)
                if (q == 0) da_out[base+i] = da;

                for (uint jj=0; jj<JN_C; jj++) {
                    uint j = j0 + jj;
                    dst[jj]  = dst[jj]*w_sh[j] + dsb*a_sh[j];
                    dstT[jj] = dstT[jj]*w_sh[i] + a_sh[i]*dsb_sh[j];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + j0 + jj] = dst[jj];
    """
    if wRaw {
        // тот же w, что в прямом ядре, и множитель dw/draw (как у v2); пишет линия q == 0
        source = sub1(source, "w_sh[i]=w[base+i];",
                      "float _s = wkv_sig(w[base+i]); float _w = metal::precise::exp(-0.606531f * _s); "
                      + "w_sh[i] = _w; wf_sh[i] = -0.606531f * _w * (_s * (1.0f - _s));")
        source = sub1(source, "dw_out[base+i] = dw;", "dw_out[base+i] = dw * wf_sh[i];")
        header += wkvDecayHelpers
    }
    let kern = MLXFast.metalKernel(
        name: "wkv7_ckpt_bwd3_H\(H)_T\(T)_P\(P)" + (wRaw ? "_wraw" : ""),
        inputNames: ["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"],
        outputNames: ["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        source: source, header: header
    )
    ckptBwd3Cache[key] = kern
    return kern
}

/// Обратное ядро v3 (столбец делят `wkv7BackwardV3P` линий SIMD-группы) — по
/// умолчанию; false — `wkv7BackwardV2` решает между v2 и прежним. Читается на
/// каждый вызов VJP: A/B в одном процессе.
public nonisolated(unsafe) var wkv7BackwardV3 = true
/// Сколько линий делят столбец состояния в обратном ядре v3 (2, 4, 8, 16).
public nonisolated(unsafe) var wkv7BackwardV3P = 4

/// Обратное ядро обучаемого WKV: true — по схеме Бо Пэна (`ckptBwdKernelV2`),
/// false — прежнее. Читается на каждый вызов VJP: A/B в одном процессе.
public nonisolated(unsafe) var wkv7BackwardV2 = true

/// Держать выходы прямого ядра (sa и чекпоинты состояния) до обратного
/// прохода — true, либо пересчитывать прямое ядро внутри VJP — false.
///
/// Пересчёт — лишний запуск прямого ядра на слой и шаг. Держать — дешевле по
/// времени, но sa [B,T,H,S] и чекпоинты [B,H,T/16,S,S] живут до обратного
/// прохода: ~40 КБ на токен и слой при H = 32. Под блочным чекпоинтом
/// (`useBlockCheckpoint`) слой в обратном проходе живёт один, и это ничего не
/// стоит; без него на длинной последовательности набегает (T = 2048, 24 слоя
/// — ~2 ГБ), тогда выгоднее false. В rwkv-metal выходы держатся всегда.
public nonisolated(unsafe) var wkv7KeepForwardOutputs = true

/// Сколько раз поставлено в граф прямое ядро обучаемого WKV (счётчик для
/// тестов: при удержании выходов — один запуск на вызов, при пересчёте — два).
public nonisolated(unsafe) var wkv7TrainForwardLaunches = 0
/// Сколько из них — с СЫРЫМ затуханием (`wRaw`). Числа у сырого пути те же, что
/// у w в fp32 операциями MLX, поэтому потеря пути видна только этим счётчиком.
public nonisolated(unsafe) var wkv7TrainRawLaunches = 0

// Дифференцируемый WKV-7 на весь T с ЯВНЫМ граничным состоянием.
// Входы [B,T,H,D], hIn [B,H,D,D] (nil ⇒ нули). Возвращает (out, hOut).
//
// Дифференцируемо и по hIn: backward-ядро уже считает dh_in_out, здесь он
// доходит до вызывающего, а не отбрасывается. Это то, что позволяет учить
// голову ПОВЕРХ кэшированного состояния (реранкер) и тюнить само состояние.
//
// hOut — второй выход, поэтому котангентов два: [d_out, d_h_out]. Если
// вызывающий не использует hOut, MLX подаёт нулевой d_h_out, и результат
// совпадает с прежним поведением.
//
// ВАЖНО: T обязана делиться на WKV7_CHUNK. Ядро считает N = T/CHUNK целочисленно,
// поэтому некратный T молча обработал бы меньше токенов — precondition делает
// это громким. (Python добивает T паддингом в _pad_to_chunk; здесь паддинг
// остаётся на стороне вызывающего, как и было.)
//
// wRaw: `w` — СЫРОЕ значение затухания (до exp(−e^−½·σ(·))), w и его
// производную считает ядро в fp32; градиент по `w` — по сырому значению.
// Паддинг на стороне вызывающего — сырым `WKV7_W_RAW_PAD`, а не единицей.
public func wkv7TrainWithState(
    _ r: MLXArray, _ w: MLXArray, _ k: MLXArray, _ v: MLXArray,
    _ a: MLXArray, _ b: MLXArray, _ hIn: MLXArray? = nil, wRaw: Bool = false
) -> (MLXArray, MLXArray) {
    let B = r.shape[0], T = r.shape[1], H = r.shape[2], D = r.shape[3]
    precondition(T % WKV7_CHUNK == 0,
                 "T (\(T)) должна делиться на CHUNK \(WKV7_CHUNK)")
    precondition(D == WKV7_HEAD_SIZE,
                 "D (\(D)) должен равняться HEAD_SIZE \(WKV7_HEAD_SIZE)")
    let h0 = hIn ?? MLXArray.zeros([B, H, D, D], dtype: .float32)
    precondition(h0.shape == [B, H, D, D],
                 "hIn \(h0.shape) должен быть [B,H,D,D] = [\(B),\(H),\(D),\(D)]")

    let N = T / WKV7_CHUNK

    func forwardKernel(_ ins: [MLXArray]) -> [MLXArray] {
        wkv7TrainForwardLaunches += 1
        if wRaw { wkv7TrainRawLaunches += 1 }
        return ckptFwdKernel(H: H, T: T, wRaw: wRaw)(
            ins, grid: (B*H, D, 1), threadGroup: (1, D, 1),
            outputShapes: [[B,T,H,D],[B,H,D,D],[B,T,H,D],[B,H,N,D,D]],
            outputDTypes: [.float32,.float32,.float32,.float32]
        )
    }

    // ВХОДЫ ОБОИХ ЯДЕР — СТРОГО fp32.
    //
    // MLX строит исходник пользовательского ядра из ТИПОВ входов, а
    // кеширует библиотеку по ИМЕНИ. Одно имя с другими типами — для него
    // «исходник сменился»: старая библиотека и её конвейер освобождаются
    // НЕМЕДЛЕННО (Device::clear_library), хотя уже закодированные, но ещё
    // не исполненные запуски в командном буфере на них ссылаются. Примелы
    // слоя 0 приходят в типе параметров (bf16 / fp16), а слоёв выше — в
    // fp32 (выход WKV), и на обратном проходе ядро слоя 0 выбивало конвейер
    // из-под ядра слоя 1: недетерминированные NaN в градиентах r/k/v слоя 1
    // и всего слоя 0 и срывы GPU (найдено 10.10).
    func backward(_ primals: [MLXArray], saFwd: MLXArray, hCkpts: MLXArray,
                  dOut: MLXArray, dHOut: MLXArray?) -> [MLXArray] {
        let dH = dHOut?.asType(.float32) ?? MLXArray.zeros([B, H, D, D], dtype: .float32)
        let P = wkv7BackwardV3 ? wkv7BackwardV3P : 1
        let kern = wkv7BackwardV3 ? ckptBwdKernelV3(H: H, T: T, P: P, wRaw: wRaw)
                 : wkv7BackwardV2 ? ckptBwdKernelV2(H: H, T: T, wRaw: wRaw)
                                  : ckptBwdKernel(H: H, T: T, wRaw: wRaw)
        return kern(
            primals[0 ..< 6].map { $0.asType(.float32) } + [hCkpts, saFwd, dOut.asType(.float32), dH],
            grid: (B*H*D*P, 1, 1), threadGroup: (D*P, 1, 1),
            outputShapes: Array(repeating: [B,T,H,D], count: 6) + [[B,H,D,D]],
            outputDTypes: Array(repeating: DType.float32, count: 7)
        )
    }

    if RWKVAblation.skipWKVBackward || !wkv7KeepForwardOutputs {
        // Пересчёт прямого ядра внутри VJP: Swift-овский VJP { primals,
        // cotangents } не получает выходов прямого прохода, а sa и чекпоинты
        // состояния обратному ядру нужны.
        let fn = CustomFunction {
            Forward { inp in
                let o = forwardKernel(inp.map { $0.asType(.float32) })
                return [o[0], o[1]]           // out, h_out; sa/ckpts — внутренние
            }
            VJP { primals, cotangents in
                if RWKVAblation.skipWKVBackward {                 // только замер, см. RWKVAblation
                    return primals.map { MLXArray.zeros($0.shape, dtype: $0.dtype) }
                }
                let f = forwardKernel(primals.map { $0.asType(.float32) })
                let g = backward(primals, saFwd: f[2], hCkpts: f[3], dOut: cotangents[0],
                                 dHOut: cotangents.count > 1 ? cotangents[1] : nil)
                // argnums Swift игнорирует ⇒ градиенты по ВСЕМ семи примелам
                // по порядку, включая dh_in (g[6]).
                return zip(g, primals).map { $0.asType($1.dtype) }
            }
        }
        let out = fn([r, w, k, v, a, b, h0])
        return (out[0], out[1])
    }

    // Выходы прямого ядра держатся до обратного прохода — без пересчёта.
    //
    // Обход того, что VJP в Swift не видит выходов Forward: прямое ядро
    // считается СНАРУЖИ дифференцируемой функции, на входах под stopGradient
    // (для автограда его выходы — константы, VJP у ядра не спрашивают), а
    // сама функция принимает их дополнительными входами и пропускает out и
    // h_out как есть. VJP тогда находит sa и чекпоинты среди своих примелов.
    // Градиент идёт только по первым семи входам: остальные четыре от
    // примелов дифференцирования не зависят, и MLX их котангенты не берёт.
    let f = forwardKernel([r, w, k, v, a, b, h0].map { stopGradient($0.asType(.float32)) })
    let fn = CustomFunction {
        Forward { inp in [stopGradient(inp[7]), stopGradient(inp[8])] }
        VJP { primals, cotangents in
            let g = backward(primals, saFwd: primals[9], hCkpts: primals[10], dOut: cotangents[0],
                             dHOut: cotangents.count > 1 ? cotangents[1] : nil)
            return zip(g, primals).map { $0.asType($1.dtype) }
                + primals[7...].map { MLXArray.zeros($0.shape, dtype: $0.dtype) }
        }
    }
    let out = fn([r, w, k, v, a, b, h0, f[0], f[1], f[2], f[3]])
    return (out[0], out[1])
}

// Совместимая обёртка: нулевое начальное состояние, конечное отбрасывается.
// Использовать ТОЛЬКО в обучаемых слоях (frozen — через wkv7Forward).
public func wkv7Train(_ r: MLXArray, _ w: MLXArray, _ k: MLXArray,
               _ v: MLXArray, _ a: MLXArray, _ b: MLXArray, wRaw: Bool = false) -> MLXArray {
    wkv7TrainWithState(r, w, k, v, a, b, nil, wRaw: wRaw).0
}
