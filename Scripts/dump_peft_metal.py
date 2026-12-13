#!/usr/bin/env python3
"""
Обмен состоянием RWKV-PEFT (.pth) с rwkv-metal 0.5.0 (model/official_state.py) —
эталон для PEFTStateMetalTests (13.12).

Пишет в .testdata:
  peft_metal_fp32.pth, peft_metal_bf16.pth -- save_official_state свёртки промпта
                                              (World 0.1B, модель в fp32, сдвиги отброшены)
  peft_metal_ref.safetensors               -- ids [64] int32, wkv [L, 1, H, S, S] fp32
С --check-swift читает .testdata/peft_swift_fp32.pth (пишет PEFTStateMetalTests,
exportPEFT того же wkv) через load_official_state и сверяет побитно.

    cd ~/Develop/rwkv-metal
    .venv/bin/python ~/Develop/SwiftRWKV/Scripts/dump_peft_metal.py [--check-swift]
"""
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Develop/rwkv-metal"))
from rwkv_metal.model.convert import load_pretrained                       # noqa: E402
from rwkv_metal.model.initial_state import fold_prompt                     # noqa: E402
from rwkv_metal.model.official_state import load_official_state, save_official_state  # noqa: E402

T = os.path.expanduser("~/Develop/SwiftRWKV/.testdata/")
PTH = T + "RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth"


def main():
    if "--check-swift" in sys.argv:
        ref = mx.load(T + "peft_metal_ref.safetensors")
        got = load_official_state(T + "peft_swift_fp32.pth")
        ok = mx.array_equal(got.wkv, ref["wkv"]).item()
        print("файл Swift (exportPEFT) в rwkv-metal:", "побитно равен" if ok else "РАСХОДИТСЯ",
              got.wkv.shape, "сдвиги нулевые:", mx.abs(got.tmix_shift).max().item() == 0)
        sys.exit(0 if ok else 1)
    m = load_pretrained(PTH, verbose=False)[0]
    m.set_dtype("float32")
    rs = np.random.RandomState(13)
    ids = rs.randint(1, 60000, size=64).astype(np.int32)
    st = fold_prompt(m, ids.tolist())
    for dt in ("float32", "bfloat16"):
        save_official_state(T + f"peft_metal_{'fp32' if dt == 'float32' else 'bf16'}.pth", st,
                            dtype=dt, allow_drop_shifts=True)
    mx.save_safetensors(T + "peft_metal_ref.safetensors", {"ids": mx.array(ids), "wkv": st.wkv.astype(mx.float32)})
    print("записано: peft_metal_{fp32,bf16}.pth, peft_metal_ref.safetensors; wkv", st.wkv.shape,
          "норма", mx.sqrt((st.wkv.astype(mx.float32) ** 2).sum()).item())


if __name__ == "__main__":
    main()
