#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 cases50.json 自洽性：用参考实现复算 50 个 y_shape。

用法:
    python3 verify_spec.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference_np import impl

CASES = os.path.join(HERE, "..", "data", "cases50.json")

NP_DTYPE = {
    "float32": np.float32, "float16": np.float16,
    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
    "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
    "uint64": np.uint64,
}


def dtype_of(name):
    if name == "bfloat16":
        from ml_dtypes import bfloat16
        return bfloat16
    return NP_DTYPE[name]


def main():
    cases = json.load(open(CASES))
    print(f"测点数: {len(cases)}")
    print(f"可见  : {[c['case'] for c in cases if c['visible']]}")
    print(f"隐藏数: {sum(1 for c in cases if not c['visible'])}")
    print()

    bad = []
    for c in cases:
        xs = tuple(c["x_shape"]) if c["x_shape"] else ()
        n = int(np.prod(xs)) if xs else 1
        try:
            x = np.arange(n, dtype=np.float64).reshape(xs)
            y = impl(x, c["perm"], c["shape"], c["transpose_first"])
        except Exception as e:
            bad.append((c["case"], f"EXC {type(e).__name__}: {e}"[:80]))
            continue
        got = list(np.asarray(y).shape)
        exp = list(c["y_shape"])
        if got != exp:
            bad.append((c["case"], f"y_shape got {got} exp {exp}"))

        # 附带校验元素数
        if c["elements"] != n:
            bad.append((c["case"], f"elements {n} != 声明 {c['elements']}"))

    print("-" * 60)
    if bad:
        print(f"✗ 不一致 {len(bad)} 处:")
        for b in bad:
            print(f"  case {b[0]:>2}: {b[1]}")
        return 1
    print("✓ 50/50 y_shape 与 reference 复算一致")
    print("✓ 50/50 elements 与声明一致")
    total = sum(c["elements"] for c in cases)
    print(f"  总元素: {total:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
