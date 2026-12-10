#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 data/cases50.json 生成 50 组测点输入 + golden 输出。

每个测点目录结构（与平台 /input/N、/output/N、golden 一致）：

    out/<case>/
        meta.json        # 该点的完整参数（dtype/shape/perm/tf/rtol/atol）
        input/x.bin      # 原始字节，按 dtype 打包
        golden/y.bin     # 参考实现输出字节

用法:
    python3 gen_cases.py --out ./cases --seed 42
    python3 gen_cases.py --out ./cases --only 0,1,2      # 只生成指定点
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_np import impl

try:
    from ml_dtypes import bfloat16 as BF16
except ImportError:
    BF16 = None

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "..", "data", "cases50.json")

# 平台 case.json 里实测出现过的取值范围；未在 50 点清单中给出的按 dtype 取默认
DEFAULT_RANGE = {
    "float32": (-10.0, 10.0),
    "float16": (-10.0, 10.0),
    "bfloat16": (-10.0, 10.0),
    "int8": (-128, 127),
    "int16": (-32768, 32767),
    "int32": (-2**31, 2**31 - 1),
    "int64": (-2**63, 2**63 - 1),
    "uint8": (0, 255),
    "uint16": (0, 65535),
    "uint32": (0, 2**32 - 1),
    "uint64": (0, 2**64 - 1),
}

NP_DTYPE = {
    "float32": np.float32,
    "float16": np.float16,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
}


def dtype_of(name):
    """bfloat16 走 ml_dtypes，其余走 numpy 原生。"""
    if name == "bfloat16":
        if BF16 is None:
            raise RuntimeError("需要 ml_dtypes 才能生成 bfloat16 数据")
        return BF16
    return NP_DTYPE[name]


def make_input(case, rng):
    dt = dtype_of(case["dtype"])
    xs = tuple(case["x_shape"]) if case["x_shape"] else ()
    n = int(np.prod(xs)) if xs else 1
    lo, hi = DEFAULT_RANGE[case["dtype"]]
    name = case["dtype"]
    if name.startswith(("float", "bfloat")):
        a = rng.uniform(lo, hi, n).astype(np.float32).astype(dt)
    elif name == "uint64":
        # 2^64-1 超出 int64 上界，直接取原始 64 bit
        a = rng.integers(0, 2**63 - 1, n, dtype=np.int64).astype(np.uint64) \
            * np.uint64(2)
    elif name == "int64":
        a = rng.integers(-(2**62), 2**62, n, dtype=np.int64).astype(dt)
    else:
        a = rng.integers(lo, hi, n, dtype=np.int64).astype(dt)
    return a.reshape(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./cases")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", help="逗号分隔的 case 号")
    a = ap.parse_args()

    cases = json.load(open(CASES))
    only = set(int(x) for x in a.only.split(",")) if a.only else None

    total = 0
    for c in cases:
        if only and c["case"] not in only:
            continue
        d = os.path.join(a.out, str(c["case"]))
        os.makedirs(os.path.join(d, "input"), exist_ok=True)
        os.makedirs(os.path.join(d, "golden"), exist_ok=True)

        # 每点独立 RNG 流，保证可复现且互不干扰
        rng = np.random.default_rng(a.seed + c["case"])
        x = make_input(c, rng)
        y = impl(x, c["perm"], c["shape"], c["transpose_first"])

        open(os.path.join(d, "input", "x.bin"), "wb").write(
            np.asarray(x).tobytes())
        open(os.path.join(d, "golden", "y.bin"), "wb").write(
            np.asarray(y).tobytes())
        json.dump(c, open(os.path.join(d, "meta.json"), "w"),
                  ensure_ascii=False, indent=1)
        total += 1
    print(f"[+] 生成 {total} 个测点 → {a.out}")


if __name__ == "__main__":
    main()
