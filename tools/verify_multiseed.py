#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""防过拟合多 Seed + 单调唯一索引 + 极值 50×4=200 次真机正确性闸门。

不修改只读的 ./cases 目录，在临时目录生成 4 组严苛测试集并全部在 910B4 真机跑完验真：
  1. monotonic_idx : 唯一单调索引 0,1,2,...（100% 抓出任意 1 元素的地址/stride 错位！）
  2. seed_1337     : 独立随机种子 #2
  3. seed_2026     : 独立随机种子 #3
  4. extremes      : 全零 / 极值 / 负边界 / 交替正负（防 NaN/符号/UB 残留污染）

用法:
  source env.sh
  python3 tools/verify_multiseed.py --code-dir /opt/atomgit/confusiontransposeD
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from gen_cases import DEFAULT_RANGE, dtype_of, make_input  # noqa: E402
from judge_npu import (  # noqa: E402
    CASES_SPEC, build_env_for_opp, run_batch, verify_case_output,
)
from reference_np import impl  # noqa: E402


def make_regime_input(case, regime):
    dt = dtype_of(case["dtype"])
    name = case["dtype"]
    xs = tuple(case["x_shape"]) if case["x_shape"] else ()
    n = int(np.prod(xs)) if xs else 1

    if regime == "monotonic_idx":
        idx = np.arange(n, dtype=np.int64)
        if name == "int8":
            arr = ((idx % 251) - 125).astype(np.int8)
        elif name == "uint8":
            arr = (idx % 251).astype(np.uint8)
        elif name == "int16":
            arr = ((idx % 60000) - 30000).astype(np.int16)
        elif name == "uint16":
            arr = (idx % 60000).astype(np.uint16)
        elif name in ("float16", "bfloat16"):
            # 用 0.25 步长 + 低周期确保 fp16/bf16 精确可表示且相邻不重
            arr = (((idx % 1024) - 512) * 0.25).astype(np.float32).astype(dt)
        elif name == "float32":
            arr = (idx.astype(np.float32) * 0.5 - 100.0).astype(np.float32)
        elif name == "uint64":
            arr = (idx.astype(np.uint64) * np.uint64(1315423911) + np.uint64(7))
        elif name == "int64":
            arr = (idx.astype(np.int64) * np.int64(1000003) - np.int64(500000))
        else:
            arr = idx.astype(dt)
        return arr.reshape(xs)

    if regime == "extremes":
        lo, hi = DEFAULT_RANGE[name]
        if name.startswith(("float", "bfloat")):
            vals = np.array([0.0, -0.0, 1.0, -1.0, 1e-4, -1e-4, 1e3, -1e3, 3.14159, -2.71828], dtype=np.float32)
            arr = np.resize(vals, n).astype(dt)
        elif name == "uint64":
            vals = np.array([0, 1, 2**32 - 1, 2**63, 2**64 - 1], dtype=np.uint64)
            arr = np.resize(vals, n)
        elif name == "int64":
            vals = np.array([0, 1, -1, 2**31, -(2**31), 2**62, -(2**62)], dtype=np.int64)
            arr = np.resize(vals, n)
        else:
            vals = np.array([0, 1, lo, hi, (lo + hi) // 2], dtype=np.int64).astype(dt)
            arr = np.resize(vals, n)
        return arr.reshape(xs)

    seed = int(regime.split("_")[1])
    rng = np.random.default_rng(seed + case["case"])
    return make_input(case, rng)


def main():
    ap = argparse.ArgumentParser(description="Multi-seed + monotonic-index + extremes 50x4 NPU correctness gate")
    ap.add_argument("--code-dir", default=os.path.join(ROOT, "code"))
    ap.add_argument("--runner-bin", default=os.path.join(ROOT, "runner", "build", "npu_runner"))
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    ap.add_argument("--regimes", default="monotonic_idx,seed_1337,seed_2026,extremes")
    ap.add_argument("--only", help="仅验证指定 case 逗号列表")
    args = ap.parse_args()

    all_cases = json.load(open(CASES_SPEC, "r", encoding="utf-8"))
    only = set(int(x) for x in args.only.split(",")) if args.only else None
    cases = [c for c in all_cases if (only is None or c["case"] in only)]
    env, _ = build_env_for_opp(args.code_dir)

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    tmp_root = tempfile.mkdtemp(prefix="ctd_multiseed_")
    total_checks = 0
    total_fail = 0
    t0 = time.perf_counter()
    try:
        for reg in regimes:
            rdir = os.path.join(tmp_root, reg)
            for c in cases:
                cid = c["case"]
                cdir = os.path.join(rdir, str(cid))
                os.makedirs(os.path.join(cdir, "input"), exist_ok=True)
                os.makedirs(os.path.join(cdir, "golden"), exist_ok=True)
                os.makedirs(os.path.join(cdir, "output"), exist_ok=True)
                x = make_regime_input(c, reg)
                y = impl(x, c["perm"], c["shape"], c["transpose_first"])
                open(os.path.join(cdir, "input", "x.bin"), "wb").write(np.asarray(x).tobytes())
                open(os.path.join(cdir, "golden", "y.bin"), "wb").write(np.asarray(y).tobytes())

            out = run_batch(
                args.runner_bin, cases, rdir, env,
                args.device, warmup=0, iters=1, rounds=1,
                use_msprof=False, gap_us=0, l2_flush_mb=0, boost_ms=0, timeout_s=120,
            )
            bad = []
            for c in cases:
                cid = c["case"]
                total_checks += 1
                res = out.get(cid)
                if not res or not res.get("ok"):
                    bad.append((cid, res.get("error", "runner failed") if res else "missing"))
                    continue
                st, ratio, max_diff, detail = verify_case_output(os.path.join(rdir, str(cid)), c)
                if st != "Pass":
                    bad.append((cid, f"{st}: {detail}"))
            total_fail += len(bad)
            status = "PASS" if not bad else f"FAIL ({len(bad)} cases)"
            print(f"[MULTISEED] {reg:<14s}: {len(cases)-len(bad)}/{len(cases)} {status}")
            for cid, msg in bad[:10]:
                print(f"    ✗ case {cid}: {msg}")
        dt_s = time.perf_counter() - t0
        print(f"\n[SUMMARY] {total_checks - total_fail}/{total_checks} passed across {len(regimes)} regimes in {dt_s:.2f}s")
        return 0 if total_fail == 0 else 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
