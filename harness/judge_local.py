#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地判题器：复刻 cannjudge 的 50 点判题流程与计分。

复刻要点（依据 docs/10、docs/05）：
  1. 50 点 → 10 批 × 5 点，**严格串行**
  2. 每批独立"容器"上下文（进程内模拟 per-index 输入视图）
  3. 每点：载入 x.bin → 跑候选 impl → 与 golden/y.bin 比对（rtol/atol）
  4. 计分：score = 2 × Σ(50点) min(1, tbest/time)^1.8
     满分 100；tbest 是全场最优耗时（平台不公开 hidden 的 tbest）

用法:
  # 1) 用参考实现自测（应 50/50 全 Pass）
  python3 judge_local.py --cases ./cases --impl reference_np

  # 2) 用自己的实现
  python3 judge_local.py --cases ./cases --impl-file ./my_impl.py

  # 3) 指定 tbest（每点一个，逗号分隔），不指定则用可见点实测值
  python3 judge_local.py --cases ./cases --tbest 3.583,3.377,3.397,3.467,3.393
"""
import argparse, importlib, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NP_DTYPE = {
    "float32": np.float32, "float16": np.float16,
    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
    "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
    "uint64": np.uint64,
}

# 平台实测的可见点 tbest（单位 µs，ConfusionTransposeD）
VISIBLE_TBEST = [3.583, 3.377, 3.397, 3.467, 3.393]

BATCH_SIZE = 5


def dtype_of(name):
    if name == "bfloat16":
        from ml_dtypes import bfloat16
        return bfloat16
    return NP_DTYPE[name]


def load_impl(spec):
    """spec 可以是模块名（reference_np）或 .py 路径。"""
    if spec.endswith(".py"):
        path = os.path.abspath(spec)
        name = os.path.splitext(os.path.basename(path))[0]
        spec_obj = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(mod)
        return mod.impl
    return importlib.import_module(spec).impl


def run_case(case_dir, case, impl, repeat):
    """跑一个测点，返回 (status, time_us, detail)。"""
    m = json.load(open(os.path.join(case_dir, "meta.json")))
    dt = dtype_of(m["dtype"])
    xs = tuple(m["x_shape"]) if m["x_shape"] else ()
    x = np.fromfile(os.path.join(case_dir, "input", "x.bin"),
                    dtype=dt).reshape(xs)
    golden = np.fromfile(os.path.join(case_dir, "golden", "y.bin"), dtype=dt)

    best = None
    y = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        try:
            y = impl(x, m["perm"], m["shape"], m["transpose_first"])
        except Exception as e:
            return "Runtime Error", None, repr(e)[:200]
        dt_us = (time.perf_counter() - t0) * 1e6
        if best is None or dt_us < best:
            best = dt_us

    ya = np.asarray(y).ravel()
    exp_shape = tuple(m["y_shape"]) if m["y_shape"] else ()
    if list(np.asarray(y).shape) != list(exp_shape):
        return ("Wrong Answer", best,
                f"shape {list(np.asarray(y).shape)} != {list(exp_shape)}")
    if ya.size != golden.size:
        return "Wrong Answer", best, f"size {ya.size} != {golden.size}"

    rtol, atol = m["rtol"], m["atol"]
    if m["dtype"].startswith(("int", "uint")):
        ok = np.array_equal(ya, golden)
        if not ok:
            n = int(np.sum(ya != golden))
            return "Wrong Answer", best, f"{n} 元素不等"
        return "Pass", best, "exact"

    af = ya.astype(np.float64)
    gf = golden.astype(np.float64)
    diff = np.abs(af - gf)
    tol = atol + rtol * np.abs(gf)
    bad = diff > tol
    if bad.any():
        ratio = float(np.mean(~bad))
        return "Wrong Answer", best, f"precision_ratio={ratio:.4f}"
    return "Pass", best, "ok"


def score_point(t_us, tbest_us):
    """单点得分（归一化到 [0, 1]）：1 / (1 + max(0, log_{1.5}(t / T)))，对应平台 100 / (1 + log_{1.5}(t / T))。"""
    if not t_us or t_us <= 0 or not tbest_us or tbest_us <= 0:
        return 0.0
    if t_us <= tbest_us:
        return 1.0
    return 1.0 / (1.0 + math.log(t_us / tbest_us) / math.log(1.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="./cases")
    ap.add_argument("--impl", default="reference_np")
    ap.add_argument("--impl-file")
    ap.add_argument("--tbest", help="逗号分隔 50 个 tbest(µs)；省略则可见点用实测值")
    ap.add_argument("--repeat", type=int, default=3, help="每点取最好成绩的次数")
    a = ap.parse_args()

    impl = load_impl(a.impl_file or a.impl)
    cases = json.load(open(os.path.join(HERE, "..", "data", "cases50.json")))

    if a.tbest:
        tb = [float(x) for x in a.tbest.split(",")]
        assert len(tb) == 50, f"--tbest 需要 50 个值，给了 {len(tb)}"
    else:
        tb = list(VISIBLE_TBEST) + [VISIBLE_TBEST[-1]] * 45
        print("[!] 未指定 --tbest：可见点用平台实测值，隐藏点暂用可见点均值替代")
        print("    隐藏点的真实 tbest 平台不公开，本地分数只反映相对趋势\n")

    results = []
    n_batch = (len(cases) + BATCH_SIZE - 1) // BATCH_SIZE
    t_all = time.perf_counter()

    print(f"{'batch':>6}  {'case':>4} {'status':<14}{'time(µs)':>10}  detail")
    print("-" * 74)
    for b in range(n_batch):
        # 严格串行：一批跑完才进下一批
        for c in cases[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]:
            d = os.path.join(a.cases, str(c["case"]))
            if not os.path.isdir(d):
                print(f"{b:>6}  {c['case']:>4} {'SKIP':<14}{'-':>10}  目录不存在")
                results.append((c, "Skip", None, "no data"))
                continue
            st, t_us, detail = run_case(d, c, impl, a.repeat)
            results.append((c, st, t_us, detail))
            tt = f"{t_us:.3f}" if t_us else "-"
            print(f"{b:>6}  {c['case']:>4} {st:<14}{tt:>10}  {detail}")

    el = time.perf_counter() - t_all

    passed = [r for r in results if r[1] == "Pass"]
    total = 0.0
    for (c, st, t_us, _), tb_us in zip(results, tb):
        if st == "Pass":
            total += score_point(t_us, tb_us)
    score = 2.0 * total

    print("-" * 74)
    print(f"Pass {len(passed)}/{len(results)}   "
          f"本地加权分 {score:.2f}/100   "
          f"总耗时 {el:.1f}s（含 {a.repeat} 次重复取最优）")
    print()
    print("说明：本分数只反映相对性能趋势。平台 tbest 是全场最优，"
          "且会随竞品刷新而漂移。")


if __name__ == "__main__":
    main()
