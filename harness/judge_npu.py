#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""910B4 真机 50 点 NPU 判题器（复刻 cannjudge 题号 2323 ConfusionTransposeD）。

完整复刻链路：
  1. 可选构建官方工程 code/（CANN ascend910b）+ 编译 C++ aclnn NPU runner
  2. 按 data/cases50.json 生成/复用 50 组输入与 golden 数据
  3. 严格按 10 批 × 5 点串行执行，每批独立子进程（模拟平台 10 个一次性容器）
  4. 设备侧仅计 ACL event 耗时（host tiling 不计入），同时打印 single_dev_us / tiling_us 供诊断
  5. 按平台精确容差判定（float32 1e-4 / float16,bf16 1e-3 / 整型 0）+ precision_ratio
  6. 按平台公式计分：score = 2 * sum(min(1, tbest_i / time_i)^1.8)

用法：
  source env.sh
  python3 harness/judge_npu.py --build                  # 构建算子 + runner 并跑全 50 点
  python3 harness/judge_npu.py                          # 直接复用已构建的算子跑全 50 点
  python3 harness/judge_npu.py --only 0,1,2,3,4         # 只跑可见 5 点
  python3 harness/judge_npu.py --fail-fast-batch        # 批内遇错标 Skipped（完全对齐平台语义）
  python3 harness/judge_npu.py --out-json reports/r.json
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CASES_SPEC = os.path.join(ROOT, "data", "cases50.json")

# 平台实测可见 5 点 tbest（µs，ConfusionTransposeD）
VISIBLE_TBEST = [3.583, 3.377, 3.397, 3.467, 3.393]
BATCH_SIZE = 5

DTYPE_BYTES = {
    "float32": 4, "float16": 2, "bfloat16": 2,
    "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8,
}

NP_DTYPE = {
    "float32": np.float32, "float16": np.float16,
    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
    "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
}


def dtype_of(name):
    if name == "bfloat16":
        from ml_dtypes import bfloat16
        return bfloat16
    return NP_DTYPE[name]


def fmt_shape(arr):
    return ",".join(str(x) for x in arr) if arr else "-"


def score_point(t_us, tbest_us):
    """单点满分 100 的平台真实计分公式：100 / (1 + max(0, log_{1.5}(t / T)))，返回折算到 2 分制的单点贡献 [0, 2]。"""
    if not t_us or t_us <= 0 or not tbest_us or tbest_us <= 0:
        return 0.0
    if t_us <= tbest_us:
        return 2.0
    s100 = 100.0 / (1.0 + math.log(t_us / tbest_us) / math.log(1.5))
    return s100 / 50.0


def build_env_for_opp(code_dir):
    env = os.environ.copy()
    ascend_home = env.get("ASCEND_HOME_PATH")
    if not ascend_home:
        raise RuntimeError("ASCEND_HOME_PATH 未设置，请先执行: source env.sh")
    opp_root = os.path.join(code_dir, "build", "packages", "vendors", "confusion_transpose_d_custom")
    prev_opp = env.get("ASCEND_CUSTOM_OPP_PATH", "")
    env["ASCEND_CUSTOM_OPP_PATH"] = f"{opp_root}:{prev_opp}" if prev_opp else opp_root
    opapi_lib = os.path.join(opp_root, "op_api", "lib")
    ascend_lib = os.path.join(ascend_home, "lib64")
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{opapi_lib}:{ascend_lib}:{prev_ld}" if prev_ld else f"{opapi_lib}:{ascend_lib}"
    # 强制对齐平台单线程设置
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("TF_NUM_INTEROP_THREADS", "1")
    env.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("TZ", "UTC")
    return env, opp_root


def build_operator(code_dir, jobs):
    print(f"[BUILD] 编译算子工程 {code_dir} (-j{jobs}) ...")
    cmd = ["bash", os.path.join(code_dir, "build.sh"), f"-j{jobs}"]
    r = subprocess.run(cmd, cwd=code_dir)
    if r.returncode != 0:
        raise RuntimeError(f"算子编译失败 (rc={r.returncode})")


def build_runner(code_dir, runner_dir, jobs):
    opp_root = os.path.join(code_dir, "build", "packages", "vendors", "confusion_transpose_d_custom")
    if not os.path.isdir(opp_root):
        raise RuntimeError(f"找不到已构建算子包: {opp_root}（请加 --build 先编译）")
    bdir = os.path.join(runner_dir, "build")
    print(f"[BUILD] 编译 NPU runner -> {bdir} ...")
    subprocess.run(
        ["cmake", "-S", runner_dir, "-B", bdir, f"-DOPP_ROOT={opp_root}"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", bdir, "--parallel", str(jobs)],
        check=True,
    )
    return os.path.join(bdir, "npu_runner")


def ensure_cases(cases_dir, seed):
    missing = False
    for i in range(50):
        d = os.path.join(cases_dir, str(i))
        if not (os.path.isfile(os.path.join(d, "input", "x.bin"))
                and os.path.isfile(os.path.join(d, "golden", "y.bin"))
                and os.path.isfile(os.path.join(d, "meta.json"))):
            missing = True
            break
    if missing:
        print(f"[DATA] 生成 50 组测点数据 (seed={seed}) -> {cases_dir} ...")
        subprocess.run(
            [sys.executable, os.path.join(HERE, "gen_cases.py"),
             "--out", cases_dir, "--seed", str(seed)],
            check=True,
        )


def verify_case_output(case_dir, c):
    dt = dtype_of(c["dtype"])
    exp_bytes = c["elements"] * DTYPE_BYTES[c["dtype"]]
    out_path = os.path.join(case_dir, "output", "y.bin")
    gld_path = os.path.join(case_dir, "golden", "y.bin")
    if not os.path.isfile(out_path):
        return "Runtime Error", 0.0, 0.0, "missing output/y.bin"
    raw = open(out_path, "rb").read()
    gld = open(gld_path, "rb").read()
    if len(raw) != exp_bytes or len(gld) != exp_bytes:
        return "Wrong Answer", 0.0, float("inf"), f"byte size {len(raw)} != {exp_bytes}"

    a = np.frombuffer(raw, dtype=dt)
    g = np.frombuffer(gld, dtype=dt)
    if c["dtype"].startswith(("int", "uint")):
        eq = (a == g)
        if np.all(eq):
            return "Pass", 1.0, 0.0, "exact"
        ratio = float(np.mean(eq))
        n_bad = int(np.sum(~eq))
        max_diff = float(np.max(np.abs(a.astype(np.float64) - g.astype(np.float64))))
        return "Wrong Answer", ratio, max_diff, f"mismatched={n_bad}/{a.size}"

    af = a.astype(np.float64)
    gf = g.astype(np.float64)
    close = np.isclose(af, gf, rtol=c["rtol"], atol=c["atol"], equal_nan=True)
    max_diff = float(np.max(np.abs(af - gf))) if af.size else 0.0
    if np.all(close):
        return "Pass", 1.0, max_diff, f"max_diff={max_diff:.2e}"
    ratio = float(np.mean(close))
    n_bad = int(np.sum(~close))
    return "Wrong Answer", ratio, max_diff, f"precision_ratio={ratio:.4f} ({n_bad}/{a.size}, max={max_diff:.2e})"


def parse_msprof_summary(prof_dir, batch_cases, parsed, msprof_iters):
    csvs = sorted(glob.glob(os.path.join(prof_dir, "PROF_*", "mindstudio_profiler_output", "op_summary_*.csv")))
    if not csvs:
        return
    rows = []
    with open(csvs[0], "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("OP Type") == "ConfusionTransposeD":
                dur = float(row["Task Duration(us)"])
                aiv = float(row.get("aiv_time(us)") or 0.0)
                blk = int(float(row.get("Block Num") or 0))
                rows.append((dur, aiv, blk))
    cursor = 0
    for c in batch_cases:
        res = parsed.get(c["case"])
        if not res or not res.get("ok"):
            continue
        n_tasks = int(res.get("launched_tasks", 0))
        if cursor + n_tasks <= len(rows) and n_tasks >= msprof_iters and msprof_iters > 0:
            slice_rows = rows[cursor:cursor + n_tasks]
            measured = slice_rows[-msprof_iters:]
            res["msprof_us"] = sum(x[0] for x in measured) / len(measured)
            res["aiv_us"] = sum(x[1] for x in measured) / len(measured)
            res["block_num"] = measured[-1][2]
        cursor += n_tasks


def run_batch(runner_bin, batch_cases, cases_dir, env, device_id, warmup, iters, rounds, use_msprof=False, gap_us=0):
    for c in batch_cases:
        os.makedirs(os.path.join(cases_dir, str(c["case"]), "output"), exist_ok=True)
        out_file = os.path.join(cases_dir, str(c["case"]), "output", "y.bin")
        if os.path.exists(out_file):
            os.remove(out_file)

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
        manifest_path = tf.name
        for c in batch_cases:
            cdir = os.path.abspath(os.path.join(cases_dir, str(c["case"])))
            nbytes = c["elements"] * DTYPE_BYTES[c["dtype"]]
            row = [
                str(c["case"]),
                cdir,
                c["dtype"],
                fmt_shape(c["x_shape"]),
                fmt_shape(c["y_shape"]),
                fmt_shape(c["perm"]),
                fmt_shape(c["shape"]),
                "1" if c["transpose_first"] else "0",
                str(nbytes),
                str(nbytes),
            ]
            tf.write("\t".join(row) + "\n")

    prof_dir = tempfile.mkdtemp(prefix="cj_msprof_") if use_msprof else None
    cases_csv = ",".join(str(c["case"]) for c in batch_cases)
    try:
        if use_msprof:
            app_cmd = f"{runner_bin} {manifest_path} {device_id} {warmup} {iters} 1 msprof {cases_csv} {gap_us}"
            cmd = ["msprof", f"--output={prof_dir}", f"--application={app_cmd}"]
        else:
            cmd = [
                runner_bin, manifest_path,
                str(device_id), str(warmup), str(iters), str(rounds), "event", cases_csv, str(gap_us),
            ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        parsed = {}
        for line in proc.stdout.splitlines():
            if line.startswith("CASE_RESULT "):
                obj = json.loads(line[len("CASE_RESULT "):])
                parsed[int(obj["case"])] = obj
        if use_msprof and prof_dir:
            parse_msprof_summary(prof_dir, batch_cases, parsed, iters)
        if proc.returncode not in (0, 2) and not parsed:
            err = (proc.stderr or proc.stdout).strip()[-300:]
            for c in batch_cases:
                parsed[c["case"]] = {"case": c["case"], "ok": False, "error": f"runner rc={proc.returncode}: {err}"}
        return parsed
    finally:
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        if prof_dir and os.path.isdir(prof_dir):
            shutil.rmtree(prof_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Ascend 910B4 50-case NPU judge for ConfusionTransposeD")
    ap.add_argument("--code-dir", default=os.path.join(ROOT, "code"))
    ap.add_argument("--runner-dir", default=os.path.join(ROOT, "runner"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "cases"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    ap.add_argument("--jobs", "-j", type=int, default=8)
    ap.add_argument("--build", action="store_true", help="先编译算子工程和 NPU runner")
    ap.add_argument("--rebuild-runner", action="store_true", help="仅重编 NPU runner")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--msprof", action="store_true",
                    help="启用 CANN msprof 硬件采样（直接采集 AI Core Task Duration(us)，最贴近 cannjudge 平台）")
    ap.add_argument("--gap-us", type=int, default=0,
                    help="msprof 模式下每次启动间隔(µs)，如 200 可模拟平台冷 ICache 态")
    ap.add_argument("--only", help="仅跑指定测点（逗号分隔），如 0,1,2,3,4")
    ap.add_argument("--tbest", help="50 个逗号分隔 tbest(µs) 或 JSON 文件路径")
    ap.add_argument("--fail-fast-batch", action="store_true",
                    help="批内某点失败后后续点标为 Skipped（模拟平台截断行为）")
    ap.add_argument("--timing-metric", choices=("auto", "msprof_us", "dev_us", "mean_dev_us", "single_dev_us"), default="auto",
                    help="用于计分的耗时指标（auto: --msprof 用 msprof_us，否则用 dev_us）")
    ap.add_argument("--plat-offset", type=float, default=0.0,
                    help="可选平台固定开销补偿(µs)，实测 --msprof 模式下 +1.25µs 与 cannjudge 可见5点最贴近")
    ap.add_argument("--out-json", help="保存详细评测结果到 JSON")
    args = ap.parse_args()

    if args.warmup is None:
        args.warmup = 2 if args.msprof else 20
    if args.iters is None:
        args.iters = 3 if args.msprof else 100
    metric = ("msprof_us" if args.msprof else "dev_us") if args.timing_metric == "auto" else args.timing_metric

    if args.build:
        build_operator(args.code_dir, args.jobs)
        runner_bin = build_runner(args.code_dir, args.runner_dir, args.jobs)
    else:
        runner_bin = os.path.join(args.runner_dir, "build", "npu_runner")
        if args.rebuild_runner or not os.path.isfile(runner_bin):
            runner_bin = build_runner(args.code_dir, args.runner_dir, args.jobs)

    ensure_cases(args.cases, args.seed)
    env, _ = build_env_for_opp(args.code_dir)

    all_cases = json.load(open(CASES_SPEC))
    if args.tbest:
        if os.path.isfile(args.tbest):
            tb = json.load(open(args.tbest))
        else:
            tb = [float(x) for x in args.tbest.split(",")]
        assert len(tb) == 50, f"--tbest 需要 50 个值，实际 {len(tb)}"
        tbest_source = "custom"
    else:
        vis_mean = sum(VISIBLE_TBEST) / len(VISIBLE_TBEST)
        tb = list(VISIBLE_TBEST) + [vis_mean] * 45
        tbest_source = "visible_measured+placeholder"

    only_set = set(int(x) for x in args.only.split(",")) if args.only else None

    mode_label = "msprof(TaskDuration)" if args.msprof else "aclrtEvent"
    print(f"[RUN] Mode={mode_label}  Device={args.device}  warmup={args.warmup}  iters={args.iters}  rounds={args.rounds}  metric={metric}")
    if tbest_source != "custom":
        print("[!] 未提供隐藏 45 点 tbest：可见 5 点用平台实测值，隐藏点用可见均值占位（总分仅作相对参考）")
    print()
    if args.msprof:
        print(f"{'bat':>3} {'id':>3} {'vis':>3} {'dtype':<8} {'status':<13} {'task(us)':>9} {'aiv(us)':>9} {'blk':>4}  detail")
    else:
        print(f"{'bat':>3} {'id':>3} {'vis':>3} {'dtype':<8} {'status':<13} {'dev(us)':>9} {'1x(us)':>9} {'tile(us)':>9}  detail")
    print("-" * 92)

    records = []
    t_wall0 = time.perf_counter()

    n_batches = (len(all_cases) + BATCH_SIZE - 1) // BATCH_SIZE
    for b in range(n_batches):
        batch = all_cases[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        if only_set is not None:
            batch = [c for c in batch if c["case"] in only_set]
            if not batch:
                continue

        # 严格串行：每批独立子进程执行
        batch_out = run_batch(
            runner_bin, batch, args.cases, env,
            args.device, args.warmup, args.iters, args.rounds,
            use_msprof=args.msprof, gap_us=args.gap_us,
        )

        batch_failed = False
        for c in batch:
            cid = c["case"]
            vis_tag = "VIS" if c["visible"] else "HID"
            if args.fail_fast_batch and batch_failed:
                rec = {
                    "batch": b, "case": cid, "visible": c["visible"], "dtype": c["dtype"],
                    "status": "Skipped", "time_us": None, "dev_us": None, "mean_dev_us": None,
                    "single_dev_us": None, "tiling_us": None, "precision_ratio": None,
                    "max_abs_diff": None, "detail": "skipped after earlier batch failure",
                }
                records.append(rec)
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {'Skipped':<13} {'-':>9} {'-':>9} {'-':>9}  batch fail-fast")
                continue

            res = batch_out.get(cid)
            if not res or not res.get("ok"):
                err = res.get("error", "no runner output") if res else "missing runner result"
                batch_failed = True
                rec = {
                    "batch": b, "case": cid, "visible": c["visible"], "dtype": c["dtype"],
                    "status": "Runtime Error", "time_us": None, "dev_us": None, "mean_dev_us": None,
                    "single_dev_us": None, "tiling_us": None, "precision_ratio": 0.0,
                    "max_abs_diff": None, "detail": err[:160],
                }
                records.append(rec)
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {'Runtime Error':<13} {'-':>9} {'-':>9} {'-':>9}  {err[:50]}")
                continue

            cdir = os.path.join(args.cases, str(cid))
            st, ratio, max_diff, detail = verify_case_output(cdir, c)
            if st != "Pass":
                batch_failed = True
            t_metric = res.get(metric)
            if t_metric is None:
                t_metric = res.get("dev_us")
            rec = {
                "batch": b, "case": cid, "visible": c["visible"], "dtype": c["dtype"],
                "x_shape": c["x_shape"], "y_shape": c["y_shape"],
                "perm": c["perm"], "shape": c["shape"], "transpose_first": c["transpose_first"],
                "elements": c["elements"],
                "status": st,
                "time_us": t_metric,
                "msprof_us": res.get("msprof_us"),
                "aiv_us": res.get("aiv_us"),
                "block_num": res.get("block_num"),
                "dev_us": res.get("dev_us"),
                "mean_dev_us": res.get("mean_dev_us"),
                "single_dev_us": res.get("single_dev_us"),
                "tiling_us": res.get("tiling_us"),
                "workspace_bytes": res.get("workspace_bytes", 0),
                "precision_ratio": ratio,
                "max_abs_diff": max_diff,
                "detail": detail,
            }
            records.append(rec)
            if args.msprof:
                mp = f"{res['msprof_us']:.3f}" if res.get("msprof_us") is not None else "-"
                av = f"{res['aiv_us']:.3f}" if res.get("aiv_us") is not None else "-"
                bk = f"{res['block_num']}" if res.get("block_num") is not None else "-"
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {st:<13} "
                      f"{mp:>9} {av:>9} {bk:>4}  {detail}")
            else:
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {st:<13} "
                      f"{res['dev_us']:>9.3f} {res['single_dev_us']:>9.3f} {res['tiling_us']:>9.3f}  {detail}")

    wall_s = time.perf_counter() - t_wall0
    passed = [r for r in records if r["status"] == "Pass"]
    vis_recs = [r for r in records if r["visible"]]
    hid_recs = [r for r in records if not r["visible"]]

    vis_score = sum(
        score_point(r["time_us"] + args.plat_offset, tb[r["case"]])
        for r in vis_recs if r["status"] == "Pass" and r["time_us"] is not None
    )
    hid_score = sum(
        score_point(r["time_us"] + args.plat_offset, tb[r["case"]])
        for r in hid_recs if r["status"] == "Pass" and r["time_us"] is not None
    )
    total_score = vis_score + hid_score

    vis_times = [r["time_us"] for r in vis_recs if r["time_us"] is not None]
    all_times = [r["time_us"] for r in records if r["time_us"] is not None]
    sum_all_us = sum(all_times)
    geomean_us = float(np.exp(np.mean(np.log([max(t, 1e-6) for t in all_times])))) if all_times else 0.0

    print("-" * 92)
    print(f"Pass: {len(passed)}/{len(records)}  "
          f"(Visible {sum(1 for r in vis_recs if r['status']=='Pass')}/{len(vis_recs)}, "
          f"Hidden {sum(1 for r in hid_recs if r['status']=='Pass')}/{len(hid_recs)})")
    if vis_times:
        print("Visible 0..4 dev(us):", " / ".join(f"{t:.3f}" for t in vis_times))
        print("Platform tbest(us)  :", " / ".join(f"{t:.3f}" for t in VISIBLE_TBEST))
    print(f"Visible score: {vis_score:.2f}/10.00 (avg {vis_score*10:.2f}/100)   Est. total score: {total_score:.2f}/100.00  [formula: 100/(1+log_1.5(t/T)), plat_offset={args.plat_offset:+.2f}us]")
    print(f"Sum(dev_us): {sum_all_us:.2f} us   GeoMean(dev_us): {geomean_us:.3f} us   Wall: {wall_s:.2f}s")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        summary = {
            "pass_count": len(passed),
            "total_count": len(records),
            "visible_score": round(vis_score, 4),
            "estimated_total_score": round(total_score, 4),
            "sum_dev_us": round(sum_all_us, 4),
            "geomean_dev_us": round(geomean_us, 4),
            "wall_seconds": round(wall_s, 3),
            "timing_metric": metric,
            "msprof_mode": args.msprof,
            "tbest_source": tbest_source,
            "warmup": args.warmup,
            "iters": args.iters,
            "rounds": args.rounds,
            "cases": records,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[REPORT] 已写入 {args.out_json}")

    return 0 if len(passed) == len(records) else 1


if __name__ == "__main__":
    sys.exit(main())
