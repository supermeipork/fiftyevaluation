#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""910B4 真机 50 点 NPU 判题器（1:1 对齐 cannjudge 题号 2323 ConfusionTransposeD）。

返回 JSON 严格超集对齐 cannjudge `GET /api/submissions/<sid>`：
  - 包含平台全部 26 个顶层字段（_id / ID / user_id / problem_id / create_time / status / score /
    judge_revision / public_only / judge_missing_cases / valid / result / theory_score / __v /
    problem / contest / group / user / total_testcase_count / can_view_code / files /
    tiling_h / tiling_key_h / tiling_key_cpp / host_cpp / kernel_cpp）
  - result[0..49] 每项包含平台全部 8 个字段（testcase_id / time / precision_ratio /
    testcase_status / score / type / best_time / msg）及本地诊断扩展字段（只多不少）
  - 计分公式：score = (1/50) * sum_{i=0..49} 100 / (1 + max(0, log_{1.5}(t_i / T_i)))

用法：
  source env.sh
  python3 harness/judge_npu.py --build -j8 --msprof --out-json reports/run.json
  python3 harness/judge_npu.py --only 0,1,2,3,4 --msprof --out-json reports/vis5.json
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CASES_SPEC = os.path.join(ROOT, "data", "cases50.json")
PLATFORM_META = os.path.join(ROOT, "data", "platform_meta.json")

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


def score_case_100(t_us, tbest_us):
    """平台单点计分公式 [0, 100]: 100 / (1 + max(0, log_{1.5}(t / T)))。"""
    if t_us is None or t_us <= 0 or not tbest_us or tbest_us <= 0:
        return 0.0
    if t_us <= tbest_us:
        return 100.0
    return 100.0 / (1.0 + math.log(t_us / tbest_us) / math.log(1.5))


def utc_iso_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def collect_code_files(code_dir, include_content=True):
    """按平台 GET /api/submissions/<sid> 的 files[] 格式收集 7 个可编辑源文件。"""
    rel_paths = [
        "op_host/confusion_transpose_d_def.cpp",
        "op_host/confusion_transpose_d_infershape.cpp",
        "op_host/confusion_transpose_d_tiling.cpp",
        "op_kernel/confusion_transpose_d.cpp",
        "op_kernel/confusion_transpose_d.h",
        "op_kernel/confusion_transpose_d_tiling_data.h",
        "op_kernel/confusion_transpose_d_tiling_key.h",
    ]
    out = []
    for rel in rel_paths:
        p = os.path.join(code_dir, rel)
        if not os.path.isfile(p):
            continue
        content = open(p, "r", encoding="utf-8", errors="replace").read() if include_content else ""
        out.append({
            "path": rel,
            "key": rel,
            "label": rel,
            "content": content,
            "editable": True,
        })
    return out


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
    r = subprocess.run(cmd, cwd=code_dir, capture_output=True, text=True)
    combined = (r.stdout or "") + ("\n" + r.stderr if r.stderr else "")
    if r.returncode != 0:
        return False, combined[-4000:]
    return True, ""


def build_runner(code_dir, runner_dir, jobs):
    opp_root = os.path.join(code_dir, "build", "packages", "vendors", "confusion_transpose_d_custom")
    if not os.path.isdir(opp_root):
        raise RuntimeError(f"找不到已构建算子包: {opp_root}（请加 --build 先编译）")
    bdir = os.path.join(runner_dir, "build")
    print(f"[BUILD] 编译 NPU runner -> {bdir} ...")
    cache_file = os.path.join(bdir, "CMakeCache.txt")
    if os.path.isfile(cache_file):
        os.remove(cache_file)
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
        return "Runtime Error", 0, 0.0, "missing output/y.bin"
    raw = open(out_path, "rb").read()
    gld = open(gld_path, "rb").read()
    if len(raw) != exp_bytes or len(gld) != exp_bytes:
        return "Wrong Answer", 0, float("inf"), f"byte size {len(raw)} != {exp_bytes}"

    a = np.frombuffer(raw, dtype=dt)
    g = np.frombuffer(gld, dtype=dt)
    if c["dtype"].startswith(("int", "uint")):
        eq = (a == g)
        if np.all(eq):
            return "Pass", 1, 0.0, "exact"
        ratio = float(np.mean(eq))
        n_bad = int(np.sum(~eq))
        max_diff = float(np.max(np.abs(a.astype(np.float64) - g.astype(np.float64))))
        return "Wrong Answer", ratio, max_diff, f"mismatched={n_bad}/{a.size}"

    af = a.astype(np.float64)
    gf = g.astype(np.float64)
    close = np.isclose(af, gf, rtol=c["rtol"], atol=c["atol"], equal_nan=True)
    max_diff = float(np.max(np.abs(af - gf))) if af.size else 0.0
    if np.all(close):
        return "Pass", 1, max_diff, f"max_diff={max_diff:.2e}"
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
                icm = float(row.get("aiv_icache_miss_rate") or 0.0)
                rows.append((dur, aiv, blk, icm))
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
            res["icache_miss_rate"] = round(sum(x[3] for x in measured) / len(measured), 4)
            res["iter_durations_us"] = [x[0] for x in measured]
        cursor += n_tasks


def run_batch(runner_bin, batch_cases, cases_dir, env, device_id, warmup, iters, rounds,
              use_msprof=False, gap_us=0, l2_flush_mb=0, timeout_s=120):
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
            app_cmd = f"{runner_bin} {manifest_path} {device_id} {warmup} {iters} 1 msprof {cases_csv} {gap_us} {l2_flush_mb}"
            cmd = ["msprof", f"--output={prof_dir}", f"--application={app_cmd}"]
        else:
            cmd = [
                runner_bin, manifest_path,
                str(device_id), str(warmup), str(iters), str(rounds), "event", cases_csv, str(gap_us), str(l2_flush_mb),
            ]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                c["case"]: {"case": c["case"], "ok": False, "tle": True,
                            "error": f"Time Limit Exceeded (>{timeout_s}s)"}
                for c in batch_cases
            }
        parsed = {}
        for line in proc.stdout.splitlines():
            if line.startswith("CASE_RESULT "):
                obj = json.loads(line[len("CASE_RESULT "):])
                parsed[int(obj["case"])] = obj
        if use_msprof and prof_dir:
            parse_msprof_summary(prof_dir, batch_cases, parsed, iters)
        if proc.returncode not in (0, 2) and not parsed:
            err = (proc.stderr or proc.stdout).strip()[-400:]
            for c in batch_cases:
                parsed[c["case"]] = {"case": c["case"], "ok": False,
                                     "error": f"[Execution failed] returncode={proc.returncode}\n{err}"}
        return parsed
    finally:
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        if prof_dir and os.path.isdir(prof_dir):
            shutil.rmtree(prof_dir, ignore_errors=True)


def build_platform_response(pmeta, records, overall_status, total_score, vis_score, hid_score,
                            sum_us, geomean_us, wall_s, args, metric, tbest_source,
                            compile_log="", mask_hidden=False):
    """构造严格超集对齐 cannjudge GET /api/submissions/<sid> 的返回 JSON。"""
    sub_oid = secrets.token_hex(12)
    create_time = utc_iso_now()
    public_only = (args.only is not None and
                   set(int(x) for x in args.only.split(",")) == {0, 1, 2, 3, 4})

    result_list = []
    for r in records:
        if mask_hidden and not r["visible"]:
            item = {
                "testcase_id": r["testcase_id"],
                "testcase_status": "Hidden",
                "time": None,
                "precision_ratio": None,
                "score": None,
                "type": r["type"],
                "best_time": None,
                "msg": "",
            }
        else:
            item = dict(r)
        result_list.append(item)

    payload = {
        # ---- 平台 GET /api/submissions/<sid> 全部 26 个标准顶层字段（只多不少）----
        "_id": sub_oid,
        "ID": args.submission_id,
        "user_id": args.user_id,
        "problem_id": pmeta["problem_id"],
        "create_time": create_time,
        "status": overall_status,
        "score": round(total_score, 2) if overall_status == "Pass" else 0,
        "judge_revision": pmeta["judge_revision"],
        "public_only": public_only,
        "judge_missing_cases": False,
        "valid": True,
        "result": result_list,
        "theory_score": 0,
        "__v": 0,
        "problem": pmeta["problem"],
        "contest": pmeta["contest"],
        "group": pmeta["group"],
        "user": {
            "_id": args.user_id,
            "ID": 0,
            "nickname": args.nickname,
            "group_nickname": None,
        },
        "total_testcase_count": pmeta["total_testcase_count"],
        "can_view_code": True,
        "files": collect_code_files(args.code_dir, include_content=not args.no_files_content),
        "tiling_h": "",
        "tiling_key_h": "",
        "tiling_key_cpp": "",
        "host_cpp": "",
        "kernel_cpp": "",
        # ---- 本地评测扩展字段（只增不减）----
        "pass_count": sum(1 for r in records if r["testcase_status"] == "Pass"),
        "total_count": len(records),
        "visible_score": round(vis_score, 4),
        "hidden_score": round(hid_score, 4),
        "estimated_total_score": round(total_score, 4),
        "sum_dev_us": round(sum_us, 4),
        "geomean_dev_us": round(geomean_us, 4),
        "wall_seconds": round(wall_s, 3),
        "timing_metric": metric,
        "msprof_mode": args.msprof,
        "l2_flush_mb": args.l2_flush_mb,
        "plat_offset": args.plat_offset,
        "tbest_source": tbest_source,
        "scoring_formula": "100 / (1 + max(0, log_1.5(t / T)))",
        "warmup": args.warmup,
        "iters": args.iters,
        "rounds": args.rounds,
        "compile_log": compile_log,
    }
    return payload


def determine_overall_status(records):
    statuses = [r["testcase_status"] for r in records]
    if all(s == "Pass" for s in statuses) and len(statuses) > 0:
        return "Pass"
    for prio in ("Compile Error", "Time Limit Exceeded", "Runtime Error", "Wrong Answer"):
        if prio in statuses:
            return prio
    return "Runtime Error"


def main():
    ap = argparse.ArgumentParser(description="Ascend 910B4 50-case NPU judge (cannjudge schema superset)")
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
                    help="msprof 模式下每次启动间隔(µs)")
    ap.add_argument("--l2-flush-mb", type=int, default=None,
                    help="每次迭代前使用 AIV aclnnAdd 读写冲刷 L2 的总字节数(MiB，默认 0；设为 216 可强制清 168MiB L2)")
    ap.add_argument("--only", help="仅跑指定测点（逗号分隔），如 0,1,2,3,4")
    ap.add_argument("--tbest", help="50 个逗号分隔 tbest(µs) 或 JSON 文件路径")
    ap.add_argument("--fail-fast-batch", action="store_true",
                    help="批内某点失败后后续点标为 Skipped（模拟平台截断行为）")
    ap.add_argument("--timing-metric", choices=("auto", "msprof_us", "dev_us", "mean_dev_us", "single_dev_us"), default="auto",
                    help="用于计分的耗时指标（auto: --msprof 用 msprof_us，否则用 dev_us）")
    ap.add_argument("--plat-offset", type=float, default=None,
                    help="可选平台空核底板补偿(µs)；默认 0.0（严格输出本机真实硬件 msprof Task Duration）")
    ap.add_argument("--calibrate-floor", action="store_true",
                    help="启用实测空核底板对齐 (+2.58us，将 warm40+6 的 1.12us 空核对齐到平台 aclnn 3.58~3.70us 底板，blk=1 误差 MAE=0.06us)")
    ap.add_argument("--batch-timeout", type=int, default=120, help="单批超时秒数（触发 Time Limit Exceeded）")
    ap.add_argument("--mask-hidden", action="store_true",
                    help="可选：将 result[5..49] 遮蔽为平台 Hidden 视图（默认输出全部 50 点完整字段）")
    ap.add_argument("--no-files-content", action="store_true", help="JSON 中 files[].content 置空以减小体积")
    ap.add_argument("--user-id", default="000000000000000000000000")
    ap.add_argument("--nickname", default="local_910b4")
    ap.add_argument("--submission-id", type=int, default=0)
    ap.add_argument("--out-json", help="保存完整平台超集 JSON 评测结果")
    args = ap.parse_args()

    if args.warmup is None:
        args.warmup = 40 if args.msprof else 20
    if args.iters is None:
        args.iters = 6 if args.msprof else 100
    if args.l2_flush_mb is None:
        args.l2_flush_mb = 0
    if args.plat_offset is None:
        args.plat_offset = 2.58 if (args.calibrate_floor and args.msprof) else 0.0
    metric = ("msprof_us" if args.msprof else "dev_us") if args.timing_metric == "auto" else args.timing_metric

    pmeta = json.load(open(PLATFORM_META, "r", encoding="utf-8"))
    all_cases = json.load(open(CASES_SPEC, "r", encoding="utf-8"))
    tc_meta_by_idx = {x["case"]: x for x in pmeta["testcases"]}
    visible_tbest = pmeta["visible_tbest_us"]

    if args.tbest:
        if os.path.isfile(args.tbest):
            tb = json.load(open(args.tbest))
        else:
            tb = [float(x) for x in args.tbest.split(",")]
        assert len(tb) == 50, f"--tbest 需要 50 个值，实际 {len(tb)}"
        tbest_source = "custom"
    else:
        vis_mean = sum(visible_tbest) / len(visible_tbest)
        tb = list(visible_tbest) + [vis_mean] * 45
        tbest_source = "live_visible_tbest+visible_mean_for_hidden"

    only_set = set(int(x) for x in args.only.split(",")) if args.only else None
    t_wall0 = time.perf_counter()

    if args.build:
        ok, compile_log = build_operator(args.code_dir, args.jobs)
        if not ok:
            print("[ERROR] 编译失败 (Compile Error):")
            print(compile_log[-1200:])
            ce_records = []
            for c in all_cases:
                cid = c["case"]
                if only_set is not None and cid not in only_set:
                    continue
                tm = tc_meta_by_idx[cid]
                ce_records.append({
                    "testcase_id": tm["testcase_id"],
                    "time": None,
                    "precision_ratio": 0,
                    "testcase_status": "Compile Error" if cid == 0 else "Skipped",
                    "score": 0,
                    "type": tm["type"],
                    "best_time": tb[cid],
                    "msg": compile_log if cid == 0 else "",
                    "case": cid,
                    "platform_id": tm["ID"],
                    "batch": cid // BATCH_SIZE,
                    "visible": c["visible"],
                    "dtype": c["dtype"],
                })
            if args.out_json:
                os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
                payload = build_platform_response(
                    pmeta, ce_records, "Compile Error", 0.0, 0.0, 0.0, 0.0, 0.0,
                    time.perf_counter() - t_wall0, args, metric, tbest_source,
                    compile_log=compile_log, mask_hidden=args.mask_hidden,
                )
                json.dump(payload, open(args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                print(f"[REPORT] Compile Error 报告已写入 {args.out_json}")
            return 1
        runner_bin = build_runner(args.code_dir, args.runner_dir, args.jobs)
    else:
        runner_bin = os.path.join(args.runner_dir, "build", "npu_runner")
        if args.rebuild_runner or not os.path.isfile(runner_bin):
            runner_bin = build_runner(args.code_dir, args.runner_dir, args.jobs)

    ensure_cases(args.cases, args.seed)
    env, _ = build_env_for_opp(args.code_dir)

    mode_label = "msprof(TaskDuration)" if args.msprof else "aclrtEvent"
    print(f"[RUN] Mode={mode_label}  Device={args.device}  warmup={args.warmup}  iters={args.iters}  "
          f"l2_flush={args.l2_flush_mb}MiB  rounds={args.rounds}  metric={metric}  plat_offset={args.plat_offset:+.2f}us")
    if tbest_source != "custom":
        print("[!] 隐藏 45 点 tbest 沿用可见 5 点实时 tbest 均值（平台不下发隐藏点 tbest）")
    print()
    if args.msprof:
        print(f"{'bat':>3} {'id':>3} {'vis':>3} {'dtype':<8} {'status':<13} {'task(us)':>9} {'aiv(us)':>9} {'blk':>4}  detail")
    else:
        print(f"{'bat':>3} {'id':>3} {'vis':>3} {'dtype':<8} {'status':<13} {'dev(us)':>9} {'1x(us)':>9} {'tile(us)':>9}  detail")
    print("-" * 92)

    records = []
    n_batches = (len(all_cases) + BATCH_SIZE - 1) // BATCH_SIZE
    for b in range(n_batches):
        batch = all_cases[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        if only_set is not None:
            batch = [c for c in batch if c["case"] in only_set]
            if not batch:
                continue

        batch_out = run_batch(
            runner_bin, batch, args.cases, env,
            args.device, args.warmup, args.iters, args.rounds,
            use_msprof=args.msprof, gap_us=args.gap_us, l2_flush_mb=args.l2_flush_mb,
            timeout_s=args.batch_timeout,
        )

        batch_failed = False
        for c in batch:
            cid = c["case"]
            tm = tc_meta_by_idx[cid]
            vis_tag = "VIS" if c["visible"] else "HID"
            base_fields = {
                "testcase_id": tm["testcase_id"],
                "type": tm["type"],
                "best_time": tb[cid],
                "case": cid,
                "platform_id": tm["ID"],
                "batch": b,
                "visible": c["visible"],
                "dtype": c["dtype"],
                "x_shape": c["x_shape"],
                "y_shape": c["y_shape"],
                "perm": c["perm"],
                "shape": c["shape"],
                "transpose_first": c["transpose_first"],
                "elements": c["elements"],
            }
            if args.fail_fast_batch and batch_failed:
                rec = {
                    **base_fields,
                    "time": None,
                    "precision_ratio": 0,
                    "testcase_status": "Skipped",
                    "score": 0,
                    "case_score": 0,
                    "msg": "",
                    "msprof_us": None,
                    "aiv_us": None,
                    "block_num": None,
                    "dev_us": None,
                    "mean_dev_us": None,
                    "single_dev_us": None,
                    "tiling_us": None,
                    "workspace_bytes": None,
                    "max_abs_diff": None,
                    "detail": "skipped after earlier batch failure",
                }
                records.append(rec)
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {'Skipped':<13} {'-':>9} {'-':>9} {'-':>9}  batch fail-fast")
                continue

            res = batch_out.get(cid)
            if not res or not res.get("ok"):
                err = res.get("error", "no runner output") if res else "missing runner result"
                st = "Time Limit Exceeded" if (res and res.get("tle")) else "Runtime Error"
                batch_failed = True
                rec = {
                    **base_fields,
                    "time": None,
                    "precision_ratio": 0,
                    "testcase_status": st,
                    "score": 0,
                    "case_score": 0,
                    "msg": err,
                    "msprof_us": None,
                    "aiv_us": None,
                    "block_num": None,
                    "dev_us": None,
                    "mean_dev_us": None,
                    "single_dev_us": None,
                    "tiling_us": None,
                    "workspace_bytes": None,
                    "max_abs_diff": None,
                    "detail": err[:160],
                }
                records.append(rec)
                print(f"{b:>3} {cid:>3} {vis_tag:>3} {c['dtype']:<8} {st:<13} {'-':>9} {'-':>9} {'-':>9}  {err[:50]}")
                continue

            cdir = os.path.join(args.cases, str(cid))
            st, ratio, max_diff, detail = verify_case_output(cdir, c)
            if st != "Pass":
                batch_failed = True
            raw_t = res.get(metric)
            if raw_t is None:
                raw_t = res.get("dev_us")
            cal_t = round(raw_t + args.plat_offset, 6) if raw_t is not None else None
            floor_proj_t = round(raw_t + 2.58, 6) if (raw_t is not None and args.msprof) else cal_t
            case_s100 = round(score_case_100(cal_t, tb[cid]), 4) if st == "Pass" else 0
            rec = {
                **base_fields,
                "time": cal_t,
                "precision_ratio": ratio,
                "testcase_status": st,
                "score": 0,
                "case_score": case_s100,
                "msg": "" if st == "Pass" else detail,
                "raw_time_us": raw_t,
                "floor_calibrated_us": floor_proj_t,
                "msprof_us": res.get("msprof_us"),
                "aiv_us": res.get("aiv_us"),
                "block_num": res.get("block_num"),
                "icache_miss_rate": res.get("icache_miss_rate"),
                "iter_durations_us": res.get("iter_durations_us"),
                "dev_us": res.get("dev_us"),
                "mean_dev_us": res.get("mean_dev_us"),
                "single_dev_us": res.get("single_dev_us"),
                "tiling_us": res.get("tiling_us"),
                "workspace_bytes": res.get("workspace_bytes", 0),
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
    overall_status = determine_overall_status(records)
    passed = [r for r in records if r["testcase_status"] == "Pass"]
    vis_recs = [r for r in records if r["visible"]]
    hid_recs = [r for r in records if not r["visible"]]

    vis_score = sum(r.get("case_score", 0) / 50.0 for r in vis_recs if r["testcase_status"] == "Pass")
    hid_score = sum(r.get("case_score", 0) / 50.0 for r in hid_recs if r["testcase_status"] == "Pass")
    total_score = vis_score + hid_score

    vis_times = [r["time"] for r in vis_recs if r["time"] is not None]
    raw_times = [r["raw_time_us"] for r in records if r.get("raw_time_us") is not None]
    sum_all_us = sum(raw_times)
    geomean_us = float(np.exp(np.mean(np.log([max(t, 1e-6) for t in raw_times])))) if raw_times else 0.0

    print("-" * 92)
    print(f"Status: {overall_status}   Pass: {len(passed)}/{len(records)}  "
          f"(Visible {sum(1 for r in vis_recs if r['testcase_status']=='Pass')}/{len(vis_recs)}, "
          f"Hidden {sum(1 for r in hid_recs if r['testcase_status']=='Pass')}/{len(hid_recs)})")
    if vis_times:
        print("Visible 0..4 time(us):", " / ".join(f"{t:.3f}" for t in vis_times))
        print("Platform tbest(us)   :", " / ".join(f"{t:.3f}" for t in visible_tbest))
    print(f"Visible score: {vis_score:.2f}/10.00 (avg {vis_score*10:.2f}/100)   "
          f"Total score: {round(total_score, 2) if overall_status=='Pass' else 0:.2f}/100.00  "
          f"[100/(1+log_1.5(t/T)), offset={args.plat_offset:+.2f}us]")
    print(f"Sum(raw_us): {sum_all_us:.2f} us   GeoMean(raw_us): {geomean_us:.3f} us   Wall: {wall_s:.2f}s")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        payload = build_platform_response(
            pmeta, records, overall_status, total_score, vis_score, hid_score,
            sum_all_us, geomean_us, wall_s, args, metric, tbest_source,
            compile_log="", mask_hidden=args.mask_hidden,
        )
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[REPORT] 平台超集 JSON 报告已写入 {args.out_json}")

    return 0 if overall_status == "Pass" else 1


if __name__ == "__main__":
    sys.exit(main())
