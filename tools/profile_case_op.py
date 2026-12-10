#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单点 msprof op (msopprof) 8-CSV 细粒度 PMU 剖析工具（Ascend 910B4）。

对指定瓶颈测点运行 msprof op，提取 OpBasicInfo / PipeUtilization / Memory / MemoryUB /
L2Cache / ResourceConflictRatio 的精确硬件状态向量（可直接喂入 ascend-rag build_optimization_brief）。

用法:
  source env.sh
  python3 tools/profile_case_op.py --case 18 --code-dir /opt/atomgit/confusiontransposeD
  python3 tools/profile_case_op.py --case 31 --l2-flush-mb 216 --code-dir /opt/atomgit/confusiontransposeD
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from judge_npu import CASES_SPEC, DTYPE_BYTES, build_env_for_opp, fmt_shape  # noqa: E402


def to_float(v):
    if v is None:
        return None
    s = str(v).strip().replace("%", "")
    if not s or s.upper() in ("NA", "N/A", "NAN", "-"):
        return None
    try:
        return float(s)
    except Exception:
        return None


def find_target_opprof_dir(out_dir):
    """在 msprof op 输出目录中定位 ConfusionTransposeD 对应的 OPPROF_* 子目录。"""
    op_dirs = sorted(glob.glob(os.path.join(out_dir, "OPPROF_*")))
    # 优先选 OpBasicInfo.csv 里含 ConfusionTransposeD 的最后一个目录（热身后）
    matched = []
    for d in op_dirs:
        bi = os.path.join(d, "OpBasicInfo.csv")
        if os.path.isfile(bi):
            txt = open(bi, "r", encoding="utf-8", errors="replace").read()
            if "ConfusionTransposeD" in txt or "confusion_transpose" in txt.lower():
                matched.append(d)
    if matched:
        return matched[-1]
    return op_dirs[-1] if op_dirs else None


def parse_opprof_dir(op_dir):
    """解析 OPPROF_* 下的全部 CSV，聚合多核 (block_id 0..N-1) 均值与峰值。"""
    csv_files = sorted(glob.glob(os.path.join(op_dir, "*.csv")))
    tables = {}
    agg = {}
    basic = {}

    for path in csv_files:
        base = os.path.basename(path)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        tables[base] = rows
        if base == "OpBasicInfo.csv":
            r0 = rows[0]
            for k, v in r0.items():
                if k and k.strip():
                    fv = to_float(v)
                    basic[k.strip()] = fv if fv is not None else (v.strip() if v else "")
            continue

        # 其余 CSV 每行对应一个 block_id (vector0 / cube0 等)
        col_vals = {}
        for r in rows:
            for k, v in r.items():
                if not k or not k.strip() or k.strip() in ("block_id", "sub_block_id"):
                    continue
                fv = to_float(v)
                if fv is not None:
                    col_vals.setdefault(k.strip(), []).append(fv)
        for k, vals in col_vals.items():
            agg[k] = round(sum(vals) / len(vals), 6)
            if k in ("aiv_time(us)", "aiv_scalar_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio"):
                agg[f"{k}__max"] = round(max(vals), 6)

    def pick(*keys):
        for k in keys:
            if k in basic and isinstance(basic[k], (int, float)):
                return basic[k]
            if k in agg:
                return agg[k]
        return None

    summary = {
        "op_name": basic.get("Op Name"),
        "task_duration_us": pick("Task Duration(us)"),
        "block_dim": int(basic["Block Dim"]) if isinstance(basic.get("Block Dim"), (int, float)) else None,
        "current_freq_mhz": pick("Current Freq"),
        "aiv_time_us": pick("aiv_time(us)"),
        "aiv_time_max_us": pick("aiv_time(us)__max"),
        "aiv_total_cycles": pick("aiv_total_cycles"),
        "aiv_vec_ratio": pick("aiv_vec_ratio"),
        "aiv_scalar_ratio": pick("aiv_scalar_ratio"),
        "aiv_scalar_time_us": pick("aiv_scalar_time(us)"),
        "aiv_mte2_ratio": pick("aiv_mte2_ratio"),
        "aiv_mte2_time_us": pick("aiv_mte2_time(us)"),
        "aiv_mte2_active_bw_gbs": pick("aiv_mte2_active_bw(GB/s)"),
        "aiv_mte3_ratio": pick("aiv_mte3_ratio"),
        "aiv_mte3_time_us": pick("aiv_mte3_time(us)"),
        "aiv_mte3_active_bw_gbs": pick("aiv_mte3_active_bw(GB/s)"),
        "aiv_icache_miss_rate": pick("aiv_icache_miss_rate"),
        "aiv_ub_read_bw_vec_gbs": pick("aiv_ub_read_bw_vector(GB/s)"),
        "aiv_ub_write_bw_vec_gbs": pick("aiv_ub_write_bw_vector(GB/s)"),
        "aiv_ub_read_bw_scalar_gbs": pick("aiv_ub_read_bw_scalar(GB/s)"),
        "aiv_ub_write_bw_scalar_gbs": pick("aiv_ub_write_bw_scalar(GB/s)"),
        "aiv_main_mem_read_bw_gbs": pick("aiv_main_mem_read_bw(GB/s)"),
        "aiv_main_mem_write_bw_gbs": pick("aiv_main_mem_write_bw(GB/s)"),
        "read_main_mem_kb": pick("read_main_memory_datas(KB)"),
        "write_main_mem_kb": pick("write_main_memory_datas(KB)"),
        "l2_read_hit_pct": pick("aiv_read_hit_rate(%)"),
        "l2_write_hit_pct": pick("aiv_write_hit_rate(%)"),
        "l2_total_hit_pct": pick("aiv_total_hit_rate(%)"),
        "vec_bankgroup_cflt": pick("aiv_vec_bankgroup_cflt_ratio"),
        "vec_bank_cflt": pick("aiv_vec_bank_cflt_ratio"),
        "vec_mte_cflt": pick("aiv_vec_mte_cflt_ratio"),
        "mte2_wait_ratio": pick("aiv_mte2_wait_ratio"),
        "mte3_wait_ratio": pick("aiv_mte3_wait_ratio"),
        "scalar_wait_ib_us": pick("aiv_scalar_wait_ib_time(us)"),
        "scalar_wait_us": pick("aiv_scalar_wait_time(us)"),
    }
    summary = {k: v for k, v in summary.items() if v is not None}
    return summary, sorted(tables.keys()), basic, agg


def main():
    ap = argparse.ArgumentParser(description="Single-case msprof op 8-CSV PMU profiler")
    ap.add_argument("--case", type=int, required=True, help="目标测点 ID (0..49)")
    ap.add_argument("--code-dir", default=os.path.join(ROOT, "code"))
    ap.add_argument("--runner-bin", default=os.path.join(ROOT, "runner", "build", "npu_runner"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "cases"))
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    ap.add_argument("--warmup", type=int, default=2, help="跳过前 warmup 次 launch，采集热身后 1 次")
    ap.add_argument("--l2-flush-mb", type=int, default=0, help=">0 时每次前清 L2（如大张量设 216）")
    ap.add_argument("--boost-ms", type=int, default=0, help="msprof op 内默认 0（replay 本身已升至 1650MHz）")
    ap.add_argument("--metrics", default="PipeUtilization,Memory,MemoryUB,L2Cache,ResourceConflictRatio")
    ap.add_argument("--keep-dir", help="保留完整 msprof op 原始 8-CSV 目录")
    ap.add_argument("--out-json", help="保存解析后的 PMU JSON")
    args = ap.parse_args()

    all_cases = json.load(open(CASES_SPEC, "r", encoding="utf-8"))
    c = all_cases[args.case]
    env, _ = build_env_for_opp(args.code_dir)
    os.makedirs(os.path.join(args.cases, str(args.case), "output"), exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
        mf = tf.name
        nbytes = c["elements"] * DTYPE_BYTES[c["dtype"]]
        row = [
            str(args.case), os.path.abspath(os.path.join(args.cases, str(args.case))),
            c["dtype"], fmt_shape(c["x_shape"]), fmt_shape(c["y_shape"]),
            fmt_shape(c["perm"]), fmt_shape(c["shape"]),
            "1" if c["transpose_first"] else "0", str(nbytes), str(nbytes),
        ]
        tf.write("\t".join(row) + "\n")

    out_dir = args.keep_dir if args.keep_dir else tempfile.mkdtemp(prefix=f"msop_c{args.case}_")
    os.makedirs(out_dir, exist_ok=True)
    try:
        app = (f"{args.runner_bin} {mf} {args.device} {args.warmup} 1 1 msprof "
               f"{args.case} 0 {args.l2_flush_mb} {args.boost_ms}")
        cmd = [
            "msprof", "op",
            f"--output={out_dir}",
            f"--aic-metrics={args.metrics}",
            "--kernel-name=ConfusionTransposeD",
            f"--launch-skip-before-match={args.warmup}",
            "--launch-count=1",
            "--replay-mode=kernel",
            f"--application={app}",
        ]
        print(f"[MSPROF-OP] case={args.case} dtype={c['dtype']} x={c['x_shape']} bytes={nbytes} l2_flush={args.l2_flush_mb}MiB ...")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print("[ERROR] msprof op failed:", r.returncode)
            print(r.stdout[-1200:])
            print(r.stderr[-1200:])
            return 1

        op_dir = find_target_opprof_dir(out_dir)
        if not op_dir:
            print("[WARN] --kernel-name=ConfusionTransposeD 未匹配，自动回退无过滤模式重试 ...")
            cmd_fb = [x for x in cmd if not x.startswith("--kernel-name=") and not x.startswith("--launch-skip-before-match=")]
            r = subprocess.run(cmd_fb, env=env, capture_output=True, text=True, timeout=180)
            op_dir = find_target_opprof_dir(out_dir)
            if not op_dir:
                print("[ERROR] 仍未生成 OPPROF 目录:\n", r.stdout[-800:])
                return 1

        summary, csv_names, basic, agg = parse_opprof_dir(op_dir)
        payload = {
            "case": args.case,
            "dtype": c["dtype"],
            "x_shape": c["x_shape"],
            "y_shape": c["y_shape"],
            "perm": c["perm"],
            "shape": c["shape"],
            "transpose_first": c["transpose_first"],
            "bytes": nbytes,
            "l2_flush_mb": args.l2_flush_mb,
            "opprof_dir": op_dir if args.keep_dir else os.path.basename(op_dir),
            "csv_files": csv_names,
            "msprof_metrics": summary,
            "basic_info": basic,
            "all_agg_metrics": agg,
        }
        print("\n=== msprof op Hardware State Vector (ready for build_optimization_brief) ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"CSV tables parsed ({len(csv_names)}): {csv_names}")
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            json.dump(payload, open(args.out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
            print(f"[SAVED] {args.out_json}")
        return 0
    finally:
        if os.path.exists(mf):
            os.remove(mf)
        if not args.keep_dir and os.path.isdir(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
