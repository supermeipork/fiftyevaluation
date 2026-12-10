#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单点 msprof op (msopprof) 8-CSV 细粒度 PMU 剖析工具（Ascend 910B4）。

对指定瓶颈测点运行 msprof op，提取 PipeUtilization / Memory / MemoryUB / L2Cache /
ResourceConflictRatio，输出结构化 JSON（可直接喂入 ascend-rag build_optimization_brief）。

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


def parse_op_csvs(out_dir):
    """解析 msprof op 输出目录中的所有 CSV，返回按文件名聚合的最后一次 ConfusionTransposeD 记录。"""
    csv_files = sorted(glob.glob(os.path.join(out_dir, "**", "*.csv"), recursive=True))
    tables = {}
    for path in csv_files:
        base = os.path.basename(path)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        # 优先筛选 ConfusionTransposeD 行；若表本身无 Name 列则取全部行
        ctd_rows = []
        for r in rows:
            name_val = (r.get("Op Name") or r.get("Name") or r.get("Kernel Name")
                        or r.get("OP Type") or "")
            if "confusion_transpose" in name_val.lower() or "confusiontransposed" in name_val.lower():
                ctd_rows.append(r)
        picked = ctd_rows if ctd_rows else rows
        tables[base] = picked
    return tables


def extract_key_metrics(tables):
    """抽取给 RAG build_optimization_brief 用的核心硬件状态向量。"""
    flat = {}
    for fname, rows in tables.items():
        # 取最后一次 launch（热身后）或全部指标行
        if len(rows) > 1 and ("Metric" in rows[0] or "Item" in rows[0]):
            for r in rows:
                k = r.get("Metric") or r.get("Item") or ""
                v = r.get("Value") or r.get("value") or ""
                if k:
                    flat[f"{fname}:{k}"] = v
        else:
            row = rows[-1]
            for k, v in row.items():
                if k and v not in (None, "", "N/A"):
                    flat[k.strip()] = v.strip()

    def to_float(val):
        try:
            return float(str(val).replace("%", "").strip())
        except Exception:
            return None

    # 标准化常用字段名（兼容不同 CANN msopprof 版本列名）
    aliases = {
        "duration_us": ["Task Duration(us)", "Duration(us)", "aiv_time(us)"],
        "aiv_vec_ratio": ["aiv_vec_ratio", "vec_ratio", "Vector Ratio"],
        "aiv_scalar_ratio": ["aiv_scalar_ratio", "scalar_ratio", "Scalar Ratio"],
        "aiv_mte2_ratio": ["aiv_mte2_ratio", "mte2_ratio", "MTE2 Ratio"],
        "aiv_mte3_ratio": ["aiv_mte3_ratio", "mte3_ratio", "MTE3 Ratio"],
        "aiv_icache_miss_rate": ["aiv_icache_miss_rate", "icache_miss_rate"],
        "ub_read_bw_gbs": ["ub_read_bw(GB/s)", "UB Read Bandwidth(GB/s)"],
        "ub_write_bw_gbs": ["ub_write_bw(GB/s)", "UB Write Bandwidth(GB/s)"],
        "l2_read_hit_rate": ["l2_read_hit_rate", "L2 Read Hit Rate", "read_hit_rate"],
        "l2_write_hit_rate": ["l2_write_hit_rate", "L2 Write Hit Rate", "write_hit_rate"],
        "ub_bank_conflict": ["ub_bank_conflict", "r_bank_conflict", "w_bank_conflict",
                             "aiv_vec_bankgroup_cflt_ratio", "aiv_vec_bank_cflt_ratio"],
    }
    summary = {}
    lower_flat = {k.lower(): v for k, v in flat.items()}
    for std_k, cand_list in aliases.items():
        for cand in cand_list:
            if cand.lower() in lower_flat:
                fv = to_float(lower_flat[cand.lower()])
                summary[std_k] = fv if fv is not None else lower_flat[cand.lower()]
                break
    return summary, flat


def main():
    ap = argparse.ArgumentParser(description="Single-case msprof op 8-CSV PMU profiler")
    ap.add_argument("--case", type=int, required=True, help="目标测点 ID (0..49)")
    ap.add_argument("--code-dir", default=os.path.join(ROOT, "code"))
    ap.add_argument("--runner-bin", default=os.path.join(ROOT, "runner", "build", "npu_runner"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "cases"))
    ap.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    ap.add_argument("--warmup", type=int, default=2, help="热身次数（msprof op kernel replay 会自动重放）")
    ap.add_argument("--l2-flush-mb", type=int, default=0, help=">0 时每次前清 L2（如大张量设 216）")
    ap.add_argument("--boost-ms", type=int, default=160)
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
            "--kernel-name=confusion_transpose_d",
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

        tables = parse_op_csvs(out_dir)
        summary, raw_flat = extract_key_metrics(tables)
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
            "csv_files": sorted(tables.keys()),
            "msprof_metrics": summary,
            "all_fields": raw_flat,
        }
        print("\n=== msprof op Key Hardware State Vector ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"CSV tables parsed ({len(tables)}): {sorted(tables.keys())}")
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
