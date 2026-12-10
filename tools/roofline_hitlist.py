#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ascend 910B4 50 点 Roofline 物理下界与计分梯度排序器（ROI Hit-List）。

按 910B4 实测物理参数（HBM 峰值 1,088 GB/s + 平台 aclnn 空核发射底板 3.28 us + 可见 5 点真 tbest）
计算每个测点的物理下界 T_floor，并按可回收平台总分潜力 (100 - case_score_roofline)/50 降序排列。

用法:
  python3 tools/roofline_hitlist.py --report reports/compass_baseline50.json --top 20
  python3 tools/roofline_hitlist.py --write-tbest data/tbest_roofline.json
  python3 tools/roofline_hitlist.py --report reports/exp1.json --baseline reports/compass_baseline50.json
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CASES_SPEC = os.path.join(ROOT, "data", "cases50.json")
PLATFORM_META = os.path.join(ROOT, "data", "platform_meta.json")

DTYPE_BYTES = {
    "float32": 4, "float16": 2, "bfloat16": 2,
    "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8,
}

# Verified 910B4 calibrated physical constants
HBM_PEAK_GBPS = 1088.0
PLAT_EMPTY_FLOOR_US = 3.280  # platform live minimum tbest across visible cases


def score_case_100(t_us, tbest_us):
    if t_us is None or t_us <= 0 or tbest_us <= 0:
        return 0.0
    if t_us <= tbest_us:
        return 100.0
    return 100.0 / (1.0 + math.log(t_us / tbest_us) / math.log(1.5))


def build_roofline_tbest():
    cases = json.load(open(CASES_SPEC, "r", encoding="utf-8"))
    pmeta = json.load(open(PLATFORM_META, "r", encoding="utf-8"))
    vis_tb = pmeta["visible_tbest_us"]
    out = []
    for c in cases:
        cid = c["case"]
        nbytes = c["elements"] * DTYPE_BYTES[c["dtype"]]
        if cid < len(vis_tb):
            t_floor = float(vis_tb[cid])
        else:
            # 读 + 写 = 2 * bytes；在 910B4 1088 GB/s 下传输下界 + 平台空核底板 3.28us
            bw_us = (2.0 * nbytes) / (HBM_PEAK_GBPS * 1e3)
            t_floor = round(PLAT_EMPTY_FLOOR_US + bw_us, 4)
        out.append(t_floor)
    return out


def main():
    ap = argparse.ArgumentParser(description="910B4 50-case Roofline Hit-List & A/B Comparator")
    ap.add_argument("--report", help="当前 compass/msprof JSON 报告")
    ap.add_argument("--baseline", help="可选基线 JSON 报告（输出逐点增量与回归告警）")
    ap.add_argument("--write-tbest", help="将 50 点物理下界写入指定 JSON 文件")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    tbest_rf = build_roofline_tbest()
    if args.write_tbest:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_tbest)), exist_ok=True)
        json.dump(tbest_rf, open(args.write_tbest, "w", encoding="utf-8"), indent=2)
        print(f"[SAVED] 50-case 910B4 Roofline tbest -> {args.write_tbest}")

    if not args.report:
        return 0

    rep = json.load(open(args.report, "r", encoding="utf-8"))
    base = json.load(open(args.baseline, "r", encoding="utf-8")) if args.baseline else None
    base_by_id = {r["case"]: r for r in base["result"]} if base else {}

    cases = json.load(open(CASES_SPEC, "r", encoding="utf-8"))
    rows = []
    tot_rf_score = 0.0
    tot_base_score = 0.0
    for r in rep["result"]:
        cid = r["case"]
        c = cases[cid]
        nbytes = c["elements"] * DTYPE_BYTES[c["dtype"]]
        t_plat = r.get("floor_calibrated_us") or r.get("time")
        t_raw = r.get("raw_time_us")
        t_fl = tbest_rf[cid]
        sc = score_case_100(t_plat, t_fl) if r["testcase_status"] == "Pass" else 0.0
        tot_rf_score += sc / 50.0
        gain_pts = (100.0 - sc) / 50.0
        excess_us = (t_plat - t_fl) if t_plat is not None else 0.0

        delta_us = None
        if cid in base_by_id:
            bt = base_by_id[cid].get("floor_calibrated_us") or base_by_id[cid].get("time")
            bsc = score_case_100(bt, t_fl) if base_by_id[cid]["testcase_status"] == "Pass" else 0.0
            tot_base_score += bsc / 50.0
            if bt is not None and t_plat is not None:
                delta_us = t_plat - bt

        rows.append({
            "case": cid, "vis": "V" if c["visible"] else "H", "dtype": c["dtype"],
            "bytes": nbytes, "raw_us": t_raw, "plat_us": t_plat, "floor_us": t_fl,
            "excess_us": excess_us, "blk": r.get("block_num"), "icm": r.get("icache_miss_rate"),
            "l2cold_us": r.get("l2cold_us"), "hbm_gbps": r.get("hbm_gbps"),
            "sc": sc, "gain_pts": gain_pts, "delta_us": delta_us,
        })

    rows.sort(key=lambda x: -x["gain_pts"])
    print(f"\n=== 910B4 Roofline Hit-List (Est Roofline-Weighted Score: {tot_rf_score:.2f}/100.00"
          + (f", vs baseline {tot_base_score:.2f} -> {tot_rf_score - tot_base_score:+.2f} pts" if base else "")
          + ") ===")
    print(f"{'id':>3} {'v':>1} {'dtype':<8} {'bytes':>8} {'raw(us)':>8} {'plat(us)':>8} {'Tfl(us)':>7} "
          f"{'ex(us)':>7} {'blk':>3} {'icm':>4} {'sc':>6} {'+pts':>5} {'d_base':>7}  note")
    print("-" * 108)
    for x in rows[:args.top]:
        note = ""
        if x["l2cold_us"] is not None:
            note = f"l2cold={x['l2cold_us']:.2f}us ({x['hbm_gbps']:.0f}GB/s)"
        elif x["bytes"] <= 1024 and (x["blk"] or 1) > 1:
            note = f"MICRO blk={x['blk']}!"
        elif (x["icm"] or 0) >= 0.03:
            note = f"warm icm={x['icm']:.2f}"
        du = f"{x['delta_us']:+.3f}" if x["delta_us"] is not None else "-"
        print(f"{x['case']:>3} {x['vis']:>1} {x['dtype']:<8} {x['bytes']:>8} "
              f"{(x['raw_us'] or 0):>8.3f} {(x['plat_us'] or 0):>8.3f} {x['floor_us']:>7.3f} "
              f"{x['excess_us']:>7.3f} {(x['blk'] or 0):>3} {(x['icm'] or 0):>4.2f} "
              f"{x['sc']:>6.1f} {x['gain_pts']:>5.2f} {du:>7}  {note}")

    if base:
        regs = [x for x in rows if x["delta_us"] is not None and x["delta_us"] > 0.15]
        if regs:
            print(f"\n[!] Regressions (> +0.15us vs baseline): {len(regs)} cases")
            for x in sorted(regs, key=lambda z: -z["delta_us"])[:10]:
                print(f"    case {x['case']:2d}: {x['delta_us']:+.3f}us ({x['plat_us']:.3f}us)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
