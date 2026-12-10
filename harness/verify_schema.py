#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 judge_npu.py 输出 JSON 是否严格超集对齐 cannjudge GET /api/submissions/<sid>。

用法:
  python3 harness/verify_schema.py reports/schema_verified.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PLATFORM_META = os.path.join(ROOT, "data", "platform_meta.json")

REQUIRED_TOP_KEYS = [
    "_id", "ID", "user_id", "problem_id", "create_time", "status", "score",
    "judge_revision", "public_only", "judge_missing_cases", "valid", "result",
    "theory_score", "__v", "problem", "contest", "group", "user",
    "total_testcase_count", "can_view_code", "files",
    "tiling_h", "tiling_key_h", "tiling_key_cpp", "host_cpp", "kernel_cpp",
]

REQUIRED_RESULT_KEYS = [
    "testcase_id", "time", "precision_ratio", "testcase_status",
    "score", "type", "best_time", "msg",
]

VALID_STATUSES = {"Pass", "Wrong Answer", "Runtime Error", "Compile Error", "Time Limit Exceeded"}
VALID_TC_STATUSES = VALID_STATUSES | {"Skipped", "Hidden"}


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 harness/verify_schema.py <report.json>")
        return 1
    rep = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    meta = json.load(open(PLATFORM_META, "r", encoding="utf-8"))

    errs = []
    missing_top = [k for k in REQUIRED_TOP_KEYS if k not in rep]
    if missing_top:
        errs.append(f"缺少顶层平台字段: {missing_top}")

    # 静态元数据精确值校验
    if rep.get("problem_id") != meta["problem_id"]:
        errs.append(f"problem_id 不匹配: {rep.get('problem_id')} != {meta['problem_id']}")
    if rep.get("total_testcase_count") != 50:
        errs.append(f"total_testcase_count != 50: {rep.get('total_testcase_count')}")
    if rep.get("problem") != meta["problem"]:
        errs.append("problem 对象不完全一致")
    if rep.get("contest") != meta["contest"]:
        errs.append("contest 对象不完全一致")
    if rep.get("group") != meta["group"]:
        errs.append("group 对象不完全一致")
    if rep.get("status") not in VALID_STATUSES:
        errs.append(f"非法 status: {rep.get('status')}")
    for fi, fobj in enumerate(rep.get("files", [])):
        for fk in ("path", "key", "label", "content", "editable"):
            if fk not in fobj:
                errs.append(f"files[{fi}] 缺少字段: {fk}")
                break

    res = rep.get("result", [])
    if len(res) != 50:
        errs.append(f"result 长度 {len(res)} != 50")
    else:
        for i, (r, tm) in enumerate(zip(res, meta["testcases"])):
            mk = [k for k in REQUIRED_RESULT_KEYS if k not in r]
            if mk:
                errs.append(f"result[{i}] 缺少字段: {mk}")
                break
            if r["testcase_id"] != tm["testcase_id"]:
                errs.append(f"result[{i}].testcase_id {r['testcase_id']} != {tm['testcase_id']}")
                break
            if r["type"] != tm["type"]:
                errs.append(f"result[{i}].type {r['type']} != {tm['type']}")
                break
            if r["testcase_status"] not in VALID_TC_STATUSES:
                errs.append(f"result[{i}].testcase_status 非法: {r['testcase_status']}")
                break

    extra_top = sorted(set(rep.keys()) - set(REQUIRED_TOP_KEYS))
    extra_res = sorted(set(res[0].keys()) - set(REQUIRED_RESULT_KEYS)) if res else []

    if errs:
        print("✗ SCHEMA 校验失败:")
        for e in errs:
            print("  -", e)
        return 1

    print(f"✓ 顶层平台字段 26/26 全部匹配 (+{len(extra_top)} 本地扩展字段)")
    print(f"✓ result[0..49] 全部 50 个 testcase_id 与 8/8 平台字段全部匹配 (+{len(extra_res)} 本地扩展字段)")
    print(f"  status={rep['status']}  score={rep['score']}  problem_id={rep['problem_id']}  files={len(rep['files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
