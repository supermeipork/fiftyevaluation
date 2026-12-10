#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提交前合规自检（对照 cannjudge ICT 2323 平台白名单与源码过滤器）。

检查项：
  1. 7 个可编辑白名单文件存在且非空
  2. 单文件大小 <= 512 KB
  3. 扫描平台已知禁用子串（含 snprintf 内含 printf 等陷阱）
  4. 检查 op_host/op_kernel/op_api 自定义文件总数 <= 20
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

WHITELIST_7 = [
    "op_host/confusion_transpose_d_def.cpp",
    "op_host/confusion_transpose_d_infershape.cpp",
    "op_host/confusion_transpose_d_tiling.cpp",
    "op_kernel/confusion_transpose_d.cpp",
    "op_kernel/confusion_transpose_d.h",
    "op_kernel/confusion_transpose_d_tiling_data.h",
    "op_kernel/confusion_transpose_d_tiling_key.h",
]

MAX_FILE_BYTES = 512 * 1024

BANNED_SUBSTRINGS = [
    "printf", "cout", "cerr", "puts", "putchar", "fwrite", "freopen",
    "syscall", "dlopen", "dlsym", "asm", "##",
    "socket", "connect", "sendto", "sendmsg", "recvfrom", "recvmsg",
    "getaddrinfo", "gethostbyname", "inet_",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", default=os.path.join(ROOT, "code"))
    args = ap.parse_args()

    errors = []
    warnings = []

    for rel in WHITELIST_7:
        p = os.path.join(args.code_dir, rel)
        if not os.path.isfile(p):
            errors.append(f"缺少白名单文件: {rel}")
            continue
        sz = os.path.getsize(p)
        if sz == 0:
            errors.append(f"文件为空: {rel}")
        if sz > MAX_FILE_BYTES:
            errors.append(f"超出 512KB 上限: {rel} ({sz} B)")
        text = open(p, "r", encoding="utf-8", errors="replace").read()
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in BANNED_SUBSTRINGS:
                if pat in line:
                    warnings.append(f"{rel}:{lineno}: 命中敏感子串 '{pat}' -> {line.strip()[:80]}")

    custom_count = 0
    for d in ("op_host", "op_kernel", "op_api"):
        dp = os.path.join(args.code_dir, d)
        if not os.path.isdir(dp):
            continue
        for fn in os.listdir(dp):
            if fn.endswith((".h", ".cpp")):
                custom_count += 1
    if custom_count > 20:
        errors.append(f"自定义 .h/.cpp 文件数 {custom_count} 超过上限 20")

    print(f"检查目录: {args.code_dir}")
    print(f"源码文件数: {custom_count}/20")
    if warnings:
        print(f"\n[!] 源码过滤器告警 ({len(warnings)} 处，提交到 cannjudge 可能返回 400):")
        for w in warnings[:30]:
            print("  ", w)
        if len(warnings) > 30:
            print(f"   ... 其余 {len(warnings) - 30} 处略")
    if errors:
        print(f"\n[✗] 严重错误 ({len(errors)} 处):")
        for e in errors:
            print("  ", e)
        return 1
    if not warnings:
        print("[✓] 全部 7 个白名单文件通过大小与源码过滤器自检")
    return 0


if __name__ == "__main__":
    sys.exit(main())
