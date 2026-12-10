#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AICore ELF & llvm-objdump 汇编/ICache 布局体检工具（Ascend 910B4）。

检查编译产物 ConfusionTransposeD_*.o 的：
  1. .text 体积与各符号偏移（确认热路径是否在首 16KB AIV ICache 窗口内）
  2. 指令总数与分类计数（DIV/MOD 标量除模、分支、PIPE_BARRIER、SET/WAIT_FLAG、MTE2/MTE3/VEC）
  3. 可选导出指定热点函数的完整 DaVinci ISA 汇编用于微秒级打磨

用法:
  source env.sh
  python3 tools/inspect_isa.py --code-dir /opt/atomgit/confusiontransposeD
  python3 tools/inspect_isa.py --code-dir /opt/atomgit/confusiontransposeD --dump-sym CtdMicro --max-lines 120
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys


def run_text(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-600:]}")
    return r.stdout


def parse_sections(obj_path):
    out = run_text(["readelf", "-SW", obj_path])
    secs = {}
    for line in out.splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", line)
        if m:
            name, addr, off, sz = m.group(1), int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16)
            secs[name] = {"addr": addr, "offset": off, "size": sz}
    return secs


def parse_symbols(obj_path):
    out = run_text(["readelf", "-sW", obj_path])
    syms = []
    for line in out.splitlines():
        m = re.match(r"\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+|0x[0-9a-fA-F]+)\s+(\S+)\s+(\S+)\s+\S+\s+(\S+)\s+(\S+)", line)
        if m:
            val = int(m.group(1), 16)
            sz_s = m.group(2)
            sz = int(sz_s, 16) if sz_s.startswith("0x") else int(sz_s)
            stype, bind, ndx, name = m.group(3), m.group(4), m.group(5), m.group(6)
            if stype == "FUNC" and sz > 0:
                syms.append({"name": name, "offset": val, "size": sz, "bind": bind, "ndx": ndx})
    syms.sort(key=lambda x: x["offset"])
    return syms


def analyze_disasm(obj_path, dump_sym=None, max_lines=150):
    out = run_text(["llvm-objdump", "-d", obj_path])
    cur_fn = None
    fn_stats = {}
    dumped = []
    for line in out.splitlines():
        hm = re.match(r"^([0-9a-fA-F]+)\s+<([^>]+)>:", line)
        if hm:
            cur_fn = hm.group(2)
            fn_stats[cur_fn] = {
                "start_hex": hm.group(1),
                "insns": 0, "pipe_barrier": 0, "set_wait_flag": 0,
                "div_mod": 0, "branches": 0, "mte_copy": 0, "vec_ops": 0,
            }
            if dump_sym and dump_sym.lower() in cur_fn.lower():
                dumped.append(line)
            continue
        if cur_fn is None:
            continue
        im = re.match(r"^\s*([0-9a-fA-F]+):\s+[0-9a-fA-F ]+\t(.+)$", line)
        if not im:
            im = re.match(r"^\s*([0-9a-fA-F]+):\s+\S+\s+(.+)$", line)
        if im:
            st = fn_stats[cur_fn]
            st["insns"] += 1
            asm = im.group(2).strip()
            au = asm.upper()
            if "PIPE_BARRIER" in au or "BARRIER" in au:
                st["pipe_barrier"] += 1
            if "SET_FLAG" in au or "WAIT_FLAG" in au:
                st["set_wait_flag"] += 1
            if re.search(r"\b(SDIV|UDIV|DIV|REM|MOD)\b", au):
                st["div_mod"] += 1
            if re.search(r"\b(B|BL|BR|JMP|CBZ|CBNZ|BEQ|BNE|BLT|BGT|BLE|BGE|LOOP)\b", au):
                st["branches"] += 1
            if any(k in au for k in ("COPY_GM_TO_UBUF", "COPY_UBUF_TO_GM", "COPY_GM_TO_CB", "MOV_OUT_TO_UB", "MTE")):
                st["mte_copy"] += 1
            if re.match(r"^V[A-Z0-9_]+", au):
                st["vec_ops"] += 1
            if dump_sym and dump_sym.lower() in cur_fn.lower() and len(dumped) < max_lines:
                dumped.append(line)
    return fn_stats, dumped


def main():
    ap = argparse.ArgumentParser(description="Inspect Ascend 910B4 AICore ELF & ISA layout")
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--obj-index", type=int, default=0, help="分析第几个 .o（默认 0）")
    ap.add_argument("--dump-sym", help="导出包含该子串的函数汇编")
    ap.add_argument("--max-lines", type=int, default=150)
    ap.add_argument("--out-json", help="保存分析结果 JSON")
    args = ap.parse_args()

    opp = os.path.join(args.code_dir, "build", "packages", "vendors", "confusion_transpose_d_custom")
    objs = sorted(glob.glob(os.path.join(
        opp, "op_impl", "ai_core", "tbe", "kernel", "ascend910b", "confusion_transpose_d", "*.o"
    )))
    if not objs:
        print(f"[ERROR] 找不到编译产物 .o: {opp}")
        return 1

    target = objs[min(args.obj_index, len(objs) - 1)]
    secs = parse_sections(target)
    syms = parse_symbols(target)
    fn_stats, dumped = analyze_disasm(target, args.dump_sym, args.max_lines)

    text_sz = secs.get(".text", {}).get("size", 0)
    print(f"[ISA] Object: {os.path.basename(target)}  file={os.path.getsize(target):,} B  .text={text_sz:,} B ({text_sz/1024:.1f} KiB, 16KB ICache={'FIT' if text_sz <= 16384 else 'SPILL'})")
    print(f"      Total .o count={len(objs)}  unique_sizes={sorted(set(os.path.getsize(p) for p in objs))}")
    print(f"\n{'offset':>8} {'size':>7} {'16KB?':>6} {'insns':>6} {'bar':>4} {'flg':>4} {'div':>4} {'br':>5} {'mte':>4} {'vec':>4}  symbol")
    print("-" * 105)
    for fn, st in sorted(fn_stats.items(), key=lambda kv: int(kv[1]["start_hex"], 16)):
        off = int(st["start_hex"], 16)
        sym_sz = next((s["size"] for s in syms if s["name"] == fn), st["insns"] * 4)
        in_16k = "IN" if (off + sym_sz) <= 16384 else ("PART" if off < 16384 else "OUT")
        print(f"0x{off:06x} {sym_sz:7d} {in_16k:>6} {st['insns']:6d} {st['pipe_barrier']:4d} "
              f"{st['set_wait_flag']:4d} {st['div_mod']:4d} {st['branches']:5d} {st['mte_copy']:4d} {st['vec_ops']:4d}  {fn[:52]}")

    if dumped:
        print(f"\n=== Disassembly matching '{args.dump_sym}' (first {len(dumped)} lines) ===")
        for ln in dumped:
            print(ln)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        json.dump({
            "object": target, "file_bytes": os.path.getsize(target),
            "sections": secs, "symbols": syms, "fn_stats": fn_stats,
        }, open(args.out_json, "w", encoding="utf-8"), indent=2)
        print(f"[SAVED] {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
