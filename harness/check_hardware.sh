#!/usr/bin/env bash
# 硬件/软件自检：逐项比对 cannjudge 判题机的实测基线
#
# 用法: bash harness/check_hardware.sh
# 退出码: 0=全部对上  1=有偏差

set -u

PASS=0
FAIL=0
WARN=0

ok()   { printf '  \033[32m✓\033[0m %-38s %s\n' "$1" "$2"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31m✗\033[0m %-38s %s\n' "$1" "$2"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[33m!\033[0m %-38s %s\n' "$1" "$2"; WARN=$((WARN+1)); }

echo "=============================================================="
echo " cannjudge 判题机基线自检"
echo " 基线来源: 容器内探针实测 (docs/01-hardware.md, docs/02-software-stack.md)"
echo "=============================================================="

# ---------------------------------------------------------------- OS
echo
echo "[1] 操作系统"
if [ -f /etc/os-release ]; then
  . /etc/os-release
  if [ "${VERSION_ID:-}" = "22.04" ]; then
    ok "OS" "$PRETTY_NAME"
  else
    bad "OS" "$PRETTY_NAME (基线 Ubuntu 22.04.4 LTS)"
  fi
else
  warn "OS" "无 /etc/os-release"
fi

KV=$(uname -r)
case "$KV" in
  5.15.0-91-generic) ok "kernel" "$KV" ;;
  5.15.*)            warn "kernel" "$KV (基线 5.15.0-91-generic，同大版本可接受)" ;;
  *)                 warn "kernel" "$KV (基线 5.15.0-91-generic)" ;;
esac

# ---------------------------------------------------------------- NPU
echo
echo "[2] NPU"
if command -v npu-smi >/dev/null 2>&1; then
  INFO=$(npu-smi info 2>/dev/null)
  if echo "$INFO" | grep -qi "910B4"; then
    ok "型号" "Ascend 910B4"
  elif echo "$INFO" | grep -qiE "910B|910"; then
    MODEL=$(echo "$INFO" | grep -oE '910[A-Za-z0-9_]*' | head -1)
    bad "型号" "$MODEL (基线 910B4；AIC/AIV/L2 不同则耗时不可比)"
  else
    bad "型号" "未识别为 910 系列"
  fi
  echo "$INFO" | sed -n '1,12p' | sed 's/^/      /'
else
  bad "npu-smi" "未安装或不在 PATH"
fi

# platform_config ini
INI=""
for d in /home/judge/Ascend/cann-*/aarch64-linux/data/platform_config \
         /usr/local/Ascend/ascend-toolkit/latest/*/data/platform_config \
         "$HOME"/Ascend/cann-*/aarch64-linux/data/platform_config; do
  [ -d "$d" ] && INI="$d" && break
done

if [ -n "$INI" ]; then
  F="$INI/Ascend910B4-1.ini"
  if [ -f "$F" ]; then
    AIC=$(grep -oE '^ai_core_cnt=[0-9]+' "$F" | cut -d= -f2)
    AIV=$(grep -oE '^vector_core_cnt=[0-9]+' "$F" | cut -d= -f2)
    HBM=$(grep -oE '^memory_size=[0-9]+' "$F" | cut -d= -f2)
    L2=$(grep -oE '^l2_size=[0-9]+' "$F" | cut -d= -f2)
    UB=$(grep -oE '^ub_size=[0-9]+' "$F" | cut -d= -f2)
    [ "${AIC:-}" = "20" ] && ok "AIC" "20" || bad "AIC" "${AIC:-?} (基线 20)"
    [ "${AIV:-}" = "40" ] && ok "AIV" "40" || bad "AIV" "${AIV:-?} (基线 40)"
    [ "${HBM:-}" = "34359738368" ] && ok "HBM" "32 GiB" || bad "HBM" "${HBM:-?} B (基线 34359738368)"
    if [ "${L2:-}" = "176160768" ]; then
      ok "L2" "168 MiB"
    elif [ "${L2:-}" = "100663296" ]; then
      bad "L2" "96 MiB (这是外部资料的值，平台实测是 168 MiB)"
    else
      bad "L2" "${L2:-?} B (基线 176160768 = 168 MiB)"
    fi
    [ "${UB:-}" = "196608" ] && ok "UB" "192 KiB" || bad "UB" "${UB:-?} B (基线 196608)"
  else
    warn "platform_config" "$INI 下无 Ascend910B4-1.ini"
  fi
else
  warn "platform_config" "未找到 platform_config 目录"
fi

# ---------------------------------------------------------------- CANN
echo
echo "[3] CANN / Driver"
CANN=$(echo "${ASCEND_HOME_PATH:-}" | grep -oE 'cann-[0-9.]+' | head -1)
if [ -n "$CANN" ]; then
  [ "$CANN" = "cann-9.1.0" ] && ok "CANN (ASCEND_HOME_PATH)" "$CANN" \
    || bad "CANN (ASCEND_HOME_PATH)" "$CANN (基线 cann-9.1.0)"
elif [ -n "${ASCEND_TOOLKIT_HOME:-}" ]; then
  C2=$(echo "$ASCEND_TOOLKIT_HOME" | grep -oE 'cann-[0-9.]+' | head -1)
  [ "$C2" = "cann-9.1.0" ] && ok "CANN (TOOLKIT_HOME)" "$C2" \
    || bad "CANN (TOOLKIT_HOME)" "${C2:-?} (基线 cann-9.1.0)"
else
  warn "CANN" "ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME 均未设置"
fi

VI=/usr/local/Ascend/driver/version.info
if [ -f "$VI" ]; then
  DV=$(grep -oE '^Version=[0-9.]+' "$VI" | cut -d= -f2)
  IV=$(grep -oE '^Innerversion=\S+' "$VI" | cut -d= -f2)
  [ "${DV:-}" = "25.5.1" ] && ok "Driver" "25.5.1 ($IV)" \
    || bad "Driver" "${DV:-?} (基线 25.5.1)"
else
  warn "Driver" "$VI 不存在"
fi

# ---------------------------------------------------------------- 环境变量
echo
echo "[4] 环境变量（影响耗时，建议对齐）"
chk_env() {
  local k="$1" want="$2" got="${!1:-}"
  if [ -z "$got" ]; then
    warn "$k" "未设置 (平台: $want)"
  elif [ "$got" = "$want" ]; then
    ok "$k" "$got"
  else
    warn "$k" "$got (平台: $want)"
  fi
}
chk_env OMP_NUM_THREADS 1
chk_env MKL_NUM_THREADS 1
chk_env OPENBLAS_NUM_THREADS 1
chk_env TF_NUM_INTEROP_THREADS 1
chk_env TF_NUM_INTRAOP_THREADS 1
chk_env PYTHONHASHSEED 0
chk_env TZ UTC

# ---------------------------------------------------------------- 宿主
echo
echo "[5] 宿主资源"
MEM_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo 2>/dev/null)
if [ -n "$MEM_KB" ]; then
  MEM_GIB=$((MEM_KB/1024/1024))
  if [ "$MEM_GIB" -ge 1400 ]; then
    ok "内存" "${MEM_GIB} GiB"
  else
    warn "内存" "${MEM_GIB} GiB (平台 1.47 TiB；单机复刻不必对齐)"
  fi
fi
NPROC=$(grep -c ^processor /proc/cpuinfo 2>/dev/null)
[ -n "$NPROC" ] && warn "CPU 核数(可见)" "$NPROC (平台容器内 24，宿主 192)"
ALLOWED=$(awk -F: '/Cpus_allowed_list/{print $2}' /proc/self/status 2>/dev/null | tr -d ' \t')
[ -n "$ALLOWED" ] && ok "Cpus_allowed_list" "$ALLOWED"

# ---------------------------------------------------------------- Python
echo
echo "[6] 本地 harness 依赖"
python3 - <<'PY' 2>/dev/null
import sys
try:
    import numpy
    print(f"  \033[32m✓\033[0m {'numpy':<38} {numpy.__version__}")
except ImportError:
    print(f"  \033[31m✗\033[0m {'numpy':<38} MISSING")
try:
    import ml_dtypes
    print(f"  \033[32m✓\033[0m {'ml_dtypes (bfloat16)':<38} {ml_dtypes.__version__}")
except ImportError:
    print(f"  \033[33m!\033[0m {'ml_dtypes (bfloat16)':<38} MISSING（case 2/12 需要）")
PY

# ---------------------------------------------------------------- 汇总
echo
echo "=============================================================="
printf ' 通过 %d   偏差 %d   警告 %d\n' "$PASS" "$FAIL" "$WARN"
if [ "$FAIL" -gt 0 ]; then
  echo " 有偏差项 → 性能数据与平台不可比，请参考 docs/08-gaps.md"
  echo "=============================================================="
  exit 1
fi
echo "=============================================================="
exit 0
