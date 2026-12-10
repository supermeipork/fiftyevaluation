#!/usr/bin/env bash
# One-command bootstrap for a fresh GitCode Notebook 910B4 container
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/venv/bin:/usr/local/bin:${PATH}"

mkdir -p /opt/atomgit/.pylib
if ! PYTHONPATH="/opt/atomgit/.pylib:${PYTHONPATH:-}" python3 -c "import ml_dtypes" 2>/dev/null; then
  echo "[BOOTSTRAP] Installing ml_dtypes==0.5.1 into /opt/atomgit/.pylib ..."
  python3 -m pip install --target /opt/atomgit/.pylib --no-deps 'ml_dtypes==0.5.1' -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

# shellcheck disable=SC1091
source "$ROOT/env.sh"
python3 "$ROOT/harness/verify_spec.py"
python3 "$ROOT/harness/gen_cases.py" --out "$ROOT/cases" --seed 42
echo "[BOOTSTRAP] Ready. Run: source env.sh && python3 harness/judge_npu.py --build -j8"
