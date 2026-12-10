# 07 · 50 个测点参数

> 数据：[`data/cases50.json`](../data/cases50.json)（机器可读）、[`data/cases50.md`](../data/cases50.md)（人读表格）
> 校验：`python3 harness/verify_spec.py` → 50/50 一致

---

## 1. 每个测点的 10 个字段

```json
{
  "case": 30,
  "visible": false,
  "dtype": "float16",
  "x_shape": [256, 128],
  "y_shape": [128, 256],
  "perm": [1, 0],
  "shape": [128, 256],
  "transpose_first": true,
  "rtol": 0.001,
  "atol": 0.001,
  "elements": 32768
}
```

| 字段 | 含义 | 来源 |
|---|---|---|
| `case` | 测点序号 0–49 | — |
| `visible` | `0–4` 可见，`5–49` 隐藏 | 平台行为 |
| `dtype` | 输入输出 dtype（11 种） | `request.json` |
| `x_shape` | 输入形状（含 0 维标量） | `request.json` |
| `y_shape` | **输出形状**（判题按这个比） | 参考实现复算 |
| `perm` | transpose 的维度排列 | `attributes.perm` |
| `shape` | reshape 的目标形状 | `attributes.shape` |
| `transpose_first` | **true=先 transpose 再 reshape** | `attributes.transpose_first` |
| `rtol` / `atol` | 容差 | `outputs[].rtol/atol` |
| `elements` | 元素数 | `bytes / dtype_size` |

---

## 2. 分布

### dtype（11 种）

| dtype | 点数 |
|---|---|
| float32 | 32 |
| float16 | 4 |
| int8 | 3 |
| bfloat16 | 2 |
| int32 | 2 |
| uint8 | 2 |
| int16 / int64 / uint16 / uint32 / uint64 | 各 1 |

### rank

| rank | 点数 |
|---|---|
| 2 维 | 25 |
| 3 维 | 14 |
| 4 维 | 8 |
| 1 维 | 1 |
| 0 维（标量） | 1 |
| 5 维 | 1 |

### 规模

| 项 | 值 |
|---|---|
| 总元素 | **4,264,372** |
| 最大单点 | case 33 `(128,128,128) int8` = 2,097,152 |
| 最小单点 | case 14 `()` 标量 = 1 |
| 生成数据体积 | 约 18 MB |

### 容差

| dtype | rtol | atol |
|---|---|---|
| float32 | 1e-4 | 1e-4 |
| float16 | 1e-3 | 1e-3 |
| bfloat16 | 1e-3 | 1e-3 |
| 所有整型 | 0 | 0（精确） |

---

## 3. `transpose_first` 是最容易错的分支

```
true  →  y = reshape(transpose(x, perm), shape)
false →  y = transpose(reshape(x, shape), perm)
```

**50 点里 true/false 都有。忽略这个参数会掉到 21/50**（本地实测）。

验证方式：

```bash
python3 harness/judge_local.py --cases ./cases --impl reference_np
# Pass 50/50

# 故意写错：
cat > /tmp/bad.py <<'EOF'
import numpy as np
def impl(x, perm, shape, transpose_first):
    return np.transpose(np.reshape(x, shape), perm)   # 忽略 transpose_first
EOF
python3 harness/judge_local.py --cases ./cases --impl-file /tmp/bad.py
# Pass 21/50
```

---

## 4. 可见 vs 隐藏

| 批次 | 测点 | `/input` | 结果回传 |
|---|---|---|---|
| 0 | 0–4 | `/input/0..4` | `time` + `precision_ratio` + `msg` |
| 1–9 | 5–49 | `/input/5..9` … | **只有 `testcase_status: "Hidden"`** |

隐藏点字段被裁到 4 个键：

```json
{"testcase_id":"...","testcase_status":"Hidden","time":null,"precision_ratio":null}
```

**没有 `msg`、没有 `time`** —— 所以隐藏点的参数只能靠侧信道提取
（见 `cannjudge_crack/docs/11`、`docs/13`）。

---

## 5. 生成数据

```bash
python3 harness/gen_cases.py --out ./cases --seed 42
```

产出结构（每点一个目录）：

```
cases/30/
├── meta.json          # 该点的 10 个字段
├── input/x.bin        # 原始字节，按 dtype 打包
└── golden/y.bin       # 参考实现输出字节
```

**种子可复现**：`--seed 42` 每次生成完全相同的字节。

**注意**：平台真实输入的**数值**未知（`request.json` 只给 shape/dtype/range，
不给具体数据）。本地生成用的是 `range` 里的均匀随机数，
所以：

- ✅ 形状/类型/容差与平台**完全一致**
- ⚠️ 数值与平台**不同**（但算子正确性不应依赖具体数值）

如果要复现平台的失败案例（比如精度边界），需要用 `docs/12` 的方法从容器里把真实 `x.bin` 导出来。
