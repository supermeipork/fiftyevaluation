# 04 · 计分公式与 tbest 语义

> 来源：`cannjudge_crack/docs/05-scoring-and-quota.md`。

---

## 1. 公式

```
score = 2 × Σ(50点) min(1, tbest_i / time_i)^1.8        满分 100
      = 2 × (可见Σ + 隐藏Σ)
```

- `time_i` —— 该点你的实现耗时
- `tbest_i` —— **该点全场最优耗时**（不是你的历史最好，是所有人里最快的）
- 指数 **1.8** —— 比线性更惩罚慢的实现
- 只计 **device 时间**（host tiling 里的 1 ms 忙等探针实证无影响）

### 反推隐藏点水平

已知可见 5 点的 `tbest` 和你的 `time`，可以反解隐藏 45 点的平均水平：

```
hr = ( (score/2 − Σ_visible min(1, tb/t)^1.8) / 45 ) ^ (1/1.8)
```

---

## 2. 可见点 tbest（ConfusionTransposeD 实测）

```
case 0 : 3.583 µs
case 1 : 3.377 µs
case 2 : 3.397 µs
case 3 : 3.467 µs
case 4 : 3.393 µs
```

**设备空 kernel 地板 ≈ 3.58 µs/例。**

⇒ 当 `time` 已经很接近 3.58 µs 时，再优化只能动 0.1–0.3 µs 级别的固定开销
（DMA 条数 / 事件 / 描述符 / Init 条数），不是带宽或多核。

---

## 3. tbest 会漂移

`tbest` 是**动态的**：竞品刷新最优值，你的分数就会**自动下降**，即使代码没变。

实测：同一份代码跨时段自然漂移 **−3.7 分**。

⇒ 不要把某次分数当作绝对水平，只能横向比同一时段的相对差距。

---

## 4. 榜单下发什么

```json
visible: {"_id","id","ID","baseline","tbest","type"}
hidden : {"_id","hidden":true}          ← 无 tbest、无 baseline
```

**连全场最优耗时都不下发 hidden 的。** 所以隐藏 45 点的 `tbest` 只能靠总分反推。

---

## 5. 本地判题的计分

`harness/judge_local.py` 的实现：

```python
def score_point(t_us, tbest_us):
    if not t_us or t_us <= 0:
        return 0.0
    return min(1.0, tbest_us / t_us) ** 1.8

score = 2.0 * sum(score_point(t, tb) for t, tb in zip(times, tbests))
```

### 关键限制

| 项 | 本地 | 平台 |
|---|---|---|
| 可见 5 点 tbest | 有实测值 | 有 |
| 隐藏 45 点 tbest | **无**，默认复用可见均值 | 有（不下发） |
| `time` 来源 | 本地 CPU/模拟器 | 910B4 device |

**所以本地分数只是"相对趋势指标"，不是平台分。**

判断本地优化有没有效，正确用法是：

```
同一批 cases、同一台机器、同一版本代码 → 改一处 → 再跑 → 比 times 变化
```

而不是看绝对分数。

---

## 6. 排名口径

平台 `ranking_submission_mode` 有两种：

| 值 | 含义 | ICT 十题 |
|---|---|---|
| `latest` | 只取**最新一次**提交 | ✅ 全部 |
| `best` | 取历史最好 | 少数克隆题 |

**`latest` 是陷阱**：失败的提交会覆盖历史 Pass 记录。
实测事故 —— 向 8 道题提交占位代码后，排行榜记录全变 `Compile Error`，分数归零。

⇒ 在 `latest` 模式下，任何测试提交都必须用真实可 Pass 的代码。
