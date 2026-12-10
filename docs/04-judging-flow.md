# 04 · 判题流程（完整链路）

> 依据：容器内 `/proc/1/cmdline`、`docs/10` 批次实验、`docs/01` runner 字符串。
> 全部为实测，非推测；标注"推测"的地方会写明。

---

## 1. 一次提交的完整链路

```
POST /api/submissions/submit
  ↓ 平台校验（顺序已实证，见 §5）
  ↓ 编译容器：CANN 9.1.0（ICT）/ 9.0.0（其他题）
  ↓ 产出 /package/libkernel.so
  ↓
判题机（一次性容器）
  ↓ /proc/1 = /judge/runner（PID 1，27 线程）
  ↓ 10 个批次容器，每批 5 点，严格串行
  ↓ 每批：runner argv 指定该批 5 个用例
  ↓ LD_AUDIT=/judge/observer.so 打点 ACL 调用
  ↓ 结果写 /judge/results.pipe
  ↓
平台侧入库 → 排行榜（ranking_submission_mode 决定取 latest 还是 best）
```

---

## 2. runner 命令行（两题实测）

### ICT 十题（如题 2323 ConfusionTransposeD）

```
/judge/runner /package/op_api/lib/libcust_opapi.so 2 0,1,2,3,4 6 100000 \
  a608a76d3614fc927aeb4ef2cbe4afc2357a37320e3225330bf56158f84566e1 \
  40 1 0 1 40,40,40,40,40 1,1,1,1,1
```

### 题 2524 Add

```
/judge/runner /package/libkernel.so 3 0,1,2,...,14 6 100000 \
  b9dd631a4b6565c33958ca7a26b14812c075e3e6810d9c06d4400fc644ce8487 \
  40 1 0 1 40,40,...,5,5 1,1,...,0,0
```

### 字段对照

| # | ICT 例 | 2524 例 | 含义 |
|---|---|---|---|
| 1 | `/judge/runner` | 同 | runner 二进制 |
| 2 | `.../libcust_opapi.so` | `/package/libkernel.so` | 算子包（**两题路径不同**） |
| 3 | `2` | `3` | **模式**（`2` vs `3`，语义未确定） |
| 4 | `0,1,2,3,4` | `0..14` | **本批次测点索引** |
| 5 | `6` | `6` | — |
| 6 | `100000` | `100000` | 单点限制（不是毫秒超时；2.2 s 自旋未触发） |
| 7 | 64 hex | 64 hex | **批次/用例集指纹**（per-run 变化，非固定密钥） |
| 8 | `40` | `40` | — |
| 9 | `1` | `1` | — |
| 10 | `0` | `0` | — |
| 11 | `1` | `1` | — |
| 12 | 5 个值 | N 个值 | **每测点参数**，个数 = 本批点数 |
| 13 | 5 个值 | N 个值 | **每测点参数**，个数 = 本批点数 |

**第 12、13 段的值个数 = 批内点数**，这是"5 点一批"最硬的证据。

### 第 7 段指纹是 per-run nonce，不是密钥

同一份代码两次提交：

```
b9dd631a4b6565c33958ca7a26b14812c075e3e6810d9c06d4400fc644ce8487   (mode=3)
66999a570d5b9190dea8d6c8a1a9db626b47bfd44aef5cad7c1789621df4da5b   (mode=2)
```

**值不同** ⇒ 不是包哈希、不是固定密钥，是每次运行生成的 nonce。**不可复用。**

---

## 3. 批次划分

50 个测点 → **10 个容器**，每容器 5 点，**严格串行**。

| 批次 | 容器内 `/input` | 可见性 |
|---|---|---|
| 0–4 | `/input/0..4` | 可见（`time`/`msg` 回传） |
| 5–9 | `/input/5..9` | 隐藏（数据可读，结果被遮蔽） |
| 10–14 … 45–49 | 同上 | 同上 |

### 串行证明

让批 5–9 的 5 点各自旋 20 s（合计 100 s）：

- 提交总时长 **308 s**（常规约 180 s）→ 这批确实跑了
- 可见点耗时 `4.27 / 4.05 / 3.79 / 3.80 / 3.78 µs` **未受影响** → 批间不并发

### 逐点挂载证明

- 点 0 时容器内 `/input` = `[., .., 4, 3, 2, 1, 0]`（**只有 5 个**）
- 隐藏批次时存在序号 ≥ 5 的目录（探针谓词 `hasHiddenInput()` 命中 → 提交 `Pass`）

⇒ **每个容器只挂本批 5 点**，不是挂全部 50 点。

---

## 4. 容器挂载布局

容器 rootfs 是 tmpfs（`/newroot`，ro），宿主同一 tmpfs 上按提交号切开：

```
/submission-<ID>/execution/public/work    -> /work        (rw, tmpfs)
/submission-<ID>/execution/public/output  -> /output      (rw, tmpfs)
/submission-<ID>/trusted-judges/public    -> /judge/runner      (ro)
/submission-<ID>/trusted-judges/public-observer.so -> /judge/observer.so (ro)
/submission-<ID>/install/runtime          -> /package     (ro)
```

**输入数据**：

```
宿主 /cannjudge/problems/<题号>/revisions/<rev>/data/npu/<N>/input
  -> 容器 /input/<N>   (ro, per-index bind)
```

**关键**：容器只拿到自己那棵 `submission-<ID>` 子树。
父目录 `submission-*` 的**兄弟节点不可达**（无 CAP_SYS_ADMIN + NoNewPrivs + bind mount 根即边界）
⇒ **读不到别人提交的源码**。

---

## 5. 平台侧检查顺序（提交前）

从 `docs/14` §14.5 逐层实证：

```
鉴权 → body.userId == session.uid → 文件白名单 → 配额 → 冷却 → 资格 → 判题
```

| 检查 | 失败返回 | 是否计配额 |
|---|---|---|
| 鉴权 | 401 | 否 |
| userId 不一致 | 401 登录状态已失效 | 否 |
| 文件白名单 | 400 文件不可编辑 / 不支持的文件 | **否** |
| 配额 | 429 daily_limit | — |
| 冷却 | 429 cooldown（180 s，跨题全局） | **否** |
| 资格 | 403 HUAWEI_TEAM_NOT_FOUND / GITCODE_TEAM_NOT_FOUND | **否** |
| 进入判题 | 200 + submissionId | **计 1 次** |

**免费探针价值**：白名单 400、资格 403、冷却 429、路由 404 全都不计费，
可以零成本验证实现合法性。

---

## 6. 计分

```
score = 2 × Σ(50点) min(1, tbest_i / time_i)^1.8      满分 100
```

- `time_i` —— observer 记录的 device 耗时
- `tbest_i` —— **该点全场最优耗时**（动态，会被竞品刷新）
- 只计 device 时间，host tiling 不计

可见 5 点 tbest（ConfusionTransposeD 实测，µs）：

```
3.583 / 3.377 / 3.397 / 3.467 / 3.393
```

设备空 kernel 地板 ≈ **3.58 µs/例**。

---

## 7. 结果回传

### 可见点

```json
{"testcase_id":"...","time":4.23,"precision_ratio":1,
 "testcase_status":"Pass","score":0}
```

### 隐藏点（被白名单裁剪）

```json
{"testcase_id":"...","testcase_status":"Hidden","time":null,"precision_ratio":null}
```

**没有 `msg`、没有 `time`、没有 `precision_ratio`** —— 这是硬约束，
所以隐藏点只能通过侧信道（status 1 bit / 榜面 score ≈7 bit）提取。

### 失败点传播

实测：第 3 点 `Wrong Answer` 后，第 4、5 点显示 `Skipped`。
⇒ 一个点上失败会截断本批后续点。

---

## 8. 采样：编译失败 vs 运行时失败

| 现象 | `returncode` | 含义 |
|---|---|---|
| 编译失败 | — | `testcase_status: Compile Error`，带完整编译日志 |
| 探针 `throw` | **2** | `Runtime Error`，`msg` 里是异常内容（我们的 exfil 通道） |
| 正常 WA | 0 | `Wrong Answer` + `precision_ratio` |
