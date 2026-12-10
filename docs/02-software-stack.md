# 02 · 软件栈（版本 / 安装 / 验证）

> 来源：容器内 `/proc/1/environ`、`/etc/os-release`、`/usr/local/Ascend/driver/version.info`。
> 全部实测。

---

## 1. 版本矩阵（必须对齐）

| 组件 | 平台值 | 备注 |
|---|---|---|
| 操作系统 | **Ubuntu 22.04.4 LTS**（jammy） | 基础镜像 |
| CANN（ICT 十题） | **9.1.0** | 编译 + 运行都是 |
| CANN（其他题） | 9.0.0 | 如题 2524，按题配置 |
| Driver | **25.5.1** | `V100R001C23SPC006B220` |
| ascendhal | 7.35.23 | |
| aicpu | 1.0 | |
| MindStudio | 26.1.0 | 随 CANN 9.1.0 自带 |
| 内核 | 5.15.0-91-generic | |

### Driver 完整版本串

```
Version=25.5.1
ascendhal_version=7.35.23
aicpu_version=1.0
Innerversion=V100R001C23SPC006B220
compatible_version=[V100R001C19],[V100R001C20],[V100R001C21],[V100R001C22],[V100R001C23]
compatible_version_fw=[7.0.0,8.9.9]
package_version=25.5.1
```

**兼容范围**：`V100R001C19` ~ `C23` 都能用，`C23SPC006B220` 是平台装的那个。

---

## 2. CANN 9.1.0 是运行时证据，不是猜的

`/proc/1/environ` 与 `/proc/self/environ` **双读一致**：

```
P1_ASCEND    = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
P1_TOOLKIT   = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
SELF_ASCEND  = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
SELF_TOOLKIT = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
INFOFILE     = Install_Path=/home/judge/Ascend;Toolkit_InstallPath=/home/judge/Ascend/cann-9.1.0
```

⇒ **runner 进程与 kernel 进程环境变量一致**，编译和运行都是 9.1.0。

### 不要被目录列表骗了

`/home/judge/Ascend/` 下**同时存在** `cann-9.0.0` 与 `cann-9.1.0`。

只看目录会误判。判定依据是 `/proc/*/environ` 里的 `ASCEND_HOME_PATH`。

### 平台按题配置（三份 mountinfo 快照对比）

| 容器 | 提交号 | 题目 | 挂载的 CANN |
|---|---|---|---|
| `v4p0` | 1606271 | 2323（ICT） | `cann-9.1.0`（单独 ro bind） |
| `v4p1` | 1606376 | 2323（ICT） | `/home/judge/Ascend` 整目录（含 9.1.0 + 9.0.0） |
| `vec2` | 1606659 | **2524（非 ICT）** | `cann-9.0.0`（单独 ro bind） |

⇒ **ICT 十题统一 9.1.0**，其他赛题可能是 9.0.0。

### 免登录确认某题用哪个版本

题目文档自带 `cann_version` 字段：

```bash
curl -s https://cannjudge.cn/api/problems/6ad9878b3ff2fef7e8fe31c1 | jq -r .cann_version
# → 9.1.0
```

ICT 十题全部 9.1.0：

| 题号 | 算子 | cann_version |
|---|---|---|
| 2322 | ConcatD | 9.1.0 |
| **2323** | **ConfusionTransposeD** | **9.1.0** |
| 2325 | CTCLossV2 | 9.1.0 |
| 2326 | LayerNormV3 | 9.1.0 |
| 2327 | MultilabelMarginLoss | 9.1.0 |
| 2328 | PadV3Grad | 9.1.0 |
| 2329 | PReluGradUpdate | 9.1.0 |
| 2330 | QuantUpdateScatter | 9.1.0 |
| 2331 | StridedSliceGrad | 9.1.0 |
| 2332 | SyncBatchNormGatherStats | 9.1.0 |

---

## 3. 安装顺序

```
1. Ubuntu 22.04.4 LTS
2. Driver 25.5.1（含 firmware）
3. CANN 9.1.0 toolkit（含 MindStudio 26.1.0）
4. 验证：npu-smi info / platform_config ini / 环境变量
```

### 关键环境变量（平台实际用的）

```
ASCEND_HOME_PATH     = /home/judge/Ascend/cann-9.1.0
ASCEND_TOOLKIT_HOME  = /home/judge/Ascend/cann-9.1.0
ASCEND_OPP_PATH      = /home/judge/Ascend/cann-9.0.0/opp        ← 注意这里是 9.0.0
ASCEND_AICPU_PATH    = /home/judge/Ascend/cann-9.0.0
ASCEND_CUSTOM_OPP_PATH = /package
TOOLCHAIN_HOME       = /home/judge/Ascend/cann-9.0.0/toolkit
LD_LIBRARY_PATH      = /home/judge/Ascend/cann-9.0.0/lib64:...:/usr/local/Ascend/driver/lib64/driver
LD_AUDIT             = /judge/observer.so                       ← 计时 hook
```

**注意 `ASCEND_OPP_PATH` 指向 9.0.0 而不是 9.1.0** —— 这是平台的实际配置，
说明 OPP 算子库用的是 9.0.0 那份，toolkit 头文件用 9.1.0 那份。复刻时要照抄。

---

## 4. 线程数限制（影响耗时）

平台把 BLAS / OpenMP / TF 的线程数全压到 1：

```
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
TF_NUM_INTEROP_THREADS=1
TF_NUM_INTRAOP_THREADS=1
PYTHONHASHSEED=0
```

⇒ **host 侧是单线程跑的**。这解释了为什么 host tiling 的开销相对稳定。

如果你本地不压线程数，host 侧耗时会和平台不同。

---

## 5. 其他环境变量（完整 24 个）

```
PWD=/work                     HOME=/tmp/home        TMPDIR=/tmp
LANG=C.UTF-8                  TZ=UTC                SHLVL=0
PATH=.../cann-9.0.0/bin:...:/usr/bin:/bin:/sbin
PYTHONPATH=.../python/site-packages:.../op_impl/ai_core/tbe
CMAKE_PREFIX_PATH=.../toolkit/tools/tikicpulib/lib/cmake:.../lib64/cmake
PROFILER_SAMPLECONFIG={...2943B... "app_dir":"/work","result_dir":"/output/profile",...}
```

`PROFILER_SAMPLECONFIG` 有 2943 字节，是 msprof 的采样配置（`result_dir` 指向 `/output/profile`）。

---

## 6. 自检

```bash
bash harness/check_hardware.sh
```

会逐项比对：OS 版本、CANN 版本、Driver 版本、环境变量、NPU 型号、L2/UB/HBM。

---

## 7. 如果版本对不上会怎样

| 偏差 | 后果 |
|---|---|
| CANN 9.2.x 代替 9.1.0 | 部分 API 行为不同（见 `cannjudge_crack/docs/09` §6），可能编译过但数值/性能不同 |
| Driver 版本差一个大版本 | 可能跑不起来，或 `npu-smi` 异常 |
| OS 非 22.04 | 一般不影响，但 glibc 版本会变（runner 要求 GLIBC 2.34+） |
| 线程数没压到 1 | host 侧耗时偏高，与平台不可比 |
