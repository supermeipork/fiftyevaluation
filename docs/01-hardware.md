# 01 · 硬件清单（买什么 / 怎么验）

> 来源：`cannjudge_crack/docs/07-hardware.md`、`docs/09-environment.md`（容器内探针实测）。
> 全部是**实测值**，不是厂商规格书。

---

## 1. NPU：Ascend 910B4

### 必须对上的 6 个数字

| 项 | 值 | 字节数 |
|---|---|---|
| 型号 | **Ascend 910B4** | — |
| AI Core（AIC） | **20** | — |
| Vector Core（AIV） | **40** | — |
| Cube Core | **20** | — |
| HBM | **32 GiB** | 34,359,738,368 |
| L2 | **168 MiB** | 176,160,768 |
| UB | **192 KiB** | 196,608 |

### 为什么必须一模一样

计分的分母 `tbest` 是**全场最优耗时**，而耗时由这些硬件参数决定：

- AIV=40 → `GetBlockIdx` 上限 40，tiling 的分核策略按 40 写
- L2=168 MiB → 决定大 shape 能否整块走 L2 复用
- HBM=32 GiB → 决定最大可分配
- UB=192 KiB → 决定单次搬入上限

**少一个核、少 72 MiB L2，tiling 参数就得重算，耗时对不上，分数不可比。**

### L2 的坑（务必注意）

外部资料常写 910B4 的 `l2_size = 96 MiB`，**实测是 168 MiB**。

按 96 MiB 估会过早判定「大 shape 掉出 L2」而切小 tile；按 168 MiB 可以保留更多整块走 L2 复用。
这个差异直接体现在 tiling 分块决策上。

### 型号判定方法（实测）

容器内 kernel 里读 `GetBlockIdx` 上限：

```
VEC TAG=VEC1;cores=40;rd=4;d0=1
```

四个候选 ini 里只有 `Ascend910B4-1.ini` 的 `vector_core_cnt` 是 40（B1/B2/9382 均为 48）。

配置文件位置：

```
/home/judge/Ascend/cann-9.0.0/aarch64-linux/data/platform_config/
├── Ascend910B1.ini      AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
├── Ascend910B4-1.ini    AIC 20 / AIV 40 / 32 GiB / L2 168 MiB   ← 平台用这个
├── Ascend910B2.ini      AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
└── Ascend910_9382.ini   AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
```

### 一个反直觉的事实

容器内**没有设备节点透传**：

```
/usr/local/Ascend/driver/device_count    → ENOENT
/etc/ascend_install.info                 → ENOENT
/sys/class/devdrv_manager/version        → ENOENT
```

`GetCoreNumAiv()=40` 是 runner 通过 **tiling 上下文下发**的，不是从 `/dev/davinci*` 或 sysfs 现查。

⇒ **实操含义**：在 tiling 里读 `GetCoreNumAiv()` 拿 40 是对的；
但不要指望读 sysfs 判断型号，型号只能靠 `platform_config/*.ini` 反推。

---

## 2. 宿主

| 项 | 值 | 来源 |
|---|---|---|
| 内存 | **1.47 TiB**（`MemTotal: 1,579,637,336 kB`） | `/proc/meminfo` |
| CPU 核数（容器可见） | **24** | `/proc/cpuinfo` |
| 实际 vCPU | **192**（`Cpus_allowed_list: 0-191`） | `/proc/self/status` |
| 磁盘 | `/dev/sda2` rootfs、`/dev/sdb` 数据 | `/proc/self/mountinfo` |
| 内核 | `5.15.0-91-generic` | `/proc/version` |
| 宿主名 | `liteserver-dae7-smoke-5` | `/proc/sys/kernel/hostname` |

### 容器只看到 24 核但宿主有 192 核

`/proc/cpuinfo` 里 `processor` 条目是 24（cgroup 限制），
但 `/proc/self/status` 的 `Cpus_allowed_list: 0-191` 暴露了宿主真实核数。

⇒ **判题机是 192 vCPU 的大机器，每个容器限 24 核。**

### 内存 1.47 TiB 的意义

不是给单个容器用的。判题机同时跑多个容器（不同提交），共享这 1.47 TiB。

⇒ 如果你只搭一台单机，内存不需要 1.47 TiB；但如果要**并发复刻多提交场景**，内存要够。

---

## 3. 硬件自检

用 `harness/check_hardware.sh` 一把过：

```bash
bash harness/check_hardware.sh
```

它会检查：

- `npu-smi info` 的型号、AIC/AIV 数、HBM
- `platform_config/*.ini` 的 `l2_size` / `ub_size`
- `/proc/meminfo`、`/proc/cpuinfo`、`/proc/self/status`
- CANN 与 Driver 版本
- 逐项和平台基线比对，输出 ✓/✗

---

## 4. 如果你没有 910B4

| 场景 | 可行做法 | 结论可信度 |
|---|---|---|
| 只验功能正确性 | 纯 CPU + `harness/reference_np.py` | **高**（50/50 已校验） |
| 验 tiling 逻辑 | CPU 模拟器（`tikicpulib`） | 中（能验分支，不验性能） |
| 验性能分数 | **必须真机 910B4** | — |
| 用 910B1/B2/910_9382 代替 | 不可行 | 核数/L2 不同，耗时不可比 |

**没有 910B4 就别追求"一模一样的性能环境"** —— 那不成立。
把精力放在功能正确性上，用 `docs/08-gaps.md` 的清单明确哪些能信、哪些不能。
