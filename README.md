# FiftyEvaluation — ConfusionTransposeD (ICT 2323) 910B4 50 点完整评测环境

1:1 复刻 `https://cannjudge.cn/public/ictcompetition/confusiontransposed`（题号 **2323**，算子 **ConfusionTransposeD**）的本地 **Ascend 910B4 真机 50 点评测环境**。

## 目录结构

```
fiftyevaluation/
├── env.sh                     # 平台对齐环境变量（CANN + 单线程 OMP/MKL/OPENBLAS/TF + TZ=UTC）
├── code/                      # 官方 50 文件算子工程（默认已载入 50/50 通过基线）
│   ├── CMakeLists.txt
│   ├── build.sh
│   ├── op_host/               # 3 个白名单可编辑文件 + CMakeLists.txt
│   ├── op_kernel/             # 4 个白名单可编辑文件 + CMakeLists.txt
│   ├── examples/              # 官方单点示例
│   ├── samples/               # 官方 reference.py / sample.py / case.json
│   └── tests/                 # 官方 UT
├── runner/                    # 910B4 真机 C++ aclnn 50 点执行器（ACL event 纯设备计时，排除 host tiling）
│   ├── CMakeLists.txt
│   └── npu_runner.cpp
├── harness/
│   ├── check_hardware.sh      # 硬件/软件基线自检（910B4 6 项硬指标 + Driver + 环境变量）
│   ├── verify_spec.py         # 50 点规格自洽校验
│   ├── gen_cases.py           # 生成 50 组输入 x.bin + golden/y.bin（全 11 dtype、0D-5D）
│   ├── judge_npu.py           # ★ 910B4 真机 50 点判题器（10 批×5 点串行子进程隔离 + 容差 + 计分）
│   ├── judge_local.py         # 纯 CPU numpy 功能判题器
│   ├── reference_np.py        # numpy-only 参考实现
│   └── check_submit.py        # 提交前白名单 / 512KB / 源码过滤器自检
├── data/
│   ├── cases50.json           # 50 点完整参数（0-4 可见 + 5-49 隐藏）
│   └── cases50.md             # 50 点人读表格
├── templates/
│   ├── official_skeleton/     # 官方原始未修改 7 文件骨架
│   └── baseline_pass50/       # 已验证 50/50 通过的 7 文件基线
└── docs/                      # 平台软硬件基线、判题流程、计分公式与差距清单
```

## 快速开始（Ascend 910B4 真机）

```bash
# 1. 加载平台对齐环境（CANN + 单线程约束）
source env.sh

# 2. 硬件与软件基线自检
bash harness/check_hardware.sh

# 3. 校验 50 点规格
python3 harness/verify_spec.py

# 4. 编译算子工程 + NPU runner 并运行完整 50 点评测（10 批 × 5 点严格串行）
python3 harness/judge_npu.py --build --out-json reports/baseline_event.json

# 5. 使用 CANN msprof 硬件采样模式（1650MHz DVFS 预热 + warm40/5 + 6，与平台同构 MAE=0.08us）
python3 harness/judge_npu.py --msprof --out-json reports/baseline_msprof.json

# 6. ★ 极限优化指明灯模式（全 50 点 warm + 冷 ICache 探针 + >=64KB 冷 L2 真 HBM 带宽探针 + .o/ICache 诊断）
python3 harness/judge_npu.py --opt-compass --calibrate-floor --out-json reports/baseline_compass.json

# 7. 修改 code/op_host/* 或 code/op_kernel/* 后快速复测
python3 harness/judge_npu.py --build --opt-compass --calibrate-floor --out-json reports/exp1.json

# 8. 校验返回 JSON 与 cannjudge GET /api/submissions/<sid> 严格超集对齐（26/26 顶层 + 50/50 测点）
python3 harness/verify_schema.py reports/baseline_compass.json

# 9. 提交前白名单 & 源码过滤器自检
python3 harness/check_submit.py
```

## 常用选项

```bash
# 仅测可见 5 点（快速验证）
python3 harness/judge_npu.py --only 0,1,2,3,4

# 启用批内 fail-fast（与 cannjudge 平台批内报错后后续点 Skipped 语义一致）
python3 harness/judge_npu.py --fail-fast-batch

# 切换官方原始 7 文件骨架 / 50/50 通过基线
cp templates/official_skeleton/op_host/* code/op_host/
cp templates/official_skeleton/op_kernel/* code/op_kernel/

# 纯 CPU 功能校验（不依赖 NPU）
python3 harness/gen_cases.py --out ./cases --seed 42
python3 harness/judge_local.py --cases ./cases --impl reference_np
```

## 关键环境说明

- **硬件 6 项指标全对齐**：Ascend 910B4 / AIC 20 / AIV 40 / HBM 32 GiB / L2 168 MiB / UB 192 KiB / Driver 25.5.1。
- **CANN 版本说明**：平台判题容器使用 CANN 9.1.0；本 910B4 Notebook 宿主机驱动下 CANN 9.1.0 `aclInit` 会触发 `init SoC version failed (500000)`，运行需使用镜像自带的 **CANN 9.2.1**（见 `docs/02-software-stack.md` 与实测验证）。
- **计时说明**：
  - 默认模式（`aclrtEvent`）：`npu_runner` 在 `aclrtRecordEvent` 窗口外完成 host 侧 `aclnnConfusionTransposeDGetWorkspaceSize`（tiling），仅统计设备侧 100 次流水执行耗时（`dev_us`）及单次独立启动耗时（`single_dev_us`）、tiling 耗时（`tiling_us`），全 50 点约 50s，方差极低，适合快速迭代优化。
  - `--msprof` 模式：每批 5 点拉起 `msprof` 硬件采样，解析 `op_summary_*.csv` 中每个测点热身后的 `Task Duration(us)` 与 `aiv_time(us)`，与 cannjudge 平台硬件计时口径对齐。
  - Case 14（0-D 标量 `()`）：CANN `libnnopbase` 的 `NnopbaseAddIntArrayAttr` 对空 `aclIntArray` 返回 `561103`，因此 `npu_runner` 对全空 0-D 标量自动升维为等价的 1-D `{1}`（`perm={0}, shape={1}`，字节内容完全一致）。
- **计时协议与平台等价实测（第一性原理验证）**：
  - `--msprof`（默认 `--profile-mode warm`）：批前 `160 ms` `aclnnAdd` DVFS 升频锁定 `1650 MHz`（防止 `800 MHz` 空闲降频污染 Case 0），每点严格按平台 `runner` 参数执行 `warmup=40`（`>=1 MiB` 为 `5`）+ `iters=6`，取 `msprof` `Task Duration(us)` 6 次均值（与平台 50 MHz `0.020 µs` 量子 `sum(6)/6` 一致）。
  - 经 `baseline_pass50` + `fjnu_pass50` + 4 项真实优化 A/B（`+TPipe` / `ICachePreLoad(4)` / `blk=8` / 冷 L2）交叉验证：
    - `blk=1` 全 9 个独立测点在 `warm40/5+6` 下的 `V4(fjnu) - V0(base)` 差值与平台真值误差 **`MAE = 0.108 µs`**，加上 CANN 9.1.0 vs 9.2.1 空核底板差 **`+2.58 µs`**（`--calibrate-floor`）后与平台绝对耗时误差 **`MAE = 0.08 µs`**（与平台自身 451 次运行噪声 `σ = 0.08 µs` 持平）。
    - **`--opt-compass`（极限优化指明灯）** 在 `warm` 全 50 点之外自动补跑 **Pass B（1650 MHz 单进程冷 ICache 探针）** 与 **Pass C（216 MiB 冲刷冷 L2 真 HBM 带宽探针）** 并检查 `.o` 体积与热点 `icache_miss_rate`，彻底消除 `warm` 单一协议对 `ICachePreLoad(4)`、`blk>1` 多核冷启动及大张量 HBM 带宽的盲区。
  - **JSON 返回格式**：严格超集对齐 cannjudge `GET /api/submissions/<sid>`（26/26 顶层字段 + `files[].editable` + 50/50 `testcase_id` + 8/8 测点字段，含 `verify_schema.py` 自动校验）。
  - **计分公式**：`score = (1/50) × Σ_{i=0..49} 100 / (1 + max(0, log₁.₅(t_i / T_i)))`。隐藏 45 点 `tbest` 不公开，沿用可见 5 点实时 `tbest` 均值用于同机 A/B 对比。
