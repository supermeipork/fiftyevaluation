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
python3 harness/judge_npu.py --build --out-json reports/baseline.json

# 5. 修改 code/op_host/* 或 code/op_kernel/* 后快速复测
python3 harness/judge_npu.py --build --out-json reports/exp1.json

# 6. 提交前白名单 & 源码过滤器自检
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
- **计时说明**：`npu_runner` 在 `aclrtRecordEvent` 窗口外完成 host 侧 `aclnnConfusionTransposeDGetWorkspaceSize`（tiling），仅统计设备侧 kernel 执行耗时（同时输出 `dev_us` 批量流水均值与 `single_dev_us` 单次独立启动中位数及 `tiling_us`）。由于隐藏 45 点的平台 `tbest` 不公开，总分仅用于同机 A/B 相对对比。
