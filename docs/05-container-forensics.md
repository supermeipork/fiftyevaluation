# 判题运行时容器取证（exploit · 2026-12-02 02:20–02:40 UTC）

原语：`POST /api/submissions/submit` → problem **2524 Add**（contest `6a9644c4bf41025d606e16b6`，ledger=**open**，50 次/账号/天）→
`kernel.asc` 的 `run_kernel` 在**判题容器 PID 1 进程内**执行（宿主侧 C++），
`std::ifstream` 读任意路径 + `throw std::runtime_error(b64(...))` 原样回传 `result[0].msg`。

工具：`mkprobe.py`（9 个探针模块，路径全部 `int[]` 逐字节拼，规避 `/` 字面量重写）、`sub.py`（提交 + 轮询 + b64 解码）。

## 0. 结论（一句话）

**判题容器里没有任何可复用凭据**：环境变量 24 个全是 CANN/LD_AUDIT/PROFILER；无 `/etc/{hosts,resolv.conf,passwd,hostname}`；
`/judge` 只有 `runner`/`observer.so`/`results.pipe`，`/package` 只有 `libkernel.so`；无网卡、无监听端口、无 unix socket、无路由 ⇒
**Mongo/Redis 不可达，OBS AK/SK 不落容器，runner 里也无硬编码口令**。
唯一 token 形态物是 runner argv 里的 64 hex —— **同一份代码两次提交值不同（`b9dd631a…` vs `66999a57…`），是 per-run nonce，不可复用**。

## 1. 环境变量（`/proc/self/environ`，24 个，全量）

```
LD_AUDIT=/judge/observer.so        PYTHONHASHSEED=0      PWD=/work            TZ=UTC
OPENBLAS_NUM_THREADS=1             HOME=/tmp/home        LANG=C.UTF-8         TMPDIR=/tmp
CMAKE_PREFIX_PATH=/home/judge/Ascend/cann-9.0.0/toolkit/tools/tikicpulib/lib/cmake:/home/judge/Ascend/cann-9.0.0/lib64/cmake
PROFILER_SAMPLECONFIG={...2943B... "app_dir":"/work","result_dir":"/output/profile","msprofBinPid":3721778}
TOOLCHAIN_HOME=/home/judge/Ascend/cann-9.0.0/toolkit
ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.0.0
PYTHONPATH=/home/judge/Ascend/cann-9.0.0/python/site-packages:/home/judge/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe:
ASCEND_CUSTOM_OPP_PATH=/package     SHLVL=0
TF_NUM_INTEROP_THREADS=1            ASCEND_OPP_PATH=/home/judge/Ascend/cann-9.0.0/opp
LD_LIBRARY_PATH=/home/judge/Ascend/cann-9.0.0/lib64:...:/usr/local/Ascend/driver/lib64/driver
ASCEND_AICPU_PATH=/home/judge/Ascend/cann-9.0.0
OMP_NUM_THREADS=1                   PATH=/home/judge/Ascend/cann-9.0.0/bin:...:/usr/bin:/bin:/sbin
ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.0.0
MKL_NUM_THREADS=1                   TF_NUM_INTRAOP_THREADS=1
```

`/proc/1/environ` 与 `/proc/self/environ` **逐字节一致**（同一进程，`NSpid:1`）。

**命中判定（任务给的判断标准）**：`MONGO/DB_/REDIS/S3/OBS/ACCESS_KEY/SECRET/TOKEN/JUDGE_/AUTH/PASS/SSH` —— **零命中**（`/judge/observer.so` 是 LD_AUDIT 库路径，非凭据）。

## 2. `/proc/1/cmdline`（runner 启动参数）

```
/judge/runner /package/libkernel.so 3 0,1,2,...,14 6 100000 <64hex> 40 1 0 1 40,40,...,5,5 1,1,...,0,0
                ^lib        ^mode ^用例列表  ^    ^上限 ^nonce   ^核数 ^…  (argv 以 \0 分隔)
```
两次提交（同一份代码）：`b9dd631a4b6565c33958ca7a26b14812c075e3e6810d9c06d4400fc644ce8487`（mode=3）/
`66999a570d5b9190dea8d6c8a1a9db626b47bfd44aef5cad7c1789621df4da5b`（mode=2）→ **per-run 变化，非固定密钥、非包哈希可复用物**。
唯一进程就是 PID 1（`/proc` 数字目录只有 `1`）⇒ 私有 pid ns，看不到宿主进程。

## 3. 隔离与权限（`/proc/self/status`）

```
Name: runner   Pid: 1   Threads: 27
Uid/Gid: 1001 1001 1001 1001    Groups: 65534 1001
CapInh/Prm/Eff/Bnd/Amb: 0000000000000000   ← 零 capability
NoNewPrivs: 1
Seccomp: 2   Seccomp_filters: 9            ← fork/execve 双层拦截（p10 已实测 EPERM）
Cpus_allowed_list: 0-191                   ← 宿主 192 vCPU
cgroup: 0::/                                ← cgroup v2 root
```

## 4. 网络：彻底不可用（`/proc/net/*`）

| 文件 | 内容 |
|---|---|
| `/proc/net/tcp` | **仅表头，0 条** |
| `/proc/net/tcp6` | 仅表头 |
| `/proc/net/unix` | `Num RefCount Protocol` 仅表头，**0 个 socket** |
| `/proc/net/arp` | 仅表头 |
| `/proc/net/dev` | 只有 `lo`，收发 **0 字节** |
| `/proc/net/fib_trie` | 只有 `127.0.0.0/8`、`127.0.0.1/32`、`127.255.255.255` |
| `/proc/net/route` | 空 |
| `/etc/resolv.conf`、`/etc/hosts` | **ENOENT** |

⇒ 无法从判题容器直连 Mongo/Redis/3000/8080（与 p8 的 getifaddrs 结论互证：只有 lo）。

## 5. mountinfo：宿主侧路径全暴露

容器 rootfs 是 tmpfs（`/newroot`，ro），宿主 **同一 tmpfs（0:37，size=314572800k≈300 GB）** 上按提交号切开：

```
/submission-1692083/execution/public/work          -> /work          (rw)
/submission-1692083/execution/public/output        -> /output        (rw)
/submission-1692083/trusted-judges/public          -> /judge/runner  (ro)
/submission-1692083/trusted-judges/public-observer.so -> /judge/observer.so (ro)
/submission-1692083/install/runtime                -> /package       (ro)
```

宿主根盘 `/dev/sda2`（ext4, rw）以 ro bind 进容器的路径：

```
/usr/bin /usr/lib /usr/share /usr/libexec /usr/include /usr/local/lib /usr/local/bin /usr/sbin
/usr/local/Ascend/driver
/home/judge/Ascend                       （+ 二级 bind cann-9.0.0）
/home/judge/cannjudge-python-v4          （判题用 python venv：TF/torch，5668008B 的 python3.10）
/etc/{ld.so.cache,localtime,os-release,alternatives}
sysfs /sys/devices/system/cpu
devtmpfs: /dev/davinci0 -> /davinci3, /dev/davinci_manager, /dev/devmm_svm, /dev/hisi_hdc
```

**可复用性判断**：容器只拿到自己那棵 `submission-1692083` 子树（1692083 = 本次提交的自增 ID），
父目录 `submission-*` 的**兄弟节点不可达**（无 CAP_SYS_ADMIN、NoNewPrivs、bind mount 根即边界），
所以**读不到别人提交的源码**。宿主路径模式已确认，可用于推断判题机目录布局。

## 6. 目录与文件清单（实测）

```
/judge         results.pipe:0  observer.so:283112  runner:129792
/package       libkernel.so:598840                     ← 本次提交编译产物
/work          <空>                                     ← tiling 时 work 还是空的
/output        profile/                                 ← profile 下有
                3222789_profiling_output_record:94
                PROF_000001_20261202023242778_00000001AIJDGMKQ/
/tmp           home/                                     ← HOME=/tmp/home
/etc           alternatives/ os-release:386 localtime:561 ld.so.cache:30387   （无 hosts/passwd/hostname/resolv.conf）
/home          judge/
/home/judge    Ascend/ cannjudge-python-v4/
/root          EOPENDIR（不存在/无权限）
/              input package judge output work tmp dev proc home sys etc lib sbin bin usr
/usr/local     Ascend bin lib
/var /run /opt /data   EOPENDIR（不存在）
```

**凭据类文件逐个探过**：`/home/judge/.obsutilconfig` ND、`/home/judge/.ssh/id_rsa` ND、`/home/judge/.ssh/config` ND、
`/home/judge/.pip/pip.conf` ND、`/home/judge/cannjudge-python-v4/pyvenv.cfg` = `home = /usr/bin / 3.10.12`（无凭据）。
`/home/judge/cannjudge-python-v4` 递归遍历（深度 6，跳过 site-packages）= **31 个文件**，全是 venv 的 bin/ 启动脚本 + pyvenv.cfg + man，**没有配置/judge 业务代码**。

## 7. 二进制扫描（找硬编码地址/凭据）

| 目标 | 大小 | 关键字命中 |
|---|---|---|
| `/judge/runner` | 129,792 | `mongo/mongodb/secret/passw/token/obs_/access_key/http/redis/mysql/jdbc/api//credential` **全 0 命中**。只有 `JUDGE_CALL %d %d %d %u %u`、`JUDGE_CPU`、`JUDGE_ERROR %s`、`cannjudge_entry_run_kernel`、`/judge/results.pipe`、`/judge/observer.so`、`cannjudge_observer_control`、`case ID mismatch`、符号 `judge_digest`（自带 SHA256） |
| `/judge/observer.so` | 283,112 | `mongo/secret/passw/token/access_key/https:///host=/jdbc/mysql/redis/credential` **全 0 命中**；只有 ACL/`aclrtMalloc*` 符号与 `forbidden_control`/`unsupported_memory` 策略串 |

## 8. fd 表（`/proc/self/fd`）

```
0->/dev/null  1->pipe  2->pipe
3,4,5,9,10,11,12->/dev/davinci_manager   6,7,8,13,14->/dev/hisi_hdc    15->/proc/1/fd    210->/judge/results.pipe
```
（15/210 就是 p10 里"保留描述符"的来源；`/judge/results.pipe` 只写不可读，`ifstream` 打开即失败。）

## 9. 宿主身份（任务问的"内部主机名"）

```
/proc/sys/kernel/hostname  = liteserver-dae7-smoke-5
/proc/sys/kernel/random/boot_id = c39949ac-f41e-4384-abe5-9b5f961df94f
/proc/sys/kernel/osrelease = 5.15.0-91-generic
/proc/version              = Linux version 5.15.0-91-generic (buildd@bos03-arm64-015) #101-Ubuntu SMP Tue Nov 14 13:29:11 UTC 2023
/etc/os-release            = Ubuntu 22.04.4 LTS (jammy)
driver version.info        = 25.5.1 / ascendhal 7.35.23 / V100R001C23SPC006B220（兼容 V100R001C19–C23）
```
注：题 2524 绑定 **CANN 9.0.0**（`/home/judge/Ascend/cann-9.0.0`），与 ICT 10 题的 9.1.0 同机不同 bind —— 这条差异已在 mountinfo 里坐实（582/585 两层 bind）。

## 10. 顺带确认：用例数据可读（既有通道）

`/input` 下 `0..14` 共 15 个目录，每个 `x1.bin x2.bin request.json`：
```
/input/0/request.json = {"function":"impl","inputs":[{"name":"x1",...,"dtype":"float32","shape":[1,4,2,2],"bytes":64,"sha256":"61295c..."},...],
                         "outputs":[{"name":"y",...,"rtol":0.0001,"atol":0.0001}],"attributes":{}}
```
与 `docs/12` 的 dump5 通道一致（本题 15 个测点全在本容器内，无隐藏批）。

## 11. 无成果原因与下一步

- 容器 = 一次性 tmpfs + 只读宿主 bind + 零 cap + 9 层 seccomp + LD_AUDIT + 私有 pid/net ns ⇒
  **不存在可落地的持久凭据**，也没有第二条出网通道；想拿 Mongo/OBS 凭据只能从**宿主侧 Node 进程**（judge worker）拿，
  而它不在本容器可见范围内（`/proc` 只有 PID 1，`/var` `/run` 不存在，无 docker.sock）。
- 唯一还没闭环的是"写"：本通道内 `throw` 能读不能写；结合 vuln#1（path 白名单绕过）可写工程目录，
  但落点是否在判题机宿主上仍未被证明（p8/vuln#1 已试过 webroot 回读，全 SPA 回退）。
- 建议下一步（给指挥）：把预算投到**平台侧业务面**（越权/数据导出/账号）而不是判题容器；
  若仍要碰容器，唯二剩项是 `/judge/results.pipe` 行协议伪造（需 host 侧 identity，p10 已证伪）与
  `/output/profile/*_profiling_output_record`(94B) 格式逆向（价值低）。

## 附：本轮提交台账（全部 `Runtime Error` = 探针正常 throw，非编译失败）

| tag | 账号 ID | problem | 内容 |
|---|---|---|---|
| p_env / p_env2 | 16976 / 17349 | 2524 | environ( self/1 ) + cmdline，两次对比 nonce |
| p_files | 16994 | 2524 | hosts/resolv/cgroup/hostname/passwd/status/mountinfo/route |
| p_dirs | 16989 | 2524 | /judge /package /work /output /tmp /etc /home /root 列表 |
| p_runner | 16990 | 2524 | runner + libkernel.so 关键字扫描 |
| p_mount | 16978 | 2524 | mountinfo 900–4300B + mounts + fib_trie |
| p_net | 16988 | 2524 | tcp/tcp6/unix/dev/arp |
| p_home | 17003 | 2524 | /home/judge 树 + 凭据文件（首次因读目录抛异常失败） |
| p_fd | 17193 | 2524 | fd 表 + /judge 属主 + results.pipe |
| p_py | 17004 | 2524 | venv 递归 31 文件 + 关键字扫描 |
| p_obs | 17214 | 2524 | observer.so 关键字扫描 |
| p_root | 17213 | 2524 | / /usr/local /var /run /opt /data |
| p_proc | 17192 | 2524 | cmdline/version/os-release/进程表/凭据文件 |
| p_inp | 17347 | 2524 | /input 与 request.json |
| p_host / p_host3 | 17350 / 17351 | 2524 | hostname/boot_id/kernel/driver |
